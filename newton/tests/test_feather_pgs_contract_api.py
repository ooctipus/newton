# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The public API of SolverFeatherPGS: diagnostics, construction, capacity, teardown, reset and notify.

A contract module: :mod:`newton.tests.test_feather_pgs_contract_lint` keeps it on the public API.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch, sentinel

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverFeatherPGS
from newton.tests import feather_pgs_scenes as scenes
from newton.tests.unittest_utils import add_function_test, get_test_devices

# ---------------------------------------------------------------------------------------------------------------------
# diagnostics
#
# The ``diagnostics`` option of SolverFeatherPGS: what it reads out, never what it computes.
#
# Every check reads the public API: the constructor, :meth:`~newton.solvers.SolverFeatherPGS.step`, the options record
# of :meth:`~newton.solvers.SolverFeatherPGS.get_path_selection` and the readouts
# (:meth:`~newton.solvers.SolverFeatherPGS.read_audit`,
# :meth:`~newton.solvers.SolverFeatherPGS.constraint_row_watermarks`). The stage-3 snapshots are read by the names
# external NaN dumpers use.
# ---------------------------------------------------------------------------------------------------------------------

Diagnostics = SolverFeatherPGS.Diagnostics
STATE_FIELDS = ("joint_q", "joint_qd", "body_q", "body_qd")
SNAPSHOTS = ("_debug_stage3_qd_work", "_debug_stage3_joint_qdd", "_debug_stage3_v_hat")
DT = 1.0 / 240.0
STEPS = 6
# Separate CUDA solver instances may order float atomic accumulations differently; CPU runs serially.
CUDA_INSTANCE_ATOL = 2.0e-6
# Every diagnostic on but NVTX, which needs the ``nvtx`` package (Warp's ScopedTimer emits the ranges). The sweep
# readout counts where the sweeps carry its counters.
ALL_ON = Diagnostics(
    snapshots=True,
    row_watermark=True,
    overflow_warning=True,
    solve_readout="sweeps",
    audit=True,
    stage_clocks=True,
    sync_timings=(1, 2),
)
ALL_OFF = Diagnostics(overflow_warning=False)


def _scene(device):
    """A two-link arm leaning onto the ground beside a dropped box: joints, limits and contacts in one world."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.6
    upper = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    builder.add_shape_box(upper, hx=0.05, hy=0.05, hz=0.2)
    lower = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    builder.add_shape_sphere(lower, radius=0.06, xform=wp.transform((0.0, 0.0, -0.2), wp.quat_identity()))
    builder.add_articulation(
        [
            builder.add_joint_revolute(
                -1,
                upper,
                axis=newton.Axis.Y,
                parent_xform=wp.transform((0.0, 0.0, 0.62), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5)),
                child_xform=wp.transform((0.0, 0.0, 0.2), wp.quat_identity()),
                limit_lower=-1.0,
                limit_upper=1.0,
            ),
            builder.add_joint_revolute(
                upper,
                lower,
                axis=newton.Axis.Y,
                parent_xform=wp.transform((0.0, 0.0, -0.2), wp.quat_identity()),
                child_xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()),
            ),
        ]
    )
    box = builder.add_body(xform=wp.transform((0.6, 0.0, 0.11), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
    builder.add_ground_plane()
    return builder.finalize(device=device)


def _rollout(model, diagnostics, steps=STEPS):
    """Step ``model`` from rest; return the solver and the published states, one per step."""
    solver = SolverFeatherPGS(model, enable_joint_limits=True, pgs_iterations=16, diagnostics=diagnostics)
    pipeline = newton.CollisionPipeline(model, growable_contacts=True)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    trajectory = []
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        state_0.clear_forces()
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        trajectory.append({name: getattr(state_0, name).numpy().copy() for name in STATE_FIELDS})
    return solver, contacts, trajectory


def test_diagnostics_change_no_published_state(test, device):
    """Publish the same states with every diagnostic on as with all of them off: bitwise on the CPU."""
    model = _scene(device)
    with contextlib.redirect_stdout(io.StringIO()):
        _, contacts, on = _rollout(model, ALL_ON)
    _, _, off = _rollout(model, ALL_OFF)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
    for step, (expected, actual) in enumerate(zip(off, on, strict=True)):
        for name, values in expected.items():
            test.assertTrue(np.all(np.isfinite(values)), f"step {step} {name}")
            if wp.get_device(device).is_cuda:
                np.testing.assert_allclose(actual[name], values, rtol=0.0, atol=CUDA_INSTANCE_ATOL)
            else:
                np.testing.assert_array_equal(actual[name], values, err_msg=f"step {step} {name}")


def test_snapshots_hold_the_step_by_name(test, device):
    """Allocate the stage-3 snapshots only when asked, and fill them with finite values of every coordinate."""
    model = _scene(device)
    solver, _, _ = _rollout(model, Diagnostics(snapshots=True), steps=2)
    for name in SNAPSHOTS:
        values = getattr(solver, name).numpy()
        test.assertEqual(values.shape, (model.joint_dof_count,), name)
        test.assertTrue(np.all(np.isfinite(values)), name)
    solver, _, _ = _rollout(model, None, steps=1)
    for name in SNAPSHOTS:
        test.assertIsNone(getattr(solver, name), name)
    record = solver.get_path_selection()["routes"]["diagnostics"]["stage3_snapshots"]
    test.assertFalse(record["enabled"])


def test_readouts_answer_only_when_asked(test, device):
    """Read the audit and the row watermarks of a solver that asked for them; refuse the audit otherwise."""
    model = _scene(device)
    solver, _, _ = _rollout(model, Diagnostics(audit=True, row_watermark=True))
    audit = solver.read_audit()
    record = solver.get_path_selection()["routes"]["diagnostics"]["audit"]
    test.assertEqual(set(audit), set(record["slots"]))
    # Every world reads, a tier's walked rows too (audit.seeded_class).
    test.assertEqual(record["reason"], "Reads every row of every world.")
    test.assertTrue(np.all(audit["steps"] == STEPS))
    test.assertTrue(np.all(np.isfinite(audit["gap"])))
    test.assertGreater(solver.constraint_row_watermarks()["contact_high_water"], 0)
    solver, _, _ = _rollout(model, None, steps=1)
    with test.assertRaisesRegex(RuntimeError, "Diagnostics"):
        solver.read_audit()
    test.assertEqual(solver.constraint_row_watermarks()["contact_high_water"], 0)


def test_sync_timings_print_their_steps(test, device):
    """Print each timed stage of the steps ``sync_timings`` names, and of no other step."""
    model = _scene(device)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        _rollout(model, Diagnostics(sync_timings=(2, 2)))
    steps = {
        int(line.split("step=")[1].split()[0]) for line in printed.getvalue().splitlines() if "[fpgs-sync]" in line
    }
    test.assertEqual(steps, {2, 3})


class TestFeatherPGSDiagnostics(unittest.TestCase):
    def test_record_reports_the_diagnostics_as_applied(self):
        """Record the request and the applied diagnostics: a readout no sweep counts applies as off."""
        model = _scene("cpu")
        requested = Diagnostics(solve_readout="sweeps", audit=True)
        solver = SolverFeatherPGS(model, diagnostics=requested)
        record = solver.get_path_selection()["options"]["diagnostics"]
        self.assertEqual(record["requested"], dataclasses.asdict(requested))
        self.assertEqual(record["source"], "argument")
        self.assertTrue(record["applied"]["audit"])
        counted = bool(solver.get_path_selection()["routes"]["sweep"]["readout"]["counted"])
        self.assertEqual(record["applied"]["solve_readout"], "sweeps" if counted else "off")
        default = SolverFeatherPGS(model).get_path_selection()["options"]["diagnostics"]
        self.assertEqual(default["source"], "default")
        self.assertEqual(default["applied"], dataclasses.asdict(Diagnostics()))

    def test_invalid_diagnostics_are_refused(self):
        """Refuse an unknown readout, a malformed timing window and anything but a Diagnostics record."""
        with self.assertRaisesRegex(ValueError, "solve_readout"):
            Diagnostics(solve_readout="every_sweep")
        for window in ((1,), (-1, 2), (0, -1)):
            with self.subTest(window=window), self.assertRaisesRegex(ValueError, "sync_timings"):
                Diagnostics(sync_timings=window)
        with self.assertRaisesRegex(TypeError, "Diagnostics"):
            SolverFeatherPGS(_scene("cpu"), diagnostics={"audit": True})


def test_contact_sensor_reads_the_solved_forces(test, device):
    """Sense a resting box's weight through the CONTACT_F observable, also after its contacts outgrow their rows.

    The pipeline starts its contact rows at one, below the box's four corner contacts: the rows grow and the
    observable's array follows them, so the sensor reads every contact the step solved.
    """
    from newton.sensors import SensorContact  # noqa: PLC0415

    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), label="box")
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=1, growable_contacts=True)
    contacts = pipeline.contacts()
    solver = SolverFeatherPGS(model, pgs_iterations=16)
    test.assertIn(solver.ObservableKind.CONTACT_F, solver.supported_observables)
    observables = solver.observables(contacts=contacts, kinds={solver.ObservableKind.CONTACT_F})
    sensor = SensorContact(model, sensing_bodies="box", request_contact_attributes=False)
    state, out, control = model.state(), model.state(), model.control()
    for _ in range(60):
        state.clear_forces()
        pipeline.collide(state, contacts)
        solver.step(state, out, control, contacts, 1.0 / 240.0, observables=observables)
        state, out = out, state
    test.assertGreater(contacts.rigid_contact_max, 1)
    test.assertEqual(observables.contact_f.shape[0], contacts.rigid_contact_max + contacts.soft_contact_max)
    sensor.update(state, contacts, observables=observables)
    weight = float(model.body_mass.numpy()[body]) * 9.81
    force = sensor.total_force.numpy()[0]
    np.testing.assert_allclose(np.abs(force), [0.0, 0.0, weight], rtol=0.05, atol=0.05 * weight)


devices = get_test_devices()
for _test in (
    test_contact_sensor_reads_the_solved_forces,
    test_diagnostics_change_no_published_state,
    test_snapshots_hold_the_step_by_name,
    test_readouts_answer_only_when_asked,
    test_sync_timings_print_their_steps,
):
    add_function_test(TestFeatherPGSDiagnostics, _test.__name__, _test, devices=devices)


# ---------------------------------------------------------------------------------------------------------------------
# substeps
#
# The ``substeps`` option: one step runs a collision pass's substeps, each from the last one's state, as the caller's
# own loop of steps against the same contacts would.
# ---------------------------------------------------------------------------------------------------------------------

SUBSTEPS = 3


def _frames(model, substeps, frames=4, count=SUBSTEPS):
    """Collide once a frame, then run the frame's ``count`` steps: in one step of ``substeps`` substeps, or in the
    caller's loop of one-substep steps, every contact row formed every substep (a row life of 1). Return the
    published state after each frame."""
    pins = SolverFeatherPGS.Pins(row_life=1)
    solver = SolverFeatherPGS(model, enable_joint_limits=True, pgs_iterations=16, substeps=substeps, pins=pins)
    pipeline = newton.CollisionPipeline(model, growable_contacts=True)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    published = []
    for _ in range(frames):
        pipeline.collide(state_0, contacts)
        state_0.clear_forces()
        for _ in range(count // substeps):
            solver.step(state_0, state_1, control, contacts, DT * substeps)
            state_0, state_1 = state_1, state_0
        published.append({name: getattr(state_0, name).numpy().copy() for name in STATE_FIELDS})
    return contacts, published


def test_substeps_run_one_collision_pass(test, device):
    """Publish each frame's state from one step of three substeps as from three steps against the frame's contacts:
    bitwise on the CPU."""
    model = _scene(device)
    contacts, looped = _frames(model, 1)
    _, inside = _frames(model, SUBSTEPS)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
    for frame, (expected, actual) in enumerate(zip(looped, inside, strict=True)):
        for name, values in expected.items():
            test.assertTrue(np.all(np.isfinite(values)), f"frame {frame} {name}")
            if wp.get_device(device).is_cuda:
                np.testing.assert_allclose(actual[name], values, rtol=0.0, atol=CUDA_INSTANCE_ATOL)
            else:
                np.testing.assert_array_equal(actual[name], values, err_msg=f"frame {frame} {name}")


def _loose_figures(device):
    """Two figures of two capsules on a ball joint outside every articulation (the solver roots each and keeps the
    ball's coordinates), bent, dropped onto a turned static box that no joint holds: a body the step passes through."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = 0.6
    ground = builder.add_link(
        xform=wp.transform((0.0, 0.0, -0.05), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3))
    )
    builder.add_shape_box(ground, hx=1.0, hy=1.0, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.6))
    along_x = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * np.pi))
    bend = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -0.4)
    for x in (-0.3, 0.3):
        joint = wp.vec3(x, 0.0, 0.07)
        links = (
            builder.add_link(
                mass=1.0,
                inertia=wp.mat33(np.eye(3) * 0.01),
                xform=wp.transform(joint - wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
            ),
            builder.add_link(
                mass=1.0,
                inertia=wp.mat33(np.eye(3) * 0.01),
                xform=wp.transform(joint + wp.quat_rotate(bend, wp.vec3(0.15, 0.0, 0.0)), bend),
            ),
        )
        for link in links:
            builder.add_shape_capsule(link, xform=along_x, radius=0.05, half_height=0.1)
        builder.add_joint_ball(
            parent=links[0],
            child=links[1],
            parent_xform=wp.transform((0.15, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform((-0.15, 0.0, 0.0), wp.quat_identity()),
        )
    return builder.finalize(device=device, skip_validation_joints=True), ground


def test_substeps_pass_a_body_no_tree_holds(test, device):
    """Hold loose ball-jointed figures for a step of eight substeps on a body no joint holds: the step passes that
    body through every substep, so the figures land as in eight steps against the frame's contacts (the balls'
    coordinates are not re-derived from their bodies between substeps: float32 rounding) and the body stays put."""
    model, ground = _loose_figures(device)
    pose = model.body_q.numpy()[ground]
    contacts, looped = _frames(model, 1, count=8)
    _, inside = _frames(model, 8, count=8)
    test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
    for frame, (expected, actual) in enumerate(zip(looped, inside, strict=True)):
        for name, values in expected.items():
            test.assertTrue(np.all(np.isfinite(actual[name])), f"frame {frame} {name}")
            np.testing.assert_allclose(actual[name], values, rtol=1.0e-5, atol=1.0e-6, err_msg=f"frame {frame} {name}")
        np.testing.assert_array_equal(actual["body_q"][ground], pose, err_msg=f"frame {frame}")


def _swinging_loop(device):
    """A swinging pendulum on a revolute joint carrying a free box on a ball joint: the solver cuts the ball into a
    loop, whose link holds a shadow of the box in the pendulum's tree."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    pendulum = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5)))
    builder.add_shape_box(pendulum, hx=0.05, hy=0.05, hz=0.1)
    hinge = builder.add_joint_revolute(
        parent=-1,
        child=pendulum,
        axis=newton.Axis.Y,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.6)),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1)),
    )
    builder.add_articulation([hinge])
    box = builder.add_body(xform=wp.transform(wp.vec3(0.2, 0.0, 0.5)))
    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.1)
    builder.add_joint_ball(
        parent=pendulum,
        child=box,
        parent_xform=wp.transform(wp.vec3(0.1, 0.0, 0.0)),
        child_xform=wp.transform(wp.vec3(-0.1, 0.0, 0.0)),
    )
    builder.joint_qd[0] = 2.0
    return builder.finalize(device=device)


def test_substeps_publish_into_the_step_input(test, device):
    """Step a model with loop shadows in steps of three substeps after a caller wrote its coordinates only (a reset):
    the step publishes into its input, the input's bodies at its coordinates and, in the input's mirror, the shadows
    the output holds. So a caller that copies each step's output over its input and steps that runs the frames of one
    that swaps them, bitwise."""
    model = _swinging_loop(device)
    published = {}
    for caller in ("swap", "copy"):
        solver = SolverFeatherPGS(model, enable_joint_limits=True, pgs_iterations=16, substeps=SUBSTEPS)
        cut = solver.cut
        state_0, state_1, control = model.state(), model.state(), model.control()
        # The reset: the hinge turned, the bodies left where the model holds them.
        joint_q = state_0.joint_q.numpy()
        joint_q[0] = 0.2
        state_0.joint_q.assign(joint_q)
        expected = model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, expected)
        frames = []
        for frame in range(6):
            solver.step(state_0, state_1, control, None, DT * SUBSTEPS)
            if frame == 0:
                np.testing.assert_allclose(state_0.body_q.numpy(), expected.body_q.numpy(), rtol=0.0, atol=1.0e-6)
            shadows = slice(model.body_count, None)
            np.testing.assert_array_equal(
                cut.mirror(state_0).body_q.numpy()[shadows], cut.mirror(state_1).body_q.numpy()[shadows]
            )
            if caller == "swap":
                state_0, state_1 = state_1, state_0
            else:
                state_0.assign(state_1)
            frames.append({name: getattr(state_0, name).numpy().copy() for name in STATE_FIELDS})
        published[caller] = frames
        test.assertGreater(cut.shadow.size, 0)
    for frame, (expected, actual) in enumerate(zip(published["swap"], published["copy"], strict=True)):
        test.assertGreater(float(np.abs(expected["joint_qd"]).max()), 0.1)
        for name, values in expected.items():
            np.testing.assert_array_equal(actual[name], values, err_msg=f"frame {frame} {name}")


class TestFeatherPGSSubsteps(unittest.TestCase):
    def test_substeps_must_be_positive(self):
        """Refuse a step of no substeps."""
        with self.assertRaisesRegex(ValueError, "substeps"):
            SolverFeatherPGS(_scene("cpu"), substeps=0)

    def test_contact_rows_live_by_the_schedule(self):
        """A tree's contact row may live the whole collision pass where it has 8 or more substeps, a free body's 3
        substeps; else both 1."""
        for substeps, life, free_life in ((1, 1, 1), (7, 1, 1), (8, 8, 3), (16, 16, 3)):
            spec = SolverFeatherPGS(_scene("cpu"), substeps=substeps).spec
            self.assertEqual((spec.row_life, spec.free_row_life), (life, free_life))


add_function_test(
    TestFeatherPGSSubsteps,
    test_substeps_run_one_collision_pass.__name__,
    test_substeps_run_one_collision_pass,
    devices=devices,
)
add_function_test(
    TestFeatherPGSSubsteps,
    test_substeps_pass_a_body_no_tree_holds.__name__,
    test_substeps_pass_a_body_no_tree_holds,
    devices=devices,
)
add_function_test(
    TestFeatherPGSSubsteps,
    test_substeps_publish_into_the_step_input.__name__,
    test_substeps_publish_into_the_step_input,
    devices=devices,
)


# ---------------------------------------------------------------------------------------------------------------------
# hetero guard
#
# Construction of SolverFeatherPGS on heterogeneous multi-world models.
#
# Heterogeneous multi-world models (worlds whose per-world DOF counts differ)
# construct on the matrix-free and split paths, as homogeneous models do.
# ---------------------------------------------------------------------------------------------------------------------


def _make_chain_world(n_links: int) -> newton.ModelBuilder:
    """A fixed-base serial chain of ``n_links`` revolute links (n_links DOFs)."""
    builder = newton.ModelBuilder()
    joints = []
    prev = -1
    for i in range(n_links):
        link = builder.add_link()
        builder.add_shape_box(link, hx=0.15, hy=0.03, hz=0.03)
        if prev == -1:
            parent_xform = wp.transform(p=wp.vec3(0.0, 0.0, 1.0), q=wp.quat_identity())
        else:
            parent_xform = wp.transform(p=wp.vec3(0.15, 0.0, 0.0), q=wp.quat_identity())
        joints.append(
            builder.add_joint_revolute(
                parent=prev,
                child=link,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=parent_xform,
                child_xform=wp.transform(p=wp.vec3(-0.15, 0.0, 0.0), q=wp.quat_identity()),
                label=f"chain_joint_{i}",
            )
        )
        prev = link
    builder.add_articulation(joints, label="chain")
    return builder


def _build_model(world_link_counts: list[int], device: str) -> newton.Model:
    """One chain world per entry in ``world_link_counts``, plus a ground plane."""
    scene = newton.ModelBuilder()
    for n_links in world_link_counts:
        scene.add_world(_make_chain_world(n_links))
    scene.add_ground_plane()
    return scene.finalize(device=device)


class TestFeatherPGSHeteroGuard(unittest.TestCase):
    """Heterogeneous and homogeneous models construct."""

    @classmethod
    def setUpClass(cls):
        if wp.get_cuda_device_count() == 0:
            raise unittest.SkipTest("SolverFeatherPGS construction tests require cuda:0")
        cls.device = "cuda:0"
        # Worlds alternate a 1-link pendulum and a 3-link chain: per-world DOF
        # counts [1, 3, 1, 3] -> heterogeneous.
        cls.hetero_model = _build_model([1, 3, 1, 3], cls.device)
        # All 3-link chains: per-world DOF counts uniform -> homogeneous.
        cls.homogeneous_model = _build_model([3, 3, 3, 3], cls.device)

    def test_hetero_constructs(self):
        solver = SolverFeatherPGS(self.hetero_model)
        self.assertEqual(solver.get_path_selection()["routes"]["sweep"]["route"], "matrix_free_gs")

    def test_homogeneous_constructs(self):
        solver = SolverFeatherPGS(self.homogeneous_model)
        self.assertEqual(solver.get_path_selection()["routes"]["sweep"]["route"], "matrix_free_gs")


# ---------------------------------------------------------------------------------------------------------------------
# safety
#
# Verify physical invariants needed by persistent FeatherPGS contacts.
# ---------------------------------------------------------------------------------------------------------------------


class TestFeatherPGSCapacityStatus(unittest.TestCase):
    def test_a_step_past_its_capacity_drops_nothing(self):
        """A step outside capture whose world asks for more rows than its capacities hold grows them and repeats: no
        contact is dropped, no status latches, and the applied options name the grown capacities."""
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device="cpu")
        # A free body's contacts are rows of the line: one row of each capacity cannot hold the box's.
        solver = SolverFeatherPGS(model, dense_max_constraints=1, mf_max_constraints=1)
        pipeline = newton.CollisionPipeline(model, growable_contacts=True)
        contacts = pipeline.contacts()
        state_in, state_out = model.state(), model.state()
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, model.control(), contacts, 1.0 / 240.0)
        solver.check_constraint_capacity()
        self.assertFalse(any(solver.constraint_capacity_status().values()))
        options = solver.get_path_selection()["options"]
        self.assertGreater(options["dense_max_constraints"]["applied"], 1)
        self.assertEqual(options["dense_max_constraints"]["requested"], 1)


# ---------------------------------------------------------------------------------------------------------------------
# teardown
#
# Keep solver teardown independent of cyclically finalized stream objects.
# ---------------------------------------------------------------------------------------------------------------------


class TestFeatherPGSTeardown(unittest.TestCase):
    def setUp(self):
        # A solver an earlier test left in a reference cycle drains its device when the collector finalizes it: collect
        # it now and hold the collector off, so the patched drains count this test's calls alone.
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)

    def test_drain_context_without_dereferencing_finalized_streams(self):
        """Drain queued work without trusting a stream's surviving Python wrapper."""
        owner = SimpleNamespace(
            model=SimpleNamespace(device=sentinel.device),
            sweep=SimpleNamespace(claim_streams=(sentinel.finalized_stream,)),
        )
        with (
            patch.object(wp, "synchronize_device") as drain,
            patch.object(wp, "synchronize_stream", side_effect=AssertionError("finalized stream handle")),
        ):
            SolverFeatherPGS.__del__(owner)
        drain.assert_called_once_with(sentinel.device)

    def test_partial_construction_and_interpreter_shutdown(self):
        """Allow missing construction state and already unavailable CUDA runtime."""
        with patch.object(wp, "synchronize_device") as drain:
            SolverFeatherPGS.__del__(SimpleNamespace())
        drain.assert_not_called()
        for error in (AttributeError, RuntimeError, TypeError):
            with self.subTest(error=error), patch.object(wp, "synchronize_device", side_effect=error):
                SolverFeatherPGS.__del__(SimpleNamespace(model=SimpleNamespace(device=sentinel.device)))


# ---------------------------------------------------------------------------------------------------------------------
# reset
#
# ``reset(state, world_mask)`` restarts the masked worlds: each steps from ``state`` as a solver built fresh would, with
# no impulse, friction anchor, cached kinematics or held mass factor carried from before; every other world steps as if
# no reset happened. A model change restarts every world's impulse history (the patch law's anchors are geometry and stay) and
# keeps the capacity status.
# ---------------------------------------------------------------------------------------------------------------------


def _resting_boxes(device, worlds=2):
    """Boxes resting on the ground, one per world, whose warm-started contacts carry impulses step to step."""
    template = newton.ModelBuilder()
    box = template.add_body(xform=wp.transform((0.0, 0.0, 0.0995), wp.quat_identity()))
    template.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1)
    template.add_ground_plane()
    builder = newton.ModelBuilder()
    builder.replicate(template, worlds)
    return builder.finalize(device=device)


def _swinging_arms(device, worlds=2):
    """Two-link arms swinging under gravity from a bent pose: their mass matrix changes with every step."""
    template = newton.ModelBuilder()
    parent, joints = -1, []
    for _ in range(2):
        link = template.add_link()
        template.add_shape_box(link, hx=0.2, hy=0.03, hz=0.03)
        joints.append(
            template.add_joint_revolute(
                parent,
                link,
                axis=newton.Axis.Y,
                parent_xform=wp.transform((0.4 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform((-0.2, 0.0, 0.0), wp.quat_identity()),
            )
        )
        parent = link
    template.add_articulation(joints)
    template.joint_q[:] = [0.8, -1.1]
    builder = newton.ModelBuilder()
    builder.replicate(template, worlds)
    return builder.finalize(device=device)


class _Run:
    """A solver with its own deterministic, matching collision pipeline, stepping its own state pair."""

    def __init__(self, model, state, **options):
        self.model = model
        self.pipeline = scenes.model_pipeline(model, "latest", growable_contacts=True)
        self.solver = SolverFeatherPGS(model, pgs_iterations=16, **options)
        self.contacts = self.pipeline.contacts()
        self.state, self.out = model.state(), model.state()
        self.state.assign(state)

    def step(self):
        self.pipeline.collide(self.state, self.contacts)
        self.state.clear_forces()
        self.solver.step(self.state, self.out, self.model.control(), self.contacts, DT)
        self.state, self.out = self.out, self.state
        return {name: getattr(self.state, name).numpy().copy() for name in STATE_FIELDS}


def _carry_friction_history(source, target):
    """Give ``target`` the friction history ``source`` stores: its stored anchors (the previous patch frame, their
    worlds and count) and the poses they were stored at."""
    stored, kept = source.laws.friction_patches, target.laws.friction_patches
    for name, view in stored._previous_rows.views.items():
        kept._previous_rows.views[name].assign(view)
    kept._record_rows.views["stored"].assign(stored._record_rows.views["stored"])
    kept.stored.assign(stored.stored)
    kept.previous_q.assign(stored.previous_q)


def _world(values: dict, model, world: int) -> dict:
    """The coordinates and bodies of ``world`` (the replicated worlds hold equal, contiguous blocks)."""
    worlds = model.world_count
    return {name: np.split(array, worlds)[world] for name, array in values.items()}


def _spun(model, state, world: int):
    """``state`` with ``world``'s resting box spinning about the normal: a state no step of the run produced, still in
    contact, so carried impulses would change its step."""
    spun = model.state()
    spun.assign(state)
    joint_qd = spun.joint_qd.numpy()
    np.split(joint_qd, model.world_count)[world][5] = 3.0
    spun.joint_qd.assign(joint_qd)
    newton.eval_fk(model, spun.joint_q, spun.joint_qd, spun)
    return spun


def test_reset_restarts_only_the_masked_worlds(test, device):
    """Step a reset world as a fresh solver does and the other world as a solver that never reset (bitwise on the
    CPU; on CUDA within the bound between solver instances): resting boxes drop their carried impulses, and swinging
    arms whose mass factor is held for 100 steps refresh it in the reset world only."""
    for scene, options in ((_resting_boxes, {}), (_swinging_arms, {"update_mass_matrix_interval": 100})):
        with test.subTest(scene=scene.__name__):
            model = scene(device)
            start = model.state()
            newton.eval_fk(model, start.joint_q, start.joint_qd, start)
            run, twin = _Run(model, start, **options), _Run(model, start, **options)
            for _ in range(8):
                run.step()
                twin.step()
            restart = model.state()
            restart.assign(run.state)
            if scene is _resting_boxes:
                test.assertGreater(int(run.contacts.rigid_contact_count.numpy()[0]), 0)
                restart = _spun(model, run.state, world=0)
            run.state.assign(restart)
            twin.state.assign(restart)
            run.solver.reset(run.state, wp.array((True, False), dtype=wp.bool, device=model.device))
            fresh = _Run(model, restart, **options)
            for step in range(3):
                stepped, continued, restarted = run.step(), twin.step(), fresh.step()
                if step == 0:
                    # The history the reset drops changes the step: the twin's world 0, which kept it, steps otherwise.
                    test.assertFalse(
                        np.array_equal(_world(continued, model, 0)["joint_qd"], _world(restarted, model, 0)["joint_qd"])
                    )
                for world, expected in ((0, restarted), (1, continued)):
                    actual, reference = _world(stepped, model, world), _world(expected, model, world)
                    for name in STATE_FIELDS:
                        message = f"step {step} world {world} {name}"
                        if wp.get_device(device).is_cuda:
                            np.testing.assert_allclose(
                                actual[name], reference[name], rtol=0.0, atol=CUDA_INSTANCE_ATOL, err_msg=message
                            )
                        else:
                            np.testing.assert_array_equal(actual[name], reference[name], err_msg=message)


def test_reset_is_capturable(test, device):
    """Replay a captured reset and step as the eager calls run them."""
    if not wp.get_device(device).is_cuda:
        test.skipTest("CUDA graphs need CUDA")
    model = _resting_boxes(device)
    start = model.state()
    newton.eval_fk(model, start.joint_q, start.joint_qd, start)
    eager, captured = _Run(model, start), _Run(model, start)
    mask = wp.array((True, False), dtype=wp.bool, device=model.device)
    for run in (eager, captured):
        for _ in range(4):
            run.step()
    # The replay reads the mask it was captured with when it runs: here it restarts the other world.
    eager.solver.reset(eager.state, mask)
    eager.solver.reset(eager.state, wp.array((False, True), dtype=wp.bool, device=model.device))
    expected = eager.step()
    captured.solver.reset(captured.state, mask)
    wp.synchronize_device(model.device)
    with wp.ScopedCapture(device=model.device) as capture:
        captured.solver.reset(captured.state, mask)
        captured.pipeline.collide(captured.state, captured.contacts)
        captured.solver.step(captured.state, captured.out, model.control(), captured.contacts, DT)
    mask.assign(np.array((False, True)))
    wp.capture_launch(capture.graph)
    for name in STATE_FIELDS:
        np.testing.assert_allclose(
            getattr(captured.out, name).numpy(), expected[name], rtol=0.0, atol=CUDA_INSTANCE_ATOL, err_msg=name
        )


class TestFeatherPGSReset(unittest.TestCase):
    def test_reset_refuses_a_mask_of_another_world_count(self):
        """Refuse a mask whose length is not the world count, whatever the solver carries."""
        model = _resting_boxes("cpu")
        for warm in (False, True):
            with self.subTest(warm_start=warm):
                scenes.model_pipeline(model, "latest" if warm else "disabled")
                solver = SolverFeatherPGS(model)
                with self.assertRaisesRegex(ValueError, "expected 2"):
                    solver.reset(model.state(), wp.ones(3, dtype=wp.bool, device="cpu"))
                solver.reset(model.state(), wp.array((True, False), dtype=wp.bool, device="cpu"))

    def test_model_change_restarts_every_world_and_keeps_the_status(self):
        """After a model change, step every world as a fresh solver that starts from the same friction history does,
        and keep the capacities a step grew.

        A model change restarts the solver's caches. The friction anchors are physical state, not a cache: a stick's
        displacement is where a contact held, so the notified solver keeps them (geometry edits retire them, and
        ``reset`` discards them), and the fresh solver is handed the same history.
        """
        model = _resting_boxes("cpu")
        start = model.state()
        newton.eval_fk(model, start.joint_q, start.joint_qd, start)
        for flags in (
            newton.ModelFlags.BODY_INERTIAL_PROPERTIES,
            newton.ModelFlags.JOINT_DOF_PROPERTIES,
            newton.ModelFlags.SHAPE_PROPERTIES,
        ):
            with self.subTest(flags=flags):
                run = _Run(model, start)
                for _ in range(8):
                    run.step()
                run.solver.notify_model_changed(flags)
                fresh = _Run(model, run.state)
                _carry_friction_history(run.solver, fresh.solver)
                stepped, expected = run.step(), fresh.step()
                for name in STATE_FIELDS:
                    np.testing.assert_array_equal(stepped[name], expected[name], err_msg=name)
        # Two rows a world (a free body's contacts are rows of the line) cannot hold a box's contacts: the step grows
        # them, and a model change keeps what it grew.
        solver = SolverFeatherPGS(model, dense_max_constraints=1, mf_max_constraints=1)
        pipeline = newton.CollisionPipeline(model, growable_contacts=True)
        contacts = pipeline.contacts()
        pipeline.collide(start, contacts)
        solver.step(start, model.state(), model.control(), contacts, DT)
        grown = solver.get_path_selection()["options"]["dense_max_constraints"]["applied"]
        solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
        solver.check_constraint_capacity()
        self.assertEqual(solver.get_path_selection()["options"]["dense_max_constraints"]["applied"], grown)


for _test in (test_reset_restarts_only_the_masked_worlds, test_reset_is_capturable):
    add_function_test(TestFeatherPGSReset, _test.__name__, _test, devices=devices)


# ---------------------------------------------------------------------------------------------------------------------
# notify
#
# ``notify_model_changed`` picks up a mass and centre-of-mass change made mid-run (domain randomization): the solver
# then steps as one built with the new inertia, and without the notification it keeps the old one.
# ---------------------------------------------------------------------------------------------------------------------

NOTIFY_DT = 1.0 / 60.0
INITIAL_JOINT_Q = 0.3
NEW_COM = (0.15, 0.0, 0.05)


def _pendulum(device, com=None, mass_scale=1.0):
    """Single-link pendulum on a Y-axis revolute joint, box COM at the origin.

    With the COM at the body origin (the pivot) gravity exerts no torque, so
    any post-randomization swing is attributable to the COM offset alone.
    """
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.density = 1000.0

    link = builder.add_link()
    builder.add_shape_box(link, hx=0.25, hy=0.05, hz=0.05)
    joint = builder.add_joint_revolute(
        -1,
        link,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.8), wp.quat_identity()),
        axis=newton.Axis.Y,
    )
    builder.add_articulation([joint])
    builder.joint_q[0] = INITIAL_JOINT_Q
    model = builder.finalize(device=device)
    if com is not None:
        _move_mass(model, com, mass_scale)
    return model


def _move_mass(model, com, mass_scale):
    """Move the link's centre of mass to ``com`` and scale its mass (inertia as given), as a randomization does."""
    body_com = model.body_com.numpy()
    body_com[0] = com
    model.body_com.assign(body_com)
    body_mass = model.body_mass.numpy()
    body_mass[0] *= mass_scale
    model.body_mass.assign(body_mass)
    body_inv_mass = model.body_inv_mass.numpy()
    body_inv_mass[0] = 1.0 / body_mass[0]
    model.body_inv_mass.assign(body_inv_mass)


def _run_trajectory(model, solver, num_steps):
    state_0 = model.state()
    state_1 = model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    contacts = model.contacts()
    control = model.control()
    joint_q_history = []
    for _ in range(num_steps):
        model.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, NOTIFY_DT)
        state_0, state_1 = state_1, state_0
        joint_q_history.append(state_0.joint_q.numpy().copy())
    return np.stack(joint_q_history)


class TestFeatherPGSNotifyInertial(unittest.TestCase):
    def test_step_refreshes_body_pose_after_generalized_coordinate_update(self):
        """A direct ``joint_q`` update must not require a caller-side FK pass.

        ``SolverFeatherPGS.step`` historically derives body poses from the
        generalized coordinates before inverse dynamics.  Reset and direct
        generalized-coordinate callers rely on that public step behavior.
        """
        device = wp.get_device()
        outputs = {}

        for caller_refreshes_fk in (False, True):
            model = _pendulum(device, com=NEW_COM)
            state_0 = model.state()
            state_1 = model.state()

            joint_q = state_0.joint_q.numpy()
            joint_q[0] = 1.1
            state_0.joint_q.assign(joint_q)
            stale_body_q = state_0.body_q.numpy().copy()

            if caller_refreshes_fk:
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

            SolverFeatherPGS(model).step(
                state_0,
                state_1,
                model.control(),
                None,
                NOTIFY_DT,
            )
            outputs[caller_refreshes_fk] = {
                "joint_q": state_1.joint_q.numpy().copy(),
                "joint_qd": state_1.joint_qd.numpy().copy(),
                "body_q": state_0.body_q.numpy().copy(),
                "stale_body_q": stale_body_q,
            }

        self.assertFalse(np.allclose(outputs[False]["stale_body_q"], outputs[True]["body_q"]))
        np.testing.assert_allclose(outputs[False]["body_q"], outputs[True]["body_q"], rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(outputs[False]["joint_q"], outputs[True]["joint_q"], rtol=0.0, atol=1.0e-6)
        np.testing.assert_allclose(outputs[False]["joint_qd"], outputs[True]["joint_qd"], rtol=0.0, atol=1.0e-6)

    def test_com_change_with_notify_matches_freshly_built_solver(self):
        """Verify a mid-run COM and mass change plus notify reproduces baked dynamics.

        The trajectory after the change must match a solver constructed with
        the new COM already in the model and stepped from the same state; a
        solver whose model keeps the old COM must diverge, proving the
        comparison is not vacuous. The kernels read mass, inertia and centre
        of mass from the model at every step, so the solver holds no copy of
        them that a missing notification could leave stale.
        """
        device = wp.get_device()
        pre_steps, post_steps = 30, 60

        # Reference: solver built with the new COM, run from the pre-change
        # state (which is static: zero torque while the COM sits at the pivot).
        reference_model = _pendulum(device, com=NEW_COM, mass_scale=2.0)
        reference_solver = SolverFeatherPGS(reference_model)
        reference = _run_trajectory(reference_model, reference_solver, post_steps)

        histories = {}
        for moved in (True, False):
            model = _pendulum(device)
            solver = SolverFeatherPGS(model)
            _run_trajectory(model, solver, pre_steps)
            if moved:
                _move_mass(model, NEW_COM, 2.0)
                solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
            histories[moved] = _run_trajectory(model, solver, post_steps)

        np.testing.assert_allclose(histories[True], reference, rtol=0.0, atol=1.0e-5)
        unmoved_drift = np.abs(histories[False] - reference).max()
        self.assertGreater(unmoved_drift, 1.0e-2, "the old centre of mass's trajectory should diverge")


if __name__ == "__main__":
    unittest.main(verbosity=2)
