# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for FeatherPGS's soft contact law (:data:`~newton._src.solvers.feather_pgs.row_laws.CONTACT_SOFT_W`): a closed
gap steps by the soft weight, its verdict in the contact row's rhs word; speculative rows and rebounds stay rigid."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.feather_pgs import field_group
from newton._src.solvers.feather_pgs.row_laws import (
    CONTACT_MAX_PUSH_SPEED,
    CONTACT_PUSH_OUT,
    CONTACT_SOFT_G,
    CONTACT_SOFT_W,
    ROW_CONTACT,
)
from newton._src.solvers.feather_pgs.row_records import DenseRows
from newton.tests.feather_pgs_free_body_rows import sweep_free_body_rows
from newton.tests.feather_pgs_law_harness import bias_rows, row_bias, row_lines
from newton.tests.unittest_utils import add_function_test, get_selected_cuda_test_devices, get_test_devices

DT = 1.0 / 60.0
PATH_DENSE = 0  # contact routing id of the dense Delassus path


def _build_scissor_model(device: str) -> newton.Model:
    """One articulation: base link + two sibling links whose boxes overlap.

    The siblings are not directly jointed, so collision produces a
    link-link contact within a single articulation (common ancestor = base).
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.default_shape_cfg.density = 1000.0
    builder.default_shape_cfg.ke = 1.0e5
    builder.default_shape_cfg.kd = 1.0e3
    builder.default_shape_cfg.mu = 0.75
    builder.default_shape_cfg.margin = 0.0
    builder.default_shape_cfg.gap = 0.0

    base = builder.add_link()
    builder.add_shape_box(base, hx=0.05, hy=0.05, hz=0.05)
    j_base = builder.add_joint_revolute(
        parent=-1,
        child=base,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
        child_xform=wp.transform_identity(),
    )

    joints = [j_base]
    for side in (1.0, -1.0):
        link = builder.add_link()
        builder.add_shape_box(link, hx=0.12, hy=0.03, hz=0.04)
        joints.append(
            builder.add_joint_revolute(
                parent=base,
                child=link,
                axis=wp.vec3(0.0, 0.0, 1.0),
                parent_xform=wp.transform(wp.vec3(0.06, side * 0.028, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.12, 0.0, 0.0), wp.quat_identity()),
            )
        )
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def _contact_rows(solver, path_id: int, contact_count: int) -> dict[int, int]:
    """contact index -> row slot for world-0 contacts routed to the given path."""
    at = slice(contact_count)
    contact_path = solver.placement.contact_path.numpy().astype(np.int32)[at]
    contact_slot = solver.placement.contact_slot.numpy().astype(np.int32)[at]
    contact_world = solver.placement.contact_world.numpy().astype(np.int32)[at]
    out = {}
    for c in range(contact_count):
        if int(contact_world[c]) == 0 and int(contact_path[c]) == path_id and int(contact_slot[c]) >= 0:
            out[c] = int(contact_slot[c])
    return out


def _solve_rows(device, n_rows, soft, iterations=300):
    """Solve ``n_rows`` identical unit contact rows on one 6-DOF body with unit mass and rhs = -1 through the general
    sweep's free-body rows, each ``soft`` (its rhs word's verdict) or rigid."""
    Z = np.zeros((n_rows, 6))
    Z[:, 2] = 1.0
    return sweep_free_body_rows(
        device,
        Z,
        np.full(n_rows, -1.0),
        np.full(n_rows, ROW_CONTACT),
        np.full(n_rows, -1),
        np.zeros(n_rows),
        soft=np.full(n_rows, soft),
        iterations=iterations,
    )


def test_regularization_fixed_points(test: unittest.TestCase, device):
    """Analytic contracts of the soft step on unit rows, ``g = 1 / (pi (pi + 2))``:

    - one determined soft row converges to ``1/(1+g)`` of the rigid impulse (the law's load deficit);
    - two redundant identical soft rows converge to the unique symmetric split ``lambda_1 = lambda_2 = 1/(2+g)``;
    - rigid rows (their verdict) take the exact rigid law (total impulse 1), so a rigid row's step equals the hard step.
    """
    g = float(CONTACT_SOFT_G)
    test.assertAlmostEqual(float(CONTACT_SOFT_W), 1.0 / (1.0 + g), places=6)
    test.assertAlmostEqual(float(CONTACT_PUSH_OUT), np.pi / (np.pi + 2.0), places=6)
    with wp.ScopedDevice(device):
        lam = _solve_rows(device, 1, True)
        test.assertAlmostEqual(float(lam[0]), 1.0 / (1.0 + g), places=5)
        # The split's odd mode contracts by w^2 a sweep; the sweep's exit law stops it inside 1e-4.
        lam = _solve_rows(device, 2, True)
        test.assertAlmostEqual(float(lam[0]), 1.0 / (2.0 + g), places=4)
        test.assertAlmostEqual(float(lam[1]), 1.0 / (2.0 + g), places=4)
        lam = _solve_rows(device, 2, False)
        test.assertAlmostEqual(float(lam.sum()), 1.0, places=5)


def _run(model, pipeline, solver, frames, dt=DT):
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    zs = []
    for _k in range(frames):
        pipeline.collide(s0, contacts)
        s0.clear_forces()
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
        zs.append(float(s0.body_q.numpy()[-1][2]))
    return s0.body_q.numpy(), zs


def _resting_box(device, rate, frames, **solver_kwargs):
    builder = newton.ModelBuilder()
    builder.rigid_gap = 0.01
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.7)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.7))
    b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
    builder.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    model = builder.finalize()
    pipeline = newton.CollisionPipeline(
        model,
        reduce_contacts=True,
        rigid_contact_max=32,
        broad_phase="nxn",
        contact_matching="latest",
        growable_contacts=True,
    )
    solver = newton.solvers.SolverFeatherPGS(
        model,
        pgs_iterations=12,
        **solver_kwargs,
    )
    _, zs = _run(model, pipeline, solver, frames, dt=1.0 / rate)
    return 0.05 - zs[-1]


def _sag_formula(rate):
    """Resting sag of a body under gravity: ``g * a * dt^2 / beta``, the soft law's ``g`` and push-out ``beta``
    (0.28 mm at 60 Hz)."""
    return float(CONTACT_SOFT_G) * 9.81 / (rate * rate) / float(CONTACT_PUSH_OUT)


def test_regularization_documented_sag(test: unittest.TestCase, device):
    """The soft law is a damped compliance: a resting box sags by ``g * a * dt^2 / beta`` on the matrix-free route."""
    with wp.ScopedDevice(device):
        for rate in (60, 120):
            sag = _resting_box(device, rate, 3 * rate)
            expected = _sag_formula(rate)
            test.assertAlmostEqual(sag, expected, delta=0.15 * expected, msg=f"{rate} Hz: sag {sag * 1000:.3f} mm")


def test_regularization_cpu_route_documented_sag(test: unittest.TestCase, device):
    """The CPU's free-body loop sweep carries the same law as the CUDA sweeps, so its
    resting box sags by the same formula."""
    with wp.ScopedDevice(device):
        sag = _resting_box(device, 60, 180)
        expected = _sag_formula(60)
        test.assertAlmostEqual(sag, expected, delta=0.15 * expected, msg=f"split sag {sag * 1000:.3f} mm")


def test_regularization_indeterminate_split(test: unittest.TestCase, device):
    """A plank on three identical supports has no unique rigid force split;
    the soft law must select the symmetric one (outer supports equal)."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.003
        cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.7)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.7))
        supports = []
        for k in range(3):
            b = builder.add_body(xform=wp.transform(wp.vec3(0.15 * (k - 1), 0.0, 0.0255), wp.quat_identity()))
            s = builder.add_shape_box(b, hx=0.025, hy=0.025, hz=0.025, cfg=cfg)
            supports.append(s)
        plank = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0605), wp.quat_identity()))
        builder.add_shape_box(plank, hx=0.2, hy=0.03, hz=0.01, cfg=cfg)
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(
            model,
            reduce_contacts=True,
            rigid_contact_max=256,
            broad_phase="nxn",
            contact_matching="latest",
            growable_contacts=True,
        )
        solver = newton.solvers.SolverFeatherPGS(
            model,
            pgs_iterations=8,
        )
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        observables = solver.observables(contacts=contacts, kinds={solver.ObservableKind.CONTACT_F})
        for _k in range(120):
            pipeline.collide(s0, contacts)
            s0.clear_forces()
            solver.step(s0, s1, control, contacts, DT, observables=observables)
            s0, s1 = s1, s0

        count = int(contacts.rigid_contact_count.numpy()[0])
        shape0 = contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = contacts.rigid_contact_shape1.numpy()[:count]
        force = contacts.rigid_contact_force.numpy()[:count]
        loads = []
        for s in supports:
            fz = 0.0
            for i in range(count):
                # plank-support pairs only (exclude support-ground)
                if s in (shape0[i], shape1[i]) and 0 not in (shape0[i], shape1[i]):
                    fz += abs(float(force[i][2]))
            loads.append(fz)
        test.assertGreater(min(loads), 0.0, f"a support carries no load: {loads}")
        test.assertAlmostEqual(
            loads[0],
            loads[2],
            delta=0.1 * max(loads),
            msg=f"outer supports asymmetric: {loads}",
        )


def test_regularization_validation(test: unittest.TestCase, device):
    """The depenetration cap is data: ``rigid_body_max_depenetration_velocity`` defaults to the law's 2 m/s, and a
    model that declares none takes it too."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        newton.solvers.SolverFeatherPGS.register_custom_attributes(builder)
        builder.add_ground_plane()
        b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        model = builder.finalize()
        test.assertEqual(float(model.rigid_body_max_depenetration_velocity.numpy()[0]), CONTACT_MAX_PUSH_SPEED)
        plain = newton.ModelBuilder()
        plain.add_ground_plane()
        b = plain.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
        plain.add_shape_box(b, hx=0.05, hy=0.05, hz=0.05)
        solver = newton.solvers.SolverFeatherPGS(plain.finalize())
        caps = solver.laws.rigid_body_max_depenetration_velocity.numpy()
        test.assertTrue(np.all(caps == CONTACT_MAX_PUSH_SPEED))


def test_exact_surface_contact_is_regularized(test: unittest.TestCase, device):
    """A zero-gap contact is closed (soft: its rhs word's lowest bit set); only a strictly positive gap is speculative
    (rigid)."""
    with wp.ScopedDevice(device):
        for phi, soft in ((0.0, 1), (-1.0e-3, 1), (1.0e-3, 0)):
            rhs = wp.zeros((1, 1), dtype=wp.float32, device=device)
            rows = field_group.upload(
                DenseRows,
                device,
                phi=[[phi]],
                row_beta=[[0.2]],
                row_type=[[ROW_CONTACT]],
                target=[[0.0]],
                restitution=[[0.0]],
                rhs=rhs,
                first=row_lines(device),
            )
            wp.launch(
                bias_rows,
                dim=(1, 1),
                inputs=[
                    rows,
                    wp.zeros_like(rhs),
                    wp.array([1], dtype=wp.int32, device=device),
                    1,
                    1,
                    row_bias(DT, 1.0, 0.0, 0),
                ],
                device=device,
            )
            test.assertEqual(int(rhs.numpy().view(np.int32)[0, 0] & 1), soft, msg=f"phi {phi}")


def test_restitution_rows_stay_rigid(test: unittest.TestCase, device):
    """A row whose rebound target fires is solved rigid, so a sphere (an isolated row) leaves the ground at ``e`` of
    its incident speed. Under the soft weight the rebound would be ``(e - g)/(1 + g)`` of it (0.69 at e = 0.8)."""

    def rebound():
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.003
        cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.7, restitution=0.8)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.7, restitution=0.8))
        b = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()))
        builder.add_shape_sphere(b, radius=0.05, cfg=cfg)
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(
            model,
            reduce_contacts=True,
            rigid_contact_max=32,
            broad_phase="nxn",
            contact_matching="latest",
            growable_contacts=True,
        )
        contacts = pipeline.contacts()
        solver = newton.solvers.SolverFeatherPGS(
            model,
            pgs_iterations=16,
        )
        s0, s1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        max_up = 0.0
        max_down = 0.0
        for _k in range(90):
            pipeline.collide(s0, contacts)
            s0.clear_forces()
            solver.step(s0, s1, control, contacts, DT)
            s0, s1 = s1, s0
            vz = float(s0.body_qd.numpy()[b][2])
            if max_up == 0.0:
                max_down = min(max_down, vz)
            max_up = max(max_up, vz)
        return max_up, -max_down

    with wp.ScopedDevice(device):
        up, down = rebound()
        test.assertGreater(up, 1.0, "no bounce measured")
        # The rebound fires on the incident velocity, the landing speed plus the step's gravity.
        ratio = up / (0.8 * (down + 9.81 * DT))
        test.assertAlmostEqual(ratio, 1.0, delta=0.05, msg=f"rebound ratio {ratio:.3f}")


class TestFeatherPGSRegularization(unittest.TestCase):
    pass


add_function_test(
    TestFeatherPGSRegularization,
    "test_regularization_fixed_points",
    test_regularization_fixed_points,
    devices=get_test_devices(),
)
add_function_test(
    TestFeatherPGSRegularization,
    "test_regularization_documented_sag",
    test_regularization_documented_sag,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestFeatherPGSRegularization,
    "test_regularization_cpu_route_documented_sag",
    test_regularization_cpu_route_documented_sag,
    devices=["cpu"],
)
add_function_test(
    TestFeatherPGSRegularization,
    "test_regularization_indeterminate_split",
    test_regularization_indeterminate_split,
    devices=get_selected_cuda_test_devices(),
)
add_function_test(
    TestFeatherPGSRegularization,
    "test_regularization_validation",
    test_regularization_validation,
    devices=get_test_devices(),
)
add_function_test(
    TestFeatherPGSRegularization,
    "test_exact_surface_contact_is_regularized",
    test_exact_surface_contact_is_regularized,
    devices=get_test_devices(),
)
add_function_test(
    TestFeatherPGSRegularization,
    "test_restitution_rows_stay_rigid",
    test_restitution_rows_stay_rigid,
    devices=get_selected_cuda_test_devices(),
)

if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2)
