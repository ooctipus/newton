# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for identity-matched FeatherPGS contact warm start."""

import dataclasses
import inspect
import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.feather_pgs import field_group
from newton._src.solvers.feather_pgs.contact_input import ContactInput, ContactRoutes
from newton._src.solvers.feather_pgs.factor.kernels import Clock
from newton._src.solvers.feather_pgs.factor.walk import WalkTrees
from newton._src.solvers.feather_pgs.friction_patches import FrictionPatches, FrictionRecord, PatchRowLaw
from newton._src.solvers.feather_pgs.row_laws import ROW_CONTACT, ROW_FRICTION
from newton._src.solvers.feather_pgs.sweep_plan import Sweep
from newton._src.solvers.feather_pgs.warm_start import (
    ContactCarry,
    carry_contacts,
    carry_wrench,
    gather_carried_contacts,
    prepare_world_impulses,
)
from newton.tests import feather_pgs_scenes
from newton.tests.feather_pgs_law_harness import keep_front_ends, row_lines
from newton.tests.feather_pgs_scenes import model_pipeline
from newton.tests.unittest_utils import add_function_test, get_test_devices


def _set_body_height(solver, model, state, body, z):
    """Move free body ``body`` to height ``z`` through its coordinates (``joint_q``, the solver's state) with the state
    notice, and its pose for the collision pipeline."""
    joint = int(np.flatnonzero(model.joint_child.numpy() == body)[0])
    q = state.joint_q.numpy()
    q[int(model.joint_q_start.numpy()[joint]) + 2] = z
    state.joint_q.assign(q)
    pose = state.body_q.numpy()
    pose[body][2] = z
    state.body_q.assign(pose)
    solver.notify_state_changed()


def step_clock(ratio, device):
    """A step clock whose duration is ``ratio`` times the last step's (:func:`.factor.kernels.clock_dt_ratio`)."""
    clock = Clock()
    clock.step, clock.dt, clock.prev_dt, clock.interval = 1, float(ratio), 1.0, 1
    return wp.array([clock], dtype=Clock, device=device)


def _build_press():
    """Build a 1-DOF prismatic press: an articulated box driven down onto the ground.

    The drive target sits below the contact height, so after touchdown the press
    stalls against the ground under a steady drive force — a persistent dense
    contact family (articulated vs. static routes to the dense path) whose
    converged impulse is constant per step. Exactly the regime warm starting
    carries impulses across, and the regime where the pre-fix carry diverged.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.30), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    joint = builder.add_joint_prismatic(
        parent=-1,
        child=body,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.30), wp.quat_identity()),
        target_ke=2.0e3,
        target_kd=50.0,
    )
    builder.add_articulation([joint], label="press")
    return builder.finalize()


def _column_speed(
    matching: str | None, boxes: int = 8, steps: int = 1440, axis: int | None = None, drift: bool = False
) -> float:
    """A column of ``boxes`` 0.2 m boxes (1 mm gaps) at rest under 4 sweeps at 1/480 s, collision every step, its
    contacts matched ``matching`` (warm started) or not (``None``, cold): the fastest box's median speed [m/s] over
    the last 1.5 s, or along world ``axis``; with ``drift`` the farthest any box strayed from the column's axis [m]
    over the run, sampled every 30 steps."""
    builder = feather_pgs_scenes._builder()
    builder.add_ground_plane(cfg=feather_pgs_scenes._cfg(mu=0.6))
    for k in range(boxes):
        feather_pgs_scenes._free_box(builder, (0.0, 0.0, 0.101 + 0.201 * k), mu=0.6)
    model = builder.finalize()
    pipeline = model_pipeline(model, matching) if matching else newton.CollisionPipeline(model)
    solver = newton.solvers.SolverFeatherPGS(model, pgs_iterations=4)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    speeds = []
    strayed = 0.0
    for step in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 1.0 / 480.0)
        state_0, state_1 = state_1, state_0
        if drift and step % 30 == 29:
            strayed = max(strayed, float(np.abs(state_0.body_q.numpy()[:, :2]).max()))
        if step >= steps - 720 and step % 30 == 29:
            linear = state_0.body_qd.numpy()[:, :3]
            speeds.append(np.linalg.norm(linear, axis=1).max() if axis is None else np.abs(linear[:, axis]).max())
    return strayed if drift else float(np.median(speeds))


def _run_press(steps: int, contact_matching: str | None = "sticky"):
    """Drive the press to a stall and record per-step contact-impulse sums and speeds: warm where its contacts carry
    identity (``contact_matching``), cold without. The pipeline is made after the solver: its first step plans the
    warm start anew.

    Returns (impulse_sum_per_step, |joint_qd|_per_step, final_state).
    """
    model = _build_press()
    solver = newton.solvers.SolverFeatherPGS(model, pgs_iterations=8, pgs_beta=0.1)
    pipeline_kwargs = {} if contact_matching is None else {"contact_matching": contact_matching}
    pipeline = newton.CollisionPipeline(model, **pipeline_kwargs, growable_contacts=True)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    targets = model.joint_target_q.numpy().copy()
    targets[0] = -0.25  # 5 cm below touchdown: sustained press after the stall
    control.joint_target_q.assign(targets)

    impulse_sums = np.zeros(steps)
    speeds = np.zeros(steps)
    for i in range(steps):
        pipeline.collide(state_0, contacts)
        state_0.clear_forces()
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
        state_0, state_1 = state_1, state_0
        counts = solver.placement.constraint_count.numpy()
        rows = solver.placement.row_type.numpy()[0, : counts[0]]
        lam = solver.placement.impulses.numpy()[0, : counts[0]]
        impulse_sums[i] = np.abs(lam[rows == ROW_CONTACT]).sum()
        speeds[i] = np.abs(state_0.joint_qd.numpy()[0])
    return impulse_sums, speeds, state_0


GATHER_DT = 1.0 / 240.0
"""The step the gather tests seed (:func:`gather_rows`)."""


def carried(impulses, ratio=1.0):
    """The rows the gather seeds from carried ``impulses`` at the step ratio ``ratio``: each contact law row's whole
    impulse (:func:`.warm_start.carry_share`: ``1 / (1 + dt 0)``, exactly one), as the kernel forms it in float32."""
    return (np.float32(1.0) * np.float32(ratio)) * np.asarray(impulses, np.float32)


def carry_of(prev_impulses, prev_types, prev_slots, device="cpu", normal=(0.0, 0.0, 1.0)):
    """The carry a step leaves (:func:`carry_contacts`): its contacts at ``prev_slots`` of world 0's line, whose rows
    held ``prev_impulses`` of kinds ``prev_types``; every contact's normal ``normal``."""
    n, rows = len(prev_slots), len(prev_types)
    carry = field_group.upload(
        ContactCarry,
        device,
        normal=wp.zeros(n, dtype=wp.vec3, device=device),
        impulse=wp.zeros(n, dtype=wp.float32, device=device),
    )
    wp.launch(
        carry_contacts,
        dim=n,
        inputs=[
            field_group.upload(
                ContactRoutes,
                device,
                count=[n],
                position=list(range(n)),
                slot=prev_slots,
                world=[0] * n,
                normal=wp.array([normal] * n, dtype=wp.vec3, device=device),
            ),
            row_lines(device),
            wp.array([prev_types], dtype=wp.int32, device=device),
            wp.zeros(1, dtype=wp.int32, device=device),
            wp.zeros(1, dtype=wp.int32, device=device),
            0,
        ],
        outputs=[wp.array([prev_impulses], dtype=wp.float32, device=device).reshape((1, rows)), carry],
        device=device,
    )
    return carry


def gather_rows(
    *,
    prev_impulses,
    prev_types,
    prev_slots,
    current_types,
    current_slots,
    match_indices,
    dt_scale=1.0,
    kept=False,
    stiffness=None,
    damping=0.0,
    held=None,
    slots_needed=None,
    taken=None,
    device="cpu",
):
    """Carry a step's contacts (:func:`carry_of`), then launch the one identity gather over the next step's contacts,
    at ``current_slots`` of world 0's line (either row class: one row index), and return the line it seeded. ``kept``:
    the next step keeps the carried step's contact set (a substep of the same collision pass). The contacts touch
    between static shapes (gap zero) at :data:`GATHER_DT`, rows at the contact law's push-out, or material rows of
    spring ``stiffness`` and dashpot ``damping``. ``held``: the line as the clear left it in a world that holds its
    contacts' slots (its contact rows kept, each contact's rows ``slots_needed``); else the world holds none and the
    line starts at zero. ``taken``: each contact's friction impulse its region took with its stored anchor (the
    patch view's ``impulse``; zero by default), which a step after a collision pass starts its friction rows from."""
    n = len(current_slots)
    patches = FrictionPatches()
    patches.record = wp.zeros(n, dtype=FrictionRecord, device=device)
    patches.impulse = wp.array(taken if taken is not None else [[0.0] * 3] * n, dtype=wp.vec3, device=device)
    law = PatchRowLaw()
    law.patches = patches
    material = {}
    if stiffness is not None:
        material = {"material": 1, "stiffness": [stiffness] * n, "damping": [damping] * n}
    impulses = wp.zeros((1, len(current_types)), dtype=wp.float32, device=device)
    if held is not None:
        impulses = wp.array([held], dtype=wp.float32, device=device)
    material["slots_needed"] = slots_needed if slots_needed is not None else [1] * n
    # No side responds (articulation -1): the gather seeds rows alone, no body's carried wrench.
    data = field_group.upload(
        ContactInput,
        device,
        art0=[-1] * n,
        art1=[-1] * n,
        shape0=[-1] * n,
        shape1=[-1] * n,
        point0=wp.zeros(n, dtype=wp.vec3, device=device),
        point1=wp.zeros(n, dtype=wp.vec3, device=device),
        normal=wp.array([[0.0, 0.0, 1.0]] * n, dtype=wp.vec3, device=device),
        margin0=[0.0] * n,
        margin1=[0.0] * n,
        point_share=[0.0] * n,
        dt=GATHER_DT,
        speculative_scale=1.0,
        **material,
    )
    # The gather reads each contact's front end as admission keeps it.
    keep_front_ends(data, patches, device)
    wp.launch(
        gather_carried_contacts,
        dim=n,
        inputs=[
            field_group.upload(
                ContactRoutes,
                device,
                count=[n],
                position=list(range(n)),
                slot=current_slots,
                world=[0] * n,
                normal=wp.array([[0.0, 0.0, 1.0]] * n, dtype=wp.vec3, device=device),
            ),
            wp.array(match_indices, dtype=wp.int32, device=device),
            wp.array([int(kept)], dtype=wp.int32, device=device),
            carry_of(prev_impulses, prev_types, prev_slots, device),
            row_lines(device),
            wp.array([1], dtype=wp.int32, device=device),  # world 0 acts: its contacts' slots hold their normal rows
            wp.array([int(held is not None)], dtype=wp.int32, device=device),
            step_clock(dt_scale, device),
            data,
            law,
            WalkTrees(),
            wp.zeros(1, dtype=wp.int32, device=device),
        ],
        outputs=[impulses, wp.zeros((1, 6), dtype=wp.int64, device=device)],
        device=device,
    )
    return impulses.numpy()[0]


class TestFeatherPGSIdentityWarmstartKernel(unittest.TestCase):
    def _clear(self, keep, held, acts):
        """The clear of one world's line of 6 rows, 2 topology rows then 4 contact rows, and of its free run of 2 rows
        from body base 6, under ``keep`` in a world that ``held`` its contacts' slots and whose rows ``acts``."""
        impulses = wp.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], dtype=wp.float32, device="cpu")
        wp.launch(
            prepare_world_impulses,
            dim=(1, 2),
            inputs=[
                row_lines("cpu"),
                wp.array([6], dtype=wp.int32, device="cpu"),
                6,
                wp.array([2], dtype=wp.int32, device="cpu"),
                wp.full(1, 6, dtype=wp.int32, device="cpu"),
                2,
                int(keep),
                wp.array([int(held)], dtype=wp.int32, device="cpu"),
                wp.array([2], dtype=wp.int32, device="cpu"),
                wp.array([int(acts)], dtype=wp.int32, device="cpu"),
                2,
            ],
            outputs=[impulses],
            device="cpu",
        )
        return impulses.numpy()[0]

    def test_noncontact_dense_cache_is_cold_initialized(self):
        """The initializer preserves no row without an identity contract: every live row of a world that does not hold
        its contacts' slots, or whose rows cannot act, or without the warm start, starts at zero."""
        for keep, held, acts in ((False, True, True), (True, False, True), (True, True, False)):
            np.testing.assert_array_equal(self._clear(keep, held, acts), np.zeros(8, dtype=np.float32))

    def test_held_world_keeps_its_contact_rows(self):
        """Under the warm start a world that holds its contacts' slots and acts keeps its contact rows' impulses, both
        classes', and clears its topology rows."""
        np.testing.assert_array_equal(self._clear(True, True, True), [0.0, 0.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

    def test_held_world_carries_its_friction(self):
        """In a world that holds its contacts' slots the gather writes each normal row from the carry and leaves its
        friction and spin rows as the last step left them (a value that is not finite: zero)."""
        c, f = ROW_CONTACT, ROW_FRICTION
        got = gather_rows(
            prev_impulses=[11.0, 22.0, 33.0, 44.0, 55.0],
            prev_types=[c, f, f, f, c],
            prev_slots=[0, 4],
            current_types=[c, f, f, f, c],
            current_slots=[0, 4],
            match_indices=[-1, -1],
            kept=True,
            held=[11.0, 22.0, float("nan"), 44.0, 55.0],
            slots_needed=[4, 1],
        )
        np.testing.assert_array_equal(got, [*carried([11.0]), 22.0, 0.0, 44.0, *carried([55.0])])

    def test_new_pass_takes_the_anchors_friction(self):
        """After a collision pass a contact with friction rows starts them from the impulse its region took with its
        stored anchor, at the step clock's ratio; a contact without friction rows takes none."""
        c, f = ROW_CONTACT, ROW_FRICTION
        got = gather_rows(
            prev_impulses=[11.0, 0.0, 0.0, 0.0, 55.0],
            prev_types=[c, f, f, f, c],
            prev_slots=[0, 4],
            current_types=[c, f, f, f, c],
            current_slots=[0, 4],
            match_indices=[0, 1],
            dt_scale=2.0,
            slots_needed=[4, 1],
            taken=[[1.0, -2.0, 3.0], [7.0, 7.0, 7.0]],
        )
        np.testing.assert_array_equal(got, carried([11.0, 1.0, -2.0, 3.0, 55.0], ratio=2.0))

    def test_only_normals_carry_across_passes(self):
        """After a collision pass the gather seeds each matched contact's normal row from the carry, and no
        neighbour's tangent lands in another contact's span: the friction rows start from their region's anchor
        alone (none here)."""
        c, f = ROW_CONTACT, ROW_FRICTION

        # Both contacts keep their spans (3 rows each): the normals carry, the pairs do not.
        got = gather_rows(
            prev_impulses=[11.0, 22.0, 33.0, 55.0, 66.0, 77.0],
            prev_types=[c, f, f, c, f, f],
            prev_slots=[0, 3],
            current_types=[c, f, f, c, f, f],
            current_slots=[0, 3],
            match_indices=[0, 1],
        )
        np.testing.assert_array_equal(got, carried([11.0, 0.0, 0.0, 55.0, 0.0, 0.0]))

        # A: 3 -> 1 rows, B: 1 -> 3 rows. A's previous second tangent lands at
        # B's current first tangent by raw offset and must not be written there.
        got = gather_rows(
            prev_impulses=[11.0, 22.0, 33.0, 55.0],
            prev_types=[c, f, f, c],
            prev_slots=[0, 3],
            current_types=[c, c, f, f],
            current_slots=[0, 1],
            match_indices=[0, 1],
        )
        np.testing.assert_array_equal(got, carried([11.0, 55.0, 0.0, 0.0]))

        # A: 1 -> 3 rows, B: 3 -> 1 rows. A's second destination tangent
        # overlaps B's previous first tangent and must stay cold.
        got = gather_rows(
            prev_impulses=[11.0, 55.0, 66.0, 77.0],
            prev_types=[c, c, f, f],
            prev_slots=[0, 1],
            current_types=[c, f, f, c],
            current_slots=[0, 3],
            match_indices=[0, 1],
        )
        np.testing.assert_array_equal(got, carried([11.0, 0.0, 0.0, 55.0]))

    def test_slot_churn_uses_identity_and_scales_dt(self):
        """Contact-order and slot churn follows match identity, not row index."""
        c, dead = ROW_CONTACT, -1
        got = gather_rows(
            prev_impulses=[55.0, 0.0, 0.0, 0.0, 11.0],
            prev_types=[c, dead, dead, dead, c],
            prev_slots=[4, 0],  # previous sorted contacts A, B
            current_types=[dead, c, dead, dead, c],
            current_slots=[1, 4],  # current sorted contacts B, A
            match_indices=[1, 0],
            dt_scale=4.0,
        )
        np.testing.assert_array_equal(got, carried([0.0, 55.0, 0.0, 0.0, 11.0], ratio=4.0))

    def test_kept_contact_set_reads_its_own_record(self):
        """On a step that keeps the last step's contact set (a substep of the same collision pass), each contact reads
        the record at its own index, whatever the pass's match index names (it names the last pass's contacts)."""
        c, dead = ROW_CONTACT, -1
        got = gather_rows(
            prev_impulses=[55.0, 0.0, 0.0, 0.0, 11.0],
            prev_types=[c, dead, dead, dead, c],
            prev_slots=[4, 0],  # this pass's contacts A, B as the last substep left them
            current_types=[c, dead, dead, dead, c],
            current_slots=[4, 0],  # the same contacts, the same slots
            match_indices=[1, -1],  # the pass's match into the previous pass
            kept=True,
        )
        np.testing.assert_array_equal(got, carried([55.0, 0.0, 0.0, 0.0, 11.0]))

    def test_the_share_is_the_rows_law(self):
        """A carried contact starts from the share its row law keeps stable, 1 / (1 + dt rho) with rho the rate its law
        undoes the carried impulse: a contact law row carries its whole impulse (its own leak bounds it), a material
        row the share of its spring's rate k / (dt k + c)."""
        c = ROW_CONTACT
        got = gather_rows(
            prev_impulses=[6.0], prev_types=[c], prev_slots=[0], current_types=[c], current_slots=[0], match_indices=[0]
        )
        self.assertEqual(float(got[0]), 6.0)
        k, damping = 2.0e4, 40.0
        got = gather_rows(
            prev_impulses=[6.0],
            prev_types=[c],
            prev_slots=[0],
            current_types=[c],
            current_slots=[0],
            match_indices=[0],
            stiffness=k,
            damping=damping,
        )
        rate = k / (GATHER_DT * k + damping)
        self.assertAlmostEqual(float(got[0]), 6.0 / (1.0 + GATHER_DT * rate), delta=1.0e-5)

    def test_contact_identity_decides_the_warm_start(self):
        """No option turns the warm start on or scales it: the model's pipeline decides it at construction, and a step
        whose contacts differ in identity plans anew (the carry starts cold there)."""
        parameters = tuple(inspect.signature(newton.solvers.SolverFeatherPGS).parameters)
        self.assertNotIn("pgs_warmstart", parameters)
        self.assertNotIn("pgs_warmstart_decay", parameters)
        model = _build_press()
        solver = newton.solvers.SolverFeatherPGS(model)
        self.assertFalse(solver.options.contact_identity)
        model_pipeline(_build_press())  # another model's pipeline decides nothing here
        pipeline = newton.CollisionPipeline(model, contact_matching="latest")
        contacts = pipeline.contacts()
        state_0, state_1 = model.state(), model.state()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, model.control(), contacts, 1.0 / 240.0)
        self.assertTrue(solver.options.contact_identity)
        self.assertTrue(solver.get_path_selection()["routes"]["laws"]["warm_start"])
        cold = newton.CollisionPipeline(model)
        contacts = cold.contacts()
        cold.collide(state_1, contacts)
        solver.step(state_1, state_0, model.control(), contacts, 1.0 / 240.0)
        self.assertFalse(solver.options.contact_identity)
        model = _build_press()
        model_pipeline(model, "latest")
        self.assertTrue(newton.solvers.SolverFeatherPGS(model).options.contact_identity)

    def test_contacts_none_is_valid(self):
        model = newton.ModelBuilder().finalize(device="cpu")
        model_pipeline(model)
        solver = newton.solvers.SolverFeatherPGS(model)
        solver.step(model.state(), model.state(), model.control(), None, 1.0 / 60.0)

    def test_identity_carry_holds_the_press(self):
        """The identity carry holds the press on the dense-row route."""
        impulses, speeds, _ = _run_press(120)
        self.assertGreater(float(impulses[-1]), 0.0)
        self.assertLess(float(np.ptp(impulses[-10:])), 1.0e-5)
        self.assertLess(float(speeds[-10:].max()), 1.0e-4)


@unittest.skipUnless(wp.get_device().is_cuda, "SolverFeatherPGS matrix-free mode requires CUDA")
class TestFeatherPGSIdentityWarmstart(unittest.TestCase):
    def test_real_contact_insertion_moves_slots_without_cross_seeding(self):
        """A newly inserted lower-key contact shifts a persistent contact's real MF slot."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body_a = builder.add_body(xform=wp.transform(wp.vec3(-0.5, 0.0, 1.0), wp.quat_identity()))
        shape_a = builder.add_shape_sphere(body_a, radius=0.1)
        body_b = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 0.099), wp.quat_identity()))
        shape_b = builder.add_shape_sphere(body_b, radius=0.1)
        builder.add_ground_plane()
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", contact_matching="sticky", growable_contacts=True)
        contacts = pipeline.contacts()
        solver = newton.solvers.SolverFeatherPGS(model, pgs_iterations=8)
        state_0, state_1 = model.state(), model.state()
        control = model.control()

        pipeline.collide(state_0, contacts)
        self.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
        solver.step(state_0, state_1, control, contacts, 1.0 / 240.0)
        old_slot = int(solver.placement.contact_slot.numpy()[0])
        old_impulse = float(solver.placement.carry_impulse.numpy()[0])
        self.assertGreater(old_impulse, 0.0)

        # Bring the lower shape-id sphere into contact. Sorting inserts it
        # before B, so B moves to a new solver slot while its match points to
        # the previous frame's sole contact.
        _set_body_height(solver, model, state_1, body_a, 0.099)
        pipeline.collide(state_1, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertEqual(count, 2)
        match = contacts.rigid_contact_match_index.numpy()[:count]
        shape0 = contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = contacts.rigid_contact_shape1.numpy()[:count]
        b_indices = np.flatnonzero((shape0 == shape_b) | (shape1 == shape_b))
        a_indices = np.flatnonzero((shape0 == shape_a) | (shape1 == shape_a))
        self.assertEqual(len(b_indices), 1)
        self.assertEqual(len(a_indices), 1)
        b_contact = int(b_indices[0])
        a_contact = int(a_indices[0])
        self.assertEqual(int(match[b_contact]), 0)
        self.assertLess(int(match[a_contact]), 0)

        solver.options = solver.laws.options = solver.factor.options = solver.placement.options = (
            solver.sweep.options
        ) = dataclasses.replace(solver.options, pgs_iterations=0)
        solver.step(state_1, state_0, control, contacts, 1.0 / 240.0)
        slots = solver.placement.contact_slot.numpy()[:count]
        b_slot = int(slots[b_contact])
        a_slot = int(slots[a_contact])
        self.assertNotEqual(b_slot, old_slot, "test did not produce actual solver-slot churn")
        impulses = solver.placement.impulses.numpy()[0]
        self.assertAlmostEqual(float(impulses[b_slot]), old_impulse, delta=1.0e-6)
        self.assertEqual(float(impulses[a_slot]), 0.0)

    def test_substeps_of_one_pass_carry_by_own_index(self):
        """Steps that share a collision pass carry each contact's impulse to itself. A lower-key contact inserted by
        the pass shifts a persistent contact's index, so the pass's match index of the persistent contact names the
        index the inserted contact holds within the pass: read on the pass's second step it would seed the inserted
        contact's impulse there and none on the inserted contact."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body_a = builder.add_body(xform=wp.transform(wp.vec3(-0.5, 0.0, 1.0), wp.quat_identity()))
        shape_a = builder.add_shape_sphere(body_a, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=3000.0))
        body_b = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 0.099), wp.quat_identity()))
        shape_b = builder.add_shape_sphere(body_b, radius=0.1)
        builder.add_ground_plane()
        model = builder.finalize()
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn", contact_matching="sticky", growable_contacts=True)
        contacts = pipeline.contacts()
        solver = newton.solvers.SolverFeatherPGS(model, pgs_iterations=8)
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        dt = 1.0 / 240.0

        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, dt)
        _set_body_height(solver, model, state_1, body_a, 0.099)
        # The pass that inserts A before B, and its first step.
        pipeline.collide(state_1, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        self.assertEqual(count, 2)
        shape0 = contacts.rigid_contact_shape0.numpy()[:count]
        shape1 = contacts.rigid_contact_shape1.numpy()[:count]
        a_contact = int(np.flatnonzero((shape0 == shape_a) | (shape1 == shape_a))[0])
        b_contact = int(np.flatnonzero((shape0 == shape_b) | (shape1 == shape_b))[0])
        match = contacts.rigid_contact_match_index.numpy()[:count]
        self.assertEqual(int(match[b_contact]), a_contact, "test did not shift the persistent contact's index")
        solver.step(state_1, state_0, control, contacts, dt)
        kept = solver.placement.carry_impulse.numpy()[:count].copy()
        self.assertGreater(kept[a_contact], 2.0 * kept[b_contact], "the two contacts' loads must differ")

        # The pass's second step, seeded only (no sweep): each contact's normal row holds its own whole carried
        # impulse.
        solver.options = solver.laws.options = solver.factor.options = solver.placement.options = (
            solver.sweep.options
        ) = dataclasses.replace(solver.options, pgs_iterations=0)
        solver.step(state_0, state_1, control, contacts, dt)
        slots = solver.placement.contact_slot.numpy()[:count]
        impulses = solver.placement.impulses.numpy()[0]
        for contact in (a_contact, b_contact):
            self.assertAlmostEqual(float(impulses[slots[contact]]), float(kept[contact]), delta=1.0e-6)

    def test_identity_warmstart_holds_static_press(self):
        """Identity warm start keeps a stalled press at the cold equilibrium.

        Regression net for the warm-start velocity accounting: carried impulses
        are installed into the starting velocity exactly once. A missing install
        accumulates the ledger (``lambda_{n+1} = lambda_n + lambda*``, the
        historical divergence); a duplicated install halves it (measured 0.5x
        cold when an earlier identity path added a second fold on top of
        ``_stage6_apply_impulses_world``). The identity-matched path must also
        stay quiet and match the cold ledger while seeding by contact identity
        rather than raw slot index.
        """
        steps = 240
        stall = slice(120, None)  # well past touchdown + transient

        lam_cold, _speed_cold, _ = _run_press(steps, None)
        lam_warm, speed_warm, state = _run_press(steps)

        self.assertTrue(np.isfinite(state.body_q.numpy()).all())

        cold_end = lam_cold[-10:].mean()
        warm_end = lam_warm[-10:].mean()

        # The solver installs carried impulses into the starting velocity
        # (the seed pass, under the warm start), so warm and cold
        # must share an equilibrium. A duplicated velocity install shows
        # up here as a halved impulse ledger (measured 0.5x when the matched
        # path folded the seed a second time); a missing install shows up as an
        # accumulating ledger (lambda_{n+1} = lambda_n + lambda*).
        warm_growth = lam_warm[-10:].mean() / max(lam_warm[stall][:10].mean(), 1e-12)
        self.assertLess(warm_growth, 1.25, f"warm-start impulse grew x{warm_growth:.2f} at a stall")
        self.assertGreater(warm_end, 0.7 * cold_end, f"warm impulse ledger {warm_end:.3f} below cold {cold_end:.3f}")
        self.assertLess(warm_end, 1.4 * cold_end, f"warm impulse ledger {warm_end:.3f} above cold {cold_end:.3f}")
        self.assertLess(
            speed_warm[stall].max(),
            0.02,
            f"press not quiet under warm start (peak |qd| {speed_warm[stall].max():.3f} m/s)",
        )

    def test_carried_column_rests(self):
        """A warm-started column of eight boxes stands for 10 s: no box strays 2 mm from the column's axis. Each contact
        starts from its whole last impulse (:func:`.warm_start.carry_share`), so no substep rebuilds a dropped share of
        a corner's support and feeds its moment error back along the column's slow modes (8 perturbed runs an arm: the
        whole carry at most 1.6 mm; the 1 / (1 + beta) share 2.9 mm on this run, 3.5 mm at most)."""
        strayed = _column_speed("sticky", steps=4800, drift=True)
        self.assertLess(strayed, 0.002)

    def test_carried_tall_column_stands(self):
        """A warm-started column of sixteen boxes stands for 10 s without drifting: no box strays 10 mm from the
        column's axis (STUDY63: 6 mm at 20 s under the whole carry; the share let it drift past 74 mm and growing)."""
        strayed = _column_speed("sticky", boxes=16, steps=4800, drift=True)
        self.assertLess(strayed, 0.010)

    def test_identity_warmstart_matches_cold_equilibrium(self):
        """The matched warm start converges to the cold solve's stall pose, not a new one.

        Warm starting changes the sweep's starting point, never the physics: at
        the stall both runs must agree on the joint position to sub-millimetre.
        """
        _, _, state_cold = _run_press(240, None)
        _, _, state_warm = _run_press(240)
        q_cold = float(state_cold.joint_q.numpy()[0])
        q_warm = float(state_warm.joint_q.numpy()[0])
        self.assertAlmostEqual(q_warm, q_cold, delta=1.0e-3)

    def test_contacts_without_identity_start_cold(self):
        """A pipeline without matching gives its contacts no identity: the press runs cold, without the carry."""
        impulses, _, state = _run_press(120, contact_matching=None)
        self.assertTrue(np.isfinite(state.body_q.numpy()).all())
        self.assertGreater(float(impulses[-1]), 0.0)


def _seed_alone(solver, pipeline, contacts, states, control, steps: int) -> np.ndarray:
    """Step a warm-started solver ``steps`` times at its iterations, then once at none: that step's sweeps run the
    seed alone (the bodies' carried wrenches walked up their trees, :func:`.factor.walk.walk_seed_kernel`, and the
    closed loop's kept rows), so the walk's velocity change after it is ``sum_i Z_i lambda_i`` over the rows' carried
    impulses. Returns that change (the walk's ``du``)."""
    for i in range(steps + 1):
        if i == steps:
            solver.options = solver.laws.options = solver.factor.options = solver.placement.options = (
                solver.sweep.options
            ) = dataclasses.replace(solver.options, pgs_iterations=0)
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        solver.step(states[0], states[1], control, contacts, 1.0 / 240.0)
        states.reverse()
    return solver.factor.walk_view().du.numpy()


def _row_order_seed(solver) -> tuple[np.ndarray, float]:
    """The seed's velocity change on the host, ``sum_i Z_i lambda_i`` over each world's dense rows, then its free
    bodies' rows, row by row in order, from the rows' stored footprints (a closed loop's corrected rows and kept
    rows among them). Returns it at the walk's coordinates and its terms' largest size."""
    from newton.tests.feather_pgs_law_harness import free_body_Z, free_rows, packed_coordinates  # noqa: PLC0415

    forest, placement = solver.forest, solver.placement
    du = np.zeros(solver.factor.walk_view().du.shape[0], np.float64)
    dofs, D = forest.world_dof_indices.numpy().reshape(-1), int(forest.max_world_dofs)
    offsets = forest.articulation_world_dof_offset.numpy()
    impulses, first = placement.impulses.numpy(), placement.dense_first.numpy()
    Z, coordinates = placement.packed_Z.numpy(), packed_coordinates(solver)
    largest = 0.0

    def add(world, local, z, lam):
        nonlocal largest
        largest = max(largest, abs(float(z) * float(lam)))
        du[int(dofs[world * D + local])] += float(z) * float(lam)

    for world in range(int(forest.world_count)):
        line = int(first[world])
        for row in range(int(placement.constraint_count.numpy()[world])):
            lam = impulses[line, row]
            if lam != 0.0:
                for e in np.flatnonzero(coordinates[line, row] >= 0):
                    add(world, int(coordinates[line, row, e]), Z[line, row, e], lam)
    if placement.free_contact_rows:
        free_Z, free_sides = free_body_Z(solver), free_rows(placement, placement.row_sides.numpy())
        free_impulses = free_rows(placement, impulses)
        for world in range(int(forest.world_count)):
            for row in range(int(placement.mf_constraint_count.numpy()[world])):
                lam = free_impulses[world, row]
                if lam == 0.0:
                    continue
                for side, art in enumerate(free_sides[world, row]):
                    if art >= 0:
                        for k in range(6):
                            add(world, int(offsets[art]) + k, free_Z[world, row, 6 * side + k], lam)
    return du, largest


@wp.kernel
def _add_wrenches(order: wp.array[int], joints: wp.array[int], forces: wp.array[wp.vec3], wrench: wp.array2d[wp.int64]):
    i = order[wp.tid()]
    carry_wrench(wrench, joints[i], forces[i], wp.cross(forces[i], wp.vec3(0.3, -0.2, 0.1)))


class TestFeatherPGSCarriedWrench(unittest.TestCase):
    def test_sums_do_not_depend_on_order(self):
        """A body's carried wrench sums its contacts' wrenches as integers: any order, the same bits."""
        rng = np.random.default_rng(7)
        n = 4096
        forces = wp.array(rng.normal(scale=3.0, size=(n, 3)).astype(np.float32), dtype=wp.vec3)
        joints = wp.array(rng.integers(0, 5, size=n).astype(np.int32), dtype=wp.int32)
        sums = []
        for order in (np.arange(n), rng.permutation(n), np.arange(n)[::-1].copy()):
            wrench = wp.zeros((5, 6), dtype=wp.int64)
            wp.launch(
                _add_wrenches, dim=n, inputs=[wp.array(order.astype(np.int32), dtype=wp.int32), joints, forces, wrench]
            )
            sums.append(wrench.numpy())
        for other in sums[1:]:
            np.testing.assert_array_equal(sums[0], other)


@unittest.skipUnless(wp.is_cuda_available(), "the colored and grouped forms need CUDA")
class TestFeatherPGSSeedPass(unittest.TestCase):
    """The warm start's seed, the bodies' carried wrenches walked up their trees into the walk's du
    (:func:`.factor.walk.walk_seed_kernel`), from which every sweep form starts: the row-order sum of the rows'
    footprints times their carried impulses, to rounding, on each form."""

    def setUp(self):
        self.device = wp.get_cuda_device()

    def _run(self, model, pins=None, matching="sticky", **options):
        solver = newton.solvers.SolverFeatherPGS(
            model, pins=pins, mf_max_constraints=16_384, pgs_iterations=4, **options
        )
        pipeline = newton.CollisionPipeline(model, contact_matching=matching)
        states = [model.state(), model.state()]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        return solver, pipeline, pipeline.contacts(), states, model.control()

    def _assert_row_order(self, solver, du):
        host, largest = _row_order_seed(solver)
        self.assertGreater(largest, 0.0, "the rows carry impulses")
        np.testing.assert_allclose(du, host, rtol=0.0, atol=1.0e-5 * largest)

    def test_colored_units_start_from_the_seed(self):
        """Free boxes on the ground: the colored units on the world's block and over its group of blocks, and the warp
        mapping (no units)."""
        from newton.tests.test_feather_pgs_sweep_colored import _box_floor  # noqa: PLC0415

        model = _box_floor(self.device, side=18)
        Pins = newton.solvers.SolverFeatherPGS.Pins
        for name, pins in (
            ("group", Pins(velocity="global", world_group=True)),
            ("block", Pins(velocity="global", world_group=False)),
            ("warp", Pins(units=False)),
        ):
            with self.subTest(form=name):
                run = self._run(model, pins)
                self._assert_row_order(run[0], _seed_alone(*run, steps=12))

    def test_colored_dense_runs_start_from_the_seed(self):
        """Hinged pairs on the ground among free boxes: a colored world's dense rows and units."""
        from newton.tests.test_feather_pgs_sweep_colored import _hinged_pairs  # noqa: PLC0415

        model = _hinged_pairs(self.device, pairs=150)
        Pins = newton.solvers.SolverFeatherPGS.Pins
        for world_group in (True, False):
            with self.subTest(world_group=world_group):
                run = self._run(model, Pins(velocity="global", world_group=world_group), dense_max_constraints=4_096)
                du = _seed_alone(*run, steps=12)
                self.assertGreater(int(run[0].placement.constraint_count.numpy()[0]), 0, "the world holds dense rows")
                self._assert_row_order(run[0], du)

    def test_grouped_pile_starts_from_the_seed(self):
        """Figures on ball joints dropped onto the floor: the grouped sweep builds warm, on the world's block and over
        its group of blocks, and the pile lands finite, every joint closed."""
        from newton.tests.test_feather_pgs_scene_features import _figure_pile, _joint_gaps  # noqa: PLC0415

        Pins = newton.solvers.SolverFeatherPGS.Pins
        for world_group in (True, False):
            with self.subTest(world_group=world_group):
                model, solver = _figure_pile(
                    self.device, pins=Pins(world_group=world_group), matching="sticky", pgs_iterations=4
                )
                self.assertIsNotNone(solver.sweep.mf_grouped_kernel, "the pile builds the grouped sweep warm")
                pipeline = model._collision_pipeline
                states = [model.state(), model.state()]
                du = _seed_alone(solver, pipeline, pipeline.contacts(), states, model.control(), steps=150)
                self.assertGreater(int(solver.placement.row_groups.colors.numpy()[0]), 0)
                self._assert_row_order(solver, du)
                poses = states[0].body_q.numpy()
                self.assertTrue(np.isfinite(poses).all())
                self.assertLess(float(_joint_gaps(model, poses).max()), 1.0e-4)

    def test_sparse_fork_starts_from_the_seed(self):
        """A forked tree hinged above the ground falls onto it (case K1, native sparse factors: its two legs share no
        factor entry), whose sweep starts from the seed."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_ground_plane()
        z = 0.12
        root = builder.add_link(xform=wp.transform(wp.vec3(0.1, 0.0, z), wp.quat_identity()))
        builder.add_shape_box(root, hx=0.1, hy=0.03, hz=0.03)
        joints = [
            builder.add_joint_revolute(
                parent=-1,
                child=root,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.1, 0.0, 0.0), wp.quat_identity()),
            )
        ]
        for side in (-1.0, 1.0):
            leg = builder.add_link(xform=wp.transform(wp.vec3(0.2, 0.1 * side, z), wp.quat_identity()))
            builder.add_shape_box(leg, hx=0.03, hy=0.1, hz=0.03)
            joints.append(
                builder.add_joint_revolute(
                    parent=root,
                    child=leg,
                    axis=wp.vec3(1.0, 0.0, 0.0),
                    parent_xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(0.0, -0.1 * side, 0.0), wp.quat_identity()),
                )
            )
        builder.add_articulation(joints, label="fork")
        model = builder.finalize(device=self.device)
        run = self._run(model)
        self.assertEqual(run[0].spec.classes.support, "factor")
        self._assert_row_order(run[0], _seed_alone(*run, steps=40))

    def test_closed_loop_starts_from_the_closed_seed(self):
        """A box resting on a four-bar's coupler (pre-elimination on): the seed's carried contact on the closed loop
        is the corrected row's response (the block closes the walk's du before its kept rows seed)."""
        from newton.tests.test_feather_pgs_contract_loops import _build_four_bar  # noqa: PLC0415

        builder = _build_four_bar()
        box = builder.add_body(xform=wp.transform(wp.vec3(0.2, 0.0, 0.47), wp.quat_identity()))
        builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05)
        model = builder.finalize(device=self.device)
        run = self._run(model, enable_bilateral_preelimination=True)
        targets = model.joint_target_q.numpy().copy()
        targets[0] = 0.0
        run[4].joint_target_q.assign(targets)
        self.assertTrue(run[0].factor.eliminates)
        self._assert_row_order(run[0], _seed_alone(*run, steps=60))


_UNWRITTEN = -12345.0
"""A carried impulse no carry writes (a normal impulse is never negative): marks the contacts an early carry skips."""


def _watched_carries(rule: bool, log: list):
    """Patch :meth:`.sweep_plan.Sweep.carry` to log each early carry (a substep before its step's last): the substep's
    held worlds, its pass word (the frame is the last substep's), each contact's world and whether the carry wrote it.
    ``rule`` False carries every contact there, as before the carry skipped any. The carry the step keeps is the one it
    would keep unwatched: the watch restores what the carry did not write."""
    carry = Sweep.carry

    def watched(self, contacts, early=False):
        if not early:
            carry(self, contacts)
            return
        placement = self.placement
        count = int(contacts.rigid_contact_count.numpy()[0])
        kept = placement.carry_impulse.numpy().copy()
        placement.carry_impulse.fill_(_UNWRITTEN)
        carry(self, contacts, rule)
        impulse = placement.carry_impulse.numpy().copy()
        skipped = impulse == _UNWRITTEN
        impulse[skipped] = kept[skipped]
        placement.carry_impulse.assign(impulse)
        log.append(
            (
                placement.world_held.numpy().copy(),
                int(placement.pass_words.numpy()[0]),
                placement.contact_world.numpy()[:count].copy(),
                ~skipped[:count],
            )
        )

    return mock.patch.object(Sweep, "carry", watched)


def _carried_run(model, steps: int, rule: bool, **options):
    """Step ``model`` (its pipeline's contacts carry identity) ``steps`` steps of eight substeps under the watched
    carry, the solver's ``options`` added; return the last state's poses and velocities, the carry and the early carries' log."""
    log = []
    with _watched_carries(rule, log):
        solver = newton.solvers.SolverFeatherPGS(model, dense_max_constraints=1024, substeps=8, **options)
        pipeline = model._collision_pipeline
        contacts = pipeline.contacts()
        state_in, state_out, control = model.state(), model.state(), model.control()
        for _ in range(steps):
            pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, control, contacts, 1.0 / 200.0)
            state_in, state_out = state_out, state_in
    carried = solver.placement.carry_impulse.numpy().copy()
    return state_in.body_q.numpy(), state_in.body_qd.numpy(), carried, log, solver


def _limited_arms(device):
    """Two worlds, each a box resting on the ground with an arm hinged at its top edge, set level: world 0's hinge
    limited to 0.3 rad, whose row the falling arm takes and leaves within the steps' substeps under a finite activation
    gap; world 1's free, its arm falling to the ground."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    for limited in (True, False):
        builder.begin_world()
        base = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_box(base, hx=0.2, hy=0.2, hz=0.1)
        root = builder.add_joint_free(child=base)
        arm = builder.add_link(xform=wp.transform(wp.vec3(0.35, 0.0, 0.2), wp.quat_identity()))
        builder.add_shape_box(arm, hx=0.15, hy=0.03, hz=0.03)
        limits = {"limit_lower": -0.3, "limit_upper": 0.3} if limited else {}
        hinge = builder.add_joint_revolute(
            parent=base,
            child=arm,
            axis=newton.Axis.Y,
            parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.1), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
            **limits,
        )
        builder.add_articulation([root, hinge])
        builder.end_world()
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    model_pipeline(model, "sticky")
    return model


def test_held_pile_carries_once_a_step(test, device):
    """Figures on ball joints (no limit takes a row: the world's topology rows are fixed) dropped onto the floor,
    eight substeps a collision pass: on a substep before the step's last where the world holds its contacts' slots,
    the carry writes no contact (no later substep of the step reads it: a held world's gather reads its rows in
    place); the steps follow, bit for bit, the steps whose every substep carries every contact."""
    from newton.tests.test_feather_pgs_scene_features import _figure_pile  # noqa: PLC0415

    model, _ = _figure_pile(device, rows=1024, grid=(2, 1, 2), matching="sticky")
    runs = {rule: _carried_run(model, 120, rule) for rule in (True, False)}
    solver = runs[True][4]
    test.assertFalse(solver.placement.world_gated_rows.numpy().any(), "no limit takes a row")
    held = 0
    for world_held, _, world, written in runs[True][3]:
        holds = world_held[np.maximum(world, 0)] != 0
        test.assertFalse(written[holds].any(), "an early carry writes no held world's contact")
        held += int(holds.any())
    test.assertGreater(held, 0, "the world holds its contacts' slots on early substeps")
    for _, _, _, written in runs[False][3]:
        test.assertTrue(written.all(), "the watch sees every contact the carry writes")
    for got, expected in zip(runs[True][:3], runs[False][:3], strict=True):
        np.testing.assert_array_equal(got, expected)


def test_limit_row_within_a_step_keeps_its_carry(test, device):
    """A hinge whose limit row comes and goes within a step's substeps (a finite activation gap; collision once a
    step): its world stops
    holding its contacts' slots on a later substep and reads the carry there, so every early carry writes its contacts;
    the world beside it, without a limit, holds, and its early carries write none. The steps equal, bit for bit, the
    steps whose every substep carries every contact."""
    model = _limited_arms(device)
    runs = {
        rule: _carried_run(model, 120, rule, enable_joint_limits=True, joint_limit_activation_gap=0.05)
        for rule in (True, False)
    }
    solver = runs[True][4]
    limits = solver.placement.world_gated_rows.numpy()
    test.assertGreater(int(limits[0]), 0, "world 0's limit row comes and goes")
    test.assertEqual(int(limits[1]), 0, "world 1 holds no limit")
    rereserved = skipped = 0
    for world_held, kept_frame, world, written in runs[True][3]:
        test.assertTrue(written[world == 0].all(), "every early carry writes the limited world's contacts")
        free = (world == 1) & (world_held[1] != 0)
        test.assertFalse(written[free].any(), "an early carry writes none of the held free world's contacts")
        skipped += int(free.any())
        rereserved += int(kept_frame != 0 and world_held[0] == 0 and (world == 0).any())
    test.assertGreater(rereserved, 0, "the limited world re-reserves within a step's frame")
    test.assertGreater(skipped, 0, "the free world's early carries skip its contacts")
    for got, expected in zip(runs[True][:3], runs[False][:3], strict=True):
        np.testing.assert_array_equal(got, expected)


class TestFeatherPGSCarryWhereRead(unittest.TestCase):
    pass


for _fn in (test_held_pile_carries_once_a_step, test_limit_row_within_a_step_keeps_its_carry):
    add_function_test(TestFeatherPGSCarryWhereRead, _fn.__name__, _fn, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
