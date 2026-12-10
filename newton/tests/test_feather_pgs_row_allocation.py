# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for FeatherPGS contact row allocation under capacity overflow and in the frame's order.

Each world's contact rows are reserved in the frame's order (its pair and contact keys), so
the rows, and the Gauss-Seidel solve that visits them, do not depend on the order in which
the collision's threads wrote the contacts. When a reservation does not fit, the row count
must still bound every accepted contact: a row that is built but lies at or past the count
is never solved, yet friction patch links can chain into it, and the patch-chain walk in
the solve kernels then never terminates.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.feather_pgs import field_group
from newton._src.solvers.feather_pgs.contact_input import ContactInput
from newton._src.solvers.feather_pgs.row_laws import CONTACT_PUSH_OUT, CONTACT_SOFT_G
from newton.solvers import SolverFeatherPGS
from newton.tests.feather_pgs_law_harness import (
    allocate_contacts,
    anchored_patches,
    finalize_counts,
    row_lines,
    row_order,
)
from newton.tests.test_feather_pgs_sparse_solver import _build_model

_UNBOUNDED = 2**31 - 1

# The matrix-free route of test_feather_pgs_solve_readout (split mode on CPU): per world two
# contacting tripods beside two free spheres, one sphere deep in a foot, whose dense and
# matrix-free contact rows an 8-sweep Gauss-Seidel solve visits in slot order.
_ROUTE_OPTIONS = {
    "enable_joint_limits": True,
    "dense_max_constraints": 96,
    "mf_max_constraints": 64,
    "pgs_iterations": 8,
}
_ROW_PATHS = (0, 1)  # dense, matrix-free


def _allocate_overflowing_contacts(device, contact_count, row_capacity):
    """Route ``contact_count`` contacts into one world with ``row_capacity`` rows.

    Contacts alternate between penetrating (three rows: normal plus two friction) and
    separated within the gap (one speculative normal row). Mixed reservation sizes are
    what let a rolled-back counter re-admit a contact behind a rejected one.
    """
    contact_shape0 = wp.zeros((contact_count,), dtype=wp.int32, device=device)
    contact_shape1 = wp.full((contact_count,), -1, dtype=wp.int32, device=device)
    points = np.zeros((contact_count, 3), dtype=np.float32)
    points[:, 2] = np.where(np.arange(contact_count) % 2 == 0, -0.01, 0.01)
    contact_point0 = wp.array(points, dtype=wp.vec3, device=device)
    contact_point1 = wp.zeros((contact_count,), dtype=wp.vec3, device=device)
    contact_normal = wp.array(
        np.tile([0.0, 0.0, -1.0], (contact_count, 1)).astype(np.float32), dtype=wp.vec3, device=device
    )
    contact_slot = wp.full((contact_count,), -1, dtype=wp.int32, device=device)
    contact_path = wp.full((contact_count,), -1, dtype=wp.int32, device=device)
    contact_world = wp.zeros((contact_count,), dtype=wp.int32, device=device)
    slots_needed = wp.zeros((contact_count,), dtype=wp.int32, device=device)
    counter = wp.zeros((1,), dtype=wp.int32, device=device)
    dropped = wp.zeros((1,), dtype=wp.int32, device=device)
    first_rejected = wp.full((1,), _UNBOUNDED, dtype=wp.int32, device=device)
    count = wp.zeros((1,), dtype=wp.int32, device=device)
    allocate_contacts(
        [
            field_group.upload(
                ContactInput,
                device,
                count=wp.array([contact_count], dtype=wp.int32, device=device),
                shape0=contact_shape0,
                shape1=contact_shape1,
                point0=contact_point0,
                point1=contact_point1,
                normal=contact_normal,
                margin0=wp.zeros((contact_count,), dtype=wp.float32, device=device),
                margin1=wp.zeros((contact_count,), dtype=wp.float32, device=device),
                body_q=wp.array([wp.transform_identity()], dtype=wp.transform, device=device),
                shape_body=wp.zeros((1,), dtype=wp.int32, device=device),
                response_dofs=wp.array([6], dtype=wp.int32, device=device),
                world=contact_world,
                slot=contact_slot,
                art0=wp.full((contact_count,), -1, dtype=wp.int32, device=device),
                art1=wp.full((contact_count,), -1, dtype=wp.int32, device=device),
                path=contact_path,
                slots_needed=slots_needed,
                first=row_lines(device),
            ),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            wp.ones((1,), dtype=wp.int32, device=device),
            wp.zeros((1,), dtype=wp.int32, device=device),
            0,
            0.0,
            0.0,
            0.0,
            row_capacity,
            row_capacity,
            1,
            0.0,
            1,
            anchored_patches(contact_count, device),
            wp.empty(0, dtype=wp.spatial_vector, device=device),
            wp.empty(0, dtype=wp.int32, device=device),
            counter,
            wp.zeros((1,), dtype=wp.int32, device=device),
            dropped,
            wp.zeros((1,), dtype=wp.int32, device=device),
            first_rejected,
            wp.full((1,), _UNBOUNDED, dtype=wp.int32, device=device),
            wp.zeros((0, 0), dtype=wp.int32, device=device),
        ],
        device,
    )
    # The dense family's finalizer, as the solver launches it for these rows.
    wp.launch(
        finalize_counts,
        dim=1,
        inputs=[counter, row_capacity, 0, first_rejected],
        outputs=[count, wp.zeros(2, dtype=wp.int32, device=device)],
        device=device,
    )
    return (
        contact_slot.numpy(),
        slots_needed.numpy(),
        int(count.numpy()[0]),
        int(counter.numpy()[0]),
        int(dropped.numpy()[0]),
    )


def _step_tripods(device, *, steps=4, broad_phase="nxn", substeps=1, **options):
    """Step the tripod worlds, the collision pipeline's pairs found by ``broad_phase``: either leaves its contacts in
    its one order. Each collision pass serves ``substeps`` solver steps, whose later builds keep its
    contact frame.

    ``options`` override the route's solver options. Returns, per solver step, the live contacts' world,
    path and slot at their frame positions, whether the build kept the last build's frame, the worlds' dense and
    matrix-free row counts, contact rows' start and dense overflow, and the output joint state.
    """
    model = _build_model(free_count=2, robot_count=2, device=device)
    solver = SolverFeatherPGS(model, pins=SolverFeatherPGS.Pins(storage="dense"), **{**_ROUTE_OPTIONS, **options})
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase=broad_phase,
        reduce_contacts=False,
        growable_contacts=True,
    )
    contacts = pipeline.contacts()
    control = model.control()
    records = []
    for step in range(steps * substeps):
        if step % substeps == 0:
            pipeline.collide(state_in, contacts)
        state_in.clear_forces()
        solver.step(state_in, state_out, control, contacts, 1.0 / 240.0)
        live = int(contacts.rigid_contact_count.numpy()[0])
        # On CPU numpy() views the solver's buffers, which the next step overwrites.
        record = {
            name: getattr(solver.placement, f"contact_{name}").numpy()[:live].copy()
            for name in ("world", "path", "slot")
        }
        record["pair_keys"] = solver.laws.friction_patches.current.keys.numpy()[:live].copy()
        record["kept"] = int(solver.laws.friction_patches.kept_frame().numpy()[0])
        # Whether the step kept the collision pass's contact set, and which worlds kept their contacts' slots.
        record["pass_kept"] = int(solver.placement.pass_words.numpy()[0])
        record["held"] = solver.placement.world_held.numpy().copy()
        # Each contact's trees with response coordinates (row_records.row_sides), which join its world's islands.
        responds = solver.forest.articulation_response_dof_count.numpy() > 0
        arts = np.stack(
            [solver.placement.contact_art_a.numpy()[:live], solver.placement.contact_art_b.numpy()[:live]], 1
        )
        trees = np.where((arts >= 0) & responds[np.maximum(arts, 0)], arts, -1)
        trees = np.where((trees[:, :1] == trees[:, 1:]), np.stack([trees[:, 0], np.full(live, -1)], 1), trees)
        record["sides"] = np.where(
            (trees >= 0).all(1, keepdims=True), np.sort(trees, 1), np.sort(trees, 1)[:, ::-1]
        ).copy()
        # Whether each contact has an immovable side (a shape without a body): those take a world's rows first.
        shape_body = model.shape_body.numpy()
        sides = [getattr(contacts, f"rigid_contact_{name}").numpy()[:live] for name in ("shape0", "shape1")]
        record["immovable"] = np.logical_or.reduce(
            [(side < 0) | (shape_body[np.maximum(side, 0)] < 0) for side in sides]
        )
        # Each family's contact rows in the world's line: the free bodies' from the line's body base.
        base = solver.placement.body_base.numpy()[solver.placement.dense_first.numpy()]
        record.update(
            counts=(
                solver.placement.constraint_count.numpy().copy(),
                base + solver.placement.mf_constraint_count.numpy(),
            ),
            dense_overflow=solver.placement.dense_first_rejected_slot.numpy() < solver.placement.slot_counter.numpy(),
            starts=(
                solver.placement.topology_rows.numpy().copy(),
                np.full(model.world_count, base, dtype=np.int32),
            ),
            joint_q=state_out.joint_q.numpy().copy(),
            joint_qd=state_out.joint_qd.numpy().copy(),
        )
        records.append(record)
        state_in, state_out = state_out, state_in
    return records


def _family_contacts(record, path, world):
    """Frame positions of the contacts that hold rows of ``path`` in ``world`` in their rows' order: those with an
    immovable side first, then the others, each in the world's row order over the body pairs of its contacts, admitted
    or not, by their islands (:func:`.feather_pgs_law_harness.row_order`)."""
    run = np.flatnonzero(record["world"] == world)
    order = row_order(run, record["pair_keys"][run], record["sides"][run])
    rank = np.empty(len(record["world"]), dtype=np.int64)
    rank[order] = np.arange(len(order))
    contacts = np.flatnonzero((record["path"] == path) & (record["world"] == world) & (record["slot"] >= 0))
    contacts = contacts[np.argsort(rank[contacts], kind="stable")]
    return contacts[np.argsort(~record["immovable"][contacts], kind="stable")]


class TestFeatherPGSContactRowOrder(unittest.TestCase):
    """Contact rows follow the frame's order, whatever order the collision wrote the contacts in."""

    def _check_collision_order_changes_nothing(self, device):
        """Step the tripods with the pairs found by two broad phases; require the same rows and states.

        The two pipelines find the same contacts in different orders. Both runs must place every world's dense and
        matrix-free contact rows in the frame's order and step bitwise alike.
        """
        sorted_runs = _step_tripods(device, broad_phase="sap")
        written_runs = _step_tripods(device)
        for step, (expected, actual) in enumerate(zip(sorted_runs, written_runs, strict=True)):
            for name in ("world", "path", "slot"):
                np.testing.assert_array_equal(actual[name], expected[name], err_msg=f"contact {name} at step {step}")
            for path in _ROW_PATHS:
                for world in np.unique(expected["world"][expected["path"] == path]):
                    slots = expected["slot"][_family_contacts(expected, path, world)]
                    self.assertTrue(
                        np.all(np.diff(slots) > 0),
                        f"step {step}: rows of path {path} in world {world} leave the reservation order: {slots}",
                    )
            for name in ("joint_q", "joint_qd"):
                np.testing.assert_array_equal(actual[name], expected[name], err_msg=f"{name} at step {step}")

    def test_collision_order_changes_nothing_cpu(self):
        """Order the contact rows by the frame on CPU, where the two pipelines write their contacts differently."""
        self._check_collision_order_changes_nothing(wp.get_device("cpu"))

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA collision order")
    def test_collision_order_changes_nothing_cuda(self):
        """Order the contact rows by the frame whatever order the CUDA collision's threads write the contacts in."""
        self._check_collision_order_changes_nothing(wp.get_device("cuda:0"))

    def test_a_family_past_its_capacity_grows_in_the_frame_order_cpu(self):
        """Keep both row families in the frame's order when the dense family asks past its capacity.

        With 40 dense rows the tripods' worlds ask past their dense rows while their matrix-free rows
        fit: the step grows the dense rows and repeats, so no row is rejected, and each family's rows
        tile the world's rows up to the finalized count, in the frame's order.
        """
        records = _step_tripods(wp.get_device("cpu"), steps=1, dense_max_constraints=40)
        for step, record in enumerate(records):
            for path in _ROW_PATHS:
                counts, starts = record["counts"][path], record["starts"][path]
                for world in np.unique(record["world"][record["path"] == path]):
                    slots = record["slot"][_family_contacts(record, path, world)]
                    needed = 3  # Every routed contact of the scene takes a normal and two friction rows.
                    rows = np.sort(np.concatenate([np.arange(slot, slot + needed) for slot in slots]))
                    np.testing.assert_array_equal(
                        rows, np.arange(starts[world], counts[world]), err_msg=f"step {step} path {path}"
                    )
                    self.assertTrue(np.all(np.diff(slots) > 0), f"step {step}: {slots}")
            self.assertFalse(np.any(record["dense_overflow"]), f"step {step}: dense rows overflowed")
            self.assertTrue(np.isfinite(record["joint_qd"]).all())


_HALF = 0.05
_SINK = 0.003
_GAP = 0.0003


def _pinch_scene(device, worlds: int, resting: bool, cover: bool):
    """Per world: a fixed-base arm, a stacked pair of boxes, and a box sunk ``_SINK`` into the ground under a static
    slab ``_GAP`` above it, so its depenetration and the slab ask more than the box can give (a squeeze none of their
    orders satisfies); after them, in the same world and touching none of them, a box resting on the ground
    (``resting``) and a static slab above it (``cover``). Returns the model and each world's first bodies (those of
    every variant) with its sunk box."""
    builder = newton.ModelBuilder()
    cfg = builder.default_shape_cfg.copy()
    cfg.mu = 0.6
    builder.add_ground_plane(cfg=cfg)
    kept, sunk_boxes = [], []
    for _ in range(worlds):
        builder.begin_world()
        base = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01), lock_inertia=True)
        builder.add_shape_box(base, hx=0.04, hy=0.04, hz=0.04, cfg=cfg)
        joints = [builder.add_joint_fixed(-1, base, parent_xform=wp.transform((-1.0, 0.0, 0.3), wp.quat_identity()))]
        link = builder.add_link(mass=0.5, inertia=wp.mat33(np.eye(3) * 0.004), lock_inertia=True)
        builder.add_shape_capsule(link, radius=0.03, half_height=0.1, cfg=cfg)
        joints.append(
            builder.add_joint_revolute(
                base,
                link,
                axis=(1.0, 0.0, 0.0),
                parent_xform=wp.transform((0.0, 0.0, -0.08), wp.quat_identity()),
                child_xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()),
            )
        )
        builder.add_articulation(joints)
        first = base
        for z in (_HALF, 3.0 * _HALF):
            box = builder.add_body(xform=wp.transform((1.0, 0.0, z), wp.quat_identity()))
            builder.add_shape_box(box, hx=_HALF, hy=_HALF, hz=_HALF, cfg=cfg)
        sunk = builder.add_body(xform=wp.transform((3.0, 0.0, _HALF - _SINK), wp.quat_identity()))
        builder.add_shape_box(sunk, hx=_HALF, hy=_HALF, hz=_HALF, cfg=cfg)
        slab = wp.transform((3.0, 0.0, 2.0 * _HALF - _SINK + _GAP + 0.01), wp.quat_identity())
        builder.add_shape_box(-1, xform=slab, hx=0.2, hy=0.2, hz=0.01, cfg=cfg)
        kept.extend(range(first, sunk + 1))
        sunk_boxes.append(sunk)
        if resting:
            box = builder.add_body(xform=wp.transform((4.0, 0.0, _HALF), wp.quat_identity()))
            builder.add_shape_box(box, hx=_HALF, hy=_HALF, hz=_HALF, cfg=cfg)
        if cover:
            lid = wp.transform((4.0, 0.0, 2.0 * _HALF + 0.001 + 0.01), wp.quat_identity())
            builder.add_shape_box(-1, xform=lid, hx=0.2, hy=0.2, hz=0.01, cfg=cfg)
        builder.end_world()
    return builder.finalize(device=device), np.array(kept), sunk_boxes


def _settle_pinch(model, steps: int = 12) -> np.ndarray:
    """Step the scene from rest on the free bodies' regions (the general sweep's dense storage); each step's poses."""
    solver = SolverFeatherPGS(
        model, pins=SolverFeatherPGS.Pins(storage="dense", tiers=0), pgs_iterations=8, dense_max_constraints=64
    )
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    control = model.control()
    poses = []
    for _ in range(steps):
        pipeline.collide(state_in, contacts)
        state_in.clear_forces()
        solver.step(state_in, state_out, control, contacts, 1.0 / 60.0)
        state_in, state_out = state_out, state_in
        poses.append(state_in.body_q.numpy().copy())
    return np.array(poses)


class TestFeatherPGSRowIslands(unittest.TestCase):
    """A world's row order is its islands': bodies that never touch keep each other's motion bit for bit."""

    def _check(self, device, worlds: int):
        """Step the pinch scene with and without a resting box and a slab over it, in every combination; the first
        bodies' motion must be the same bits in each. The order of a body's rows was once a stride over every pair of
        its world, so the resting box and its slab, a pair more, reordered the sunk box's rows: its squeeze resolved
        the other way and it rose 2.5 mm into its slab."""
        runs = {}
        for resting in (False, True):
            for cover in (False, True):
                model, kept, sunk_boxes = _pinch_scene(device, worlds, resting, cover)
                runs[resting, cover] = _settle_pinch(model)[:, kept]
        base = runs[False, False]
        for variant, poses in runs.items():
            np.testing.assert_array_equal(poses, base, err_msg=f"resting box, cover: {variant}")
        # The squeeze's rows are soft, so the law splits it, not their order: at rest both push out alike but for the
        # box's weight, ``p_ground - p_slab = g g0 dt^2 / CONTACT_PUSH_OUT``, with ``p_ground + p_slab = _SINK - _GAP``.
        # The box never rises into its slab past that split (the stride order once put it 2.5 mm in).
        model, kept, sunk_boxes = _pinch_scene(device, worlds, False, False)
        index = {body: k for k, body in enumerate(kept)}
        slab_bottom = 2.0 * _HALF - _SINK + _GAP
        weight = float(CONTACT_SOFT_G) * 9.81 * (1.0 / 60.0) ** 2 / float(CONTACT_PUSH_OUT)
        split = 0.5 * ((_SINK - _GAP) - weight)
        for sunk in sunk_boxes:
            self.assertLess(float((base[:, index[sunk], 2] + _HALF - slab_bottom).max()), split)

    def _check_kept_frame(self, device):
        """Two solver steps a collision pass: the second build keeps the frame, and its reservation reads the islands'
        order the first left (the order is the frame's pairs' alone); every step's rows follow the reference order."""
        records = _step_tripods(device, steps=3, substeps=2)
        self.assertEqual([record["kept"] for record in records], [0, 1] * 3)
        for step, record in enumerate(records):
            for path in _ROW_PATHS:
                for world in np.unique(record["world"][record["path"] == path]):
                    slots = record["slot"][_family_contacts(record, path, world)]
                    self.assertTrue(np.all(np.diff(slots) > 0), f"step {step}, path {path}, world {world}: {slots}")

    def _check_pass_keeps_its_rows(self, device):
        """Three solver steps a collision pass: the contact set's work (admission, reservation, units) is the pass's.
        The later steps keep the frame, and each world whose topology rows did not move keeps every contact's path and
        slot and its rows; the rows then follow the reference order as on the pass's first step."""
        substeps = 3
        records = _step_tripods(device, steps=3, substeps=substeps)
        self.assertEqual([record["pass_kept"] for record in records], [0, 1, 1] * 3)
        held = 0
        for step, record in enumerate(records):
            if not record["pass_kept"]:
                self.assertFalse(record["held"].any(), f"step {step}")
                continue
            first = records[step - step % substeps]
            for world in np.flatnonzero(record["held"]):
                held += 1
                mine = first["world"] == world
                for name in ("path", "slot"):
                    np.testing.assert_array_equal(record[name][mine], first[name][mine], f"step {step}, {name}")
                for family in range(2):
                    self.assertEqual(record["counts"][family][world], first["counts"][family][world])
                    self.assertEqual(record["starts"][family][world], first["starts"][family][world])
        self.assertGreater(held, 0)

    def test_a_collision_pass_keeps_its_rows_cpu(self):
        self._check_pass_keeps_its_rows(wp.get_device("cpu"))

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA")
    def test_a_collision_pass_keeps_its_rows_cuda(self):
        self._check_pass_keeps_its_rows(wp.get_device("cuda:0"))

    def test_a_kept_frame_keeps_its_islands_order_cpu(self):
        self._check_kept_frame(wp.get_device("cpu"))

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA")
    def test_a_kept_frame_keeps_its_islands_order_cuda(self):
        self._check_kept_frame(wp.get_device("cuda:0"))

    def test_bodies_that_never_touch_keep_their_motion_cpu(self):
        self._check(wp.get_device("cpu"), worlds=1)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA")
    def test_bodies_that_never_touch_keep_their_motion_cuda(self):
        # From 1,024 worlds the free bodies' contacts are regions on the GPU (no world takes the colored mapping).
        self._check(wp.get_device("cuda:0"), worlds=1024)


class _TripodPass:
    """The tripods of :func:`_step_tripods` whose joint limits take rows only near the limit, stepped a collision pass
    of ``substeps`` solver steps at a time: the first step's frame is the pass's, the later ones keep it, and a limit
    row that leaves on a later step makes its world reserve its contacts' rows anew on a kept frame."""

    def __init__(self, device, substeps: int = 4):
        self.model = _build_model(free_count=2, robot_count=2, device=device)
        self.solver = SolverFeatherPGS(
            self.model,
            pins=SolverFeatherPGS.Pins(storage="dense"),
            **{**_ROUTE_OPTIONS, "joint_limit_activation_gap": 0.02},
        )
        self.pipeline = newton.CollisionPipeline(
            self.model, broad_phase="nxn", reduce_contacts=False, growable_contacts=True
        )
        self.contacts = self.pipeline.contacts()
        self.states = [self.model.state(), self.model.state()]
        newton.eval_fk(self.model, self.states[0].joint_q, self.states[0].joint_qd, self.states[0])
        self.control = self.model.control()
        self.substeps = substeps
        self.reserved_on_kept_frames = 0

    def step_pass(self, watch: bool = False):
        """One collision pass; ``watch`` counts its later steps where a world reserves anew (outside capture only)."""
        self.pipeline.collide(self.states[0], self.contacts)
        for _ in range(self.substeps):
            self.states[0].clear_forces()
            self.solver.step(self.states[0], self.states[1], self.control, self.contacts, 1.0 / 240.0)
            self.states.reverse()
            if watch and self.solver.placement.pass_words.numpy()[0]:
                self.reserved_on_kept_frames += int((self.solver.placement.world_held.numpy() == 0).sum())

    def state(self) -> dict:
        return {
            name: getattr(self.states[0], name).numpy().copy() for name in ("body_q", "body_qd", "joint_q", "joint_qd")
        }


class TestFeatherPGSCapturedPass(unittest.TestCase):
    """The step builds the friction patches beside the tree factor's chain, and a captured collision pass replays bit
    for bit as the same pass stepped eagerly."""

    def test_the_patch_build_runs_beside_the_tree_chain(self):
        """The patch build forks right after FK/ID, beside the chain's refreshes, walk and predictor, and joins right
        before the row pass's bound, which reads the pass word the build publishes."""
        order = [stage.name for stage in _TripodPass("cpu").solver._plan.stages]
        self.assertEqual(order[order.index("fk_id") + 1], "build_patches")
        self.assertEqual(order[order.index("bound_topology") - 1], "join_patches")
        for stage in ("refresh", "predict", "begin_rows", "write_limits"):
            self.assertLess(order.index("build_patches"), order.index(stage), stage)
            self.assertLess(order.index(stage), order.index("join_patches"), stage)

    @unittest.skipUnless(wp.is_cuda_available(), "graph capture needs CUDA")
    def test_a_captured_pass_replays_as_eager_steps(self):
        """Capture one collision pass of four steps and replay it: every replay's bodies and joints equal the same pass
        stepped eagerly, bit for bit. The patch build's contact launches bind on its own stream (nothing is captured
        unbound), and a joint limit that leaves mid-pass makes worlds reserve on a kept frame, where the reservation
        runs at the contact count."""
        device = wp.get_device("cuda:0")
        graph, eager = _TripodPass(device), _TripodPass(device)
        for twin in (graph, eager):
            twin.step_pass()
        with wp.ScopedCapture(device=device) as capture:
            graph.step_pass()
        pool = graph.solver.laws.friction_patches.pool
        self.assertEqual(len(pool._unbound_captures), 0, "every contact launch bound")
        for replay in range(6):
            wp.capture_launch(capture.graph)
            eager.step_pass(watch=True)
            expected, actual = eager.state(), graph.state()
            for name, values in expected.items():
                np.testing.assert_array_equal(actual[name], values, err_msg=f"replay {replay} {name}")
        self.assertGreater(eager.reserved_on_kept_frames, 0, "a limit row must leave on a kept frame")
        self.assertFalse(pool.launch_failed(), pool.launch_status())
        self.assertGreater(int(graph.contacts.rigid_contact_count.numpy()[0]), 0, "the tripods must touch")


def _box_pile(device, **options):
    """A pile of free boxes, three layers of nine, dropped onto the floor."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for k in range(27):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.3 * (k % 3), 0.3 * (k // 3 % 3), 0.11 + 0.25 * (k // 9)), wp.quat_identity())
        )
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    return model, SolverFeatherPGS(model, dense_max_constraints=1024, mf_max_constraints=1024, **options)


def _tripods(device, free_count: int, **options):
    """The tripod worlds (:func:`_build_model`), beside ``free_count`` free spheres a world, on the route's options."""
    model = _build_model(free_count=free_count, robot_count=2, device=device)
    return model, SolverFeatherPGS(model, pins=SolverFeatherPGS.Pins(storage="dense"), **_ROUTE_OPTIONS, **options)


def _held_step_kinds(build, steps: int, substeps: int, dt: float) -> list[dict]:
    """Two copies of a scene (``build``) stepped alike, ``substeps`` solver steps a collision pass, through step
    ``steps - 1``, a later step of its pass, before which the second copy's pass words are cleared: its writers then
    write every contact row's kind and parent as at a pass's first step (:data:`.placement.CONTACT_PASS`). Returns
    each copy's row kinds and parents after it, which worlds held their rows and the pass words it read."""
    runs = []
    for cleared in (False, True):
        model, solver = build()
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        state_in, state_out, control = model.state(), model.state(), model.control()
        if model.joint_count:
            newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        for step in range(steps):
            if step % substeps == 0:
                pipeline.collide(state_in, contacts)
            if cleared and step == steps - 1:
                solver.placement.world_writes.zero_()
            state_in.clear_forces()
            solver.step(state_in, state_out, control, contacts, dt)
            state_in, state_out = state_out, state_in
        placement = solver.placement
        runs.append(
            {
                "row_type": placement.row_type.numpy().copy(),
                "row_parent": placement.row_parent.numpy().copy(),
                "held": placement.world_held.numpy().copy(),
                "writes": placement.world_writes.numpy()[0].copy(),
                "contacts": int(contacts.rigid_contact_count.numpy()[0]),
            }
        )
    return runs


class TestFeatherPGSHeldKinds(unittest.TestCase):
    """A later step of a collision pass that holds the pass's rows and patch regions keeps its contact rows' kinds and
    ring parents (:func:`.row_build.contact_row_writer`): they equal a full writer's, the pass words cleared."""

    def _check(self, device, build, steps: int, substeps: int, dt: float, written: bool = True):
        """Check the step ``steps - 1`` and, where it keeps no pass's kinds, the same substep of the next seven passes:
        which worlds keep their kinds follows the trajectory (on CUDA under the soft contact law, the tripods without
        spheres keep none from the second pass to the eighth)."""
        kept = False
        for later in range(8):
            held, full = _held_step_kinds(build, steps + later * substeps, substeps, dt)
            self.assertGreater(held["contacts"], 0, "the scene touches")
            self.assertTrue(held["held"].any(), "a world holds its rows")
            self.assertFalse(full["writes"].any(), "the cleared copy writes every kind")
            for name in ("row_type", "row_parent"):
                np.testing.assert_array_equal(held[name], full[name], err_msg=name)
            kept = bool(held["writes"].any())
            if kept or not written:
                break
        if written:
            self.assertTrue(kept, "a world keeps the pass's kinds")

    def _scenes(self, device):
        from newton.tests.test_feather_pgs_scene_features import _DT, _figure_pile  # noqa: PLC0415

        self._check(device, lambda: _tripods(device, 2), 11, 4, 1.0 / 240.0)
        self._check(device, lambda: _tripods(device, 0), 11, 4, 1.0 / 240.0)
        self._check(device, lambda: _figure_pile(device, grid=(2, 2, 2)), 95, 4, _DT)
        self._check(device, lambda: _box_pile(device), 63, 4, 1.0 / 240.0, written=False)

    def test_a_held_step_keeps_its_rows_kinds_cpu(self):
        self._scenes(wp.get_device("cpu"))

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA")
    def test_a_held_step_keeps_its_rows_kinds_cuda(self):
        self._scenes(wp.get_device("cuda:0"))


def _moved_frames(build, steps: int, passes: int, dt: float, moved: bool) -> list:
    """A scene (``build``, four substeps a step) stepped ``steps`` times, a collision pass every ``passes`` steps (a
    step between passes keeps its contacts: its first substep's build moves the kept frame from the stored poses). With
    ``moved`` as the solver runs (a substep before its step's last moves the frame after its finish, and the next
    substep builds nothing), else every substep's finish stores and every substep builds, the held frame moved there.
    Returns each step's poses and velocities, then the last step's patch frame, records and stored anchors."""
    model, solver = build()
    state = solver.laws.friction_patches
    if not moved:
        # The patch state outlives a plan grown anew (the sweep and its stages do not).
        finish, patches = state.finish, state.build
        state.finish = lambda *arguments, moves=False: finish(*arguments[:10])
        state.build = lambda model, state, contacts, held=False, **gates: patches(model, state, contacts, **gates)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_in, state_out, control = model.state(), model.state(), model.control()
    if model.joint_count:
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    out = []
    for step in range(steps):
        if step % passes == 0:
            pipeline.collide(state_in, contacts)
        state_in.clear_forces()
        solver.step(state_in, state_out, control, contacts, dt)
        state_in, state_out = state_out, state_in
        out += [state_in.body_q.numpy().copy(), state_in.body_qd.numpy().copy()]
    stored = state.previous.valid.numpy() != 0
    out += [
        getattr(state.current, name).numpy().copy()
        for name in ("center", "displacement", "anchor_a", "anchor_b", "valid", "pressured", "pressure")
    ]
    out += [state.view.record.numpy().copy(), state.previous.stored.numpy()[stored].copy(), stored]
    return out


class TestFeatherPGSMovedFrame(unittest.TestCase):
    """A substep before its step's last moves the held patch frame right after its finish, and the next substep builds
    nothing (:meth:`.friction_patches._FrictionPatchState.finish`): every step's bodies, the last frame, its records and
    its stored anchors equal those of every substep storing and building, the held frame moved by the build."""

    def _check(self, device, build, steps: int, dt: float):
        moved, built = (_moved_frames(build, steps, 2, dt, moved) for moved in (True, False))
        self.assertTrue(moved[-1].any(), "a stored anchor")
        for k, (a, b) in enumerate(zip(moved, built, strict=True)):
            np.testing.assert_array_equal(a, b, err_msg=f"item {k}")

    def _scenes(self, device):
        from newton.tests.test_feather_pgs_scene_features import _DT, _figure_pile  # noqa: PLC0415

        self._check(device, lambda: _tripods(device, 2, substeps=4), 12, 1.0 / 60.0)
        self._check(device, lambda: _figure_pile(device, grid=(2, 2, 2), substeps=4), 24, 4 * _DT)
        self._check(device, lambda: _box_pile(device, substeps=4), 16, 1.0 / 60.0)

    def test_a_moved_frame_equals_a_held_build_cpu(self):
        self._scenes(wp.get_device("cpu"))

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA")
    def test_a_moved_frame_equals_a_held_build_cuda(self):
        self._scenes(wp.get_device("cuda:0"))


class TestFeatherPGSRowAllocationCPU(unittest.TestCase):
    def test_overflowing_allocation_launches_and_bounds_rows_cpu(self):
        """Launch the overflowing allocation on CPU, so its operand list is checked without a GPU.

        The CPU's one lane reserves the world's contacts one at a time; the same invariants hold.
        """
        slot, needed, count, counter, dropped = _allocate_overflowing_contacts(wp.get_device("cpu"), 300, 48)
        accepted = slot >= 0
        self.assertTrue(accepted.any())
        self.assertGreater(dropped, 0)
        self.assertLessEqual(count, 48)
        self.assertEqual(counter, int(needed[accepted].sum()) + dropped)
        self.assertEqual(int(np.sum(needed[accepted])), count)
        self.assertLessEqual(int(np.max(slot[accepted] + needed[accepted])), count)


@unittest.skipUnless(wp.is_cuda_available(), "a warp's lanes reserve together on CUDA")
class TestFeatherPGSRowAllocation(unittest.TestCase):
    def test_overflow_keeps_every_accepted_contact_below_the_count(self):
        """No accepted contact may hold rows at or past the finalized count.

        A counter rolled back for a rejected reservation once left a contact accepted at slot
        s past the final count, its rows built but never solved while patch links still chained
        into them. With 3000 mixed one- and three-row contacts into 48 rows nearly every
        reservation is rejected.
        """
        device = wp.get_device()
        worst_excess = 0
        for _ in range(40):
            slot, needed, count, counter, dropped = _allocate_overflowing_contacts(device, 3000, 48)
            accepted = slot >= 0
            self.assertLessEqual(count, 48)
            self.assertEqual(
                counter,
                int(needed[accepted].sum()) + dropped,
                "counter must equal accepted rows plus rejected reservations",
            )
            excess = int(np.max(slot[accepted] + needed[accepted])) - count if accepted.any() else 0
            worst_excess = max(worst_excess, excess)
            self.assertEqual(int(np.sum(needed[accepted])), count, "accepted rows must fill exactly [0, count)")
        self.assertLessEqual(worst_excess, 0, f"accepted rows reach {worst_excess} past the row count")


if __name__ == "__main__":
    unittest.main()
