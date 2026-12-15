# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The free-body row build of the response operators on its own: the row word the sweeps decode, the rows' whitening
by the dynamics' mass matrix, and the records the rows' writers store.
"""

import contextlib
import unittest
from unittest import mock

import numpy as np
import warp as wp

from newton._src.core.memory import Place
from newton._src.solvers.feather_pgs import row_metadata
from newton._src.solvers.feather_pgs.row_laws import ROW_CONTACT
from newton._src.solvers.feather_pgs.row_metadata import (
    DENSE_FIELDS,
    MOVING_QUAD,
    RECORD_WORDS,
    SPLIT_WORDS,
    pack_moving_words,
    pack_row_record,
    record_field,
    record_views,
    split_word,
    unpack_mf_header,
    validate_record_rows,
)
from newton.tests.feather_pgs_law_harness import unpacked_rows, walk_inverse

DEVICE = "cpu"


class TestFreeBodyRowsBuild(unittest.TestCase):
    """The free-body rows' build."""

    def test_meta_word_is_the_consumed_word(self):
        """The packed word's fields are the ones the sweeps' row loop decodes."""
        word = pack_row_record("w", free=True, dof_a="a", dof_b="b", diagonal="inv", indent="")
        self.assertEqual(word.count("make_int4"), 1, "a free row's header is one quad")
        self.assertIn("make_int4((a << 16) | (b & 0xFFFF), __float_as_int(inv), __float_as_int(rhs),", word)
        consume = unpack_mf_header("w", "")
        self.assertIn("int dof_a = packed_dofs >> 16;", consume)
        self.assertIn("int dof_b = (packed_dofs << 16) >> 16;", consume)
        self.assertIn("float mf_diag = __int_as_float(w.y);", consume)
        with self.assertRaises(ValueError):
            validate_record_rows(70000)

    def _box_step(self, armature: float = 0.0, pins=None):
        """A 1 kg, 0.2 m box resting tilted on the ground (its lowest edge 5 mm into it), one step: the solver."""
        import newton  # noqa: PLC0415

        mass, half = 1.0, 0.1
        builder = newton.ModelBuilder()
        rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)
        principal = 2.0 * mass * half * half / 3.0
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.12), rotation),
            mass=mass,
            inertia=wp.mat33(principal, 0.0, 0.0, 0.0, principal, 0.0, 0.0, 0.0, principal),
        )
        builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        builder.joint_armature[-6:] = [armature] * 6
        builder.add_ground_plane()
        model = builder.finalize(device=DEVICE)
        solver = newton.solvers.SolverFeatherPGS(model, pins=newton.solvers.SolverFeatherPGS.Pins(**(pins or {})))
        pipeline = newton.CollisionPipeline(model, growable_contacts=True)
        contacts = pipeline.contacts()
        state, out = model.state(), model.state()
        pipeline.collide(state, contacts)
        solver.step(state, out, model.control(), contacts, 1.0 / 240.0)
        return solver

    def test_writers_store_the_rows_records(self):
        """Every streamed row's record (:func:`.row_metadata.pack_row_record`), which the one writer stores, holds the
        row as the step left it: its sides' first coordinates and widths, its diagonal, its residual at ``du = 0`` (a
        contact normal's tagged with its verdict), its kind, parent and friction coefficient. Under the pin ``mf_storage='line'`` every row streams its record."""
        solver = self._box_step(pins={"mf_storage": "line"})
        p = solver.placement
        self.assertTrue(p.writes_records)
        self.assertEqual(p.record_first, 0)
        rows = int(p.constraint_count.numpy()[0])
        self.assertGreater(rows, 0, "the box must touch the ground")
        line = int(p.dense_first.numpy()[0])
        record = record_views(p.row_record.numpy(), p.row_moving.numpy(), p.body_base.numpy(), p.dense_record_words)[0]
        record = record[line][:rows]
        offset = p.forest.articulation_world_dof_offset.numpy()
        dofs = p.forest.articulation_response_dof_count.numpy()
        sides = p.row_sides.numpy()[line, p.record_first : rows]
        first_a = np.where(sides[:, 0] >= 0, offset[np.maximum(sides[:, 0], 0)], -1)
        first_b = np.where(sides[:, 1] >= 0, offset[np.maximum(sides[:, 1], 0)], -1)
        width_a = np.where(sides[:, 0] >= 0, dofs[np.maximum(sides[:, 0], 0)], 0)
        width_b = np.where(sides[:, 1] >= 0, dofs[np.maximum(sides[:, 1], 0)], 0)
        np.testing.assert_array_equal(record[:, 0] >> 16, first_a)
        np.testing.assert_array_equal((record[:, 0] << 16) >> 16, first_b)
        np.testing.assert_array_equal(record[:, record_field("widths")], width_a | (width_b << 16))
        rows_at = slice(p.record_first, rows)
        np.testing.assert_array_equal(
            record[:, record_field("diagonal")].view(np.float32), p.diag.numpy()[line, rows_at]
        )
        rhs = p.rhs.numpy()[line, rows_at]
        residual = (rhs + p.row_incident.numpy()[line, rows_at]).view(np.int32)
        # A contact normal's residual keeps its rhs word's verdict in its lowest bit (:func:`.row_metadata.rhs_tag`).
        contact = p.row_type.numpy()[line, rows_at] == ROW_CONTACT
        residual[contact] = (residual[contact] & ~1) | (rhs.view(np.int32)[contact] & 1)
        np.testing.assert_array_equal(record[:, record_field("rhs")], residual)
        np.testing.assert_array_equal(record[:, 3] & 0xFFFF, p.row_type.numpy()[line, rows_at])
        np.testing.assert_array_equal(record[:, 3] >> 16, p.row_parent.numpy()[line, rows_at])
        np.testing.assert_array_equal(record[:, record_field("mu")].view(np.float32), p.row_mu.numpy()[line, rows_at])

    def test_split_records_hold_the_rows(self):
        """A split record (:func:`.row_metadata.split_records`, here forced on a small world) holds each side's first
        coordinate and the row's parent in a word of their own, its kind word no parent."""
        with mock.patch.object(row_metadata, "_RECORD_MAX_DOFS", -1):
            solver = self._box_step(pins={"mf_storage": "line"})
            p = solver.placement
            self.assertTrue(p.split_records)
            rows = int(p.constraint_count.numpy()[0])
            self.assertGreater(rows, 0, "the box must touch the ground")
            line = int(p.dense_first.numpy()[0])
            views = record_views(
                p.row_record.numpy(), p.row_moving.numpy(), p.body_base.numpy(), p.dense_record_words, split=True
            )
            record = views[0][line][:rows]
        self.assertEqual(record.shape[1], RECORD_WORDS + SPLIT_WORDS)
        offset = p.forest.articulation_world_dof_offset.numpy()
        sides = p.row_sides.numpy()[line, p.record_first : rows]
        first_a = np.where(sides[:, 0] >= 0, offset[np.maximum(sides[:, 0], 0)], -1)
        first_b = np.where(sides[:, 1] >= 0, offset[np.maximum(sides[:, 1], 0)], -1)
        rows_at = slice(p.record_first, rows)
        np.testing.assert_array_equal(record[:, 0], first_a)
        np.testing.assert_array_equal(record[:, split_word(record.shape[1], 0)], first_b)
        np.testing.assert_array_equal(record[:, split_word(record.shape[1], 1)], p.row_parent.numpy()[line, rows_at])
        np.testing.assert_array_equal(record[:, 3] & 0xFFFF, p.row_type.numpy()[line, rows_at])
        np.testing.assert_array_equal((record[:, 3] >> 16) & 0xFFFF, 0xFFFF)

    def test_split_records_step_as_packed(self):
        """The split record is a move: a stack of boxes on a two-link arm's links steps to the same bits as with the
        packed record, the rows streamed or staged."""
        for pins in ({}, {"mf_storage": "line"}):
            with self.subTest(pins=pins):
                packed = _arm_stack_run(DEVICE, pins)
                self.assertFalse(packed[0].placement.split_records)
                with mock.patch.object(row_metadata, "_RECORD_MAX_DOFS", -1):
                    split = _arm_stack_run(DEVICE, pins)
                    self.assertTrue(split[0].placement.split_records)
                np.testing.assert_array_equal(split[1], packed[1])
                np.testing.assert_array_equal(split[2], packed[2])

    def test_rows_see_the_dynamics_mass_matrix(self):
        """Whiten a free box's contact rows by the factor of its dynamics' mass matrix, armature included.

        A 1 kg, 0.2 m box rests tilted on the ground with a free-joint armature of 0.05 kg m^2, several times its
        principal inertia (1/150 kg m^2): every row's diagonal is ``J H^-1 J^T + cfm`` with ``H`` the box's spatial
        inertia at its center of mass plus the armature, and the rows hold ``Z = L^-1 J^T`` with ``L L^T = H``.
        """
        import newton  # noqa: PLC0415

        armature, mass, half = 0.05, 1.0, 0.1
        builder = newton.ModelBuilder()
        rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)
        principal = 2.0 * mass * half * half / 3.0
        body = builder.add_body(
            # Its lowest edge 5 mm into the ground: the rows exist (a world whose contacts separate needs none).
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.12), rotation),
            mass=mass,
            inertia=wp.mat33(principal, 0.0, 0.0, 0.0, principal, 0.0, 0.0, 0.0, principal),
        )
        builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        builder.joint_armature[-6:] = [armature] * 6
        builder.add_ground_plane()
        model = builder.finalize(device=DEVICE)
        solver = newton.solvers.SolverFeatherPGS(model)
        pipeline = newton.CollisionPipeline(model, growable_contacts=True)
        contacts = pipeline.contacts()
        state, out = model.state(), model.state()
        pipeline.collide(state, contacts)
        solver.step(state, out, model.control(), contacts, 1.0 / 240.0)
        # A free body is a one-node tree: its contact rows are the line's, packed at the world's coordinates.
        rows = int(solver.placement.constraint_count.numpy()[0])
        self.assertGreater(rows, 0, "the box must touch the ground")
        # H at the center of mass: m on the linear block, the world-frame inertia on the angular one, plus armature.
        basis = np.array(wp.quat_to_matrix(rotation), dtype=np.float64).reshape(3, 3)
        inertia = basis @ (model.body_inertia.numpy()[body].astype(np.float64)) @ basis.T
        H = np.zeros((6, 6))
        H[:3, :3] = mass * np.eye(3)
        H[3:, 3:] = inertia
        H += armature * np.eye(6)
        L = np.linalg.inv(walk_inverse(solver, 0))  # the walk: H = L L^T
        np.testing.assert_allclose(L @ L.T, H, rtol=1e-5, atol=1e-6)
        # The box is each row's one body (the ground has none): the row's Jacobian over the world's six coordinates.
        J = unpacked_rows(solver)[0][0, :rows]
        expected = np.einsum("ri,ij,rj->r", J, np.linalg.inv(H), J) + solver.options.pgs_cfm
        np.testing.assert_allclose(solver.placement.diag.numpy()[0, :rows], expected, rtol=1e-5)


def _arm_stack_run(device, pins=None, steps: int = 8):
    """A two-link arm on the ground with three boxes stacked on its links (dense and free rows), ``steps`` steps: the
    solver and the bodies' state."""
    import newton  # noqa: PLC0415

    builder = newton.ModelBuilder()
    link_cfg = newton.ModelBuilder.ShapeConfig(density=500.0)
    parent, joints = -1, []
    for k in range(2):
        link = builder.add_link(xform=wp.transform(wp.vec3(0.3 * k, 0.0, 0.06), wp.quat_identity()))
        builder.add_shape_box(link, hx=0.15, hy=0.05, hz=0.05, cfg=link_cfg)
        if parent < 0:
            joint = builder.add_joint_free(link)
        else:
            joint = builder.add_joint_revolute(
                parent,
                link,
                parent_xform=wp.transform(wp.vec3(0.15, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.15, 0.0, 0.0), wp.quat_identity()),
                axis=wp.vec3(0.0, 1.0, 0.0),
                limit_lower=-0.5,
                limit_upper=0.5,
            )
        joints.append(joint)
        parent = link
    builder.add_articulation(joints)
    for k in range(3):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.16 + 0.1 * k), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.04, hy=0.04, hz=0.04)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    # The stack's rows a world (38) past the default line's 32.
    solver = newton.solvers.SolverFeatherPGS(
        model, dense_max_constraints=64, pins=newton.solvers.SolverFeatherPGS.Pins(**(pins or {}))
    )
    pipeline = newton.CollisionPipeline(model, growable_contacts=True)
    contacts = pipeline.contacts()
    state, out = model.state(), model.state()
    for _ in range(steps):
        pipeline.collide(state, contacts)
        solver.step(state, out, model.control(), contacts, 1.0 / 240.0)
        state, out = out, state
    return solver, state.body_q.numpy(), state.body_qd.numpy()


def _box_run(device, pins=None, steps: int = 12):
    """A tilted box on the ground (its lowest edge 5 mm into it), ``steps`` steps: the most rows of the line a step
    held, the solver and the box's state."""
    import newton  # noqa: PLC0415
    from newton.solvers import SolverFeatherPGS  # noqa: PLC0415

    builder = newton.ModelBuilder()
    rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.12), rotation))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    solver = SolverFeatherPGS(model, pins=SolverFeatherPGS.Pins(**(pins or {})))
    pipeline = newton.CollisionPipeline(model, growable_contacts=True)
    contacts = pipeline.contacts()
    state, out = model.state(), model.state()
    rows = 0
    for _ in range(steps):
        pipeline.collide(state, contacts)
        solver.step(state, out, model.control(), contacts, 1.0 / 240.0)
        rows = max(rows, int(solver.placement.constraint_count.numpy()[0]))
        state, out = out, state
    return rows, solver, state.body_q.numpy(), state.body_qd.numpy()


class TestHeldDenseRows(unittest.TestCase):
    """A tree's contact rows held between the substeps that form them (a row life past 1)."""

    @staticmethod
    def _pair(life: int, substeps: int, box: bool):
        """A hinged box pair resting on the ground (its contacts the tree's dense rows; ``box``: a free box on its
        root, :func:`.test_feather_pgs_sweep_colored.add_hinged_pair`) and a solver whose rows live ``life`` substeps
        of ``substeps``, every row's record streamed (``mf_storage='line'``)."""
        import newton  # noqa: PLC0415
        from newton.tests.test_feather_pgs_sweep_colored import add_hinged_pair  # noqa: PLC0415

        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        add_hinged_pair(builder, 0.0, lift=0.0 if box else 5.0)
        model = builder.finalize(device=DEVICE)
        solver = newton.solvers.SolverFeatherPGS(
            model,
            substeps=substeps,
            pgs_iterations=8,
            pins=newton.solvers.SolverFeatherPGS.Pins(mf_storage="line", row_life=life),
        )
        return model, solver, newton.CollisionPipeline(model, contact_matching="sticky")

    def test_held_row_takes_the_fresh_rows_rhs_where_its_tree_rests(self):
        """One step of two substeps from rest: rows held on the second substep (a row life of 2) keep the
        diagonals the first substep formed (those of a step of that one substep alone, bit for bit; the row keeps its
        diagonal, which its record holds too: the row pass clears none on a substep that holds) and re-form their rhs at
        the second substep's poses; where the tree barely moved (it starts at rest, one 2 ms substep), each held row's
        rhs word is the fresh rows' (a row life of 1) to float rounding of the tree's motion. A fresh friction row's
        diagonal is not the held one's: it takes the friction point the first substep's impulses moved."""
        words = {}
        for name, life, substeps in (("first", 1, 1), ("fresh", 1, 2), ("held", 2, 2)):
            model, solver, pipeline = self._pair(life, substeps, box=False)
            self.assertEqual(solver.spec.classes.support, "dense")
            contacts = pipeline.contacts()
            state, out = model.state(), model.state()
            pipeline.collide(state, contacts)
            solver.step(state, out, model.control(), contacts, substeps / 480.0)
            p = solver.placement
            self.assertEqual(int(p.world_held.numpy()[0]), int(substeps > 1), "the world keeps its slots")
            rows = int(p.constraint_count.numpy()[0])
            self.assertGreater(rows, 0, "the pair must touch the ground")
            line = int(p.dense_first.numpy()[0])
            views = record_views(p.row_record.numpy(), p.row_moving.numpy(), p.body_base.numpy(), p.dense_record_words)
            record = views[0][line][:rows]
            np.testing.assert_array_equal(
                record[:, record_field("diagonal")].view(np.float32), p.diag.numpy()[line, :rows]
            )
            words[name] = record[:, [record_field("diagonal"), record_field("rhs")]].view(np.float32)
        held = words["held"]
        self.assertTrue(np.isfinite(held).all())
        np.testing.assert_array_equal(held[:, 0], words["first"][:, 0])
        self.assertFalse(np.array_equal(held[:, 0], words["fresh"][:, 0]))
        np.testing.assert_allclose(held[:, 1], words["fresh"][:, 1], rtol=1.0e-4, atol=1.0e-6)

    def test_held_row_stores_its_moving_quad_alone(self):
        """A held row's store is one whole quad in an array of its own (:data:`.row_metadata.MOVING`: its diagonal, rhs,
        idle key and idle root, :data:`.row_metadata.MOVING_QUAD`), on the packed and the split record: the text stores
        one ``int4``, and after a substep that holds the rows every fixed word of each dense row's record is the one its
        collision pass's first substep stored, bit for bit, and its moving quad is the held substep's."""
        self.assertEqual(DENSE_FIELDS[4 * MOVING_QUAD : 4 * MOVING_QUAD + 4], ("diagonal", "rhs", "key", "root"))
        self.assertEqual(pack_moving_words("w").count("*reinterpret_cast<int4*>"), 1)
        for split in (False, True):
            with self.subTest(split=split), mock.patch.object(row_metadata, "_RECORD_MAX_DOFS", -1 if split else 32767):
                fixed, moving = {}, {}
                for name, life, substeps in (("first", 1, 1), ("held", 2, 2)):
                    model, solver, pipeline = self._pair(life, substeps, box=False)
                    contacts = pipeline.contacts()
                    state, out = model.state(), model.state()
                    pipeline.collide(state, contacts)
                    solver.step(state, out, model.control(), contacts, substeps / 480.0)
                    p = solver.placement
                    self.assertEqual(p.split_records, split)
                    rows = int(p.constraint_count.numpy()[0])
                    self.assertGreater(rows, 0, "the pair must touch the ground")
                    line = int(p.dense_first.numpy()[0])
                    views = record_views(p.row_record.numpy(), None, p.body_base.numpy(), p.dense_record_words, split)
                    fixed[name] = views[0][line][:rows]
                    moving[name] = p.row_moving.numpy()[line, : 4 * rows].reshape(rows, 4)
                np.testing.assert_array_equal(fixed["held"], fixed["first"])
                self.assertFalse(np.array_equal(moving["held"], moving["first"]))

    def test_stack_held_three_substeps_rests_at_its_fresh_rows_depth(self):
        """A free box on a hinged pair, both resting on the ground (every contact a dense row of the tree), held two
        substeps of three (a row life of 3): after 40 frames of six substeps every body rests within 0.2 mm
        of where rows formed every substep rest it."""
        settled = []
        for life in (1, 3):
            model, solver, pipeline = self._pair(life, 6, box=True)
            contacts = pipeline.contacts()
            states = [model.state(), model.state()]
            control = model.control()
            for frame in range(40):
                src, dst = states[frame % 2], states[(frame + 1) % 2]
                pipeline.collide(src, contacts)
                src.clear_forces()
                solver.step(src, dst, control, contacts, 6.0 / 240.0)
            settled.append(states[0].body_q.numpy())
        self.assertTrue(np.isfinite(settled[1]).all())
        np.testing.assert_allclose(settled[1][:, :3], settled[0][:, :3], rtol=0.0, atol=2.0e-4)

    @staticmethod
    def _spun_pairs(device, spins: tuple[float, ...], substeps: int, life: int | None = None) -> dict:
        """Hinged pairs on the ground in one world (their free boxes aloft), pair ``k`` spun about the vertical at
        ``spins[k]`` rad/s, one step of ``substeps`` substeps of 1/480 s whose rows live ``life`` substeps (``None``:
        the schedule's), every row's record streamed. Return the solver, each row's pair, the hold the one writer
        took on each substep and, after each substep, the rows' entries and record words (their diagonal, their rhs)."""
        import newton  # noqa: PLC0415
        from newton._src.solvers.feather_pgs.row_records import UNIT_CONTACT, UNIT_SHIFT  # noqa: PLC0415
        from newton._src.solvers.feather_pgs.rows import RowLaws  # noqa: PLC0415
        from newton._src.solvers.feather_pgs.step_plan import StepPlan  # noqa: PLC0415
        from newton.tests.test_feather_pgs_sweep_colored import add_hinged_pair  # noqa: PLC0415

        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for k in range(len(spins)):
            add_hinged_pair(builder, float(k), lift=5.0)
        model = builder.finalize(device=device)
        pins = {"mf_storage": "line"} if life is None else {"mf_storage": "line", "row_life": life}
        solver = newton.solvers.SolverFeatherPGS(
            model, substeps=substeps, pgs_iterations=8, pins=newton.solvers.SolverFeatherPGS.Pins(**pins)
        )
        pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
        state, out = model.state(), model.state()
        # Pair k's root: its free joint, after the k pairs before it (their root, hinge and free box's joints).
        qd, starts = state.joint_qd.numpy(), model.joint_qd_start.numpy()
        for k, spin in enumerate(spins):
            qd[int(starts[3 * k]) + 5] = spin
        state.joint_qd.assign(qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        found = {"holds": [], "entries": [], "words": []}

        def rows():
            wp.synchronize_device(device)
            p = solver.placement
            count, line = int(p.constraint_count.numpy()[0]), int(p.dense_first.numpy()[0])
            views = record_views(p.row_record.numpy(), p.row_moving.numpy(), p.body_base.numpy(), p.dense_record_words)
            record = views[0][line][:count]
            return (
                count,
                line,
                p.packed_Z.numpy()[line, :count].copy(),
                record[:, [record_field("diagonal"), record_field("rhs")]].view(np.float32).copy(),
            )

        # Each substep's plan (the step plans anew where the contacts carry identity) and the one writer's calls.
        run, write_walked = StepPlan.run, RowLaws.write_walked

        def snapped(plan, step):
            run(plan, step)
            _, _, entries, words = rows()
            found["entries"].append(entries)
            found["words"].append(words)

        def walked(laws, *args):
            # The rest's hold: a write of the topology's rows (their part alone) holds none.
            if len(args) > 5:
                found["holds"].append(args[5])
            write_walked(laws, *args)

        with mock.patch.object(StepPlan, "run", snapped), mock.patch.object(RowLaws, "write_walked", walked):
            solver.step(state, out, model.control(), contacts, substeps / 480.0)
        count, line, _, _ = rows()
        source = solver.placement.unit_source.numpy()[line, :count]
        assert ((source >> UNIT_SHIFT) == UNIT_CONTACT).all(), "every row a contact's"
        contact = (source & ((1 << UNIT_SHIFT) - 1)) // 4
        shape_body = model.shape_body.numpy()
        bodies = np.maximum(
            shape_body[contacts.rigid_contact_shape0.numpy()[contact]],
            shape_body[contacts.rigid_contact_shape1.numpy()[contact]],
        )
        # Each pair's root, child and free box: three bodies a pair.
        found.update(solver=solver, pair=bodies // 3)
        return found

    def test_turned_row_is_formed_again_and_a_resting_row_holds(self):
        """Two hinged pairs on the ground in one world, the second spun about the vertical at 40 rad/s, one step of two
        substeps of 1/480 s. Held on the second substep (a row life of 2), the spinning pair's rows would turn
        0.167 rad by its end since they formed, past ``contact_row_turn`` (0.05 rad): they are formed again, their
        entries, diagonal and rhs those of rows formed every substep (a row life of 1) bit for bit. The resting pair's
        rows hold: their diagonals are the first substep's (a step of that one substep alone), not the fresh ones."""
        found = {
            name: self._spun_pairs(DEVICE, (0.0, 40.0), substeps, life)
            for name, life, substeps in (("first", 1, 1), ("fresh", 1, 2), ("held", 2, 2))
        }
        self.assertEqual(found["held"]["holds"], [0, 2])
        self._check_spun(found, spun=1)

    def _check_spun(self, found: dict, spun: int):
        """The spun pair's rows, formed on every substep that uses them, are the fresh rows bit for bit; the resting
        pair's rows hold their first substep's diagonals."""
        held, fresh, first = found["held"], found["fresh"], found["first"]
        spinning = held["pair"] == spun
        np.testing.assert_array_equal(held["pair"], fresh["pair"])
        np.testing.assert_array_equal(held["pair"], first["pair"])
        self.assertTrue(spinning.any() and not spinning.all(), "both pairs must touch the ground")
        np.testing.assert_array_equal(held["entries"][-1][spinning], fresh["entries"][-1][spinning])
        np.testing.assert_array_equal(held["words"][-1][spinning], fresh["words"][-1][spinning])
        np.testing.assert_array_equal(held["words"][-1][~spinning, 0], first["words"][-1][~spinning, 0])
        self.assertFalse(np.array_equal(held["words"][-1][~spinning, 0], fresh["words"][-1][~spinning, 0]))

    def test_a_pass_of_eight_forms_resting_rows_once(self):
        """Two hinged pairs on the ground in one world, the second spun about the vertical at 40 rad/s, one step of
        eight substeps of 1/480 s, its rows living the pass (:func:`.step_plan.row_life`): the one writer holds them
        from the second substep on, counting the substeps since the pass formed them. The resting pair's rows form
        once: their entries and records' diagonals stay the first substep's through the pass (a step of that one
        substep alone). The spinning pair turns past ``contact_row_turn`` by the second substep (0.167 rad) and forms
        its rows on it and every later one: they are rows formed every substep (a row life of 1) bit for bit."""
        devices = ["cpu"] + (["cuda:0"] if wp.get_cuda_device_count() > 0 else [])
        for device in devices:
            with self.subTest(device=device):
                found = {
                    name: self._spun_pairs(device, (0.0, 40.0), substeps, life)
                    for name, life, substeps in (("first", 1, 1), ("fresh", 1, 8), ("held", None, 8))
                }
                held = found["held"]
                self.assertEqual(held["solver"].spec.row_life, 8)
                self.assertEqual(held["holds"], [0, 2, 3, 4, 5, 6, 7, 8])
                self.assertEqual(found["fresh"]["holds"], [0] * 8)
                self._check_spun(found, spun=1)
                resting = held["pair"] == 0
                for entries in held["entries"][1:]:
                    np.testing.assert_array_equal(entries[resting], held["entries"][0][resting])

    def test_turned_row_forms_again_from_the_substep_its_turn_passes_the_bound(self):
        """Two hinged pairs on the ground in one world, the second spun about the vertical at 9.6 rad/s, one step of
        eight substeps of 1/480 s, its rows living the pass. By the end of the second substep the spinning pair has
        turned 0.04 rad since the pass formed its rows, within ``contact_row_turn`` (0.05 rad): its rows hold (their
        entries the first substep's); by the end of the third 0.06 rad: its rows form again there and on every later
        substep of the pass (their entries move each substep). The resting pair's rows form once."""
        devices = ["cpu"] + (["cuda:0"] if wp.get_cuda_device_count() > 0 else [])
        for device in devices:
            with self.subTest(device=device):
                held = self._spun_pairs(device, (0.0, 9.6), 8)
                spinning, entries = held["pair"] == 1, held["entries"]
                self.assertTrue(spinning.any() and not spinning.all(), "both pairs must touch the ground")
                np.testing.assert_array_equal(entries[1][spinning], entries[0][spinning])
                for k in range(2, 8):
                    self.assertFalse(np.array_equal(entries[k][spinning], entries[k - 1][spinning]), f"substep {k}")
                for k in range(1, 8):
                    np.testing.assert_array_equal(entries[k][~spinning], entries[0][~spinning])

    def test_a_warp_walks_its_turned_rows_alone(self):
        """Twelve hinged pairs on the ground in one world, the seventh spun about the vertical at 40 rad/s, one step of
        eight substeps of 1/480 s, its rows living the pass, with fused multiply-adds off in the one writer: on the
        GPU the world's rows take turns of more than a warp's lanes, so in a held turn the warp of the spun pair's
        rows walks them while a warp of resting rows holds its rows and walks none. The spun pair's rows are rows
        formed every substep bit for bit; the resting pairs' rows hold their first substep's."""
        from newton._src.solvers.feather_pgs import walk_rows  # noqa: PLC0415

        spins = tuple(40.0 if k == 6 else 0.0 for k in range(12))
        fused = wp.get_module_options(walk_rows).get("fuse_fp", True)
        wp.set_module_options({"fuse_fp": False}, walk_rows)
        try:
            devices = ["cpu"] + (["cuda:0"] if wp.get_cuda_device_count() > 0 else [])
            for device in devices:
                with self.subTest(device=device):
                    found = {
                        name: self._spun_pairs(device, spins, substeps, life)
                        for name, life, substeps in (("first", 1, 1), ("fresh", 1, 8), ("held", None, 8))
                    }
                    held = found["held"]
                    self.assertEqual(held["holds"], [0, 2, 3, 4, 5, 6, 7, 8])
                    self._check_spun(found, spun=6)
                    if wp.get_device(device).is_cuda:
                        placement = held["solver"].placement
                        lanes = walk_rows.writer_lanes(
                            placement.dense_internal_max_rows, placement.dense_max_constraints, device, 1
                        )
                        warps = np.arange(held["pair"].size) // 32
                        spun = set(warps[held["pair"] == 6])
                        turns = {warp * 32 // lanes for warp in spun}
                        resting = [warp for warp in set(warps) - spun if warp * 32 // lanes in turns]
                        self.assertGreater(lanes, 32, "a turn spans warps")
                        self.assertTrue(resting, "a warp of the spun pair's turn holds only resting rows")
        finally:
            wp.set_module_options({"fuse_fp": fused}, walk_rows)

    def test_held_box_lands_on_a_line_without_records(self):
        """A free 1 kg box dropped from 0.5 m (2.9 m/s at the ground), one collision pass a 1/60 s step of four
        substeps, the warm start carrying its contacts' impulses, its rows held (a row life of 2 and 4) on a line
        whose dense rows keep no records: it lands as rows formed every substep land it, on its own line and in a run
        of the arena (lines of four rows, which its contact rows pass, :func:`.placement._take_runs`). A held row keeps
        the diagonal the substep that formed it left; were it cleared, the row would sit out its held substeps while
        the carried impulse acted alone, and the box would leave the ground (1.7 m/s at life 2, 6.5 m/s at life 4)."""
        import newton  # noqa: PLC0415
        from newton._src.solvers.feather_pgs import placement as placement_module  # noqa: PLC0415

        for arena in (False, True):
            for life in (2, 4):
                lines = mock.patch.object(placement_module, "LINE_QUANTUM", 4) if arena else contextlib.nullcontext()
                with lines:
                    builder = newton.ModelBuilder()
                    builder.add_ground_plane()
                    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()))
                    shape = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.6, gap=0.01)
                    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=shape)
                    model = builder.finalize(device=DEVICE)
                    pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
                    solver = newton.solvers.SolverFeatherPGS(
                        model, substeps=4, pgs_iterations=4, pins=newton.solvers.SolverFeatherPGS.Pins(row_life=life)
                    )
                    placement = solver.placement
                    self.assertFalse(
                        placement.writes_records and placement.record_first == 0, "no dense row keeps a record"
                    )
                    contacts = pipeline.contacts()
                    state, out, control = model.state(), model.state(), model.control()
                    rise = 0.0
                    for _ in range(30):
                        pipeline.collide(state, contacts)
                        state.clear_forces()
                        solver.step(state, out, control, contacts, 1.0 / 60.0)
                        state, out = out, state
                        rise = max(rise, float(state.body_qd.numpy()[0][2]))
                with self.subTest(arena=arena, life=life):
                    ran = int(solver.placement.arena_record.numpy()[0]) > 0
                    self.assertEqual(ran, arena, "the box's rows run in the arena exactly where its line is short")
                    self.assertLess(rise, 0.05, "the box must not leave the ground")


class TestLineImpulses(unittest.TestCase):
    """The line's impulses read and written in place, where the line is past the sweep's stage."""

    def test_line_impulses_in_place_hold_the_staged_values(self):
        """Every impulse in place (the test pin ``mf_storage='line'``) steps bit for bit as staged ones: both places
        hold the same values."""
        devices = ["cpu"] + (["cuda:0"] if wp.get_cuda_device_count() > 0 else [])
        for device in devices:
            with self.subTest(device=device):
                _, solver, q, qd = _box_run(device, {"mf_storage": "line"})
                self.assertIs(solver.sweep.general_sweep.places.dense_impulses, Place.GLOBAL)
                rows, _, q0, qd0 = _box_run(device)
                self.assertGreater(rows, 0, "the box must touch the ground")
                np.testing.assert_array_equal(q, q0)
                np.testing.assert_array_equal(qd, qd0)

    def test_velocity_in_global_memory_holds_the_staged_values(self):
        """The general sweep's velocity change in global memory (the test pin ``velocity='global'``; a world past a
        block's reach takes it there) steps bit for bit as the staged one, the rows staged or in place."""
        devices = ["cpu"] + (["cuda:0"] if wp.get_cuda_device_count() > 0 else [])
        for device in devices:
            for pins in ({}, {"mf_storage": "line"}):
                with self.subTest(device=device, pins=pins):
                    solver, q, qd = _arm_stack_run(device, {**pins, "velocity": "global"})
                    self.assertIs(solver.sweep.general_sweep.places.velocity, Place.GLOBAL)
                    staged, q0, qd0 = _arm_stack_run(device, pins)
                    self.assertIs(staged.sweep.general_sweep.places.velocity, Place.SHARED)
                    np.testing.assert_array_equal(q, q0)
                    np.testing.assert_array_equal(qd, qd0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
