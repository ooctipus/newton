# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the slot-order and carrier independent patch-friction comparisons on CPU."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.feather_pgs.row_laws import ROW_CONTACT, ROW_FRICTION, ROW_TORSION
from newton._src.solvers.feather_pgs.row_metadata import record_views
from newton._src.solvers.feather_pgs.warm_start import prepare_world_impulses
from newton.solvers import SolverFeatherPGS
from newton.tests import feather_pgs_sparse_scene as sparse_scene
from newton.tests.feather_pgs_patch_parity import (
    SLIDING_FEET,
    SLIDING_ITERATIONS,
    SLIDING_REGION_BOUNDS,
    STANDING_REGION_BOUNDS,
    STANDING_VELOCITY_ATOL,
    anchor_sites,
    assert_anchor_sites_close,
    assert_contact_impulses_close,
    assert_factor_rows_consistent,
    assert_history_close,
    assert_loaded_anchors,
    assert_patch_rows_close,
    assert_region_impulses_close,
    assert_ring_coulomb,
    assert_rows_close,
    assert_states_close,
    contact_rows,
    patch_rows,
    ring_budget_ratios,
    ring_load,
    standing_model,
)
from newton.tests.feather_pgs_patch_reference import store_frame
from newton.tests.test_feather_pgs_friction_patches import _ground_box, _patch_fixture

# The dense split reference of the patch parity tests, on CPU.
_DENSE_SPLIT = {"friction_anchor_beta": 0.2}


def _standing_cases(count, *, twin=False, iterations=8, **shape):
    """Build dense split standing cases on CPU; with ``twin`` the last one's torsos start one float32 ulp higher."""
    options = {**_DENSE_SPLIT, "pgs_iterations": iterations}
    cases = [
        sparse_scene.make_case(False, options=dict(options), standing=True, device="cpu", **shape) for _ in range(count)
    ]
    if twin:
        model, _solver, state, *_ = cases[-1]
        q = state.joint_q.numpy().reshape(model.world_count, -1)
        q[:, 2] = np.nextafter(q[:, 2], np.float32(1.0))
        state.joint_q.assign(q.reshape(-1))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return cases


@contextlib.contextmanager
def _ring_pool_dropped(solver):
    """Cut the normal rows out of their patch rings once the rows are final (their writers form each normal's ring
    parent with its kind and store the streamed records), before the impulses start: each anchor's budget pools its own
    normal only, in the row store and in the streamed rows' records."""
    launch = wp.launch

    def cut(kernel, *args, **kwargs):
        if kernel is prepare_world_impulses:
            placement = solver.placement
            kinds, parents = placement.row_type.numpy(), placement.row_parent.numpy()
            normals = kinds == ROW_CONTACT
            parents[normals] = -1
            placement.row_parent.assign(parents)
            if placement.writes_records:
                records = placement.row_record.numpy()
                # Each line's dense rows' fixed quads from row 0 (where they stream; the kind word in the first), its
                # free rows' headers from its body base (record_layout).
                bases = placement.body_base.numpy()
                dense, free = record_views(records, None, bases, placement.dense_record_words)
                for line, base in enumerate(bases):
                    for words, start in ((dense[line], 0), (free[line], int(base))):
                        rows = min(words.shape[0], normals.shape[1] - start)
                        cut_rows = normals[line, start : start + rows]
                        kinds = words[:rows, 3]
                        # The kind in the low half, no parent (0xFFFF) in the high half (row_metadata.record_kind).
                        kinds[cut_rows] = (kinds[cut_rows] & 0xFFFF) | np.int32(-0x10000)
                placement.row_record.assign(records)
        return launch(kernel, *args, **kwargs)

    with mock.patch.object(wp, "launch", cut):
        yield


_LINE_RECORDS = ("row_type", "row_parent", "row_mu", "rhs", "impulses", "phi", "target_velocity", "row_sides")
"""The contact rows' records a slot permutation moves: the line's, by the line's row (the slots' and parents' index)."""


def _permuted_slots(solver, contacts, shift):
    """Reserve the same contact row blocks of the line in rotated order, as other atomic outcomes would."""
    count = int(contacts.rigid_contact_count.numpy()[0])
    slot, path = solver.placement.contact_slot.numpy().copy(), solver.placement.contact_path.numpy()
    world, needed = solver.placement.contact_world.numpy(), solver.placement.contact_slots_needed.numpy()
    routed = [c for c in range(count) if path[c] == 0 and slot[c] >= 0 and needed[c] > 0]
    rows = {name: getattr(solver.placement, name).numpy() for name in _LINE_RECORDS}
    permuted = {name: values.copy() for name, values in rows.items()}
    moved = {}
    for w in np.unique(world[routed]):
        blocks = [c for c in routed if world[c] == w]
        # This fixture's rows are contacts only, so the blocks tile the world's rows.
        assert sorted(int(slot[c]) + k for c in blocks for k in range(int(needed[c]))) == list(
            range(int(solver.placement.constraint_count.numpy()[w]))
        )
        start = 0
        for c in blocks[shift:] + blocks[:shift]:
            for k in range(int(needed[c])):
                moved[(w, int(slot[c]) + k)] = start + k
            slot[c] = start
            start += int(needed[c])
    for (w, old), new in moved.items():
        for name in _LINE_RECORDS:
            permuted[name][w, new] = rows[name][w, old]
        parent = int(rows["row_parent"][w, old])
        permuted["row_parent"][w, new] = moved.get((w, parent), parent)
    arrays = {name: wp.array(values, device="cpu") for name, values in permuted.items()}
    stand_in = SimpleNamespace(
        placement=SimpleNamespace(
            **arrays,
            constraint_count=solver.placement.constraint_count,
            contact_slot=wp.array(slot, device="cpu"),
            contact_path=solver.placement.contact_path,
            contact_world=solver.placement.contact_world,
            contact_slots_needed=solver.placement.contact_slots_needed,
        ),
        spec=SimpleNamespace(classes=SimpleNamespace(packed_size=None)),
        laws=SimpleNamespace(friction_patches=solver.laws.friction_patches),
    )
    return stand_in


class TestFeatherPGSPatchParity(unittest.TestCase):
    def test_contact_rows_ignore_slot_order(self):
        """Key rows and patch rings by contact, so other slot reservations compare equal."""
        with wp.ScopedDevice("cpu"):
            _model, solver, contacts, step = _ground_box("cpu")
            for _ in range(20):
                step()
            # A free body is a one-node tree: its contacts are rows of the line (route 0).
            rows = contact_rows(solver, contacts, route=0)
        normals = [c for c, record in rows.items() if record["types"][0] == ROW_CONTACT]
        anchors = [c for c, record in rows.items() if len(record["types"]) >= 3]
        # A resting box face: four ring-linked normals, friction rows only on its one anchor, a pair and a spin row.
        self.assertEqual(len(normals), 4)
        self.assertEqual(len(anchors), 1)
        self.assertTrue(all(rows[c]["parents"][0] not in (-1, c) for c in normals))
        for c in anchors:
            np.testing.assert_array_equal(rows[c]["types"][1:3], [ROW_FRICTION] * 2)
            np.testing.assert_array_equal(rows[c]["parents"][1:3], [c, c])
            self.assertGreater(rows[c]["patch"][0], 0.0)
        self.assertEqual(assert_ring_coulomb(solver, route=0), 1)
        for shift in (1, 2, 3):
            with self.subTest(shift=shift):
                stand_in = _permuted_slots(solver, contacts, shift)
                self.assertFalse(
                    np.array_equal(stand_in.placement.contact_slot.numpy(), solver.placement.contact_slot.numpy())
                )
                permuted = contact_rows(stand_in, contacts, route=0)
                assert_rows_close(rows, permuted, atol=0.0, rtol=0.0)
                assert_contact_impulses_close(rows, permuted, atol=0.0, rtol=0.0)
        # A resting box carries its weight: an impulse changed on one contact is reported on that contact.
        self.assertGreater(sum(float(rows[c]["impulses"][0]) for c in normals), 0.0)
        changed = {c: dict(record, impulses=record["impulses"].copy()) for c, record in rows.items()}
        changed[anchors[0]]["impulses"][1] += 1.0e-3
        with self.assertRaisesRegex(AssertionError, f"contact {anchors[0]} impulses"):
            assert_contact_impulses_close(rows, changed)
        # A load-scaled bound admits a change within its share of that contact's normal impulse only.
        load = float(rows[anchors[0]]["impulses"][0])
        self.assertGreater(load, 0.0)
        changed[anchors[0]]["impulses"][1] = rows[anchors[0]]["impulses"][1] + 0.9 * 5.0e-3 * load
        assert_contact_impulses_close(rows, changed, atol=0.0, rtol=0.0, load_rtol=5.0e-3)
        changed[anchors[0]]["impulses"][1] = rows[anchors[0]]["impulses"][1] + 1.1 * 5.0e-3 * load
        with self.assertRaisesRegex(AssertionError, f"contact {anchors[0]} impulses"):
            assert_contact_impulses_close(rows, changed, atol=0.0, rtol=0.0, load_rtol=5.0e-3)

    def test_ring_coulomb_accepts_the_pooled_budget(self):
        """Accept friction bounded by the ring's pooled normal load and reject an exceeded budget."""
        count = wp.array([7], dtype=int, device="cpu")
        rows = wp.array([[0, 2, 2, 0, 0, 2, 2] + [-1] * 25], dtype=int, device="cpu")
        parents = wp.array([[3, 0, 0, 4, 0, 4, 4] + [-1] * 25], dtype=int, device="cpu")
        mu = wp.array([[0.5, 0.25, 0.25, 0.5, 0.5, 0.25, 0.25] + [0] * 25], dtype=float, device="cpu")
        rhs = wp.array([[0, -100, 0, -4, 0, -100, 0] + [0] * 25], dtype=float, device="cpu")
        # The rows' solution with a unit Delassus operator: the ring of normals 0, 3 and 4 carries 4, and each
        # anchor's first tangent row takes the pooled budget 0.25 * 4 = 1.
        impulses = wp.array([[0, 1, 0, 4, 0, 1, 0] + [0] * 25], dtype=float, device="cpu")
        solved = impulses.numpy()
        stand_in = SimpleNamespace(
            placement=SimpleNamespace(
                constraint_count=count,
                row_type=rows,
                row_parent=parents,
                row_mu=mu,
                rhs=rhs,
                impulses=impulses,
                phi=wp.zeros_like(rhs),
                target_velocity=wp.zeros_like(rhs),
            )
        )
        # Each anchor's own normal carries no load: only the pooled ring budget admits the solution.
        self.assertGreater(solved[0, 1], solved[0, 0] * 0.25)
        self.assertEqual(assert_ring_coulomb(stand_in), 2)
        solved[0, 5] = 1.5
        impulses.assign(solved)
        with self.assertRaisesRegex(AssertionError, "pooled budget"):
            assert_ring_coulomb(stand_in)

    def test_ring_walk_rejects_malformed_rings(self):
        """Pool a closed ring and fail, instead of looping forever, on one that never returns to its start."""
        impulses = np.array([1.0, 2.0, 4.0, 8.0])
        self.assertEqual(ring_load(np.array([1, 2, 0, -1]), impulses, 0), 7.0)
        self.assertEqual(ring_load(np.array([-1, 2, 0, -1]), impulses, 0), 1.0)
        with self.assertRaisesRegex(AssertionError, "does not close"):
            ring_load(np.array([1, 2, 1, -1]), impulses, 0)
        with self.assertRaisesRegex(AssertionError, "past the 4 live rows"):
            ring_load(np.array([1, 7, 0, -1]), impulses, 0)

    def test_standing_feet_keep_loaded_ring_anchors(self):
        """Carry ring-linked anchors from step to step on the standing fixture, and restart a reset world's."""
        with wp.ScopedDevice("cpu"):
            model = standing_model("cpu")
            solver = SolverFeatherPGS(model, friction_anchor_beta=0.2, pgs_iterations=8, dense_max_constraints=32)
            pipeline = newton.CollisionPipeline(model, rigid_contact_max=32, growable_contacts=True)
            contacts, control = pipeline.contacts(), model.control()
            state, output = model.state(), model.state()
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            for step in range(12):
                reset = step == 6
                if reset:
                    solver.reset(state, world_mask=wp.array([True, False], dtype=wp.bool, device="cpu"))
                pipeline.collide(state, contacts)
                solver.step(state, output, control, contacts, 1.0 / 400.0)
                state.assign(output)
                # Two feet per world, each a ring of four normals with one anchor.
                count = assert_loaded_anchors(solver, contacts, carried=step > 0, reset_worlds=(0,) if reset else ())
                self.assertEqual(count, 4)
            with self.assertRaisesRegex(AssertionError, "carried history"):
                assert_loaded_anchors(solver, contacts, carried=False)
            # The feet hold the torso at its standing height.
            np.testing.assert_allclose(state.body_q.numpy()[:: model.body_count // 2, 2], 0.48, atol=1.0e-3)
            self.assertLess(float(np.abs(state.body_qd.numpy()).max()), 1.0e-2)

    def test_history_comparison_detects_lifecycle_differences(self):
        """Match equal anchor histories and report a changed validity bit or carried displacement."""
        points = np.array([[x, y, 0.0] for x in (-0.05, 0.05) for y in (-0.05, 0.05)], dtype=np.float32)
        histories = []
        for _ in range(2):
            _model, state, _contacts, patches = _patch_fixture(points)
            store_frame(patches, state)
            histories.append(patches)
        valid = np.flatnonzero(histories[0].previous.valid.numpy())
        self.assertGreater(valid.size, 0)
        assert_history_close(*histories)
        changed = histories[1].previous.valid.numpy()
        changed[valid[0]] = 0
        histories[1].previous.valid.assign(changed)
        with self.assertRaisesRegex(AssertionError, "previous.valid"):
            assert_history_close(*histories)
        changed[valid[0]] = 1
        histories[1].previous.valid.assign(changed)
        stored = histories[1].previous.stored.numpy()
        stored["displacement"][valid[0], 0] += 1.0e-3
        histories[1].previous.stored.assign(stored)
        with self.assertRaisesRegex(AssertionError, "previous.displacement"):
            assert_history_close(*histories)

    def test_patch_rows_ignore_which_edge_member_carries_an_anchor(self):
        """Match the standing fixture and a one-ulp twin by anchor location, with rounding unable to move anchor rows.

        On the rectangular feet the two corners of each short support edge tie.
        The builder keeps an edge whole and carries its friction rows on the
        edge's last contact, so float32 rounding no longer picks the carrier.
        The twin's torsos start one ulp higher. The states (twists within
        STANDING_VELOCITY_ATOL), the carrier-agnostic rows, the region bounds, the
        anchor sites and each arm's stored history hold at every step of the
        masked-reset schedule, and both arms keep the same carriers throughout.
        """
        cases = _standing_cases(2, twin=True)
        moved = 0
        for index in range(24):
            if index in (5, 13, 19):
                selected = wp.array([index != 13, index != 5], dtype=wp.bool, device="cpu")
                for case in cases:
                    case[1].reset(case[2], world_mask=selected)
            for case in cases:
                sparse_scene.step(case)
            assert_states_close(cases[0][2], cases[1][2], velocity_atol=STANDING_VELOCITY_ATOL)
            rows = [patch_rows(case[1], case[-1], sparse_scene.DT) for case in cases]
            assert_patch_rows_close(*rows)
            assert_region_impulses_close(*rows, **STANDING_REGION_BOUNDS)
            assert_anchor_sites_close(*(anchor_sites(case[1], case[-1]) for case in cases))
            carriers = [
                {anchor["contact"] for region in record["regions"].values() for anchor in region["anchors"]}
                for record in rows
            ]
            moved += carriers[0] != carriers[1]
        self.assertEqual(moved, 0, "Rounding must not move an anchor's rows to the other corner of its edge")

    def test_sliding_feet_expose_a_dropped_ring_pool(self):
        """Keep sliding anchors at their pooled budget and reject a budget that pools only its own normal.

        Both feet slide (SLIDING_FEET) with every anchor at its pooled ring
        budget, so kinetic friction fixes each region's friction. A one-ulp twin
        stays within SLIDING_REGION_BOUNDS; an arm whose normal rows leave their
        rings once the rows are final, so each anchor's divided budget pools only its
        own normal, does not.
        """
        reference, twin = _standing_cases(2, twin=True, iterations=SLIDING_ITERATIONS, **SLIDING_FEET)
        (unpooled,) = _standing_cases(1, iterations=SLIDING_ITERATIONS, **SLIDING_FEET)
        ratios, rejected = [], 0
        for _ in range(24):
            for case in (reference, twin):
                sparse_scene.step(case)
            with _ring_pool_dropped(unpooled[1]):
                sparse_scene.step(unpooled)
            assert_states_close(reference[2], twin[2], velocity_atol=STANDING_VELOCITY_ATOL)
            rows = [patch_rows(case[1], case[-1], sparse_scene.DT) for case in (reference, twin, unpooled)]
            assert_patch_rows_close(rows[0], rows[1], lifecycle=False)
            assert_region_impulses_close(rows[0], rows[1], **SLIDING_REGION_BOUNDS)
            for case in (reference, twin):
                assert_ring_coulomb(case[1])
                ratios.extend(ring_budget_ratios(case[1]))
            try:
                assert_region_impulses_close(rows[0], rows[2], **SLIDING_REGION_BOUNDS)
            except AssertionError:
                rejected += 1
        self.assertGreater(float(np.mean(np.asarray(ratios) > 0.99)), 0.9, "Sliding anchors must load their budget")
        self.assertEqual(rejected, 24, "A budget without the ring's load must change region friction every step")

    def test_history_comparison_requires_equal_capacity(self):
        """Name both contact capacities instead of comparing differently sized histories slot by slot."""
        square = [[x, y, 0.0] for x in (-0.05, 0.05) for y in (-0.05, 0.05)]
        _model, state, _contacts, small = _patch_fixture(np.array(square, dtype=np.float32))
        _model, _state, _contacts, large = _patch_fixture(np.array(square * 4, dtype=np.float32))
        self.assertEqual((small.capacity, large.capacity), (8, 16))
        store_frame(small, state)
        with self.assertRaisesRegex(AssertionError, "hold 8 and 16 contact slots"):
            assert_history_close(small, large)

    def test_warm_start_carries_friction(self):
        """Start every warm-started sweep from the carried normals, and its friction and spin rows where the last
        substep left them: in place on a substep that shares the pass, after a collision pass from the impulse the
        region's stored anchor carried (turned with the bodies; the first pass has none).

        The friction's anchor moves its rows' target and its carried impulse the sweeps' start (:mod:`.warm_start`):
        the warm-started dense split stance seeds its matched normals and starts its friction from the last impulses.
        """
        case = sparse_scene.make_case(
            False,
            options=_DENSE_SPLIT,
            contact_matching="latest",
            standing=True,
            device="cpu",
        )
        solver = case[1]
        # On the sweep's class: a capacity's growth plans the step anew with a sweep of its own.
        starts, ends, dispatch = [], [], type(solver.sweep).solve

        def recorded(sweep, *args, **kwargs):
            placement = solver.placement
            starts.append((placement.impulses.numpy().copy(), placement.row_type.numpy().copy()))
            result = dispatch(sweep, *args, **kwargs)
            ends.append(placement.impulses.numpy().copy())
            return result

        passes = (True, False, True, False, False)
        with mock.patch.object(type(solver.sweep), "solve", recorded):
            for collide in passes:
                sparse_scene.step(case, collide)
        self.assertEqual(len(starts), len(passes))
        for k, (collide, (impulses, types)) in enumerate(zip(passes, starts, strict=True)):
            friction = (types == ROW_FRICTION) | (types == ROW_TORSION)
            self.assertTrue(np.any(friction))
            if k == 0:
                np.testing.assert_array_equal(impulses[friction], 0.0)
                continue
            last = ends[k - 1][friction]
            self.assertTrue(np.any(last != 0.0))
            if collide:
                scale = float(np.abs(last).max())
                np.testing.assert_allclose(impulses[friction], last, rtol=0.0, atol=1.0e-2 * scale)
            else:
                np.testing.assert_array_equal(impulses[friction], last)
        # The stance's normals carry from the second step on.
        for impulses, types in starts[1:]:
            self.assertGreater(float(impulses[types == ROW_CONTACT].sum()), 0.0)

    def test_sparse_rows_must_carry_their_impulses(self):
        """Reject a factor delta without a seeded row's response, a stale incident and an undecoded velocity.

        Synthetic rows stand in for a native sparse split step, which needs
        CUDA: physical rows J, factor rows z = J F for an invertible factor
        transform F, the factor delta z^T lambda and v_out = v_hat + F delta.
        """
        rng = np.random.default_rng(3)
        jacobian = rng.normal(size=(6, 4))
        transform = np.tril(rng.normal(size=(4, 4))) + 3.0 * np.eye(4)
        z = jacobian @ transform
        impulses = np.abs(rng.normal(size=6)) * 1.0e-2
        v_hat = rng.normal(size=4) * 0.1
        delta = z.T @ impulses
        rows = {
            "z": z,
            "jacobian": jacobian,
            "impulses": impulses,
            "incident": jacobian @ v_hat,
            "delta": delta,
            "v_hat": v_hat,
            "v_out": v_hat + transform @ delta,
        }
        assert_factor_rows_consistent(**rows)
        # A sweep that leaves a seeded row out of its starting delta still decodes v_out from that delta.
        unseeded = delta - z[4] * impulses[4]
        with self.assertRaisesRegex(AssertionError, "factor delta"):
            assert_factor_rows_consistent(**{**rows, "delta": unseeded, "v_out": v_hat + transform @ unseeded})
        with self.assertRaisesRegex(AssertionError, "row incident"):
            assert_factor_rows_consistent(**{**rows, "incident": jacobian @ (1.01 * v_hat)})
        with self.assertRaisesRegex(AssertionError, "decoded velocity"):
            assert_factor_rows_consistent(**{**rows, "v_out": v_hat})


if __name__ == "__main__":
    unittest.main()
