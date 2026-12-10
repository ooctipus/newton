# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for FeatherPGS sleeping (the rest law, ``feather_pgs/sleep.py``, and the pipeline's sleep filter)."""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.sleep_filter import SleepFilter
from newton._src.solvers.feather_pgs.row_laws import CONTACT_SOFT_G
from newton.solvers import SolverFeatherPGS

_H = 0.02
_DT, _SUBSTEPS = 0.01, 8


def _run(model, steps, bind=True, on_step=None, **options):
    """Step ``model`` at 100 Hz collision and 8 substeps (the solver's ``options``; with its ``substeps`` option, a
    call steps that many of them); return the body poses after each step, the asleep flag of each body's tree after
    each step (``None`` unbound) and the solver."""
    pipeline = newton.CollisionPipeline(model, broad_phase="sap", include_static_kinematic_pairs=False)
    solver = SolverFeatherPGS(model, pgs_iterations=8, **options)
    contacts = pipeline.contacts()
    sleep = solver.collision_sleep_filter() if bind else None
    if sleep is not None:
        pipeline.configure_sleep_filter(*sleep)
    s0, s1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    shape_body = model.shape_body.numpy()
    first_shape = [int(np.flatnonzero(shape_body == b)[0]) for b in range(model.body_count)]
    poses, asleep = [], []
    for step in range(steps):
        if on_step is not None:
            on_step(step, solver, s0, control)
        pipeline.collide(s0, contacts, dt=_DT / _SUBSTEPS)
        calls = _SUBSTEPS // options.get("substeps", 1)
        for _ in range(calls):
            solver.step(s0, s1, control, contacts, _DT / calls)
            s0, s1 = s1, s0
        poses.append(s0.body_q.numpy().copy())
        if sleep is not None:
            index = sleep[0].numpy()[first_shape]
            state = sleep[1].numpy()
            asleep.append(
                np.array([index[b, 1] >= 0 and state[index[b, 0], index[b, 1]] >= 0 for b in range(model.body_count)])
            )
    return np.array(poses), (np.array(asleep) if sleep is not None else None), solver


def _boxes(striker_height=None, device="cpu"):
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for i, x in enumerate((0.0, 0.2, 0.4)):
        body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, _H + 0.005 * (i + 1)), wp.quat_identity()))
        builder.add_shape_box(body, hx=_H, hy=_H, hz=_H)
    if striker_height is not None:
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, striker_height), wp.quat_identity()))
        builder.add_shape_box(body, hx=_H, hy=_H, hz=_H)
    return builder.finalize(device=device)


class TestFeatherPGSSleep(unittest.TestCase):
    def test_resting_boxes_sleep_and_hold_their_pose(self):
        poses, asleep, _ = _run(_boxes(), 60)
        self.assertTrue(asleep[-1].all(), "three boxes at rest on the ground fall asleep")
        held = [k for k in range(len(poses) - 1) if asleep[k].all() and asleep[k + 1].all()]
        self.assertTrue(held)
        for k in held:
            np.testing.assert_array_equal(poses[k], poses[k + 1])
        self.assertGreater(poses[-1][:, 2].min(), _H - 1.0e-4)

    def test_the_law_decides_once_a_step(self):
        """A step of the solver's own substeps tests the law once, on its last substep, counting the step's substeps
        after a quiet test and one after a moving one: the boxes fall asleep no sooner than when each substep is a step
        of its own and within a step of it, and hold their pose. The steps take four substeps, two a frame: the most
        a pass declares whose free-body spring is the one-substep step's (:func:`.row_laws.contact_omega_dt`), so both
        forms solve one law."""
        tests = []

        def count_tests(step, solver, *_):
            if step == 0:
                test = solver.sleep.test
                solver.sleep.test = lambda *arguments: (tests.append(step), test(*arguments))

        _, each, _ = _run(_boxes(), 40)
        poses, once, _ = _run(_boxes(), 40, on_step=count_tests, substeps=_SUBSTEPS // 2)
        self.assertEqual(len(tests), 80, "one test a step")
        onset = [int(np.flatnonzero(asleep.all(axis=1))[0]) for asleep in (each, once)]
        self.assertLessEqual(onset[0], onset[1])
        self.assertLessEqual(onset[1], onset[0] + 1)
        held = [k for k in range(len(poses) - 1) if once[k].all() and once[k + 1].all()]
        self.assertTrue(held)
        for k in held:
            np.testing.assert_array_equal(poses[k], poses[k + 1])

    def test_a_falling_box_wakes_the_box_it_strikes_before_the_impact(self):
        poses, asleep, _ = _run(_boxes(striker_height=0.5), 60)
        # Box 0 rests and sleeps long before the striker arrives (about 0.3 s), wakes before the impact and never
        # sinks into the ground; all four rest asleep at the end.
        self.assertTrue(asleep[20, 0])
        self.assertFalse(asleep[25:35, 0].all())
        self.assertGreater(poses[:, 0, 2].min(), _H - 2.0e-4)
        self.assertGreater(poses[-1, 3, 2], 3.0 * _H - 2.0e-4)
        self.assertTrue(asleep[-1].all())

    def test_the_rest_speed_is_the_scenes(self):
        """The rest speed is a solver option: at zero no tree is ever quiet, so the boxes that rest and sleep at the
        default stay awake."""
        _, asleep, _ = _run(_boxes(), 60, sleep_velocity_threshold=0.0)
        self.assertFalse(asleep.any())

    def test_a_box_creeping_down_a_ramp_slides_as_if_awake(self):
        # 26.7 degrees against a friction angle of 26.57: the box accelerates at 0.026 m/s^2 and stays under 3 mm/s
        # for over 0.1 s, so only the sticking test tells it from a box at rest.
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.mu = 0.5
        tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.radians(26.7))
        builder.add_shape_box(
            -1, xform=wp.transform(wp.quat_rotate(tilt, wp.vec3(0.0, 0.0, -0.05)), tilt), hx=1.0, hy=0.5, hz=0.05
        )
        body = builder.add_body(xform=wp.transform(wp.quat_rotate(tilt, wp.vec3(0.0, 0.0, _H)), tilt))
        builder.add_shape_box(body, hx=_H, hy=_H, hz=_H)
        model = builder.finalize(device="cpu")
        bound, asleep, _ = _run(model, 30)
        unbound, _, _ = _run(model, 30, bind=False)
        self.assertFalse(asleep.any())
        np.testing.assert_array_equal(bound, unbound)

    def test_an_unfiltered_law_counts_nothing(self):
        """Without a pipeline that filters by the rest law no tree can fall asleep: the law neither holds nor counts,
        so every tree keeps its starting state while the boxes rest (bound, they fall asleep)."""
        model = _boxes()
        start = SolverFeatherPGS(model).sleep.tree_asleep.numpy()
        _, _, unbound = _run(model, 60, bind=False)
        self.assertFalse(unbound.sleep.filtered)
        np.testing.assert_array_equal(unbound.sleep.tree_asleep.numpy(), start)
        _, asleep, bound = _run(model, 60)
        self.assertTrue(bound.sleep.filtered)
        self.assertTrue(asleep[-1].all())

    def test_a_driven_tree_never_sleeps(self):
        builder = newton.ModelBuilder()
        link = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(link, hx=0.1, hy=0.02, hz=0.02)
        joint = builder.add_joint_revolute(-1, link, axis=newton.Axis.Y, target_ke=100.0, target_kd=10.0)
        builder.add_articulation([joint])
        free = builder.add_body(xform=wp.transform(wp.vec3(2.0, 0.0, _H), wp.quat_identity()))
        builder.add_shape_box(free, hx=_H, hy=_H, hz=_H)
        builder.add_ground_plane()
        model = builder.finalize(device="cpu")
        _, asleep, _ = _run(model, 40)
        self.assertFalse(asleep[:, 0].any(), "the driven link never sleeps")
        self.assertTrue(asleep[-1, 1], "the box beside it does")

    def test_a_box_on_a_still_driven_body_rests_until_it_is_commanded(self):
        # A platform a drive holds still is resting load: the box on it sleeps, as the box beside it on the ground
        # does. A new drive target 1 cm up commands the platform: the pass after the command wakes the box, which
        # rides the platform up without sinking into it (an asleep box is a static side to a still platform), then
        # rests on it again.
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        platform = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_box(platform, hx=0.1, hy=0.1, hz=0.01)
        joint = builder.add_joint_prismatic(
            -1,
            platform,
            axis=newton.Axis.Z,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
            target_ke=1.0e4,
            target_kd=100.0,
        )
        builder.add_articulation([joint])
        held = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.11 + _H), wp.quat_identity()))
        builder.add_shape_box(held, hx=_H, hy=_H, hz=_H)
        free = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, _H), wp.quat_identity()))
        builder.add_shape_box(free, hx=_H, hy=_H, hz=_H)

        def raise_at(step, solver, state, control):
            if step == 40:
                control.joint_target_q.assign(np.array([0.01], dtype=np.float32))

        poses, asleep, _ = _run(builder.finalize(device="cpu"), 100, on_step=raise_at)
        self.assertTrue(asleep[39, held], "the box on the still platform sleeps")
        self.assertTrue(asleep[39, free])
        self.assertFalse(asleep[41:50, held].any(), "the pass after the command wakes it")
        gap = (poses[:, held, 2] - _H) - (poses[:, platform, 2] + 0.01)
        self.assertGreater(gap.min(), -1.0e-4, "the box never sinks into the platform")
        self.assertGreater(poses[-1, held, 2] - poses[39, held, 2], 0.009, "it rides the platform up")
        self.assertTrue(asleep[-1, held], "and rests on it again")

    def test_a_reset_wakes_its_worlds(self):
        def reset_at(step, solver, state, control):
            if step == 30:
                solver.reset(state, wp.array([True], dtype=wp.bool, device="cpu"))

        _, asleep, _ = _run(_boxes(), 31, on_step=reset_at)
        self.assertTrue(asleep[29].all())
        self.assertFalse(asleep[30].any())

    def test_a_gravity_change_wakes_its_worlds_alone(self):
        # Two worlds of resting boxes: the model's gravity is written for both, changed in world 1 only. World 0's
        # boxes stay asleep (nothing changed for them, and nothing is read again on the host); world 1's wake.
        world = newton.ModelBuilder()
        world.add_ground_plane()
        for x in (0.0, 0.2):
            body = world.add_body(xform=wp.transform(wp.vec3(x, 0.0, _H + 0.005), wp.quat_identity()))
            world.add_shape_box(body, hx=_H, hy=_H, hz=_H)
        builder = newton.ModelBuilder()
        builder.replicate(world, 2)
        model = builder.finalize(device="cpu")

        def lower_gravity(step, solver, state, control):
            if step == 40:
                gravity = model.gravity.numpy()
                gravity[1, 2] *= 0.5
                model.gravity.assign(gravity)
                solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)

        _, asleep, _ = _run(model, 41, on_step=lower_gravity)
        self.assertTrue(asleep[39].all())
        self.assertTrue(asleep[40, :2].all(), "world 0's gravity is as it was: its boxes sleep on")
        self.assertFalse(asleep[40, 2:].any(), "world 1's gravity changed: its boxes wake")

    def test_a_fast_striker_wakes_the_box_at_the_pass_that_predicts_the_impact(self):
        # Speculative contacts over the 10 ms window: a box dropped 0.5 m reaches the resting box at 3 m/s, 30 mm a
        # window against 10 mm of contact gaps, so only the swept boxes of the pass before the impact overlap. That
        # pass must wake the box it makes contacts with: a held box takes the impact with its velocity zeroed after
        # every sweep, and the striker sinks into it (2 mm before the island joined over the swept boxes).
        builder = newton.ModelBuilder()
        builder.default_shape_cfg.gap = 0.005
        builder.add_ground_plane()
        box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, _H + 0.001), wp.quat_identity()))
        builder.add_shape_box(box, hx=_H, hy=_H, hz=_H)
        striker = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 3.0 * _H + 0.5), wp.quat_identity()))
        builder.add_shape_box(striker, hx=_H, hy=_H, hz=_H)
        model = builder.finalize(device="cpu")
        pipeline = newton.CollisionPipeline(
            model, broad_phase="sap", include_static_kinematic_pairs=False, speculative_contact_gap_max=0.05
        )
        solver = SolverFeatherPGS(model, pgs_iterations=8)
        contacts = pipeline.contacts()
        shape_sleep_index, tree_asleep = solver.collision_sleep_filter()
        pipeline.configure_sleep_filter(shape_sleep_index, tree_asleep)
        s0, s1, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        box_tree = shape_sleep_index.numpy()[int(np.flatnonzero(model.shape_body.numpy() == box)[0])]
        slept, deepest = False, 0.0
        for _ in range(40):
            pipeline.collide(s0, contacts, dt=_DT)
            asleep = tree_asleep.numpy()[box_tree[0], box_tree[1]] >= 0
            slept = slept or asleep
            n = int(contacts.rigid_contact_count.numpy()[0])
            bodies = (
                model.shape_body.numpy()[contacts.rigid_contact_shape0.numpy()[:n]],
                model.shape_body.numpy()[contacts.rigid_contact_shape1.numpy()[:n]],
            )
            struck = bool(
                np.any((bodies[0] == striker) & (bodies[1] == box) | (bodies[0] == box) & (bodies[1] == striker))
            )
            self.assertFalse(struck and asleep, "a pass makes contacts with the box only after waking it")
            for _ in range(_SUBSTEPS):
                solver.step(s0, s1, control, contacts, _DT / _SUBSTEPS)
                s0, s1 = s1, s0
                q = s0.body_q.numpy()
                deepest = max(deepest, (q[box, 2] + _H) - (q[striker, 2] - _H))
        self.assertTrue(slept, "the box rests and sleeps before the striker arrives")
        # The speculative rows stop the striker at the box; the closed rows then are soft and keep at most 2 g / (1 + 2
        # g) of its arrival speed for a substep (two equal boxes: the rows' compliance g D with D = 2 / m), whatever the
        # box under it gives (2 mm for a held box).
        g, arrival = float(CONTACT_SOFT_G), math.sqrt(2.0 * 9.81 * 0.5)
        self.assertLess(deepest, 1.05 * 2.0 * g / (1.0 + 2.0 * g) * arrival * _DT / _SUBSTEPS)

    def test_no_tree_that_can_rest_builds_no_sleep_state(self):
        builder = newton.ModelBuilder()
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()))
        builder.add_shape_box(body, hx=_H, hy=_H, hz=_H)
        builder.body_flags[body] = int(newton.BodyFlags.KINEMATIC)
        solver = SolverFeatherPGS(builder.finalize(device="cpu"))
        self.assertIsNone(solver.collision_sleep_filter())


def _lowest_labels(count: int, edges: np.ndarray) -> np.ndarray:
    """Each node's component labelled by its lowest node (a host union-find)."""
    parent = np.arange(count)

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(count)])


class TestFeatherPGSSleepIslands(unittest.TestCase):
    """The sleep filter's islands are the overlap graph's components, each labelled by its lowest tree."""

    def _check(self, device):
        """Join trees by candidate pairs whose boxes all overlap, with one tree in some islands not ready: every tree's
        label must be its island's lowest tree, a ready island must sleep and a held-back one stay awake. Graphs: a
        chain joined from its high end, a star on its highest tree, and random dense worlds (many threads uniting the
        same roots at once)."""
        rng = np.random.default_rng(3)
        worlds, trees = 64, 256
        count = worlds * trees
        world_base = (np.arange(worlds) * trees)[:, None]
        chain = np.stack([np.arange(trees - 1), np.arange(1, trees)], axis=1)[::-1]
        star = np.stack([np.full(trees - 1, trees - 1), np.arange(trees - 1)], axis=1)
        dense = rng.integers(0, trees, (8 * trees, 2))
        dense = dense[dense[:, 0] != dense[:, 1]]
        graphs = {"chain": chain, "star": star, "dense": dense}
        index = np.stack([np.arange(count) // trees, np.arange(count) % trees], axis=1)
        shape_sleep_index = wp.array(index, dtype=wp.vec2i, device=device)
        shape_body = wp.array(np.arange(count), dtype=wp.int32, device=device)
        body_qd = wp.zeros(count, dtype=wp.spatial_vector, device=device)
        lower = wp.zeros(count, dtype=wp.vec3, device=device)
        upper = wp.array(np.ones((count, 3)), dtype=wp.vec3, device=device)
        displacement = wp.zeros(0, dtype=wp.vec3, device=device)
        for name, graph in graphs.items():
            edges = (graph[None, :, :] + world_base[:, :, None]).reshape(-1, 2)
            edges = edges[rng.permutation(len(edges))]
            labels = _lowest_labels(count, edges)
            state = np.full(count, -1, dtype=np.int32)
            hold = rng.random(count) < 0.01
            state[hold] = -5
            tree_asleep = wp.array(state.reshape(worlds, trees), dtype=wp.int32, device=device)
            sleep_filter = SleepFilter(shape_sleep_index, tree_asleep, shape_body, device)
            for _ in range(2):  # the second pass starts from the first pass's reseeded islands
                tree_asleep.assign(state.reshape(worlds, trees))
                pairs = wp.array(edges, dtype=wp.vec2i, device=device)
                sleep_filter.apply(
                    pairs, wp.array([len(edges)], dtype=wp.int32, device=device), lower, upper, displacement, body_qd
                )
                np.testing.assert_array_equal(sleep_filter.root.numpy(), labels, err_msg=name)
                held = np.zeros(count, dtype=bool)
                held[labels[hold]] = True
                expected = np.where(hold, -5, np.where(held[labels], -1, np.arange(count) % trees))
                np.testing.assert_array_equal(tree_asleep.numpy().reshape(-1), expected, err_msg=name)

    def test_islands_are_labelled_by_their_lowest_tree_cpu(self):
        self._check(wp.get_device("cpu"))

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA")
    def test_islands_are_labelled_by_their_lowest_tree_cuda(self):
        self._check(wp.get_device("cuda:0"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
