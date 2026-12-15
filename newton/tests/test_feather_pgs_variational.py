# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The tree's energy-keeping step (:mod:`newton._src.solvers.feather_pgs.variational`): trees whose explicit step
drifts keep their energy in free flight, where the explicit step gains it or blows up; a tree under the budget steps
as without the step, and so does an actuated one (one its model declares actuated is not held); floating trees keep
their momentum; the published state is the whole end state (a caller that copies it back steps as one that swaps); the
switch's memory is the step call; a stalled step is retried in halves; the step is built at the coordinate counts
its trees hold; on CUDA the lane schedule is the serial one's arithmetic (bit for bit without fused multiply-adds)."""

import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.feather_pgs import variational
from newton.solvers import SolverFeatherPGS


def _devices() -> tuple:
    return ("cpu", "cuda:0") if wp.is_cuda_available() else ("cpu",)


# PhoenX's pile ragdoll (newton/examples/phoenx/ragdoll_pile_scene.py): a torso and five limbs on ball-like D6 joints,
# boxes of density 200.
_BODIES = (
    ((0.0, 0.0, 1.10), (0.24, 0.13, 0.35)),
    ((0.0, 0.0, 1.63), (0.17, 0.13, 0.17)),
    ((-0.37, 0.0, 1.10), (0.10, 0.12, 0.30)),
    ((0.37, 0.0, 1.10), (0.10, 0.12, 0.30)),
    ((-0.13, 0.0, 0.36), (0.10, 0.12, 0.36)),
    ((0.13, 0.0, 0.36), (0.10, 0.12, 0.36)),
)
_JOINTS = (
    (1, (0.0, 0.0, 1.455)),
    (2, (-0.27, 0.0, 1.40)),
    (3, (0.27, 0.0, 1.40)),
    (4, (-0.13, 0.0, 0.735)),
    (5, (0.13, 0.0, 0.735)),
)

# The 32k pile's runaway ragdoll at frame 242 (2 sweeps, perturbation 3; its left leg at 341 rad/s), 35 m from the
# world origin: body_q and body_qd.
_FRAME_242_Q = (
    (32.157692, -15.563781, 0.94752151, -0.90837312, -0.060254518, -0.40329123, 0.092649221),
    (32.546452, -15.372808, 0.70714188, -0.06873668, -0.71772975, -0.4996528, -0.48008981),
    (32.298054, -15.731927, 0.35180193, -0.38887841, -0.30530739, 0.10780625, 0.86251891),
    (32.811329, -15.529707, 1.130917, -0.76502872, 0.48969939, 0.29148632, -0.29993561),
    (31.451853, -15.756537, 1.1376657, -0.72190362, 0.20324522, -0.55620116, 0.35803202),
    (32.19482, -15.331018, 1.2631676, -0.68693477, -0.006656542, 0.42055771, -0.59262788),
)
_FRAME_242_QD = (
    (-4.9689217, -7.4888687, -1.1149588, 11.665696, -12.464505, -5.3701625),
    (0.48829842, -8.4814253, 5.325439, -3.2916594, -20.543964, -17.472874),
    (-0.13004494, -4.2057214, 1.085122, -14.898149, 21.477371, 17.074339),
    (-11.166171, -14.337368, 13.011436, 0.093986511, -32.367085, -18.1334),
    (-5.0233574, -17.533127, -13.763341, 330.45468, 80.774193, -14.690823),
    (-10.401528, -9.0950565, 7.3911004, 26.80682, -15.614565, 3.7851195),
)

# EXEC122's arm (seed 1, arm 11) at its substep 464, where the step's fixed point stalls (a joint at 138 rad/s, 0.58 rad a
# substep): joint_q and joint_qd.
_STALL_Q = (4.873655, -3.1120324, 17.180496, 0.7788673, 0.3165912, 0.337677, 16.906637)
_STALL_QD = (88.45326, -10.6600895, 123.17737, 0.80886096, -106.555214, -9.523608, 90.66978)


def _ragdoll(device, count=None):
    """One pile ragdoll, its torso on a free joint, in free flight; ``count`` of them, a world each, where given."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    config = newton.ModelBuilder.ShapeConfig(density=200.0)
    config.collision_group = -1
    axes = [newton.ModelBuilder.JointDofConfig.create_unlimited(a) for a in newton.Axis]
    bodies = []
    for center, half in _BODIES:
        body = builder.add_link(xform=wp.transform(center, wp.quat_identity()))
        builder.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2], cfg=config)
        bodies.append(body)
    joints = [builder.add_joint_free(bodies[0])]
    for child, anchor in _JOINTS:
        joints.append(
            builder.add_joint_d6(
                parent=bodies[0],
                child=bodies[child],
                parent_xform=wp.transform(np.subtract(anchor, _BODIES[0][0]), wp.quat_identity()),
                child_xform=wp.transform(np.subtract(anchor, _BODIES[child][0]), wp.quat_identity()),
                angular_axes=axes,
                collision_filter_parent=False,
            )
        )
    builder.add_articulation(joints)
    if count is not None:
        ragdoll, builder = builder, newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.replicate(ragdoll, count)
    return builder.finalize(device=device)


def _spinning(model, spin):
    """Each ragdoll's torso turning at 3 rad/s and drifting, every limb with it, its left leg also spinning at
    ``spin`` (one value, or one a ragdoll) about a skew axis through its hip (STUDY87's probe)."""
    state = model.state()
    q = state.body_q.numpy()
    com = model.body_com.numpy()
    x = np.array([wp.transform_point(wp.transform(q[i, :3], q[i, 3:]), wp.vec3(*com[i])) for i in range(len(q))])
    turn = 3.0 * np.array([0.3, 1.0, 0.2]) / np.linalg.norm([0.3, 1.0, 0.2])
    axis = np.array([1.0, 0.4, 0.3]) / np.linalg.norm([1.0, 0.4, 0.3])
    qd = np.zeros((len(q), 6))
    for r, rate in enumerate(np.broadcast_to(spin, len(q) // 6)):
        body = 6 * r
        for i in range(body, body + 6):
            qd[i, :3] = np.array((0.5, 0.0, 0.0)) + np.cross(turn, x[i] - x[body])
            qd[i, 3:] = turn
        qd[body + 4, 3:] += rate * axis
        qd[body + 4, :3] += np.cross(rate * axis, x[body + 4] - np.asarray(_JOINTS[3][1]))
    state.body_qd.assign(qd.astype(np.float32))
    newton.eval_ik(model, state, state.joint_q, state.joint_qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return state


def _arm(device, links=7, rate=3.0, arms=1, spread=0.0):
    """``arms`` fixed-base revolute arms of ``links`` links (alternating axes, 0.08 x 0.06 x 0.30 m boxes of density
    1000), a world each, no gravity, every joint at ``rate`` times (1 + ``spread`` u), u uniform in [-1, 1] from a fixed
    seed: at seven links and 3 rad/s FeatherPGS, Featherstone and MuJoCo's Euler all run it away at h 1/240."""
    arm = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    mass = 1000.0 * 0.08 * 0.06 * 0.30
    inertia = wp.mat33(np.diag([0.06**2 + 0.30**2, 0.08**2 + 0.30**2, 0.08**2 + 0.06**2]) * mass / 12.0)
    parent, joints = -1, []
    for k in range(links):
        link = arm.add_link(
            xform=wp.transform((0.0, 0.0, 0.3 * k + 0.15), wp.quat_identity()),
            mass=mass,
            inertia=inertia,
            lock_inertia=True,
        )
        joints.append(
            arm.add_joint_revolute(
                parent=parent,
                child=link,
                axis=((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))[k % 2],
                parent_xform=wp.transform((0.0, 0.0, 0.15 if parent >= 0 else 0.0), wp.quat_identity()),
                child_xform=wp.transform((0.0, 0.0, -0.15), wp.quat_identity()),
            )
        )
        parent = link
    arm.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(arm, arms)
    model = builder.finalize(device=device)
    state = model.state()
    u = np.random.default_rng(1).uniform(-1.0, 1.0, size=arms * links)
    state.joint_qd.assign((rate * (1.0 + spread * u)).astype(np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state


def _stalled(device):
    """The seven-link arm in the state where its step's fixed point stalls (``_STALL_Q``, ``_STALL_QD``)."""
    model, state = _arm(device)
    state.joint_q.assign(np.asarray(_STALL_Q, dtype=np.float32))
    state.joint_qd.assign(np.asarray(_STALL_QD, dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state


def _energy(solver, state):
    """Each tree's kinetic energy of the published rates in the coordinates of the solver's own model (its ragdoll's D6
    joints are balls)."""
    model = solver.model
    inner = model.state()
    inner.body_q.assign(state.body_q)
    inner.body_qd.assign(state.body_qd)
    newton.eval_ik(model, inner, inner.joint_q, inner.joint_qd)
    H = newton.eval_mass_matrix(model, inner).numpy().astype(np.float64)
    v = inner.joint_qd.numpy().astype(np.float64)
    start, dof_start = model.articulation_start.numpy(), model.joint_qd_start.numpy()
    energy = np.zeros(model.articulation_count)
    for art in range(model.articulation_count):
        d0, d1 = dof_start[start[art]], dof_start[start[art + 1]]
        energy[art] = 0.5 * v[d0:d1] @ H[art, : d1 - d0, : d1 - d0] @ v[d0:d1]
    return energy


def _momentum(model, state, bodies=None):
    """The linear and angular momentum about the world origin of the bodies of ``state`` (those of ``bodies``, a range,
    where given)."""
    mass, inertia, com = model.body_mass.numpy(), model.body_inertia.numpy(), model.body_com.numpy()
    q, qd = state.body_q.numpy(), state.body_qd.numpy()
    bodies = range(model.body_count) if bodies is None else bodies
    linear, angular = (mass[bodies, None] * qd[bodies, :3]).sum(axis=0), np.zeros(3)
    for i in bodies:
        x = np.asarray(wp.transform_point(wp.transform(q[i, :3], q[i, 3:]), wp.vec3(*com[i])))
        R = np.array(wp.quat_to_matrix(wp.quat(*q[i, 3:]))).reshape(3, 3)
        angular += np.cross(x, mass[i] * qd[i, :3]) + R @ inertia[i] @ R.T @ qd[i, 3:]
    return linear, angular


def _run(model, state, *, seconds, substeps=8, every=6, sweeps=2):
    """Step ``state`` in 1/60 s frames; each tree's energy against its start every ``every`` frames."""
    solver = SolverFeatherPGS(model, pgs_iterations=sweeps, substeps=substeps)
    start = _energy(solver, state)
    out, control = model.state(), model.control()
    ratios = []
    for frame in range(1, int(round(seconds * 60)) + 1):
        solver.step(state, out, control, None, 1.0 / 60.0)
        state, out = out, state
        if frame % every == 0:
            ratios.append(_energy(solver, state) / start)
    return solver, state, np.asarray(ratios)


class TestVariational(unittest.TestCase):
    def test_spinning_limb_keeps_energy(self):
        """STUDY87's spin probe: the explicit step gains 13% in 2 s at 62 rad/s, 4.3x at 102 and blows up at 202;
        the energy-keeping step holds it within 1%, 2% and 2%."""
        for device in _devices():
            for spin, bound in ((62.0, 0.01), (102.0, 0.02), (202.0, 0.02)):
                with self.subTest(device=device, spin=spin):
                    model = _ragdoll(device)
                    solver, _, ratios = _run(model, _spinning(model, spin), seconds=2.0)
                    self.assertEqual(solver.factor.variational.count, 1)
                    self.assertTrue(np.isfinite(ratios).all())
                    self.assertLess(np.abs(ratios - 1.0).max(), bound)

    def test_pile_state_keeps_energy(self):
        """The 32k pile's runaway ragdoll at frame 242 (its leg at 341 rad/s, 35 m out) in free flight: the explicit
        step gains 58% in 0.5 s; the energy-keeping step holds it within 1%."""
        for device in _devices():
            with self.subTest(device=device):
                model = _ragdoll(device)
                state = model.state()
                state.body_q.assign(np.asarray(_FRAME_242_Q, dtype=np.float32))
                state.body_qd.assign(np.asarray(_FRAME_242_QD, dtype=np.float32))
                newton.eval_ik(model, state, state.joint_q, state.joint_qd)
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                _, _, ratios = _run(model, state, seconds=0.5, every=3)
                self.assertLess(np.abs(ratios - 1.0).max(), 0.01)

    def test_arm_keeps_energy(self):
        """Sixteen seven-link arms at h 1/240 over 2 s, their rates 1% apart (the arm is chaotic: one start is one
        sample; the explicit step loses every arm): every arm stays finite, and the median arm's largest energy error
        is under 0.5%. The largest arms' 1-3.6% are converged steps at ~1 rad a substep (a link whipping at ~250
        rad/s): the step's own accuracy at that length, PhoenX's too."""
        for device in _devices():
            with self.subTest(device=device):
                model, state = _arm(device, arms=16, spread=0.01)
                solver, _, ratios = _run(model, state, seconds=2.0, substeps=4, every=3)
                self.assertTrue(np.isfinite(ratios).all())
                self.assertLess(np.median(np.abs(ratios - 1.0).max(axis=0)), 0.005)
                self.assertGreater(int(solver.factor.variational.work.iterations.numpy()[0]), 0)

    def test_stalled_step_is_retried(self):
        """One substep of the arm from the state where its fixed point stalls (h 1/240): taken as it stops, the step
        gains 10.6% of the energy; retried in halves it keeps it within 0.5%."""
        for device in _devices():
            with self.subTest(device=device):
                model, state = _stalled(device)
                solver = SolverFeatherPGS(model, pgs_iterations=2, substeps=1)
                start = _energy(solver, state)
                out = model.state()
                solver.step(state, out, model.control(), None, 1.0 / 240.0)
                self.assertGreater(int(solver.factor.variational.work.iterations.numpy()[0]), 0)
                self.assertLess(abs(_energy(solver, out)[0] / start[0] - 1.0), 0.005)

    def test_tree_under_budget_steps_as_without(self):
        """A chain swinging slowly under gravity stays under the budget: it steps bit for bit as a solver that holds
        no tree for the step."""
        for device in _devices():
            with self.subTest(device=device):
                states = []
                for law in (True, False):
                    builder = newton.ModelBuilder()
                    parent, joints = -1, []
                    for k in range(3):
                        link = builder.add_link(
                            mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01), xform=wp.transform((0.2 * k, 0.0, 1.0))
                        )
                        joints.append(
                            builder.add_joint_revolute(
                                parent,
                                link,
                                axis=newton.Axis.Y,
                                parent_xform=wp.transform((0.0, 0.0, 1.0) if parent < 0 else (0.2, 0.0, 0.0)),
                            )
                        )
                        parent = link
                    builder.add_articulation(joints)
                    model = builder.finalize(device=device)
                    held = (lambda m: np.zeros(0, dtype=np.int32)) if not law else variational.eligible_trees
                    with mock.patch.object(variational, "eligible_trees", held):
                        solver = SolverFeatherPGS(model, pgs_iterations=4, substeps=2)
                    self.assertEqual(solver.factor.variational.count, int(law))
                    state, out, control = model.state(), model.state(), model.control()
                    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                    for _ in range(30):
                        solver.step(state, out, control, None, 1.0 / 240.0)
                        state, out = out, state
                    if law:
                        self.assertEqual(int(solver.factor.variational.work.iterations.numpy()[0]), 0)
                    states.append((state.joint_q.numpy(), state.joint_qd.numpy(), state.body_q.numpy()))
                for on, off in zip(*states, strict=True):
                    np.testing.assert_array_equal(on, off)

    def test_actuated_tree_stays_explicit(self):
        """The spinning arm takes the step; the same arm with joint forces in its control, or drive gains set after
        the solver is built, stays on the explicit step: bit for bit as a solver that holds no tree for the step. An
        arm its model declares actuated (an effort actuator, Isaac Lab's explicit actuators) is not held at all."""
        for device in _devices():
            for actuation in (None, "joint_f", "gains", "declared"):
                with self.subTest(device=device, actuation=actuation):
                    runs = []
                    for law in (True, False):
                        model, state = _arm(device)
                        if actuation == "declared":
                            model.joint_target_mode.fill_(int(newton.JointTargetMode.EFFORT))
                        held = variational.eligible_trees if law else (lambda m: np.zeros(0, dtype=np.int32))
                        with mock.patch.object(variational, "eligible_trees", held):
                            solver = SolverFeatherPGS(model, pgs_iterations=4, substeps=4)
                        self.assertEqual(solver.factor.variational.count, int(law and actuation != "declared"))
                        out, control = model.state(), model.control()
                        if actuation == "joint_f":
                            control.joint_f.fill_(0.01)
                        elif actuation == "gains":
                            model.joint_target_kd.fill_(0.01)
                        for _ in range(30):
                            solver.step(state, out, control, None, 1.0 / 60.0)
                            state, out = out, state
                        if solver.factor.variational.count:
                            taken = int(solver.factor.variational.work.iterations.numpy()[0])
                            if actuation is None:
                                self.assertGreater(taken, 0)
                            else:
                                self.assertEqual(taken, 0)
                        runs.append((state.joint_q.numpy(), state.joint_qd.numpy(), state.body_q.numpy()))
                    if actuation is not None:
                        for on, off in zip(*runs, strict=True):
                            np.testing.assert_array_equal(on, off)

    def test_floating_tree_keeps_momentum(self):
        """Eight spinning ragdolls (their legs at 100-107 rad/s: one start is one sample of a rounding-sensitive
        path, which moves one ragdoll's error 0.1-1% from build to build) without gravity over 1 s: every ragdoll
        stays finite and keeps its linear momentum about the world origin within 0.1%, and the median ragdoll its
        angular momentum within 1% (0.3% on the CPU). The explicit step keeps neither (the median ragdoll's angular
        momentum ~5.5x off, a linear one 60%). A substep the switch leaves explicit conserves neither exactly."""
        spins = np.arange(100.0, 108.0)
        for device in _devices():
            for law in (True, False):
                with self.subTest(device=device, law=law):
                    model = _ragdoll(device, len(spins))
                    state = _spinning(model, spins)
                    held = variational.eligible_trees if law else (lambda m: np.zeros(0, dtype=np.int32))
                    with mock.patch.object(variational, "eligible_trees", held):
                        solver = SolverFeatherPGS(model, pgs_iterations=2, substeps=8)
                    ragdolls = [range(6 * r, 6 * r + 6) for r in range(len(spins))]
                    start = [_momentum(model, state, bodies) for bodies in ragdolls]
                    out, control = model.state(), model.control()
                    for _ in range(60):
                        solver.step(state, out, control, None, 1.0 / 60.0)
                        state, out = out, state
                    self.assertTrue(np.isfinite(state.body_qd.numpy()).all())
                    linear, angular = [], []
                    for bodies, (linear0, angular0) in zip(ragdolls, start, strict=True):
                        linear1, angular1 = _momentum(model, state, bodies)
                        linear.append(np.abs(linear1 - linear0).max() / np.linalg.norm(linear0))
                        angular.append(np.abs(angular1 - angular0).max() / np.linalg.norm(angular0))
                    if law:
                        self.assertLess(max(linear), 1.0e-3)
                        self.assertLess(np.median(angular), 1.0e-2)
                    else:
                        self.assertGreater(np.median(angular), 1.0e-2)

    def test_copied_state_steps_as_swapped(self):
        """The published state is the whole end state: the arm on the step, its output copied back into the input
        each frame (as graph-captured loops do), steps bit for bit as with the states swapped."""
        for device in _devices():
            with self.subTest(device=device):
                runs = []
                for copy in (False, True):
                    model, state = _arm(device)
                    solver = SolverFeatherPGS(model, pgs_iterations=4, substeps=4)
                    out, control = model.state(), model.control()
                    for _ in range(30):
                        solver.step(state, out, control, None, 1.0 / 60.0)
                        if copy:
                            state.assign(out)
                        else:
                            state, out = out, state
                    self.assertGreater(int(solver.factor.variational.work.iterations.numpy()[0]), 0)
                    runs.append((state.joint_q.numpy(), state.joint_qd.numpy(), state.body_q.numpy()))
                for swapped, copied in zip(*runs, strict=True):
                    np.testing.assert_array_equal(swapped, copied)

    def test_tumbling_trees_stay_on(self):
        """Fast-tumbling ragdolls (no gravity, 1 s) stay on from the substep their switch first turns on, and every one
        keeps its linear momentum within 0.1% and its angular within 1% (the median one on CUDA). Their signed drift
        crosses zero twice a tumble: a switch decided afresh on a call's first substep left one explicit substep where
        a crossing fell there, losing up to 2.4% of the ragdoll's linear momentum and 45% of its angular in it. On the
        CPU three spins where it fell; on CUDA, where a device's rounding picks its own, 96 spins at 100-124 rad/s."""
        test = variational.VariationalStep.test

        def recorded(step, *args):
            test(step, *args)
            on = np.zeros(model.articulation_count, dtype=int)
            for s in step.schedules:
                on[s.switch.arts.numpy()] = s.switch.latched.numpy()
            switches.append(on)

        for device in _devices():
            spins = np.array((106.25, 107.5, 122.75)) if device == "cpu" else 100.0 + 0.25 * np.arange(96)
            with self.subTest(device=device):
                model = _ragdoll(device, len(spins))
                state = _spinning(model, spins)
                solver = SolverFeatherPGS(model, pgs_iterations=2, substeps=8)
                ragdolls = [range(6 * r, 6 * r + 6) for r in range(len(spins))]
                start = [_momentum(model, state, bodies) for bodies in ragdolls]
                switches = []
                out, control = model.state(), model.control()
                with mock.patch.object(variational.VariationalStep, "test", recorded):
                    for _ in range(60):
                        solver.step(state, out, control, None, 1.0 / 60.0)
                        state, out = out, state
                self.assertTrue(np.isfinite(state.body_qd.numpy()).all())
                for on in np.asarray(switches).T:
                    self.assertTrue(on.any())
                    self.assertTrue(on[np.argmax(on) :].all())
                linear, angular = [], []
                for bodies, (linear0, angular0) in zip(ragdolls, start, strict=True):
                    linear1, angular1 = _momentum(model, state, bodies)
                    linear.append(np.abs(linear1 - linear0).max() / np.linalg.norm(linear0))
                    angular.append(np.abs(angular1 - angular0).max() / np.linalg.norm(angular0))
                self.assertLess(max(linear), 1.0e-3)
                self.assertLess(max(angular) if device == "cpu" else np.median(angular), 1.0e-2)

    def test_switch_memory_is_the_call(self):
        """The switch's memory is the last call: inside a call a tree that turned on stays on to the call's last
        substep (the spinning ragdoll, whose drift crosses zero); a tree turns off only on a call's first substep,
        after a call that measured its drift under the budget at every substep."""
        test = variational.VariationalStep.test

        def recorded(step, state_in, control, dt, v_hat, first):
            test(step, state_in, control, dt, v_hat, first)
            if first:
                calls.append([])
            calls[-1].append(int(step.on_counts.numpy().sum()))

        for device in _devices():
            with self.subTest(device=device):
                model = _ragdoll(device)
                state = _spinning(model, 102.0)
                solver = SolverFeatherPGS(model, pgs_iterations=2, substeps=8)
                calls = []
                out, control = model.state(), model.control()
                with mock.patch.object(variational.VariationalStep, "test", recorded):
                    for _ in range(30):
                        solver.step(state, out, control, None, 1.0 / 60.0)
                        state, out = out, state
                self.assertEqual([len(on) for on in calls], [8] * 30)
                self.assertGreater(sum(map(sum, calls)), 0)
                for on in calls:
                    self.assertEqual(on, sorted(on))

    def test_kept_factor_is_the_formed_one(self):
        """A tree on at the call's substep before starts its step from the end factor its last step stored at this
        pose: one call of the spinning ragdoll steps as with every start factor formed, to the step's own rounding
        (the two part no farther than 4x the formed step parts from itself under a 1e-7 relative nudge of its start
        rates)."""
        test = variational.VariationalStep.test

        def formed(step, *args):
            test(step, *args)
            kept.append(int(step.work.kept.numpy().max()))
            step.work.kept.zero_()

        for device in _devices():
            with self.subTest(device=device):
                runs = []
                for patch, nudge in ((test, 0.0), (formed, 0.0), (formed, 1.0e-7)):
                    model = _ragdoll(device)
                    state = _spinning(model, 102.0)
                    if nudge:
                        qd = state.joint_qd.numpy()
                        qd *= 1.0 + nudge * np.random.default_rng(7).uniform(-1.0, 1.0, size=qd.shape)
                        state.joint_qd.assign(qd)
                        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                    solver = SolverFeatherPGS(model, pgs_iterations=2, substeps=8)
                    kept, out = [], model.state()
                    with mock.patch.object(variational.VariationalStep, "test", patch):
                        solver.step(state, out, model.control(), None, 1.0 / 60.0)
                    if patch is formed:
                        self.assertEqual(kept, [0] + [1] * 7)
                    runs.append(out.joint_qd.numpy())
                kept_part = np.abs(runs[0] - runs[1]).max()
                nudge_part = np.abs(runs[2] - runs[1]).max()
                self.assertGreater(nudge_part, 0.0)
                self.assertLessEqual(kept_part, 4.0 * nudge_part)

    def test_kernels_follow_the_trees_counts(self):
        """The test and the step are built at the coordinate counts the eligible trees' joints hold (their light laws
        to the widest): a pile ragdoll's at 3 (its balls) and 6 (its free root), a revolute chain's at 1."""
        scenes = (
            ("ragdoll", _ragdoll, (3, 6)),
            ("chain", lambda d: _arm(d, 32, 1.0)[0], (1,)),
        )
        for device in _devices():
            for name, build, counts in scenes:
                with self.subTest(device=device, scene=name):
                    step = SolverFeatherPGS(build(device), pgs_iterations=2, substeps=8).factor.variational
                    self.assertEqual(step.counts, counts)
                    key = "_".join(str(count) for count in counts)
                    for s in step.steps:
                        for kernel in (s.test, s.step):
                            if kernel is not None:
                                self.assertTrue(kernel.key.endswith(f"_{key}"), kernel.key)

    def test_lane_schedule_is_the_serial_one(self):
        """On CUDA a tree up to a warp's joints takes the lane schedule (a lane a joint), the serial schedule's
        arithmetic: with fused multiply-adds off the two step the spinning pile ragdoll, eight ragdolls (several trees a
        warp, some resting, the spinning ones' factors kept), the seven-link arm, a 32-link chain and the arm's stalled
        substep (the lane tree retried by the serial kernel) bit for bit, their switches equal in every substep."""
        if not wp.is_cuda_available():
            self.skipTest("the lane schedule runs on CUDA")
        test = variational.VariationalStep.test

        def recorded(step, *args):
            test(step, *args)
            switches[id(step)].append([int(x) for s in step.schedules for x in s.switch.latched.numpy()])

        def ragdoll(device):
            model = _ragdoll(device)
            return model, _spinning(model, 102.0)

        def ragdolls(device):
            # Several trees a warp, the resting ones off and the spinning ones on (kept after a call's first substep).
            model = _ragdoll(device, 8)
            return model, _spinning(model, np.array((100.0, 0.0, 101.0, 102.0, 0.0, 103.0, 0.0, 104.0)))

        fused = wp.get_module_options(variational).get("fuse_fp", True)
        wp.set_module_options({"fuse_fp": False}, variational)
        try:
            scenes = (
                ("ragdoll", ragdoll, 20, 8, 1.0 / 60.0),
                ("ragdolls", ragdolls, 20, 8, 1.0 / 60.0),
                ("arm", _arm, 20, 8, 1.0 / 60.0),
                ("chain", lambda d: _arm(d, 32, 1.0), 20, 8, 1.0 / 60.0),
                ("stall", _stalled, 1, 1, 1.0 / 240.0),
            )
            for name, build, calls, substeps, frame in scenes:
                with self.subTest(scene=name):
                    runs, switches = [], {}
                    for lanes in (variational.LANES, 0):
                        model, state = build("cuda:0")
                        with mock.patch.object(variational, "LANES", lanes):
                            solver = SolverFeatherPGS(model, pgs_iterations=2, substeps=substeps)
                        step = solver.factor.variational
                        self.assertEqual(step.schedules[0].lanes > 1, lanes > 0)
                        switches[id(step)] = []
                        out, control = model.state(), model.control()
                        with mock.patch.object(variational.VariationalStep, "test", recorded):
                            for _ in range(calls):
                                solver.step(state, out, control, None, frame)
                                state, out = out, state
                        self.assertGreater(int(step.work.iterations.numpy()[0]), 0)
                        if name == "stall" and lanes:
                            self.assertEqual(int(step.on_counts.numpy()[-1]), 1)
                        runs.append((state.joint_q.numpy(), state.joint_qd.numpy(), state.body_qd.numpy()))
                    self.assertEqual(*switches.values())
                    for laned, serial in zip(*runs, strict=True):
                        np.testing.assert_array_equal(laned, serial)
        finally:
            wp.set_module_options({"fuse_fp": fused}, variational)


if __name__ == "__main__":
    unittest.main()
