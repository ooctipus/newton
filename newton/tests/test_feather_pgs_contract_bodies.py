# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The laws of trees and free bodies under SolverFeatherPGS, on its public API.

A free base's momentum against the exported forces, and the gyroscopic update of free bodies. A contract module:
:mod:`newton.tests.test_feather_pgs_contract_lint` keeps it on the public API.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverFeatherPGS, SolverFeatherstone
from newton.tests.unittest_utils import add_function_test, get_test_devices

# ---------------------------------------------------------------------------------------------------------------------
# free base momentum
#
# Momentum conservation for a rotating floating-base articulation.
#
# FeatherPGS solves the free base in a world-aligned frame centred on a material point of the root
# body. Three things have to agree about that point, and they did not:
#
# * the root link's linear inertial wrench was zeroed, discarding the term that carries the
#   reference point as the body rotates;
# * the free-base linear coordinate was integrated without its ``omega x v`` transport term;
# * the public-to-internal shift moved the coordinate to the root body's *origin* while the frame
#   sits on the root body's *centre of mass*.
#
# Each partially compensated the others, so any one of them in isolation looked defensible. Together
# they made every rotating multi-link articulation create linear momentum from nothing — and also
# every *tumbling* single free body whose centre of mass is offset from the body origin, because the
# shift's step-to-step cancellation only survives while the angular velocity is constant.
#
# With no gravity, no contacts and no external wrench, the centre-of-mass velocity of a free
# articulation is exactly constant, so any measured drift is spurious. :class:`SolverFeatherstone`
# solves the same dynamics without those three deviations and is used here as the reference.
# ---------------------------------------------------------------------------------------------------------------------

DT = 1.0 / 200.0
STEPS = 60
# Spin about x, transverse to the stack axis, so the composite COM offset is swept through the
# rotation. A spin parallel to the offset cannot excite the term at all.
OMEGA = (20.0, 0.0, 0.0)
LINK_MASS = 1.0
LINK_HALF = 0.10  # half the stack spacing; the composite COM sits this far above the root COM


def _link_inertia(mass, radius=0.05, height=0.20):
    """Solid-cylinder inertia tensor about the link's own centre of mass."""
    i_xy = mass * (3.0 * radius**2 + height**2) / 12.0
    i_z = 0.5 * mass * radius**2
    return wp.mat33(i_xy, 0.0, 0.0, 0.0, i_xy, 0.0, 0.0, 0.0, i_z)


def _build_welded_pair(device, root_com_z=0.0):
    """Two links welded by a fixed joint: composite COM sits ``LINK_HALF`` above the root COM.

    ``root_com_z`` offsets the root link's own centre of mass from its origin, which is the case
    every real robot link has and no bare primitive does.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=LINK_MASS,
        com=wp.vec3(0.0, 0.0, root_com_z),
        inertia=_link_inertia(LINK_MASS),
    )
    upper = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF), wp.quat_identity()),
        mass=LINK_MASS,
        com=wp.vec3(0.0, 0.0, 0.0),
        inertia=_link_inertia(LINK_MASS),
    )
    free = builder.add_joint_free(parent=-1, child=root)
    weld = builder.add_joint_fixed(
        parent=root,
        child=upper,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([free, weld])
    return builder.finalize(device=device)


def _build_equivalent_single(device):
    """One link carrying the welded pair's composite mass properties.

    Same total mass, same centre-of-mass offset from the body origin and same inertia about that
    centre of mass as :func:`_build_welded_pair`, so the two models are the same physical object.
    """
    total = 2.0 * LINK_MASS
    single = _link_inertia(LINK_MASS)
    i_xy = 2.0 * (single[0, 0] + LINK_MASS * LINK_HALF**2)
    i_z = 2.0 * single[2, 2]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=total,
        com=wp.vec3(0.0, 0.0, LINK_HALF),
        inertia=wp.mat33(i_xy, 0.0, 0.0, 0.0, i_xy, 0.0, 0.0, 0.0, i_z),
    )
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _build_serial_chain(device, depth=2):
    """Free root followed by ``depth`` revolute links in series, axes transverse to the spin."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    prev = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=LINK_MASS,
        com=wp.vec3(0.0, 0.0, 0.0),
        inertia=_link_inertia(LINK_MASS),
    )
    joints = [builder.add_joint_free(parent=-1, child=prev)]
    for level in range(depth):
        link = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF * (level + 1)), wp.quat_identity()),
            mass=LINK_MASS,
            com=wp.vec3(0.0, 0.0, 0.0),
            inertia=_link_inertia(LINK_MASS),
        )
        joints.append(
            builder.add_joint_revolute(
                parent=prev,
                child=link,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, 2.0 * LINK_HALF), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
            )
        )
        prev = link
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def _build_single_offset_com_tumbling(device):
    """One free link with a triaxial inertia and a centre of mass offset from its origin.

    Distinct principal moments let a non-principal spin tumble, so the angular velocity changes
    within every step. The public-to-internal shift's residual is ``(w_out - w_in) x com_offset``
    per step: it needs both the tumble and the offset to be nonzero, which is why bodies spun about
    a principal axis (and every zero-offset primitive) cannot see it. The offset magnitude matches
    a humanoid pelvis.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        mass=2.0 * LINK_MASS,
        com=wp.vec3(0.0, 0.0, -0.076),
        inertia=wp.mat33(0.04, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.06),
    )
    joint = builder.add_joint_free(parent=-1, child=body)
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _com_velocity(model, state):
    """Centre-of-mass velocity of the whole articulation [m/s]."""
    mass = model.body_mass.numpy().astype(np.float64)
    body_qd = state.body_qd.numpy().astype(np.float64).reshape(-1, 6)
    return (mass[:, None] * body_qd[:, :3]).sum(axis=0) / mass.sum()


def _spin_free_articulation(model, omega=OMEGA):
    """Spin the articulation with its composite centre of mass at rest, then step.

    Returns the largest centre-of-mass velocity drift [m/s] seen over the run.
    """
    state_0, state_1 = model.state(), model.state()

    # The free joint's linear coordinate is the ROOT body's COM velocity, which for a multi-link
    # articulation is not the composite COM. Give it the orbital velocity that leaves the composite
    # COM at rest, so both models start from the same physical state.
    body_q = state_0.body_q.numpy().astype(np.float64).reshape(-1, 7)
    mass = model.body_mass.numpy().astype(np.float64)
    com_local = model.body_com.numpy().astype(np.float64).reshape(-1, 3)
    com_world = body_q[:, :3] + com_local  # identity orientation at build time
    composite = (mass[:, None] * com_world).sum(axis=0) / mass.sum()
    root_com = com_world[0]

    joint_qd = state_0.joint_qd.numpy()
    joint_qd[0:3] = np.cross(np.array(omega), root_com - composite)
    joint_qd[3:6] = omega
    state_0.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    solver = SolverFeatherPGS(model, angular_damping=0.0)
    control = model.control()
    reference = _com_velocity(model, state_0)
    worst = 0.0
    for _ in range(STEPS):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
        worst = max(worst, float(np.linalg.norm(_com_velocity(model, state_0) - reference)))
    return worst


class TestFeatherPgsFreeBaseMomentum(unittest.TestCase):
    """Free articulations must not create linear momentum while they rotate."""

    def test_single_link_conserves_com_velocity(self):
        """A lone rotating free body in free fall holds its centre-of-mass velocity.

        With no gravity the public-to-internal shift cancels step to step, so this case passes even
        on the defective formulation; it pins the baseline, not the fix. The gravity variant below
        is the discriminating single-body case.
        """
        model = _build_equivalent_single(wp.get_device())
        self.assertLess(_spin_free_articulation(model), 1e-6)

    def test_single_link_offset_com_tumbling(self):
        """A lone tumbling free body with an offset centre of mass conserves its COM velocity.

        Tumbling changes the angular velocity within each step, so the public-to-internal shift's
        reference-point error stops cancelling step to step: on the defective formulation this body
        drifts at ~0.5 m/s within the run, versus ~1e-7 here, on every route. This is the
        single-body case the fix corrects — every
        real robot root link has an offset centre of mass; it fails without the fix.
        """
        model = _build_single_offset_com_tumbling(wp.get_device())
        self.assertLess(_spin_free_articulation(model, omega=(20.0, 0.5, 0.0)), 1e-3)

    def test_welded_pair_conserves_com_velocity(self):
        """A welded two-link articulation holds it to the integrator's own accuracy.

        The pair is the same physical object as the single link above -- same mass, centre of mass
        and inertia -- but its composite centre of mass sits away from the frame origin, so it
        exercises the reference-point bias. As one rigid body it drifts ~1e-6 m/s over this run; as a
        tree of two links ~0.20 m/s with the per-link frame correction and ~1.64 m/s without it; the
        bound sits between the last two.
        """
        model = _build_welded_pair(wp.get_device())
        self.assertLess(_spin_free_articulation(model), 0.5)

    def test_welded_pair_holds_com_velocity_as_one_body(self):
        """A welded pair is one rigid body: at either step it holds its centre-of-mass velocity to the offset single
        link's bound.

        The pair is the single link above with its centre of mass away from its root's frame, as the tumbling link's
        is: its drift is float32 rounding of the root's public velocity (~1e-6 m/s), not a truncation error in dt (a
        tree of two links drifts ~0.2 m/s at dt 1/200 and ~0.1 m/s at 1/400).
        """
        global DT  # noqa: PLW0603 - the step size is the quantity under test
        original = DT
        try:
            for dt in (1.0 / 200.0, 1.0 / 400.0):
                DT = dt
                self.assertLess(_spin_free_articulation(_build_welded_pair(wp.get_device())), 1e-3)
        finally:
            DT = original

    def test_offset_root_com_conserves_com_velocity(self):
        """A root link whose own COM is offset from its origin conserves momentum too.

        This exercises the public-to-internal free-base shift, which is an identity only when the
        frame origin and the coordinate refer to the same point. It is a no-op for a bare primitive
        and the dominant error term for a real robot link.
        """
        model = _build_welded_pair(wp.get_device(), root_com_z=-0.076)
        self.assertLess(_spin_free_articulation(model), 0.5)

    def test_matches_featherstone_reference(self):
        """FeatherPGS tracks the chain's true motion at least as closely as SolverFeatherstone at the same step.

        Featherstone solves the same dynamics without FeatherPGS's frame re-centring machinery, so it is an
        independent reference; at 1/64 of the step it is the converged motion. A depth-2 serial chain is the
        shallowest case that distinguishes a correct free-base bias from one that merely looks right on a welded pair.
        Spun at 20 rad/s its explicit step loses 5% of the energy in 20 steps, so the chain takes the energy-keeping
        step, which must land no farther from the converged motion than Featherstone's explicit step does.
        """
        model = _build_serial_chain(wp.get_device(), depth=2)
        trajectories = []
        for solver_cls, substeps in ((SolverFeatherstone, 64), (SolverFeatherstone, 1), (SolverFeatherPGS, 1)):
            state_0, state_1 = model.state(), model.state()
            joint_qd = state_0.joint_qd.numpy()
            joint_qd[3:6] = OMEGA
            state_0.joint_qd.assign(joint_qd)
            newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
            solver = solver_cls(model, angular_damping=0.0)
            control = model.control()
            for _ in range(20 * substeps):
                solver.step(state_0, state_1, control, None, DT / substeps)
                state_0, state_1 = state_1, state_0
            trajectories.append(state_0.body_qd.numpy().astype(np.float64).copy())
        reference, explicit, feather_pgs = trajectories
        explicit_error = float(np.abs(explicit - reference).max())
        self.assertLessEqual(float(np.abs(feather_pgs - reference).max()), explicit_error)


# ---------------------------------------------------------------------------------------------------------------------
# gyroscopic
#
# Free rigid bodies must not gain energy from their gyroscopic bias.
# ---------------------------------------------------------------------------------------------------------------------


def _body_omega(state, body=0):
    q = wp.quat(*state.body_q.numpy()[body, 3:])
    omega = wp.vec3(*state.body_qd.numpy()[body, 3:])
    return np.asarray(wp.quat_rotate_inv(q, omega), dtype=np.float64)


def _model(device, inertia, omega, *, armature=0.0, mass=1.0):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.add_body(mass=mass, inertia=wp.mat33(inertia), com=wp.vec3(0.03, -0.02, 0.01))
    model = builder.finalize(device=device)
    model.joint_armature.fill_(armature)
    state, output = model.state(), model.state()
    state.joint_qd.assign(np.array([0.1, 0.2, 0.3, *omega], dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state, output


def test_free_spin_energy(test, device):
    inertia = np.diag([0.001, 0.02, 0.0205])
    model, state, output = _model(device, inertia, (100.0, 20.0, 50.0))
    solver = newton.solvers.SolverFeatherPGS(model, angular_damping=0.0)
    control = model.control()
    omega = _body_omega(state)
    energy = 0.5 * omega @ inertia @ omega
    momentum = np.linalg.norm(inertia @ omega)
    for step in range(1000):
        solver.step(state, output, control, None, 1.0 / 240.0)
        state, output = output, state
        omega = _body_omega(state)
        observed = 0.5 * omega @ inertia @ omega
        test.assertTrue(np.isfinite(observed), f"nonfinite energy at step {step}")
        test.assertAlmostEqual(observed / energy, 1.0, delta=1.0e-3, msg=f"step {step}")
    test.assertAlmostEqual(np.linalg.norm(inertia @ omega) / momentum, 1.0, delta=1.0e-3)
    np.testing.assert_allclose(state.body_qd.numpy()[0, :3], [0.1, 0.2, 0.3], atol=2.0e-4)


def test_principal_axis_torque(test, device):
    inertia = np.diag([0.04, 0.02, 0.05])
    for armature in (0.0, 0.03):
        model, state, output = _model(device, inertia, (0.0, 0.0, 2.0), armature=armature)
        solver = newton.solvers.SolverFeatherPGS(model, angular_damping=0.0)
        control = model.control()
        torque = 0.1
        dt = 1.0 / 240.0
        for _ in range(120):
            state.body_f.assign(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, torque]], dtype=np.float32))
            solver.step(state, output, control, None, dt)
            state, output = output, state
        expected = 2.0 + 120 * dt * torque / (inertia[2, 2] + armature)
        test.assertAlmostEqual(float(state.body_qd.numpy()[0, 5]), expected, delta=1.0e-4)


def test_rotated_inertia_and_armature(test, device):
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
    basis = np.asarray(wp.quat_to_matrix(rotation), dtype=np.float64).reshape(3, 3)
    local_basis = np.asarray(wp.quat_to_matrix(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.4))).reshape(3, 3)
    for scale, armature in ((1.0e-5, 0.0), (1.0, 0.003), (1.0e5, 0.0)):
        inertia = scale * local_basis @ np.diag([0.001, 0.02, 0.0205]) @ local_basis.T
        omega = basis @ local_basis @ np.array([20.0, 4.0, 10.0])
        model, state, output = _model(device, inertia, omega, mass=scale)
        rotor = armature * np.array([1.0, 2.0, 3.0])
        model.joint_armature.assign(np.array([0.0, 0.0, 0.0, *rotor], dtype=np.float32))
        q = state.joint_q.numpy()
        q[3:7] = np.asarray(rotation)
        state.joint_q.assign(q)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = newton.solvers.SolverFeatherPGS(model, angular_damping=0.0)
        control = model.control()
        w = _body_omega(state)
        initial = w @ inertia @ w + np.dot(rotor, omega * omega)
        for _ in range(200):
            solver.step(state, output, control, None, 1.0 / 240.0)
            state, output = output, state
        w = _body_omega(state)
        omega = state.body_qd.numpy()[0, 3:].astype(np.float64)
        final = w @ inertia @ w + np.dot(rotor, omega * omega)
        test.assertAlmostEqual(final / initial, 1.0, delta=1.0e-3, msg=f"scale={scale}, armature={armature}")


def test_gyro_precession_converges(test, device):
    inertia = np.diag([0.001, 0.02, 0.0205])
    inverse = np.linalg.inv(inertia)
    initial = np.array([20.0, 4.0, 10.0])
    duration = 0.2

    def derivative(omega):
        return inverse @ np.cross(inertia @ omega, omega)

    # Independent double-precision Euler-equation reference in the body frame.
    reference = initial.copy()
    h = duration / 4096
    for _ in range(4096):
        k1 = derivative(reference)
        k2 = derivative(reference + 0.5 * h * k1)
        k3 = derivative(reference + 0.5 * h * k2)
        k4 = derivative(reference + h * k3)
        reference += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    errors = []
    for steps in (48, 96):
        model, state, output = _model(device, inertia, initial)
        solver = newton.solvers.SolverFeatherPGS(model, angular_damping=0.0)
        control = model.control()
        for _ in range(steps):
            solver.step(state, output, control, None, duration / steps)
            state, output = output, state
        errors.append(np.linalg.norm(_body_omega(state) - reference))
    test.assertLess(errors[0], 0.1)
    test.assertLess(errors[1], 0.35 * errors[0])


def _mixed_scene(device, *, arm, totes):
    """Build two worlds with free bodies on both sides of a 19-DOF articulation."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    if totes:
        template.add_body(
            xform=wp.transform(wp.vec3(-0.5, 0.0, 0.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(np.diag([0.001, 0.02, 0.0205])),
            com=wp.vec3(0.03, -0.02, 0.01),
        )
    if arm:
        joints = []
        parent = -1
        for _ in range(19):
            body = template.add_link(mass=0.5, inertia=wp.mat33(np.eye(3) * 0.02))
            joints.append(
                template.add_joint_revolute(
                    parent,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.1, 0.0, 0.0), wp.quat_identity()),
                    axis=newton.Axis.Z,
                    target_ke=40.0,
                    target_kd=4.0,
                    armature=0.01,
                )
            )
            parent = body
        template.add_articulation(joints)
    if totes:
        template.add_body(
            xform=wp.transform(wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()),
            mass=2.0,
            inertia=wp.mat33(np.diag([0.04, 0.002, 0.041])),
            com=wp.vec3(-0.02, 0.01, 0.04),
        )
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(template, 2, spacing=(3.0, 0.0, 0.0))
    model = builder.finalize(device=device)
    state, output = model.state(), model.state()
    velocity = state.joint_qd.numpy()
    free_joints = np.flatnonzero(model.joint_type.numpy() == newton.JointType.FREE)
    for i, joint in enumerate(free_joints):
        start = int(model.joint_qd_start.numpy()[joint])
        velocity[start + 3 : start + 6] = (100.0, 20.0, 50.0) if i % 2 == 0 else (20.0, 100.0, 50.0)
    state.joint_qd.assign(velocity)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    control.joint_target_q.fill_(0.1)
    # None of these scenes has a constraint row.
    solver = newton.solvers.SolverFeatherPGS(model, angular_damping=0.0)
    return model, solver, control, [state, output]


def _route(solver):
    """Return the route-deciding entries of a solver's path selection."""
    selection = solver.get_path_selection()
    sweep = selection["routes"]["sweep"]
    return selection["cached_prediction"], selection["sparse_mass_matrix"], sweep["route"], sweep["tiers"]


def test_mixed_arm_and_spinning_bodies(test, device):
    """Preserve isolated arm and rotor dynamics with mixed response sizes and graph replay."""
    executions = ("eager", "graph") if wp.get_device(device).is_cuda else ("eager",)
    for execution in executions:
        with test.subTest(execution=execution):
            scenes = [
                _mixed_scene(device, arm=True, totes=True),
                _mixed_scene(device, arm=True, totes=False),
                _mixed_scene(device, arm=False, totes=True),
            ]
            # The comparisons below hold within one route. The spin is not chaotic, but world
            # angular velocity w = R I^-1 R^T L with I_min = 0.001 kg*m^2 turns a one-ulp
            # orientation difference into 2e-4 rad/s within seven steps.
            routes = [_route(scene[1]) for scene in scenes]
            test.assertEqual(routes, [routes[0]] * len(routes), "scenes compared across routes")
            test.assertEqual(routes[0][0], "tree")
            test.assertIsNone(routes[0][3])
            model, _, _, states = scenes[0]
            free_bodies = (0, 20, 21, 41)
            inertias = model.body_inertia.numpy().astype(np.float64)

            def energies(state, free_bodies=free_bodies, inertias=inertias):
                """Measure each free body's rotational energy in its inertia frame."""
                values = []
                for body in free_bodies:
                    omega = _body_omega(state, body)
                    values.append(omega @ inertias[body] @ omega)
                return np.asarray(values)

            initial_energy = energies(states[0])

            def step(scenes=scenes):
                """Advance the mixed scene and its independent controls together."""
                for _, scene_solver, control, pair in scenes:
                    scene_solver.step(pair[0], pair[1], control, None, 1.0 / 240.0)
                    pair[0], pair[1] = pair[1], pair[0]

            # Compile and initialize the same layouts before capture.
            step()
            graph = None
            if execution == "graph":
                with wp.ScopedCapture(device=device) as capture:
                    step()
                    step()
                graph = capture.graph
            for _ in range(100):
                if graph is None:
                    step()
                    step()
                else:
                    wp.capture_launch(graph)
                current = scenes[0][3][0]
                np.testing.assert_allclose(energies(current) / initial_energy, 1.0, atol=1.0e-3, rtol=0.0)
                for field in ("body_q", "body_qd"):
                    width = 7 if field == "body_q" else 6
                    mixed = getattr(current, field).numpy().reshape(2, 21, width)
                    arm = getattr(scenes[1][3][0], field).numpy().reshape(2, 19, width)
                    totes = getattr(scenes[2][3][0], field).numpy().reshape(2, 2, width)
                    np.testing.assert_allclose(mixed[:, 1:20], arm, atol=3.0e-5, rtol=1.0e-6)
                    np.testing.assert_allclose(mixed[:, [0, 20]], totes, atol=3.0e-5, rtol=1.0e-6)
            test.assertGreater(float(np.abs(scenes[1][3][0].joint_q.numpy()).max()), 0.01)


class TestFeatherPGSGyroscopic(unittest.TestCase):
    """The free roots' gyroscopic update, on every test device."""


for _device in get_test_devices():
    add_function_test(
        TestFeatherPGSGyroscopic,
        "test_mixed_arm_and_spinning_bodies",
        test_mixed_arm_and_spinning_bodies,
        devices=[_device],
    )
    add_function_test(TestFeatherPGSGyroscopic, "test_free_spin_energy", test_free_spin_energy, devices=[_device])
    add_function_test(
        TestFeatherPGSGyroscopic, "test_principal_axis_torque", test_principal_axis_torque, devices=[_device]
    )
    add_function_test(
        TestFeatherPGSGyroscopic,
        "test_rotated_inertia_and_armature",
        test_rotated_inertia_and_armature,
        devices=[_device],
    )
    add_function_test(
        TestFeatherPGSGyroscopic, "test_gyro_precession_converges", test_gyro_precession_converges, devices=[_device]
    )


# ---------------------------------------------------------------------------------------------------------------------
# gravity compensation
#
# A body's weight is ``(1 - c) m g`` under its gravity compensation fraction ``c`` (``body_gravity_compensation``),
# and its inertia is unchanged: the body moves as if a force ``-c m g`` held it at its center of mass. Each scene
# below is one tree class of the solver: a free body, a serial arm, and a fixed root over one-coordinate leaves (a
# slide and a turn, each with a welded body).
# ---------------------------------------------------------------------------------------------------------------------

GRAVITY = -9.81
COMPENSATION_DT = 1.0 / 240.0


def _compensated_scene(device, kind, fractions):
    """Two worlds of one tree class under gravity, a world's body ``i`` compensated by
    ``fractions[i % len(fractions)]``."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, GRAVITY))
    SolverFeatherPGS.register_custom_attributes(template)
    count = [0]

    def attributes():
        fraction = fractions[count[0] % len(fractions)]
        count[0] += 1
        return {"body_gravity_compensation": fraction}

    inertia = wp.mat33(np.diag([0.004, 0.006, 0.005]))
    if kind == "free":
        template.add_body(mass=1.5, inertia=inertia, com=wp.vec3(0.03, -0.02, 0.01), custom_attributes=attributes())
    elif kind == "arm":
        joints = []
        parent = -1
        for index in range(5):
            body = template.add_link(
                mass=0.4 + 0.2 * index, inertia=inertia, com=wp.vec3(0.05, 0.01, -0.02), custom_attributes=attributes()
            )
            joints.append(
                template.add_joint_revolute(
                    parent,
                    body,
                    parent_xform=wp.transform(wp.vec3(0.12, 0.0, 0.0), wp.quat_identity()),
                    axis=(newton.Axis.Y, newton.Axis.X, newton.Axis.Z)[index % 3],
                    armature=0.01,
                )
            )
            parent = body
        template.add_articulation(joints)
    else:
        tilt = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 0.5, 0.0)), 0.3)
        root = template.add_link(mass=2.0, inertia=inertia, custom_attributes=attributes())
        joints = [template.add_joint_fixed(-1, root, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), tilt))]
        for index, add_joint in enumerate((template.add_joint_prismatic, template.add_joint_revolute)):
            leaf = template.add_link(
                mass=0.3, inertia=inertia, com=wp.vec3(0.04, 0.0, 0.02), custom_attributes=attributes()
            )
            joints.append(
                add_joint(
                    root,
                    leaf,
                    parent_xform=wp.transform(wp.vec3(0.1 * index, 0.05, 0.0), wp.quat_identity()),
                    axis=(newton.Axis.Z, newton.Axis.Y)[index],
                    armature=0.002,
                )
            )
            weld = template.add_link(
                mass=0.2, inertia=inertia, com=wp.vec3(-0.01, 0.03, 0.0), custom_attributes=attributes()
            )
            joints.append(
                template.add_joint_fixed(
                    leaf, weld, parent_xform=wp.transform(wp.vec3(0.06, 0.0, 0.0), wp.quat_identity())
                )
            )
        template.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, GRAVITY))
    SolverFeatherPGS.register_custom_attributes(builder)
    builder.replicate(template, 2, spacing=(2.0, 0.0, 0.0))
    model = builder.finalize(device=device)
    return model


def _run(model, steps, *, hold=None):
    """Step a contact-free model from rest; ``hold`` is the force [N] along z held at each body's center of mass."""
    solver = SolverFeatherPGS(model, angular_damping=0.0)
    state, output, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    wrench = None
    if hold is not None:
        wrench = np.zeros((model.body_count, 6), dtype=np.float32)
        wrench[:, 2] = hold
    for _ in range(steps):
        if wrench is not None:
            state.body_f.assign(wrench)
        solver.step(state, output, control, None, COMPENSATION_DT)
        state, output = output, state
    return state


def test_gravity_compensation_weightless(test, device):
    """A fully compensated tree at rest stays at rest, in every tree class."""
    for kind in ("free", "arm", "leaves"):
        with test.subTest(kind=kind):
            model = _compensated_scene(device, kind, (1.0,))
            start = model.state()
            state = _run(model, 20)
            np.testing.assert_array_equal(state.joint_qd.numpy(), 0.0)
            np.testing.assert_array_equal(state.joint_q.numpy(), start.joint_q.numpy())


def test_gravity_compensation_free_fall(test, device):
    """A free body falls at ``(1 - c) g``, and a notified write to the fraction acts from the next step."""
    model = _compensated_scene(device, "free", (0.25,))
    np.testing.assert_array_equal(model.body_gravity_compensation.numpy(), np.float32(0.25))
    model.body_gravity_compensation.assign(np.array([0.25, 0.0], dtype=np.float32))
    steps = 30
    state = _run(model, steps)
    velocity = state.joint_qd.numpy().reshape(2, 6)[:, 2]
    expected = np.array([0.75, 1.0]) * GRAVITY * steps * COMPENSATION_DT
    np.testing.assert_allclose(velocity, expected, rtol=1.0e-5)
    solver = SolverFeatherPGS(model, angular_damping=0.0)
    output, control = model.state(), model.control()
    solver.step(state, output, control, None, COMPENSATION_DT)
    state, output = output, state
    velocity = velocity + expected / steps
    np.testing.assert_allclose(state.joint_qd.numpy().reshape(2, 6)[:, 2], velocity, rtol=1.0e-5)
    model.body_gravity_compensation.fill_(1.0)
    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    solver.step(state, output, control, None, COMPENSATION_DT)
    np.testing.assert_allclose(output.joint_qd.numpy().reshape(2, 6)[:, 2], velocity, rtol=1.0e-6)
    model.body_gravity_compensation.fill_(0.0)
    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    solver.step(output, state, control, None, COMPENSATION_DT)
    np.testing.assert_allclose(
        state.joint_qd.numpy().reshape(2, 6)[:, 2], velocity + GRAVITY * COMPENSATION_DT, rtol=1.0e-5
    )


def test_gravity_compensation_is_a_held_weight(test, device):
    """Compensation ``c`` moves a tree as the force ``-c m g`` at each body's center of mass does."""
    fractions = (0.3, 1.0, 0.0, 0.65)
    for kind in ("free", "arm", "leaves"):
        with test.subTest(kind=kind):
            compensated = _compensated_scene(device, kind, fractions)
            plain = _compensated_scene(device, kind, (0.0,))
            fraction = compensated.body_gravity_compensation.numpy()
            np.testing.assert_array_equal(
                fraction.reshape(2, -1), np.resize(np.float32(fractions), fraction.shape[0] // 2)[None].repeat(2, 0)
            )
            hold = -fraction * plain.body_mass.numpy() * GRAVITY
            a = _run(compensated, 60)
            b = _run(plain, 60, hold=hold)
            free = _run(plain, 60)
            for field in ("joint_q", "joint_qd"):
                value = getattr(a, field).numpy()
                np.testing.assert_allclose(value, getattr(b, field).numpy(), rtol=2.0e-4, atol=2.0e-5)
            # The fractions change the motion: the comparison above is not between two trees at rest.
            test.assertGreater(float(np.abs(a.joint_qd.numpy() - free.joint_qd.numpy()).max()), 0.05)


# ---------------------------------------------------------------------------------------------------------------------
# gravity a world
#
# ``Model.gravity`` holds a vector a world and the global world's last: a body feels its own world's, a body of the
# global world (``body_world == -1``) the last, as SolverFeatherstone reads it. The scenes are the compensation
# tests' three trees with no compensation, each a held tree group; the one-coordinate class has its own test
# (``test_feather_pgs_coordinate_trees``).
# ---------------------------------------------------------------------------------------------------------------------

OTHER_GRAVITY = (1.5, -2.0, -3.0)


def _worlds(model, state, field):
    """A state field of a two-world scene, a row a world."""
    return getattr(state, field).numpy().reshape(2, -1)


def test_gravity_is_each_worlds_own(test, device):
    """A world under another gravity moves as it does where every world has that gravity, bit for bit, and the
    world beside it as where none has: in every tree class."""
    for kind in ("free", "arm", "leaves"):
        with test.subTest(kind=kind):
            plain = _compensated_scene(device, kind, (0.0,))
            other = _compensated_scene(device, kind, (0.0,))
            other.set_gravity(OTHER_GRAVITY)
            mixed = _compensated_scene(device, kind, (0.0,))
            mixed.set_gravity(OTHER_GRAVITY, world=1)
            np.testing.assert_array_equal(mixed.gravity.numpy()[:2], np.float32([(0.0, 0.0, GRAVITY), OTHER_GRAVITY]))
            a, b, m = _run(plain, 20), _run(other, 20), _run(mixed, 20)
            for field in ("joint_q", "joint_qd", "body_q", "body_qd"):
                np.testing.assert_array_equal(_worlds(mixed, m, field)[0], _worlds(plain, a, field)[0])
                np.testing.assert_array_equal(_worlds(mixed, m, field)[1], _worlds(other, b, field)[1])
            # The two gravities move the tree apart: the equalities above are not between two trees at rest.
            test.assertGreater(float(np.abs(_worlds(plain, a, "joint_qd") - _worlds(other, b, "joint_qd")).max()), 0.05)


def test_gravity_write_reaches_its_world_on_the_next_step(test, device):
    """A notified write to one world's gravity repairs that world's cached dynamics alone and acts on its next step;
    the world beside it steps bit for bit as without the write."""
    flags = newton.ModelFlags.MODEL_PROPERTIES
    for kind in ("free", "arm", "leaves"):
        with test.subTest(kind=kind):
            states = []
            for write in (False, True):
                model = _compensated_scene(device, kind, (0.0,))
                solver = SolverFeatherPGS(model, angular_damping=0.0)
                state, output, control = model.state(), model.state(), model.control()
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
                for step in range(10):
                    if step == 5:
                        before = state.joint_qd.numpy().reshape(2, -1).copy()
                        if write:
                            model.set_gravity(OTHER_GRAVITY, world=1)
                            solver.notify_model_changed(flags)
                            # The cached dynamics of the written world are stale, the other world's stand.
                            valid = solver.factor.fk_id_cache_valid.numpy().copy()
                            world = solver.forest.articulation_world
                            test.assertTrue(np.all(valid[world == 0] == 1))
                            test.assertTrue(np.all(valid[world == 1] == 0))
                            # A notification that changes no world's gravity invalidates none.
                            solver.factor.fk_id_cache_valid.fill_(1)
                            solver.notify_model_changed(flags)
                            test.assertTrue(np.all(solver.factor.fk_id_cache_valid.numpy() == 1))
                            solver.factor.fk_id_cache_valid.assign(valid)
                    solver.step(state, output, control, None, COMPENSATION_DT)
                    state, output = output, state
                    if step == 5:
                        after = state.joint_qd.numpy().reshape(2, -1).copy()
                states.append((state, before, after))
            (plain, _, plain_after), (written, before, after) = states
            for field in ("joint_q", "joint_qd", "body_q", "body_qd"):
                np.testing.assert_array_equal(_worlds(model, written, field)[0], _worlds(model, plain, field)[0])
            # The step after the write differs in the written world.
            test.assertGreater(float(np.abs(after[1] - plain_after[1]).max()), 1.0e-3)
            if kind == "free":
                # A free body's velocity gains the new gravity times the step on that step.
                expected = np.float64(OTHER_GRAVITY) * COMPENSATION_DT
                np.testing.assert_allclose(after[1][:3] - before[1][:3], expected, rtol=1.0e-4, atol=1.0e-7)


def test_gravity_of_the_global_world(test, device):
    """A body outside every world feels the global world's gravity, the last entry, as SolverFeatherstone has it."""
    template = newton.ModelBuilder(gravity=(0.0, 0.0, GRAVITY))
    template.add_body(mass=1.5, inertia=wp.mat33(np.diag([0.004, 0.006, 0.005])))
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, GRAVITY))
    builder.replicate(template, 2, spacing=(2.0, 0.0, 0.0))
    builder.add_body(
        mass=1.0, inertia=wp.mat33(np.diag([0.004, 0.006, 0.005])), xform=wp.transform(wp.vec3(0.0, 3.0, 0.0))
    )
    model = builder.finalize(device=device)
    np.testing.assert_array_equal(model.body_world.numpy(), [0, 1, -1])
    model.set_gravity(OTHER_GRAVITY, world=-1)
    model.set_gravity((0.0, 0.0, 0.0), world=1)
    steps = 20
    velocities = []
    for solver_cls in (SolverFeatherPGS, SolverFeatherstone):
        solver = solver_cls(model, angular_damping=0.0)
        state, output, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        for _ in range(steps):
            solver.step(state, output, control, None, COMPENSATION_DT)
            state, output = output, state
        velocities.append(state.joint_qd.numpy().reshape(3, 6)[:, :3].astype(np.float64))
    expected = np.float64([(0.0, 0.0, GRAVITY), (0.0, 0.0, 0.0), OTHER_GRAVITY]) * steps * COMPENSATION_DT
    np.testing.assert_allclose(velocities[0], expected, rtol=1.0e-5, atol=1.0e-7)
    np.testing.assert_allclose(velocities[0], velocities[1], rtol=1.0e-5, atol=1.0e-7)


class TestFeatherPGSWorldGravity(unittest.TestCase):
    """Each world's own gravity, on every test device."""


class TestFeatherPGSGravityCompensation(unittest.TestCase):
    """A body's gravity compensation fraction, on every test device."""


for _device in get_test_devices():
    for _test in (
        test_gravity_is_each_worlds_own,
        test_gravity_write_reaches_its_world_on_the_next_step,
        test_gravity_of_the_global_world,
    ):
        add_function_test(TestFeatherPGSWorldGravity, _test.__name__, _test, devices=[_device])
    add_function_test(
        TestFeatherPGSGravityCompensation,
        "test_gravity_compensation_weightless",
        test_gravity_compensation_weightless,
        devices=[_device],
    )
    add_function_test(
        TestFeatherPGSGravityCompensation,
        "test_gravity_compensation_free_fall",
        test_gravity_compensation_free_fall,
        devices=[_device],
    )
    add_function_test(
        TestFeatherPGSGravityCompensation,
        "test_gravity_compensation_is_a_held_weight",
        test_gravity_compensation_is_a_held_weight,
        devices=[_device],
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
