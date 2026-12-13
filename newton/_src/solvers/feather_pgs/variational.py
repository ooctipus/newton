# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The tree's energy-keeping step: PhoenX's discrete variational midpoint where a tree's explicit step drifts.

The held tree steps each tree explicitly: its velocity products ``c(q, v)`` are taken at the substep's start. For a
tree whose bodies turn fast relative to one another that step gains or loses energy every substep (a tumbling ragdoll
gains about 100% a second at 30-40 rad/s, a free seven-link arm runs away), which no sweep count removes. Each
substep, after the predictor, every eligible tree measures its explicit step's energy drift (:func:`drift_test`); a
tree past its budget takes, after the finish, the variational midpoint step for its torque-free motion
(:func:`midpoint_step`); every other tree keeps the explicit step bit for bit.

**The test** (PhoenX's ``_explicit_step_drift_terms``, one forward scan a tree): each body's twist ``V`` and
acceleration ``A`` at the substep's start from the predictor's coordinate acceleration ``(v_hat - v) / h`` (a floating
root's less gravity's uniform share: in spatial rates a uniform acceleration is not product-free), the joints'
relative twists and accelerations, the Coriolis rate ``k_c = k_p + A_c x JV_c + V_c x JA_c``, the drift
``d = sum (h_b . k_b - A_b . (V_b x* h_b))`` and the kinetic energy, all in the frame moving with a floating root's
origin. A tree turns on where ``h^2 |d| / 2`` passes 1% of its kinetic energy a second; a tree at rest stays off. An
actuated tree (drive gains, or joint forces in this substep's control) stays explicit and skips the test: the budget
leaves out the actuators' power. The
switch's memory is the step call: a tree that turns on stays on to the end of the call's substeps and is decided again at
the next call's first (a drift crossing zero inside a call leaves no explicit substep).

**The step** (PhoenX's ``_midpoint_momentum_step``): the target momentum is the published post-row momentum at the
start pose with the predictor's explicit products taken out, ``T = M(q0) (v + v_out - v_hat) + h J^T (G + f)``;
the fixed point ``J(q0)^T p(q0, q1(v_mid)) = T`` (each body's secant linear and geodesic midpoint angular
momentum) is solved by the tree's articulated-body factor at the start pose from halfway between ``M^-1 T`` and
``v_out``; it stops at PhoenX's tolerance or where the residual stops falling (the float32 floor). The tree's output
state is the fixed point's end pose and its exact end rates, ``M(q1) v1 = J(q1)^T p``, by the factor at the end pose:
the published state is the true end state, nothing is carried into the next substep. Its FK/ID cache is cleared: the
next substep's FK/ID publishes the tree again (after the carry beside it, which reads that state, joins).

Eligible trees: two or more coordinates, some below the root (a tree of welds is one rigid body; a free one steps on the
free path), joints in parent-first order, a free root or a fixed base, ball,
revolute, prismatic, D6 and fixed joints below, no drive gains and no passive springs or damping (the momentum takes
gravity and applied wrenches). Every pose is relative to the tree's own origin (about the world origin
at 30 m float32 secant momenta lose energy).
"""

import numpy as np
import warp as wp

from ...core.execution import Beside
from ...sim import JointType
from .spatial_laws import (
    inertia_apply,
    inertia_at,
    inertia_matrix,
    joint_frame_pose,
    joint_motion,
    joint_transform,
    point_velocity,
    weight_fraction,
    wrench_shift,
)

wp.set_module_options({"enable_backward": False, "max_unroll": 1})

ENERGY_RATE = 0.01
"""The drift budget: 1% of the tree's kinetic energy a second (PhoenX's ``_MIDPOINT_ENERGY_RATE``)."""

TOLERANCE = 1.0e-8
"""The fixed point's tolerance on ``r . dx`` against ``T . v_start`` (PhoenX's)."""

ITERATIONS = 16
"""The fixed point's iterations at most."""

_mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)
_vec6 = wp.types.vector(length=6, dtype=wp.float32)


@wp.struct
class EnergyTrees:
    """The eligible trees and the model's tables the test and the step read."""

    arts: wp.array[int]
    joint_start: wp.array[int]
    joint_type: wp.array[int]
    joint_parent: wp.array[int]
    joint_child: wp.array[int]
    joint_q_start: wp.array[int]
    joint_qd_start: wp.array[int]
    joint_dof_dim: wp.array2d[int]
    joint_axis: wp.array[wp.vec3]
    joint_X_p: wp.array[wp.transform]
    joint_X_c: wp.array[wp.transform]
    armature: wp.array[float]
    kinematic: wp.array[int]
    ke: wp.array[float]
    kd: wp.array[float]
    body_mass: wp.array[float]
    body_com: wp.array[wp.vec3]
    body_inertia: wp.array[wp.mat33]
    body_world: wp.array[int]
    compensation: wp.array[float]
    gravity: wp.array[wp.vec3]


@wp.struct
class EnergyWork:
    """Each body's and coordinate's scratch (a tree's own entries), each eligible tree's switch (on in this step call)
    and the on list."""

    pose0: wp.array[wp.transform]
    pose1: wp.array[wp.transform]
    S0: wp.array[wp.spatial_vector]
    S1: wp.array[wp.spatial_vector]
    inertia: wp.array[wp.spatial_matrix]
    articulated: wp.array[wp.spatial_matrix]
    U: wp.array[wp.spatial_vector]
    Dinv: wp.array2d[float]
    reduced: wp.array[float]
    Fb: wp.array[wp.spatial_vector]
    Tw: wp.array[wp.spatial_vector]
    Ab: wp.array[wp.spatial_vector]
    kk: wp.array[wp.spatial_vector]
    Mb: wp.array[wp.spatial_vector]
    target: wp.array[float]
    vmid: wp.array[float]
    rhs: wp.array[float]
    dx: wp.array[float]
    latched: wp.array[int]
    on: wp.array[int]
    on_count: wp.array[int]
    iterations: wp.array[int]


@wp.func
def motion_cross(a: wp.spatial_vector, b: wp.spatial_vector) -> wp.spatial_vector:
    """``a x b`` of two twists (Newton's layout, linear on top)."""
    wa = wp.spatial_bottom(a)
    wb = wp.spatial_bottom(b)
    return wp.spatial_vector(wp.cross(wa, wp.spatial_top(b)) + wp.cross(wp.spatial_top(a), wb), wp.cross(wa, wb))


@wp.func
def force_cross(a: wp.spatial_vector, b: wp.spatial_vector) -> wp.spatial_vector:
    """``a x* b`` of a twist and a wrench (Newton's layout)."""
    wa = wp.spatial_bottom(a)
    return wp.spatial_vector(
        wp.cross(wa, wp.spatial_top(b)),
        wp.cross(wa, wp.spatial_bottom(b)) + wp.cross(wp.spatial_top(a), wp.spatial_top(b)),
    )


@wp.func
def turn_by(rotation: wp.quat, omega: wp.vec3, dt: float) -> wp.quat:
    """``rotation`` turned by the world rotation vector ``omega dt`` (exponential map)."""
    rate = wp.length(omega)
    if rate * dt < 1.0e-8:
        return rotation
    return wp.normalize(wp.quat_from_axis_angle(omega / rate, rate * dt) * rotation)


@wp.func
def midpoint_momentum(rotation0: wp.quat, rotation1: wp.quat, inertia: wp.mat33, dt: float) -> wp.vec3:
    """``I(R_half) omega`` for the geodesic from ``rotation0`` to ``rotation1`` over ``dt``: the angular momentum of the
    midpoint discrete Lagrangian, odd under swapping the ends (PhoenX's ``_midpoint_rotational_momentum``)."""
    delta = rotation1 * wp.quat_inverse(rotation0)
    if delta[3] < 0.0:
        delta = -delta
    vector = wp.vec3(delta[0], delta[1], delta[2])
    sine = wp.length(vector)
    omega = vector * (2.0 / dt)
    if sine > 1.0e-8:
        omega = vector * (2.0 * wp.atan2(sine, delta[3]) / (sine * dt))
    half = wp.normalize(delta + wp.quat_identity()) * rotation0
    return wp.quat_rotate(half, inertia * wp.quat_rotate_inv(half, omega))


@wp.func
def body_inertia(m: EnergyTrees, body: int, pose: wp.transform) -> wp.spatial_matrix:
    """A body's spatial inertia about the tree's origin at ``pose`` (relative to it)."""
    mass, moment, rotational = inertia_at(
        m.body_mass[body],
        m.body_inertia[body],
        wp.transform_get_rotation(pose),
        wp.transform_point(pose, m.body_com[body]),
    )
    return inertia_matrix(mass, moment, rotational)


@wp.func
def body_momentum(m: EnergyTrees, body: int, pose: wp.transform, twist: wp.spatial_vector) -> wp.spatial_vector:
    """A body's momentum about the tree's origin at ``pose`` for its ``twist`` about the origin."""
    mass, moment, rotational = inertia_at(
        m.body_mass[body],
        m.body_inertia[body],
        wp.transform_get_rotation(pose),
        wp.transform_point(pose, m.body_com[body]),
    )
    return inertia_apply(mass, moment, rotational, twist)


@wp.func
def joint_base(m: EnergyTrees, j: int, poses: wp.array[wp.transform], origin: wp.vec3) -> wp.transform:
    """Joint ``j``'s parent anchor relative to the tree's origin (the poses are relative to it)."""
    p = m.joint_parent[j]
    if p >= 0:
        return poses[p] * m.joint_X_p[j]
    X = m.joint_X_p[j]
    return wp.transform(wp.transform_get_translation(X) - origin, wp.transform_get_rotation(X))


@wp.func
def columns(
    m: EnergyTrees,
    j: int,
    poses: wp.array[wp.transform],
    origin: wp.vec3,
    q: wp.array[float],
    qd: wp.array[float],
    S: wp.array[wp.spatial_vector],
) -> wp.spatial_vector:
    """Joint ``j``'s columns about the tree's origin into ``S`` (:func:`.spatial_laws.joint_motion`); returns its
    relative twist at the rates ``qd``."""
    twist, _ = joint_motion(
        m.joint_type[j],
        m.joint_axis,
        m.joint_dof_dim[j, 0],
        m.joint_dof_dim[j, 1],
        joint_base(m, j, poses, origin),
        q,
        m.joint_q_start[j],
        qd,
        m.joint_qd_start[j],
        S,
    )
    return twist


@wp.func
def floating(m: EnergyTrees, js: int) -> bool:
    return m.joint_type[js] == JointType.FREE and m.joint_parent[js] < 0


@wp.func
def tree_gravity(m: EnergyTrees, root: int) -> wp.vec3:
    return m.gravity[wp.max(m.body_world[root], 0)]


@wp.func
def twists(m: EnergyTrees, w: EnergyWork, js: int, je: int, S: wp.array[wp.spatial_vector], v: wp.array[float]):
    """Each body's twist about the origin (``w.Tw``) for the rates ``v`` with the columns ``S``."""
    for j in range(js, je):
        p = m.joint_parent[j]
        tw = wp.spatial_vector()
        if p >= 0:
            tw = w.Tw[p]
        for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
            tw = tw + S[d] * v[d]
        w.Tw[m.joint_child[j]] = tw


@wp.func
def project(m: EnergyTrees, w: EnergyWork, js: int, je: int, S: wp.array[wp.spatial_vector], out: wp.array[float]):
    """``J^T`` of the body wrenches ``w.Mb`` (subtree sums, in place) into ``out``."""
    for r in range(je - js):
        j = je - 1 - r
        p = m.joint_parent[j]
        if p >= 0:
            w.Mb[p] = w.Mb[p] + w.Mb[m.joint_child[j]]
    for j in range(js, je):
        c = m.joint_child[j]
        for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
            out[d] = wp.dot(S[d], w.Mb[c])


@wp.func
def invert(matrix: _mat66, size: int) -> _mat66:
    """The inverse of a symmetric positive ``size`` x ``size`` block (Cholesky), the identity past it."""
    factor = _mat66(0.0)
    for row in range(6):
        if row < size:
            for col in range(6):
                if col <= row:
                    value = matrix[row, col]
                    for inner in range(6):
                        if inner < col:
                            value -= factor[row, inner] * factor[col, inner]
                    if row == col:
                        factor[row, col] = wp.sqrt(wp.max(value, 1.0e-20))
                    else:
                        factor[row, col] = value / factor[col, col]
        else:
            factor[row, row] = 1.0
    inverse = _mat66(0.0)
    for column in range(6):
        if column < size:
            forward = _vec6(0.0)
            solution = _vec6(0.0)
            for row in range(6):
                if row < size:
                    value = float(0.0)
                    if row == column:
                        value = 1.0
                    for col in range(6):
                        if col < row:
                            value -= factor[row, col] * forward[col]
                    forward[row] = value / factor[row, row]
            for reverse in range(6):
                row = 5 - reverse
                if row < size:
                    value = forward[row]
                    for col in range(6):
                        if col > row and col < size:
                            value -= factor[col, row] * solution[col]
                    solution[row] = value / factor[row, row]
            for row in range(6):
                if row < size:
                    inverse[row, column] = solution[row]
    return inverse


@wp.func
def factor(m: EnergyTrees, w: EnergyWork, js: int, je: int, S: wp.array[wp.spatial_vector]):
    """The tree's articulated-body factor of ``M(q) + armature`` at the pose of the columns ``S`` and ``w.inertia``."""
    for j in range(js, je):
        c = m.joint_child[j]
        w.articulated[c] = w.inertia[c]
    for r in range(je - js):
        j = je - 1 - r
        c = m.joint_child[j]
        d0 = m.joint_qd_start[j]
        n = m.joint_qd_start[j + 1] - d0
        A = w.articulated[c]
        D = _mat66(0.0)
        for k in range(n):
            w.U[d0 + k] = A * S[d0 + k]
        for k in range(n):
            for l in range(n):
                D[k, l] = wp.dot(S[d0 + k], w.U[d0 + l])
            D[k, k] = D[k, k] + m.armature[d0 + k]
        Di = invert(D, n)
        for k in range(n):
            for l in range(6):
                w.Dinv[d0 + k, l] = Di[k, l]
        for k in range(n):
            for l in range(n):
                A = A - Di[k, l] * wp.outer(w.U[d0 + k], w.U[d0 + l])
        p = m.joint_parent[j]
        if p >= 0:
            w.articulated[p] = w.articulated[p] + A


@wp.func
def solve(
    m: EnergyTrees,
    w: EnergyWork,
    js: int,
    je: int,
    S: wp.array[wp.spatial_vector],
    f: wp.array[float],
    x: wp.array[float],
) -> float:
    """``x = (M(q) + armature)^-1 f`` by the factor at the columns ``S``; returns ``x . f``."""
    for j in range(js, je):
        w.Fb[m.joint_child[j]] = wp.spatial_vector()
    for r in range(je - js):
        j = je - 1 - r
        c = m.joint_child[j]
        d0 = m.joint_qd_start[j]
        n = m.joint_qd_start[j + 1] - d0
        bias = w.Fb[c]
        for k in range(n):
            w.reduced[d0 + k] = f[d0 + k] - wp.dot(S[d0 + k], bias)
        carried = bias
        for k in range(n):
            gain = float(0.0)
            for l in range(n):
                gain += w.Dinv[d0 + k, l] * w.reduced[d0 + l]
            carried = carried + w.U[d0 + k] * gain
        p = m.joint_parent[j]
        if p >= 0:
            w.Fb[p] = w.Fb[p] + carried
    work = float(0.0)
    for j in range(js, je):
        c = m.joint_child[j]
        p = m.joint_parent[j]
        d0 = m.joint_qd_start[j]
        n = m.joint_qd_start[j + 1] - d0
        tw = wp.spatial_vector()
        if p >= 0:
            tw = w.Tw[p]
        rhs = _vec6(0.0)
        for k in range(n):
            rhs[k] = w.reduced[d0 + k] - wp.dot(w.U[d0 + k], tw)
        for k in range(n):
            value = float(0.0)
            for l in range(n):
                value += w.Dinv[d0 + k, l] * rhs[l]
            x[d0 + k] = value
            work += value * f[d0 + k]
            tw = tw + S[d0 + k] * value
        w.Tw[c] = tw
    return work


@wp.func
def end_poses(
    m: EnergyTrees,
    w: EnergyWork,
    js: int,
    je: int,
    q0: wp.array[float],
    origin: wp.vec3,
    dt: float,
    q1: wp.array[float],
):
    """Move the tree from ``q0`` by ``dt`` at the rates ``w.vmid`` (PhoenX's ``_midpoint_pose_pass``): a free root's
    centre of mass and every ball child turn by their own world rates at the start pose, the other joints advance
    their coordinates; the coordinates go to ``q1``, the body poses relative to the origin to ``w.pose1``."""
    twists(m, w, js, je, w.S0, w.vmid)
    for j in range(js, je):
        kind = m.joint_type[j]
        c = m.joint_child[j]
        qs = m.joint_q_start[j]
        d0 = m.joint_qd_start[j]
        X0 = w.pose0[c]
        base = joint_base(m, j, w.pose1, origin)
        if kind == JointType.FREE:
            rotation = wp.transform_get_rotation(m.joint_X_p[j])
            linear = wp.quat_rotate(rotation, wp.vec3(w.vmid[d0 + 0], w.vmid[d0 + 1], w.vmid[d0 + 2]))
            angular = wp.quat_rotate(rotation, wp.vec3(w.vmid[d0 + 3], w.vmid[d0 + 4], w.vmid[d0 + 5]))
            R1 = turn_by(wp.transform_get_rotation(X0), angular, dt)
            c1 = wp.transform_point(X0, m.body_com[c]) + dt * linear
            X1 = wp.transform(c1 - wp.quat_rotate(R1, m.body_com[c]), R1)
            w.pose1[c] = X1
            world = wp.transform(wp.transform_get_translation(X1) + origin, R1)
            Xj = wp.transform_inverse(m.joint_X_p[j]) * world * m.joint_X_c[j]
            position = wp.transform_get_translation(Xj)
            turn = wp.transform_get_rotation(Xj)
            for k in range(3):
                q1[qs + k] = position[k]
            for k in range(4):
                q1[qs + 3 + k] = turn[k]
        elif kind == JointType.BALL:
            Rc1 = turn_by(wp.transform_get_rotation(X0), wp.spatial_bottom(w.Tw[c]), dt)
            rel = wp.normalize(
                wp.quat_inverse(wp.transform_get_rotation(base)) * Rc1 * wp.transform_get_rotation(m.joint_X_c[j])
            )
            for k in range(4):
                q1[qs + k] = rel[k]
            w.pose1[c] = base * wp.transform(wp.vec3(0.0), rel) * wp.transform_inverse(m.joint_X_c[j])
        else:
            for k in range(m.joint_qd_start[j + 1] - d0):
                q1[qs + k] = q0[qs + k] + dt * w.vmid[d0 + k]
            motion = joint_transform(kind, m.joint_axis, d0, m.joint_dof_dim[j, 0], m.joint_dof_dim[j, 1], q1, qs)
            w.pose1[c] = base * joint_frame_pose(wp.transform_identity(), motion, m.joint_X_c[j])


@wp.func
def step_momentum(m: EnergyTrees, body: int, X0: wp.transform, X1: wp.transform, dt: float) -> wp.spatial_vector:
    """A body's step momentum at its centre of mass: the secant linear and the geodesic midpoint angular momentum."""
    lin = (m.body_mass[body] / dt) * (
        wp.transform_point(X1, m.body_com[body]) - wp.transform_point(X0, m.body_com[body])
    )
    ang = midpoint_momentum(wp.transform_get_rotation(X0), wp.transform_get_rotation(X1), m.body_inertia[body], dt)
    return wp.spatial_vector(lin, ang)


@wp.kernel
def drift_test(
    m: EnergyTrees,
    w: EnergyWork,
    q0: wp.array[float],
    qd0: wp.array[float],
    body_q0: wp.array[wp.transform],
    joint_f: wp.array[float],
    v_hat: wp.array[float],
    dt: float,
    first: bool,
):
    """Each eligible tree's drift test (the module docstring) on the call's first substep and while it is off; a tree
    that is on joins the on list, an actuated one stays off."""
    t = wp.tid()
    art = m.arts[t]
    js = m.joint_start[art]
    je = m.joint_start[art + 1]
    on = int(0)
    blocked = int(0)
    for j in range(js, je):
        if m.kinematic[j] != 0:
            blocked = 1
        for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
            if m.ke[d] != 0.0 or m.kd[d] != 0.0 or joint_f[d] != 0.0:
                blocked = 1
    root = m.joint_child[js]
    origin = wp.transform_point(body_q0[root], m.body_com[root])
    g = tree_gravity(m, root)
    free = floating(m, js)
    drift = float(0.0)
    energy = float(0.0)
    u = wp.vec3(0.0)
    frame_acc = wp.vec3(0.0)
    if blocked == 0 and not first and w.latched[t] != 0:
        on = 1
    elif blocked == 0:
        for j in range(js, je):
            c = m.joint_child[j]
            X = body_q0[c]
            w.pose0[c] = wp.transform(wp.transform_get_translation(X) - origin, wp.transform_get_rotation(X))
        for j in range(js, je):
            c = m.joint_child[j]
            p = m.joint_parent[j]
            d0 = m.joint_qd_start[j]
            jv = columns(m, j, w.pose0, origin, q0, qd0, w.S0)
            ja = wp.spatial_vector()
            for d in range(d0, m.joint_qd_start[j + 1]):
                ja = ja + w.S0[d] * ((v_hat[d] - qd0[d]) / dt)
            V = jv
            A = ja
            if p >= 0:
                V = w.Tw[p] + jv
                A = w.Ab[p] + ja
            elif free:
                # The root's rates are its centre of mass's: less gravity's uniform acceleration, plus the change of
                # the twist about the point the centre of mass passes (PhoenX's origin rates, v_c x w).
                A = (
                    A
                    - wp.spatial_vector(g, wp.vec3(0.0))
                    + wp.spatial_vector(wp.cross(wp.spatial_top(jv), wp.spatial_bottom(jv)), wp.vec3(0.0))
                )
                # The frame moves with the root body's own origin.
                u = point_velocity(V, wp.transform_get_translation(w.pose0[c]))
                frame_acc = wp.cross(wp.spatial_bottom(V), u)
            w.Tw[c] = V
            w.Ab[c] = A
        for j in range(js, je):
            c = m.joint_child[j]
            p = m.joint_parent[j]
            V = w.Tw[c] - wp.spatial_vector(u, wp.vec3(0.0))
            A = w.Ab[c] + wp.spatial_vector(frame_acc, wp.vec3(0.0))
            JV = V
            JA = A
            if p >= 0:
                JV = V - (w.Tw[p] - wp.spatial_vector(u, wp.vec3(0.0)))
                JA = A - (w.Ab[p] + wp.spatial_vector(frame_acc, wp.vec3(0.0)))
            k = motion_cross(A, JV) + motion_cross(V, JA)
            if p >= 0:
                k = k + w.kk[p]
            w.kk[c] = k
            h = body_momentum(m, c, w.pose0[c], V)
            drift += wp.dot(h, k) - wp.dot(A, force_cross(V, h))
            energy += 0.5 * wp.dot(V, h)
        if energy > 0.0 and 0.5 * dt * dt * wp.abs(drift) > ENERGY_RATE * dt * energy:
            on = 1
    w.latched[t] = on
    if on != 0:
        w.on[wp.atomic_add(w.on_count, 0, 1)] = t


@wp.kernel
def midpoint_step(
    m: EnergyTrees,
    w: EnergyWork,
    q0: wp.array[float],
    qd0: wp.array[float],
    body_q0: wp.array[wp.transform],
    body_f: wp.array[wp.spatial_vector],
    v_hat: wp.array[float],
    dt: float,
    q1: wp.array[float],
    qd1: wp.array[float],
    body_q1: wp.array[wp.transform],
    body_qd1: wp.array[wp.spatial_vector],
    cache_valid: wp.array[int],
):
    """The variational midpoint step of each tree on the on list (the module docstring), after the finish: ``qd1`` holds
    the post-row rates on entry; the tree's output state on exit."""
    i = wp.tid()
    if i >= w.on_count[0]:
        return
    t = w.on[i]
    art = m.arts[t]
    js = m.joint_start[art]
    je = m.joint_start[art + 1]
    root = m.joint_child[js]
    origin = wp.transform_point(body_q0[root], m.body_com[root])
    g = tree_gravity(m, root)
    # The start pose's columns and inertias, the factor.
    for j in range(js, je):
        c = m.joint_child[j]
        X = body_q0[c]
        w.pose0[c] = wp.transform(wp.transform_get_translation(X) - origin, wp.transform_get_rotation(X))
    for j in range(js, je):
        c = m.joint_child[j]
        w.inertia[c] = body_inertia(m, c, w.pose0[c])
        columns(m, j, w.pose0, origin, q0, qd0, w.S0)
    factor(m, w, js, je, w.S0)
    # The target T = M0 (v + v_out - v_hat) + h J0^T (G + f): the post-row momentum less the products.
    for j in range(js, je):
        for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
            w.vmid[d] = qd0[d] + qd1[d] - v_hat[d]
    twists(m, w, js, je, w.S0, w.vmid)
    for j in range(js, je):
        c = m.joint_child[j]
        com = wp.transform_point(w.pose0[c], m.body_com[c])
        weight = m.body_mass[c] * weight_fraction(m.compensation[c]) * g
        load = wrench_shift(body_f[c] + wp.spatial_vector(weight, wp.vec3(0.0)), com)
        w.Mb[c] = w.inertia[c] * w.Tw[c] + dt * load
    project(m, w, js, je, w.S0, w.target)
    scale = float(0.0)
    for j in range(js, je):
        for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
            w.target[d] = w.target[d] + m.armature[d] * w.vmid[d]
    # The fixed point starts halfway between v_start = M0^-1 T (the predictor's free motion) and v_out.
    solve(m, w, js, je, w.S0, w.target, w.dx)
    for j in range(js, je):
        for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
            scale += w.target[d] * w.dx[d]
            w.vmid[d] = 0.5 * (w.dx[d] + qd1[d])
    previous = float(3.4e38)
    it = int(0)
    while it < ITERATIONS:
        end_poses(m, w, js, je, q0, origin, dt, q1)
        for j in range(js, je):
            c = m.joint_child[j]
            p = step_momentum(m, c, w.pose0[c], w.pose1[c], dt)
            w.Mb[c] = wrench_shift(p, wp.transform_point(w.pose0[c], m.body_com[c]))
        project(m, w, js, je, w.S0, w.rhs)
        for j in range(js, je):
            for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
                w.rhs[d] = w.target[d] - w.rhs[d] - m.armature[d] * w.vmid[d]
        residual = solve(m, w, js, je, w.S0, w.rhs, w.dx)
        it += 1
        if residual > previous:
            # The float32 floor: the residual stopped falling.
            break
        for j in range(js, je):
            for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
                w.vmid[d] = w.vmid[d] + w.dx[d]
        previous = residual
        if residual <= TOLERANCE * scale:
            break
    wp.atomic_add(w.iterations, 0, it)
    # The end: its poses about the end's origin (a free root's rates are its centre of mass's, which moved), each
    # body's step momentum there, and the exact end rates M(q1) v1 = J(q1)^T p by the factor at the end pose.
    end_poses(m, w, js, je, q0, origin, dt, q1)
    shift = wp.transform_point(w.pose1[root], m.body_com[root])
    for j in range(js, je):
        c = m.joint_child[j]
        X1 = w.pose1[c]
        body_q1[c] = wp.transform(wp.transform_get_translation(X1) + origin, wp.transform_get_rotation(X1))
        p = step_momentum(m, c, w.pose0[c], X1, dt)
        w.pose1[c] = wp.transform(wp.transform_get_translation(X1) - shift, wp.transform_get_rotation(X1))
        w.Mb[c] = wrench_shift(p, wp.transform_point(w.pose1[c], m.body_com[c]))
        w.inertia[c] = body_inertia(m, c, w.pose1[c])
    for j in range(js, je):
        columns(m, j, w.pose1, origin + shift, q1, w.vmid, w.S1)
    factor(m, w, js, je, w.S1)
    project(m, w, js, je, w.S1, w.rhs)
    for j in range(js, je):
        for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
            w.rhs[d] = w.rhs[d] + m.armature[d] * w.vmid[d]
    solve(m, w, js, je, w.S1, w.rhs, qd1)
    for j in range(js, je):
        c = m.joint_child[j]
        twist = w.Tw[c]
        body_qd1[c] = wp.spatial_vector(
            point_velocity(twist, wp.transform_point(w.pose1[c], m.body_com[c])), wp.spatial_bottom(twist)
        )
    cache_valid[art] = 0


def eligible_trees(model) -> np.ndarray:
    """The articulations the step holds (the module docstring), from the model's tables."""
    count = int(model.articulation_count)
    if not count or not model.joint_count:
        return np.zeros(0, dtype=np.int32)
    start = model.articulation_start.numpy()
    kind = model.joint_type.numpy()
    parent = model.joint_parent.numpy()
    child = model.joint_child.numpy()
    qd_start = model.joint_qd_start.numpy()
    zeros = np.zeros(int(model.joint_dof_count))
    gains = [
        getattr(model, name, None)
        for name in ("joint_target_ke", "joint_target_kd", "joint_stiffness", "joint_damping")
    ]
    gains = [zeros if gain is None else gain.numpy() for gain in gains]
    below = {
        int(JointType.BALL),
        int(JointType.REVOLUTE),
        int(JointType.PRISMATIC),
        int(JointType.D6),
        int(JointType.FIXED),
    }
    trees = []
    for art in range(count):
        js, je = int(start[art]), int(start[art + 1])
        dofs = slice(int(qd_start[js]), int(qd_start[je]))
        # A tree with no coordinates below its root is one rigid body (a free one is the free path's).
        if qd_start[je] == qd_start[js + 1] or qd_start[je] - qd_start[js] < 2 or parent[js] >= 0:
            continue
        if int(kind[js]) not in below | {int(JointType.FREE)}:
            continue
        if any(int(kind[j]) not in below for j in range(js + 1, je)):
            continue
        if any(int(parent[j]) not in child[js:j] for j in range(js + 1, je)):
            continue
        if any(np.any(gain[dofs] != 0.0) for gain in gains):
            continue
        trees.append(art)
    return np.asarray(trees, dtype=np.int32)


class VariationalStep:
    """The energy-keeping step of one solver's tree factor (the module docstring): its tables, its scratch and its two
    launches."""

    def __init__(self, factor):
        model = factor.model
        device = model.device
        self.device = device
        arts = eligible_trees(model)
        self.count = int(arts.size)
        self.beside = Beside(device) if self.count else None
        if not self.count:
            return
        bodies, dofs = max(1, int(model.body_count)), max(1, int(model.joint_dof_count))
        zeros = wp.zeros(dofs, dtype=wp.float32, device=device)
        m = EnergyTrees()
        m.arts = wp.array(arts, dtype=wp.int32, device=device)
        m.joint_start = model.articulation_start
        m.joint_type, m.joint_parent, m.joint_child = model.joint_type, model.joint_parent, model.joint_child
        m.joint_q_start, m.joint_qd_start, m.joint_dof_dim = (
            model.joint_q_start,
            model.joint_qd_start,
            model.joint_dof_dim,
        )
        m.joint_axis, m.joint_X_p, m.joint_X_c = model.joint_axis, model.joint_X_p, model.joint_X_c
        m.armature, m.kinematic = factor.dof_armature, factor.kinematic_joint_mask
        ke, kd = getattr(model, "joint_target_ke", None), getattr(model, "joint_target_kd", None)
        m.ke = zeros if ke is None else ke
        m.kd = zeros if kd is None else kd
        self.no_force = zeros
        m.body_mass, m.body_com, m.body_inertia = model.body_mass, model.body_com, model.body_inertia
        m.body_world, m.compensation, m.gravity = model.body_world, factor.body_gravity_compensation, model.gravity
        w = EnergyWork()

        def z(n, dtype):
            return wp.zeros(n, dtype=dtype, device=device)

        w.pose0, w.pose1 = z(bodies, wp.transform), z(bodies, wp.transform)
        w.S0, w.S1, w.U = z(dofs, wp.spatial_vector), z(dofs, wp.spatial_vector), z(dofs, wp.spatial_vector)
        w.inertia, w.articulated = z(bodies, wp.spatial_matrix), z(bodies, wp.spatial_matrix)
        w.Dinv = wp.zeros((dofs, 6), dtype=wp.float32, device=device)
        w.Fb, w.Tw, w.Ab, w.kk, w.Mb = (z(bodies, wp.spatial_vector) for _ in range(5))
        w.reduced, w.target, w.vmid, w.rhs, w.dx = (z(dofs, wp.float32) for _ in range(5))
        w.latched, w.on = z(self.count, wp.int32), z(self.count, wp.int32)
        w.on_count, w.iterations = z(1, wp.int32), z(1, wp.int32)
        self.trees, self.work = m, w

    def test(self, state_in, control, dt: float, v_hat: wp.array, first: bool) -> None:
        """The drift test of every eligible tree, after the predictor (beside the rows); ``first``: the call's first
        substep."""
        joint_f = control.joint_f if control is not None and control.joint_f is not None else self.no_force
        self.work.on_count.zero_()
        wp.launch(
            drift_test,
            dim=self.count,
            inputs=[
                self.trees,
                self.work,
                state_in.joint_q,
                state_in.joint_qd,
                state_in.body_q,
                joint_f,
                v_hat,
                dt,
                first,
            ],
            device=self.device,
        )

    def step(self, factor, state_in, state_out, dt: float, v_hat: wp.array) -> None:
        """The midpoint step of the trees that are on, after the finish: their output state."""
        model = factor.model
        wp.launch(
            midpoint_step,
            dim=self.count,
            inputs=[
                self.trees,
                self.work,
                state_in.joint_q,
                state_in.joint_qd,
                state_in.body_q,
                state_in.body_f,
                v_hat,
                dt,
            ],
            outputs=[
                state_out.joint_q,
                state_out.joint_qd,
                state_out.body_q,
                state_out.body_qd,
                factor.fk_id_cache_valid,
            ],
            device=model.device,
        )
