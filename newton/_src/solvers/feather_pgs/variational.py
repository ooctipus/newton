# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The tree's energy-keeping step: PhoenX's discrete variational midpoint where a tree's explicit step drifts.

The held tree steps each tree explicitly: its velocity products ``c(q, v)`` are taken at the substep's start. For a
tree whose bodies turn fast relative to one another that step gains or loses energy every substep (a tumbling ragdoll
gains about 100% a second at 30-40 rad/s, a free seven-link arm runs away), which no sweep count removes. Each
substep, after the finish, every eligible tree measures its explicit step's energy drift (the test); a tree past its
budget takes the variational midpoint step for its torque-free motion (the step); every other tree keeps the explicit
step bit for bit.

**The test** (PhoenX's ``_explicit_step_drift_terms``, one forward pass a tree): each body's twist ``V`` and
acceleration ``A`` at the substep's start from the predictor's coordinate acceleration ``(v_hat - v) / h`` (a floating
root's less gravity's uniform share: in spatial rates a uniform acceleration is not product-free), the joints'
relative twists and accelerations, the Coriolis rate ``k_c = k_p + A_c x JV_c + V_c x JA_c``, the drift
``d = sum (h_b . k_b - A_b . (V_b x* h_b))`` and the kinetic energy, all in the frame moving with a floating root's
origin. A tree turns on where ``h^2 |d| / 2`` passes 1% of its kinetic energy a second; a tree at rest stays off. An
actuated tree stays explicit, since the budget leaves out the actuators' power: one its model declares actuated is not
held (below); one with drive gains or joint forces in this substep's control skips the test. The switch's memory is
the last call: every substep the test measures every tree no actuation blocks whose drift has not yet passed the budget
in this call; a tree that turns on stays on to the end of the call's substeps, and turns off only on a call's first
substep after a call that measured its drift under the budget at every substep. A tumbling tree's signed drift crosses
zero twice a tumble: decided afresh on a call's first substep, a crossing there leaves one explicit substep, which at
~110 rad/s loses a few percent of the tree's linear momentum and up to half its angular. A slow tree let go near a
crossing loses little, the explicit step's error going as the square of its turn a substep.

**The step** (PhoenX's ``_midpoint_momentum_step``): the target momentum is the published post-row momentum at the
start pose with the predictor's explicit products taken out, ``T = M(q0) (v + v_out - v_hat) + h J^T (G + f)``;
the fixed point ``J(q0)^T p(q0, q1(v_mid)) = T`` (each body's secant linear and geodesic midpoint angular
momentum) is solved by the tree's articulated-body factor at the start pose (a tree on at the call's substep before
starts from the end factor its last step stored at this pose: one factor a pose) from halfway between ``M^-1 T`` and
``v_out``; it stops at PhoenX's tolerance or where the residual stops falling. A fixed point that stops above its
float32 floor (:data:`ROUNDING`) stalled: no solution lies near its start, the step being too long for the tree's
turning (a seven-link arm at ~0.6 rad a substep gains 10% in that one substep if it is taken). Such a step is retried
in halves, PhoenX's: each sub-step from the last one's end, a stalled one at half length, down to ``dt /``
:data:`UNITS`. The tree's output state is the last fixed point's end pose and its exact end rates,
``M(q1) v1 = J(q1)^T p``, by the factor at the end pose: the published state is the true end state, nothing is carried
into the next substep. Its FK/ID cache is cleared: the next substep's FK/ID publishes the tree again (after the carry
beside it, which reads that state, joins).

**One law, two schedules.** A joint's laws are written once: its columns and rates, its Coriolis rate and drift terms,
its factor step (``U = A S``, ``D^-1``, and below a parent the projected inertia ``A - U W^T``, ``W = U D^-1``), its
solve steps, its end pose and its load. The serial schedule walks a tree's joints on one thread (the CPU, and trees past
a warp's :data:`LANES` joints); the lane schedule (CUDA) gives a tree a lane a joint, four trees a warp at least: a
value that passes root to leaf comes from the parent's lane a depth level a round, one that passes leaf to root from the
children's lanes last child first (the serial loop's order), and the tree's sums run in joint order, so both schedules
do one arithmetic. Both are built at the coordinate counts the trees' joints hold (:func:`schedule_laws`): a joint's
factor step is written once with its count a constant (:func:`factor_law`), so a revolute joint issues one coordinate's
work, not six, and the light laws run their slots to the widest count. Each schedule launches its test over its trees
and its step over the trees its test turned on, after the finish. The serial step halves its own stalled trees; the lane
step lists its stalled trees and leaves them to one more launch of the serial step from ``dt / 2`` (the halving's loop
and its live values in the lane kernel spill its registers: the bridge's time doubles).

Eligible trees: two or more coordinates, some below the root (a tree of welds is one rigid body; a free one steps on the
free path), joints in parent-first order, a free root or a fixed base, ball, revolute, prismatic, D6 and fixed joints
below, no actuator (a coordinate's target mode, ``Model.joint_target_mode``, or drive gains: the sleep's rule) and no
passive springs or damping (the momentum takes gravity and applied wrenches). Every pose is relative to the tree's own
origin (about the world origin at 30 m float32 secant momenta lose energy).
"""

import functools
from typing import Any, NamedTuple

import numpy as np
import warp as wp

from ...sim import JointType
from .device_preludes import lane_any, lane_last, lane_read, lane_word
from .kernel_template import python_kernel
from .spatial_laws import (
    coordinate_transform,
    inertia_apply,
    inertia_at,
    inertia_matrix,
    joint_frame_pose,
    joint_motion,
    point_velocity,
    weight_fraction,
    wrench_shift,
)

wp.set_module_options({"enable_backward": False, "max_unroll": 6})

ENERGY_RATE = 0.01
"""The drift budget: 1% of the tree's kinetic energy a second (PhoenX's ``_MIDPOINT_ENERGY_RATE``)."""

TOLERANCE = 1.0e-8
"""The fixed point's tolerance on ``r . dx`` against ``T . v_start`` (PhoenX's)."""

ITERATIONS = 16
"""The fixed point's iterations at most."""

UNITS = 16
"""A stalled step's shortest sub-step is dt / UNITS: PhoenX's four halvings (``_MIDPOINT_MAX_HALVINGS``)."""

ROUNDING = 64.0 * 2.0**-24
"""The float32 floor's rounding on the bodies' centres of mass: a fixed point that stops above
``TOLERANCE * scale + (ROUNDING / h)^2 sum m |x|^2`` stalled (no solution near its start: the step is too long for the
tree's turning) and is retried in halves. PhoenX takes 8 eps for its free bodies; FPGS composes each body's pose through
its tree, and its fixed points stop at up to 16x that (32 eps) on the bridge and the ragdoll piles (STUDY90), so twice
that: 64 eps leaves none of them stalled, while a stalled arm stops ~4e5x above it."""

LANES = 32
"""The joints of the widest tree the lane schedule holds (a warp); a wider tree takes the serial schedule."""

_mat66 = wp.types.matrix(shape=(6, 6), dtype=wp.float32)
_vec6 = wp.types.vector(length=6, dtype=wp.float32)


@wp.struct
class EnergyTrees:
    """The model's tables the test and the step read, and each joint's lane facts: its depth in its tree, its parent
    joint's lane (-1 at the root) and its children's lanes (a bit a lane)."""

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
    depth: wp.array[int]
    parent_lane: wp.array[int]
    children: wp.array[wp.uint32]


@wp.struct
class EnergySwitch:
    """One schedule's trees: each one's articulation, its deepest level and most children (the lane schedule's
    rounds), its switch (on at this substep), its memory (its drift past the budget at some substep of the call so
    far), and the on list."""

    arts: wp.array[int]
    levels: wp.array[int]
    families: wp.array[int]
    latched: wp.array[int]
    over: wp.array[int]
    on: wp.array[int]
    on_count: wp.array[int]


@wp.struct
class EnergyWork:
    """Each body's and coordinate's scratch (a tree's own entries; the lane schedule keeps only its columns and
    factor here), the step's iterations, the lane schedule's stalled trees (the retry list and its count), and each
    articulation's kept factor (1: its step starts from the factor stored at this pose)."""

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
    qs: wp.array[float]
    vs: wp.array[float]
    iterations: wp.array[int]
    retry: wp.array[int]
    retry_count: wp.array[int]
    kept: wp.array[int]


# ---------------------------------------------------------------------------------------------------------------------
# Spatial algebra
# ---------------------------------------------------------------------------------------------------------------------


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
def relative(X: wp.transform, origin: wp.vec3) -> wp.transform:
    """``X`` relative to the tree's origin."""
    return wp.transform(wp.transform_get_translation(X) - origin, wp.transform_get_rotation(X))


# ---------------------------------------------------------------------------------------------------------------------
# A joint's laws (both schedules)
# ---------------------------------------------------------------------------------------------------------------------


@wp.func
def floating(m: EnergyTrees, js: int) -> bool:
    return m.joint_type[js] == JointType.FREE and m.joint_parent[js] < 0


@wp.func
def tree_gravity(m: EnergyTrees, root: int) -> wp.vec3:
    return m.gravity[wp.max(m.body_world[root], 0)]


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
def step_momentum(m: EnergyTrees, body: int, X0: wp.transform, X1: wp.transform, dt: float) -> wp.spatial_vector:
    """A body's step momentum at its centre of mass: the secant linear and the geodesic midpoint angular momentum."""
    lin = (m.body_mass[body] / dt) * (
        wp.transform_point(X1, m.body_com[body]) - wp.transform_point(X0, m.body_com[body])
    )
    ang = midpoint_momentum(wp.transform_get_rotation(X0), wp.transform_get_rotation(X1), m.body_inertia[body], dt)
    return wp.spatial_vector(lin, ang)


@wp.func
def joint_base(m: EnergyTrees, j: int, parent_pose: wp.transform, origin: wp.vec3) -> wp.transform:
    """Joint ``j``'s parent anchor relative to the tree's origin; ``parent_pose`` is its parent body's (relative to the
    origin; unread at a root)."""
    if m.joint_parent[j] >= 0:
        return parent_pose * m.joint_X_p[j]
    return relative(m.joint_X_p[j], origin)


@wp.func
def columns(
    m: EnergyTrees,
    j: int,
    base: wp.transform,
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
        base,
        q,
        m.joint_q_start[j],
        qd,
        m.joint_qd_start[j],
        S,
    )
    return twist


@wp.func
def blocked(m: EnergyTrees, j: int, joint_f: wp.array[float]) -> int:
    """Whether joint ``j`` is actuated: kinematic, a drive gain, or a joint force in this substep's control."""
    flag = int(0)
    if m.kinematic[j] != 0:
        flag = 1
    for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
        if m.ke[d] != 0.0 or m.kd[d] != 0.0 or joint_f[d] != 0.0:
            flag = 1
    return flag


@wp.func
def root_acceleration(jv: wp.spatial_vector, ja: wp.spatial_vector, g: wp.vec3) -> wp.spatial_vector:
    """A floating root's acceleration: its rates are its centre of mass's, less gravity's uniform acceleration, plus
    the change of the twist about the point the centre of mass passes (PhoenX's origin rates, ``v_c x w``)."""
    return (
        ja
        - wp.spatial_vector(g, wp.vec3(0.0))
        + wp.spatial_vector(wp.cross(wp.spatial_top(jv), wp.spatial_bottom(jv)), wp.vec3(0.0))
    )


@wp.func
def frame_rates(root_twist: wp.spatial_vector, root_pose: wp.transform):
    """The velocity of a floating root body's origin and the frame's acceleration: the test's frame moves with it."""
    u = point_velocity(root_twist, wp.transform_get_translation(root_pose))
    return u, wp.cross(wp.spatial_bottom(root_twist), u)


@wp.func
def coriolis(
    V: wp.spatial_vector,
    A: wp.spatial_vector,
    Vp: wp.spatial_vector,
    Ap: wp.spatial_vector,
    parent: bool,
    u: wp.vec3,
    frame_acc: wp.vec3,
) -> wp.spatial_vector:
    """A joint's own Coriolis rate ``A x JV + V x JA`` in the moving frame (its parent's body twist ``Vp`` and
    acceleration ``Ap``)."""
    Vf = V - wp.spatial_vector(u, wp.vec3(0.0))
    Af = A + wp.spatial_vector(frame_acc, wp.vec3(0.0))
    JV = Vf
    JA = Af
    if parent:
        JV = Vf - (Vp - wp.spatial_vector(u, wp.vec3(0.0)))
        JA = Af - (Ap + wp.spatial_vector(frame_acc, wp.vec3(0.0)))
    return motion_cross(Af, JV) + motion_cross(Vf, JA)


@wp.func
def drift_terms(
    m: EnergyTrees,
    c: int,
    pose: wp.transform,
    V: wp.spatial_vector,
    A: wp.spatial_vector,
    k: wp.spatial_vector,
    u: wp.vec3,
    frame_acc: wp.vec3,
) -> wp.vec2:
    """A body's drift ``h . k - A . (V x* h)`` and kinetic energy in the moving frame."""
    Vf = V - wp.spatial_vector(u, wp.vec3(0.0))
    Af = A + wp.spatial_vector(frame_acc, wp.vec3(0.0))
    h = body_momentum(m, c, pose, Vf)
    return wp.vec2(wp.dot(h, k) - wp.dot(Af, force_cross(Vf, h)), 0.5 * wp.dot(Vf, h))


@wp.func
def over_budget(drift: float, energy: float, dt: float) -> int:
    """Whether a tree's explicit step drifts past the budget."""
    if energy > 0.0 and 0.5 * dt * dt * wp.abs(drift) > ENERGY_RATE * dt * energy:
        return 1
    return 0


@wp.func
def remembered(s: EnergySwitch, t: int, over: int, first: bool):
    """A tree's switch, its call's memory and whether its factor is kept, from its drift now (``over``,
    :func:`over_budget`): on where it was on earlier in the call or is past the budget now, and on a call's first
    substep where it was past the budget at some substep of the last call; the memory restarts there and gathers the
    call's substeps after. A tree on at the call's substep before is on now, and its step stored its end factor at this
    pose: kept, its step starts from it."""
    if first:
        return over | s.over[t], over, 0
    return s.latched[t] | over, over | s.over[t], s.latched[t]


@functools.cache
def factor_law(count: int):
    """A joint's step of the articulated-body factor of ``M(q) + armature``, written once with its coordinate count
    ``count`` a constant (``n``, a joint law's count, is ``count`` here): from its articulated inertia ``A`` its
    ``U = A S`` and ``D^-1`` (stored), and below a parent its projected inertia ``A - U W^T``, ``W = U D^-1``
    (returned; a root has none to pass, a fixed joint passes ``A``). ``D^-1`` is the Cholesky inverse of
    ``D = S^T U + armature``, one reciprocal a pivot."""

    @wp.func(name=f"invert_{count}")
    def invert(matrix: _mat66) -> _mat66:
        factor = _mat66(0.0)
        recip = _vec6(0.0)
        for row in range(count):
            for col in range(count):
                if col <= row:
                    value = matrix[row, col]
                    for inner in range(count):
                        if inner < col:
                            value -= factor[row, inner] * factor[col, inner]
                    if row == col:
                        factor[row, col] = wp.sqrt(wp.max(value, 1.0e-20))
                        recip[row] = 1.0 / factor[row, col]
                    else:
                        factor[row, col] = value * recip[col]
        inverse = _mat66(0.0)
        for column in range(count):
            forward = _vec6(0.0)
            solution = _vec6(0.0)
            for row in range(count):
                value = float(0.0)
                if row == column:
                    value = 1.0
                for col in range(count):
                    if col < row:
                        value -= factor[row, col] * forward[col]
                forward[row] = value * recip[row]
            for reverse in range(count):
                row = count - 1 - reverse
                value = forward[row]
                for col in range(count):
                    if col > row:
                        value -= factor[col, row] * solution[col]
                solution[row] = value * recip[row]
            for row in range(count):
                inverse[row, column] = solution[row]
        return inverse

    @wp.func(name=f"factor_step_{count}")
    def factor_step(
        A: wp.spatial_matrix,
        S: wp.spatial_matrix,
        n: int,
        d0: int,
        parent: bool,
        armature: wp.array[float],
        U: wp.array[wp.spatial_vector],
        Dinv: wp.array2d[float],
    ) -> wp.spatial_matrix:
        D = _mat66(0.0)
        Ui = wp.spatial_matrix()
        for a in range(count):
            Ui[a] = A * S[a]
            U[d0 + a] = Ui[a]
        for a in range(count):
            for b in range(count):
                D[a, b] = wp.dot(S[a], Ui[b])
            D[a, a] = D[a, a] + armature[d0 + a]
        Di = invert(D)
        for a in range(count):
            for b in range(6):
                Dinv[d0 + a, b] = Di[a, b]
        if parent:
            for a in range(count):
                W = wp.spatial_vector()
                for b in range(count):
                    W = W + Di[a, b] * Ui[b]
                A = A - wp.outer(Ui[a], W)
        return A

    return factor_step


@functools.cache
def factor_at(counts: tuple[int, ...]):
    """A joint's factor step at its own count ``n`` among ``counts``: :func:`factor_law` at the first count where the
    joint holds it, at the others elsewhere (the last count's law where it holds none before it)."""
    own = factor_law(counts[0])
    if len(counts) == 1:
        return own
    count, other = counts[0], factor_at(counts[1:])

    @wp.func(name="factor_at_" + "_".join(str(n) for n in counts))
    def factor_step(
        A: wp.spatial_matrix,
        S: wp.spatial_matrix,
        n: int,
        d0: int,
        parent: bool,
        armature: wp.array[float],
        U: wp.array[wp.spatial_vector],
        Dinv: wp.array2d[float],
    ) -> wp.spatial_matrix:
        if n == count:
            return own(A, S, n, d0, parent, armature, U, Dinv)
        return other(A, S, n, d0, parent, armature, U, Dinv)

    return factor_step


@wp.func
def body_load(
    m: EnergyTrees,
    c: int,
    pose: wp.transform,
    inertia: wp.spatial_matrix,
    twist: wp.spatial_vector,
    body_f: wp.array[wp.spatial_vector],
    g: wp.vec3,
    dt: float,
) -> wp.spatial_vector:
    """A body's target momentum ``I V + h (G + f)`` about the origin."""
    com = wp.transform_point(pose, m.body_com[c])
    weight = m.body_mass[c] * weight_fraction(m.compensation[c]) * g
    return inertia * twist + dt * wrench_shift(body_f[c] + wp.spatial_vector(weight, wp.vec3(0.0)), com)


@wp.func
def end_pose(
    m: EnergyTrees,
    j: int,
    pose0: wp.transform,
    base: wp.transform,
    twist: wp.spatial_vector,
    v: _vec6,
    q0: wp.array[float],
    origin: wp.vec3,
    dt: float,
    q1: wp.array[float],
) -> wp.transform:
    """Joint ``j``'s move from ``q0`` by ``dt`` at the rates ``v`` (PhoenX's ``_midpoint_pose_pass``): a free root's
    centre of mass and a ball child turn by their own world rates (``twist``) at the start pose, the other joints
    advance their coordinates; the coordinates go to ``q1``, its body's end pose (relative to the origin) is
    returned."""
    kind = m.joint_type[j]
    c = m.joint_child[j]
    qs = m.joint_q_start[j]
    d0 = m.joint_qd_start[j]
    if kind == JointType.FREE:
        rotation = wp.transform_get_rotation(m.joint_X_p[j])
        linear = wp.quat_rotate(rotation, wp.vec3(v[0], v[1], v[2]))
        angular = wp.quat_rotate(rotation, wp.vec3(v[3], v[4], v[5]))
        R1 = turn_by(wp.transform_get_rotation(pose0), angular, dt)
        c1 = wp.transform_point(pose0, m.body_com[c]) + dt * linear
        X1 = wp.transform(c1 - wp.quat_rotate(R1, m.body_com[c]), R1)
        world = wp.transform(wp.transform_get_translation(X1) + origin, R1)
        Xj = wp.transform_inverse(m.joint_X_p[j]) * world * m.joint_X_c[j]
        position = wp.transform_get_translation(Xj)
        turn = wp.transform_get_rotation(Xj)
        for a in range(3):
            q1[qs + a] = position[a]
        for a in range(4):
            q1[qs + 3 + a] = turn[a]
        return X1
    if kind == JointType.BALL:
        Rc1 = turn_by(wp.transform_get_rotation(pose0), wp.spatial_bottom(twist), dt)
        turn = wp.normalize(
            wp.quat_inverse(wp.transform_get_rotation(base)) * Rc1 * wp.transform_get_rotation(m.joint_X_c[j])
        )
        for a in range(4):
            q1[qs + a] = turn[a]
        return base * wp.transform(wp.vec3(0.0), turn) * wp.transform_inverse(m.joint_X_c[j])
    q = _vec6(0.0)
    for a in range(6):
        if a < m.joint_qd_start[j + 1] - d0:
            q[a] = q0[qs + a] + dt * v[a]
            q1[qs + a] = q[a]
    motion = coordinate_transform(kind, m.joint_axis, d0, m.joint_dof_dim[j, 0], m.joint_dof_dim[j, 1], q)
    return base * joint_frame_pose(wp.transform_identity(), motion, m.joint_X_c[j])


# ---------------------------------------------------------------------------------------------------------------------
# The serial schedule: a thread a tree, its values in the bodies' and coordinates' scratch
# ---------------------------------------------------------------------------------------------------------------------


@wp.func
def parent_of(poses: wp.array[wp.transform], p: int) -> wp.transform:
    if p >= 0:
        return poses[p]
    return wp.transform_identity()


@wp.func
def subtree_sums(m: EnergyTrees, w: EnergyWork, js: int, je: int):
    """The body wrenches ``w.Mb`` summed over each subtree, in place, last child first."""
    for r in range(je - js):
        j = je - 1 - r
        p = m.joint_parent[j]
        if p >= 0:
            w.Mb[p] = w.Mb[p] + w.Mb[m.joint_child[j]]


# ---------------------------------------------------------------------------------------------------------------------
# The lane schedule: a lane a joint (CUDA), values between joints by the lane group's reads
# ---------------------------------------------------------------------------------------------------------------------


# Lane ``source``'s value, on every lane of the group (:func:`.device_preludes.lane_read` a word at a time).
@wp.func_native(
    lane_word("    for (int k = 0; k < 6; ++k) value[k] = READ(value[k], source);\n    return value;\n", "lanes")
)
def lane_value(value: wp.spatial_vector, source: int, lanes: int) -> wp.spatial_vector: ...


@wp.func_native(
    lane_word(
        "    for (int k = 0; k < 3; ++k) value.p[k] = READ(value.p[k], source);\n"
        "    for (int k = 0; k < 4; ++k) value.q[k] = READ(value.q[k], source);\n    return value;\n",
        "lanes",
    )
)
def lane_value(value: wp.transform, source: int, lanes: int) -> wp.transform: ...


@wp.func_native(
    lane_word(
        "    for (int i = 0; i < 36; ++i) value.data[i / 6][i % 6] = READ(value.data[i / 6][i % 6], source);\n"
        "    return value;\n",
        "lanes",
    )
)
def lane_value(value: wp.spatial_matrix, source: int, lanes: int) -> wp.spatial_matrix: ...


@wp.func
def from_parent(
    start: wp.spatial_vector, own: wp.spatial_vector, parent_lane: int, depth: int, levels: int, lanes: int
) -> wp.spatial_vector:
    """Root to leaf, a depth level a round: below the root each joint's value becomes its parent's plus ``own``."""
    value = start
    for level in range(1, levels + 1):
        parent = lane_value(value, wp.max(parent_lane, 0), lanes)
        if depth == level:
            value = parent + own
    return value


@wp.func
def from_children(start: Any, value: Any, children: wp.uint32, families: int, lanes: int):
    """``start`` plus the children's ``value``, last child first (the serial loop's order)."""
    total = start
    rest = children
    for _ in range(families):
        source = wp.max(lane_last(rest, lanes), 0)
        child = lane_value(value, source, lanes)
        if rest != wp.uint32(0):
            total = total + child
            rest = rest ^ (wp.uint32(1) << wp.uint32(source))
    return total


@wp.func
def subtree_sum(
    own: wp.spatial_vector, children: wp.uint32, depth: int, levels: int, families: int, lanes: int
) -> wp.spatial_vector:
    """Leaf to root, a depth level a round: each joint's ``own`` plus its children's subtree sums."""
    total = own
    for r in range(levels + 1):
        added = from_children(own, total, children, families, lanes)
        if depth == levels - r:
            total = added
    return total


# ---------------------------------------------------------------------------------------------------------------------
# The schedules at the trees' coordinate counts
# ---------------------------------------------------------------------------------------------------------------------


@functools.cache
def schedule_laws(counts: tuple[int, ...]) -> tuple:
    """The test and step of both schedules for trees whose joints hold ``counts`` coordinates (each count once, rising):
    a joint's factor step is :func:`factor_law` at its own count (:func:`factor_at`), and its light laws (its entries,
    columns, stored factor, solve steps, twist, momenta and sums) run their slots to the widest count, ``widest``,
    guarded by its own. Returns the variant's key and its kernels' functions by name (serial test and step, lane test
    and step), each a closure over ``counts``, which :func:`schedule_kernels` builds."""
    widest = max(counts)
    key = "_".join(str(count) for count in counts)

    def law(function):
        return wp.func(function, name=f"{function.__name__}_{key}")

    @law
    def entries(x: wp.array[float], d0: int, n: int) -> _vec6:
        """A joint's ``n`` coordinates of ``x`` from ``d0``."""
        out = _vec6(0.0)
        for a in range(widest):
            if a < n:
                out[a] = x[d0 + a]
        return out

    @law
    def store(x: wp.array[float], d0: int, n: int, values: _vec6):
        """A joint's ``n`` coordinates into ``x`` from ``d0``."""
        for a in range(widest):
            if a < n:
                x[d0 + a] = values[a]

    @law
    def rows(S: wp.array[wp.spatial_vector], d0: int, n: int) -> wp.spatial_matrix:
        """A joint's ``n`` columns from ``d0``, as the rows of a matrix."""
        out = wp.spatial_matrix()
        for a in range(widest):
            if a < n:
                out[a] = S[d0 + a]
        return out

    @law
    def stored_factor(U: wp.array[wp.spatial_vector], Dinv: wp.array2d[float], d0: int, n: int):
        """A joint's stored factor: its ``U`` rows and ``D^-1``."""
        Ui = wp.spatial_matrix()
        Di = _mat66(0.0)
        for a in range(widest):
            if a < n:
                Ui[a] = U[d0 + a]
                for b in range(widest):
                    Di[a, b] = Dinv[d0 + a, b]
        return Ui, Di

    @law
    def joint_acceleration(
        S: wp.array[wp.spatial_vector], d0: int, n: int, qd0: wp.array[float], v_hat: wp.array[float], dt: float
    ) -> wp.spatial_vector:
        """A joint's relative acceleration at the predictor's coordinate acceleration ``(v_hat - v) / h``."""
        ja = wp.spatial_vector()
        for a in range(widest):
            if a < n:
                ja = ja + S[d0 + a] * ((v_hat[d0 + a] - qd0[d0 + a]) / dt)
        return ja

    @law
    def solve_up(f: _vec6, bias: wp.spatial_vector, S: wp.spatial_matrix, Ui: wp.spatial_matrix, Di: _mat66, n: int):
        """A joint's leaf-to-root solve step: its reduced force against its children's carried ``bias``, and its own
        carried bias for its parent."""
        reduced = _vec6(0.0)
        for a in range(widest):
            if a < n:
                reduced[a] = f[a] - wp.dot(S[a], bias)
        carried = bias
        for a in range(widest):
            if a < n:
                gain = float(0.0)
                for b in range(widest):
                    if b < n:
                        gain += Di[a, b] * reduced[b]
                carried = carried + Ui[a] * gain
        return reduced, carried

    @law
    def solve_down(reduced: _vec6, parent_twist: wp.spatial_vector, Ui: wp.spatial_matrix, Di: _mat66, n: int) -> _vec6:
        """A joint's root-to-leaf solve step: its solution against its parent body's twist."""
        rhs = _vec6(0.0)
        for a in range(widest):
            if a < n:
                rhs[a] = reduced[a] - wp.dot(Ui[a], parent_twist)
        x = _vec6(0.0)
        for a in range(widest):
            if a < n:
                value = float(0.0)
                for b in range(widest):
                    if b < n:
                        value += Di[a, b] * rhs[b]
                x[a] = value
        return x

    @law
    def joint_twist(parent_twist: wp.spatial_vector, S: wp.spatial_matrix, v: _vec6, n: int) -> wp.spatial_vector:
        """A body's twist: its parent's plus its joint's columns at the rates ``v``."""
        twist = parent_twist
        for a in range(widest):
            if a < n:
                twist = twist + S[a] * v[a]
        return twist

    @law
    def momentum(
        S: wp.spatial_matrix, wrench: wp.spatial_vector, n: int, d0: int, armature: wp.array[float], v: _vec6
    ) -> _vec6:
        """A joint's generalized momentum ``S^T w + armature v`` of its subtree's momentum ``w``."""
        out = _vec6(0.0)
        for a in range(widest):
            if a < n:
                out[a] = wp.dot(S[a], wrench) + armature[d0 + a] * v[a]
        return out

    @law
    def residual_of(
        target: _vec6,
        S: wp.spatial_matrix,
        wrench: wp.spatial_vector,
        n: int,
        d0: int,
        armature: wp.array[float],
        v: _vec6,
    ) -> _vec6:
        """A joint's fixed-point residual ``T - S^T w - armature v``."""
        out = _vec6(0.0)
        for a in range(widest):
            if a < n:
                out[a] = target[a] - wp.dot(S[a], wrench) - armature[d0 + a] * v[a]
        return out

    factor_step = factor_at(counts)

    @law
    def twists(m: EnergyTrees, w: EnergyWork, js: int, je: int, S: wp.array[wp.spatial_vector], v: wp.array[float]):
        """Each body's twist about the origin (``w.Tw``) for the rates ``v`` with the columns ``S``."""
        for j in range(js, je):
            p = m.joint_parent[j]
            d0 = m.joint_qd_start[j]
            n = m.joint_qd_start[j + 1] - d0
            parent = wp.spatial_vector()
            if p >= 0:
                parent = w.Tw[p]
            w.Tw[m.joint_child[j]] = joint_twist(parent, rows(S, d0, n), entries(v, d0, n), n)

    @law
    def factor(m: EnergyTrees, w: EnergyWork, js: int, je: int, S: wp.array[wp.spatial_vector]):
        """The tree's articulated-body factor of ``M(q) + armature`` at the pose of the columns ``S`` and ``w.inertia``."""
        for j in range(js, je):
            c = m.joint_child[j]
            w.articulated[c] = w.inertia[c]
        for r in range(je - js):
            j = je - 1 - r
            d0 = m.joint_qd_start[j]
            n = m.joint_qd_start[j + 1] - d0
            p = m.joint_parent[j]
            A = factor_step(w.articulated[m.joint_child[j]], rows(S, d0, n), n, d0, p >= 0, m.armature, w.U, w.Dinv)
            if p >= 0:
                w.articulated[p] = w.articulated[p] + A

    @law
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
            d0 = m.joint_qd_start[j]
            n = m.joint_qd_start[j + 1] - d0
            Ui, Di = stored_factor(w.U, w.Dinv, d0, n)
            reduced, carried = solve_up(entries(f, d0, n), w.Fb[m.joint_child[j]], rows(S, d0, n), Ui, Di, n)
            store(w.reduced, d0, n, reduced)
            p = m.joint_parent[j]
            if p >= 0:
                w.Fb[p] = w.Fb[p] + carried
        work = float(0.0)
        for j in range(js, je):
            p = m.joint_parent[j]
            d0 = m.joint_qd_start[j]
            n = m.joint_qd_start[j + 1] - d0
            parent = wp.spatial_vector()
            if p >= 0:
                parent = w.Tw[p]
            Ui, Di = stored_factor(w.U, w.Dinv, d0, n)
            Sj = rows(S, d0, n)
            value = solve_down(entries(w.reduced, d0, n), parent, Ui, Di, n)
            store(x, d0, n, value)
            for a in range(widest):
                if a < n:
                    work += value[a] * f[d0 + a]
            w.Tw[m.joint_child[j]] = joint_twist(parent, Sj, value, n)
        return work

    @law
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
        """Each joint's :func:`end_pose` at the rates ``w.vmid``: the coordinates to ``q1``, the poses to ``w.pose1``."""
        twists(m, w, js, je, w.S0, w.vmid)
        for j in range(js, je):
            c = m.joint_child[j]
            d0 = m.joint_qd_start[j]
            base = joint_base(m, j, parent_of(w.pose1, m.joint_parent[j]), origin)
            v = entries(w.vmid, d0, m.joint_qd_start[j + 1] - d0)
            w.pose1[c] = end_pose(m, j, w.pose0[c], base, w.Tw[c], v, q0, origin, dt, q1)

    def drift_test(
        m: EnergyTrees,
        w: EnergyWork,
        s: EnergySwitch,
        lanes: int,
        q0: wp.array[float],
        qd0: wp.array[float],
        body_q0: wp.array[wp.transform],
        joint_f: wp.array[float],
        v_hat: wp.array[float],
        dt: float,
        first: bool,
    ):
        """Each tree's drift test (the module docstring) every substep, a thread a tree, and its switch
        (:func:`remembered`): every substep the test measures every tree whose drift has not yet passed the budget in
        this call, one already past it staying on with its memory set; a tree that is on joins the on list, an
        actuated one stays off and forgets."""
        t = wp.tid()
        art = s.arts[t]
        js = m.joint_start[art]
        je = m.joint_start[art + 1]
        actuated = int(0)
        for j in range(js, je):
            actuated = actuated | blocked(m, j, joint_f)
        on = int(0)
        over = int(0)
        kept = int(0)
        if actuated == 0 and not first and s.over[t] != 0:
            # Past the budget at a substep of this call already: on to the call's end, no measurement.
            on, over, kept = remembered(s, t, 1, first)
        elif actuated == 0:
            root = m.joint_child[js]
            origin = wp.transform_point(body_q0[root], m.body_com[root])
            g = tree_gravity(m, root)
            free = floating(m, js)
            for j in range(js, je):
                c = m.joint_child[j]
                w.pose0[c] = relative(body_q0[c], origin)
            for j in range(js, je):
                c = m.joint_child[j]
                p = m.joint_parent[j]
                d0 = m.joint_qd_start[j]
                jv = columns(m, j, joint_base(m, j, parent_of(w.pose0, p), origin), q0, qd0, w.S0)
                ja = joint_acceleration(w.S0, d0, m.joint_qd_start[j + 1] - d0, qd0, v_hat, dt)
                V = jv
                A = ja
                if p >= 0:
                    V = w.Tw[p] + jv
                    A = w.Ab[p] + ja
                elif free:
                    A = root_acceleration(jv, ja, g)
                w.Tw[c] = V
                w.Ab[c] = A
            u = wp.vec3(0.0)
            frame_acc = wp.vec3(0.0)
            if free:
                u, frame_acc = frame_rates(w.Tw[root], w.pose0[root])
            drift = float(0.0)
            energy = float(0.0)
            for j in range(js, je):
                c = m.joint_child[j]
                p = m.joint_parent[j]
                Vp = wp.spatial_vector()
                Ap = wp.spatial_vector()
                if p >= 0:
                    Vp = w.Tw[p]
                    Ap = w.Ab[p]
                k = coriolis(w.Tw[c], w.Ab[c], Vp, Ap, p >= 0, u, frame_acc)
                if p >= 0:
                    k = w.kk[p] + k
                w.kk[c] = k
                terms = drift_terms(m, c, w.pose0[c], w.Tw[c], w.Ab[c], k, u, frame_acc)
                drift += terms[0]
                energy += terms[1]
            on, over, kept = remembered(s, t, over_budget(drift, energy, dt), first)
        s.over[t] = over
        s.latched[t] = on
        w.kept[art] = kept
        if on != 0:
            s.on[wp.atomic_add(s.on_count, 0, 1)] = t

    def midpoint_step(
        m: EnergyTrees,
        w: EnergyWork,
        s: EnergySwitch,
        lanes: int,
        units: int,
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
        """The variational midpoint step (the module docstring) of each tree on the on list, a thread a tree, in sub-steps
        from ``dt * units / UNITS``: a sub-step whose fixed point stalls is retried at half length (PhoenX's halvings); a
        taken one ends at its end pose and exact end rates, the next one's start. ``qd1`` holds the post-row rates on
        entry, the tree's output state on exit."""
        i = wp.tid()
        if i >= s.on_count[0]:
            return
        art = s.arts[s.on[i]]
        js = m.joint_start[art]
        je = m.joint_start[art + 1]
        root = m.joint_child[js]
        origin = wp.transform_point(body_q0[root], m.body_com[root])
        g = tree_gravity(m, root)
        # The start pose's columns and inertias, the factor (kept: the last substep's end factor, at this pose).
        for j in range(js, je):
            c = m.joint_child[j]
            w.pose0[c] = relative(body_q0[c], origin)
        for j in range(js, je):
            c = m.joint_child[j]
            w.inertia[c] = body_inertia(m, c, w.pose0[c])
            columns(m, j, joint_base(m, j, parent_of(w.pose0, m.joint_parent[j]), origin), q0, qd0, w.S0)
        if w.kept[art] == 0:
            factor(m, w, js, je, w.S0)
        # The target T = M0 (v + v_out - v_hat) + h J0^T (G + f): the post-row momentum less the products.
        for j in range(js, je):
            for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
                w.vmid[d] = qd0[d] + qd1[d] - v_hat[d]
        twists(m, w, js, je, w.S0, w.vmid)
        for j in range(js, je):
            c = m.joint_child[j]
            w.Mb[c] = body_load(m, c, w.pose0[c], w.inertia[c], w.Tw[c], body_f, g, dt)
        subtree_sums(m, w, js, je)
        for j in range(js, je):
            d0 = m.joint_qd_start[j]
            n = m.joint_qd_start[j + 1] - d0
            T = momentum(rows(w.S0, d0, n), w.Mb[m.joint_child[j]], n, d0, m.armature, entries(w.vmid, d0, n))
            store(w.target, d0, n, T)
        # The fixed point starts halfway between v_start = M0^-1 T (the predictor's free motion) and v_out (the restart
        # guess ``vs``); the sub-steps start at the start coordinates (``qs``).
        solve(m, w, js, je, w.S0, w.target, w.dx)
        scale = float(0.0)
        for j in range(js, je):
            for k in range(m.joint_q_start[j], m.joint_q_start[j + 1]):
                w.qs[k] = q0[k]
            for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
                scale += w.target[d] * w.dx[d]
                w.vmid[d] = 0.5 * (w.dx[d] + qd1[d])
                w.vs[d] = w.vmid[d]
        left = int(UNITS)
        size = int(units)
        total = int(0)
        while left > 0:
            size = wp.min(size, left)
            h = dt * float(size) / float(UNITS)
            previous = float(3.4e38)
            it = int(0)
            while it < ITERATIONS:
                end_poses(m, w, js, je, w.qs, origin, h, q1)
                for j in range(js, je):
                    c = m.joint_child[j]
                    p = step_momentum(m, c, w.pose0[c], w.pose1[c], h)
                    w.Mb[c] = wrench_shift(p, wp.transform_point(w.pose0[c], m.body_com[c]))
                subtree_sums(m, w, js, je)
                for j in range(js, je):
                    d0 = m.joint_qd_start[j]
                    n = m.joint_qd_start[j + 1] - d0
                    r = residual_of(
                        entries(w.target, d0, n),
                        rows(w.S0, d0, n),
                        w.Mb[m.joint_child[j]],
                        n,
                        d0,
                        m.armature,
                        entries(w.vmid, d0, n),
                    )
                    store(w.rhs, d0, n, r)
                residual = solve(m, w, js, je, w.S0, w.rhs, w.dx)
                it += 1
                if residual > previous:
                    # The residual stopped falling: the float32 floor, or a stall.
                    break
                for j in range(js, je):
                    for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
                        w.vmid[d] = w.vmid[d] + w.dx[d]
                previous = residual
                if residual <= TOLERANCE * scale:
                    break
            total += it
            # Stopped above the float32 floor at the sub-step's length (a stall): the sub-step again at half length from
            # the same start guess, down to dt / UNITS (taken there).
            floor = TOLERANCE * scale
            if previous > floor and size > 1:
                moment = float(0.0)
                for j in range(js, je):
                    c = m.joint_child[j]
                    x = wp.transform_point(w.pose0[c], m.body_com[c])
                    moment += m.body_mass[c] * wp.dot(x, x)
                floor += (ROUNDING / h) * (ROUNDING / h) * moment
            if previous > floor and size > 1:
                size = size // 2
                for j in range(js, je):
                    for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
                        w.vmid[d] = w.vs[d]
            else:
                # The sub-step's end: its poses about the end's origin (a free root's rates are its centre of mass's, which
                # moved), each body's step momentum there, and the exact end rates M(q1) v1 = J(q1)^T p by the factor at
                # the end pose.
                end_poses(m, w, js, je, w.qs, origin, h, q1)
                shift = wp.transform_point(w.pose1[root], m.body_com[root])
                for j in range(js, je):
                    c = m.joint_child[j]
                    X1 = w.pose1[c]
                    body_q1[c] = wp.transform(wp.transform_get_translation(X1) + origin, wp.transform_get_rotation(X1))
                    p = step_momentum(m, c, w.pose0[c], X1, h)
                    w.pose1[c] = relative(X1, shift)
                    w.Mb[c] = wrench_shift(p, wp.transform_point(w.pose1[c], m.body_com[c]))
                    w.inertia[c] = body_inertia(m, c, w.pose1[c])
                for j in range(js, je):
                    base = joint_base(m, j, parent_of(w.pose1, m.joint_parent[j]), origin + shift)
                    columns(m, j, base, q1, qd0, w.S1)
                factor(m, w, js, je, w.S1)
                subtree_sums(m, w, js, je)
                for j in range(js, je):
                    d0 = m.joint_qd_start[j]
                    n = m.joint_qd_start[j + 1] - d0
                    T = momentum(rows(w.S1, d0, n), w.Mb[m.joint_child[j]], n, d0, m.armature, entries(w.vmid, d0, n))
                    store(w.rhs, d0, n, T)
                solve(m, w, js, je, w.S1, w.rhs, qd1)
                left -= size
                if left > 0:
                    # The next sub-step starts at this end: its pose, coordinates, columns and factor, its end momentum
                    # the target and its end rates the start guess.
                    origin = origin + shift
                    scale = float(0.0)
                    for j in range(js, je):
                        c = m.joint_child[j]
                        w.pose0[c] = w.pose1[c]
                        for k in range(m.joint_q_start[j], m.joint_q_start[j + 1]):
                            w.qs[k] = q1[k]
                        for d in range(m.joint_qd_start[j], m.joint_qd_start[j + 1]):
                            w.S0[d] = w.S1[d]
                            w.target[d] = w.rhs[d]
                            scale += w.rhs[d] * qd1[d]
                            w.vmid[d] = qd1[d]
                            w.vs[d] = qd1[d]
        wp.atomic_add(w.iterations, 0, total)
        for j in range(js, je):
            c = m.joint_child[j]
            twist = w.Tw[c]
            body_qd1[c] = wp.spatial_vector(
                point_velocity(twist, wp.transform_point(w.pose1[c], m.body_com[c])), wp.spatial_bottom(twist)
            )
        cache_valid[art] = 0

    @law
    def factor_lanes(
        own: wp.spatial_matrix,
        S: wp.spatial_matrix,
        n: int,
        d0: int,
        parent: bool,
        children: wp.uint32,
        depth: int,
        levels: int,
        families: int,
        lanes: int,
        armature: wp.array[float],
        U: wp.array[wp.spatial_vector],
        Dinv: wp.array2d[float],
    ):
        """The tree's articulated-body factor, leaf to root: each joint's :func:`factor_step` on its inertia plus its
        children's projected inertias."""
        projected = own
        for r in range(levels + 1):
            A = from_children(own, projected, children, families, lanes)
            if depth == levels - r:
                projected = factor_step(A, S, n, d0, parent, armature, U, Dinv)

    @law
    def solve_lanes(
        f: _vec6,
        S: wp.spatial_matrix,
        n: int,
        d0: int,
        parent_lane: int,
        children: wp.uint32,
        depth: int,
        levels: int,
        families: int,
        lanes: int,
        U: wp.array[wp.spatial_vector],
        Dinv: wp.array2d[float],
    ):
        """:func:`solve` a lane a joint: the joint's solution and its body's twist."""
        Ui, Di = stored_factor(U, Dinv, d0, n)
        carried = wp.spatial_vector()
        reduced = _vec6(0.0)
        for r in range(levels + 1):
            bias = from_children(wp.spatial_vector(), carried, children, families, lanes)
            if depth == levels - r:
                reduced, carried = solve_up(f, bias, S, Ui, Di, n)
        x = _vec6(0.0)
        twist = wp.spatial_vector()
        for level in range(levels + 1):
            parent = lane_value(twist, wp.max(parent_lane, 0), lanes)
            if depth == level:
                if parent_lane < 0:
                    parent = wp.spatial_vector()
                x = solve_down(reduced, parent, Ui, Di, n)
                twist = joint_twist(parent, S, x, n)
        return x, twist

    @law
    def joint_sum(values: _vec6, n: int, joints: int, lanes: int) -> float:
        """The sum of every joint's coordinate ``values`` in joint order (the serial loops' order), on every lane."""
        total = float(0.0)
        for lane in range(joints):
            count = lane_read(n, lane, lanes)
            for a in range(widest):
                value = lane_read(values[a], lane, lanes)
                if a < count:
                    total += value
        return total

    @law
    def end_poses_lanes(
        m: EnergyTrees,
        j: int,
        pose0: wp.transform,
        pose1: wp.transform,
        S: wp.spatial_matrix,
        v: _vec6,
        n: int,
        parent_lane: int,
        depth: int,
        levels: int,
        lanes: int,
        q0: wp.array[float],
        origin: wp.vec3,
        dt: float,
        q1: wp.array[float],
    ):
        """:func:`end_poses` a lane a joint, root to leaf: the joint's body twist at ``v`` and its end pose."""
        twist = wp.spatial_vector()
        for level in range(levels + 1):
            parent = lane_value(twist, wp.max(parent_lane, 0), lanes)
            parent_pose = lane_value(pose1, wp.max(parent_lane, 0), lanes)
            if depth == level:
                if parent_lane < 0:
                    parent = wp.spatial_vector()
                twist = joint_twist(parent, S, v, n)
                pose1 = end_pose(m, j, pose0, joint_base(m, j, parent_pose, origin), twist, v, q0, origin, dt, q1)
        return twist, pose1

    def drift_test_lanes(
        m: EnergyTrees,
        w: EnergyWork,
        s: EnergySwitch,
        lanes: int,
        q0: wp.array[float],
        qd0: wp.array[float],
        body_q0: wp.array[wp.transform],
        joint_f: wp.array[float],
        v_hat: wp.array[float],
        dt: float,
        first: bool,
    ):
        """:func:`drift_test` a lane a joint."""
        thread = wp.tid()
        t = thread // lanes
        lane = thread - t * lanes
        art = s.arts[t]
        js = m.joint_start[art]
        joints = m.joint_start[art + 1] - js
        idle = lane >= joints
        j = js + wp.min(lane, joints - 1)
        flag = int(0)
        if not idle:
            flag = blocked(m, j, joint_f)
        on = int(0)
        over = int(0)
        kept = int(0)
        actuated = lane_any(flag != 0, lanes)
        if not actuated and not first and s.over[t] != 0:
            on, over, kept = remembered(s, t, 1, first)
        elif not actuated:
            levels = s.levels[t]
            depth = m.depth[j]
            if idle:
                depth = -1
            pl = m.parent_lane[j]
            root = m.joint_child[js]
            origin = wp.transform_point(body_q0[root], m.body_com[root])
            g = tree_gravity(m, root)
            free = floating(m, js)
            c = m.joint_child[j]
            p = m.joint_parent[j]
            pose0 = relative(body_q0[c], origin)
            parent_pose = wp.transform_identity()
            if p >= 0:
                parent_pose = relative(body_q0[p], origin)
            jv = wp.spatial_vector()
            ja = wp.spatial_vector()
            if not idle:
                d0 = m.joint_qd_start[j]
                jv = columns(m, j, joint_base(m, j, parent_pose, origin), q0, qd0, w.S0)
                ja = joint_acceleration(w.S0, d0, m.joint_qd_start[j + 1] - d0, qd0, v_hat, dt)
            A = ja
            if pl < 0 and free:
                A = root_acceleration(jv, ja, g)
            V = from_parent(jv, jv, pl, depth, levels, lanes)
            A = from_parent(A, ja, pl, depth, levels, lanes)
            u = wp.vec3(0.0)
            frame_acc = wp.vec3(0.0)
            if free:
                u, frame_acc = frame_rates(lane_value(V, 0, lanes), relative(body_q0[root], origin))
            Vp = lane_value(V, wp.max(pl, 0), lanes)
            Ap = lane_value(A, wp.max(pl, 0), lanes)
            own = coriolis(V, A, Vp, Ap, pl >= 0, u, frame_acc)
            k = from_parent(own, own, pl, depth, levels, lanes)
            terms = drift_terms(m, c, pose0, V, A, k, u, frame_acc)
            drift = float(0.0)
            energy = float(0.0)
            for source in range(joints):
                drift += lane_read(terms[0], source, lanes)
                energy += lane_read(terms[1], source, lanes)
            on, over, kept = remembered(s, t, over_budget(drift, energy, dt), first)
        if lane == 0:
            s.over[t] = over
            s.latched[t] = on
            w.kept[art] = kept
            if on != 0:
                s.on[wp.atomic_add(s.on_count, 0, 1)] = t

    def midpoint_step_lanes(
        m: EnergyTrees,
        w: EnergyWork,
        s: EnergySwitch,
        lanes: int,
        units: int,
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
        """:func:`midpoint_step` a lane a joint, its whole step only (``units`` is the serial one's): every value that
        passes between joints by the lane group's reads, a joint's columns, factor and coordinates in its lane. A tree
        whose fixed point stalls goes on the retry list, which the serial kernel steps in halves from ``dt / 2``."""
        thread = wp.tid()
        i = thread // lanes
        lane = thread - i * lanes
        if i >= s.on_count[0]:
            return
        t = s.on[i]
        art = s.arts[t]
        js = m.joint_start[art]
        joints = m.joint_start[art + 1] - js
        idle = lane >= joints
        j = js + wp.min(lane, joints - 1)
        d0 = m.joint_qd_start[j]
        n = m.joint_qd_start[j + 1] - d0
        levels = s.levels[t]
        families = s.families[t]
        depth = m.depth[j]
        children = m.children[j]
        if idle:
            depth = -1
            children = wp.uint32(0)
        pl = m.parent_lane[j]
        parent = pl >= 0
        root = m.joint_child[js]
        origin = wp.transform_point(body_q0[root], m.body_com[root])
        g = tree_gravity(m, root)
        c = m.joint_child[j]
        p = m.joint_parent[j]
        com = m.body_com[c]
        # The start pose's columns and inertia, the factor (kept: the last substep's end factor, at this pose).
        pose0 = relative(body_q0[c], origin)
        parent_pose = wp.transform_identity()
        if p >= 0:
            parent_pose = relative(body_q0[p], origin)
        inertia = body_inertia(m, c, pose0)
        if not idle:
            columns(m, j, joint_base(m, j, parent_pose, origin), q0, qd0, w.S0)
        S0 = rows(w.S0, d0, n)
        if w.kept[art] == 0:
            factor_lanes(inertia, S0, n, d0, parent, children, depth, levels, families, lanes, m.armature, w.U, w.Dinv)
        # The target T = M0 (v + v_out - v_hat) + h J0^T (G + f).
        out = entries(qd1, d0, n)
        vmid = entries(qd0, d0, n) + out - entries(v_hat, d0, n)
        twist = joint_twist(wp.spatial_vector(), S0, vmid, n)
        for level in range(1, levels + 1):
            above = lane_value(twist, wp.max(pl, 0), lanes)
            if depth == level:
                twist = joint_twist(above, S0, vmid, n)
        total = subtree_sum(
            body_load(m, c, pose0, inertia, twist, body_f, g, dt), children, depth, levels, families, lanes
        )
        target = momentum(S0, total, n, d0, m.armature, vmid)
        # The fixed point starts halfway between v_start = M0^-1 T and v_out.
        dx, twist = solve_lanes(target, S0, n, d0, pl, children, depth, levels, families, lanes, w.U, w.Dinv)
        scale = joint_sum(wp.cw_mul(target, dx), n, joints, lanes)
        vmid = 0.5 * (dx + out)
        previous = float(3.4e38)
        it = int(0)
        pose1 = pose0
        while it < ITERATIONS:
            twist, pose1 = end_poses_lanes(
                m, j, pose0, pose1, S0, vmid, n, pl, depth, levels, lanes, q0, origin, dt, q1
            )
            Mb = wrench_shift(step_momentum(m, c, pose0, pose1, dt), wp.transform_point(pose0, com))
            total = subtree_sum(Mb, children, depth, levels, families, lanes)
            rhs = residual_of(target, S0, total, n, d0, m.armature, vmid)
            dx, twist = solve_lanes(rhs, S0, n, d0, pl, children, depth, levels, families, lanes, w.U, w.Dinv)
            residual = joint_sum(wp.cw_mul(dx, rhs), n, joints, lanes)
            it += 1
            if residual > previous:
                # The residual stopped falling: the float32 floor, or a stall.
                break
            vmid = vmid + dx
            previous = residual
            if residual <= TOLERANCE * scale:
                break
        if lane == 0:
            wp.atomic_add(w.iterations, 0, it)
        if previous > TOLERANCE * scale:
            # Stopped above the float32 floor (a stall): the tree goes on the retry list, which the serial schedule steps
            # in halves, and its output is left to it.
            xc = wp.transform_point(pose0, com)
            moment = joint_sum(_vec6(m.body_mass[c] * wp.dot(xc, xc), 0.0, 0.0, 0.0, 0.0, 0.0), 1, joints, lanes)
            if previous > TOLERANCE * scale + (ROUNDING / dt) * (ROUNDING / dt) * moment:
                if lane == 0:
                    w.retry[wp.atomic_add(w.retry_count, 0, 1)] = t
                return
        # The end: poses about the end's origin, each body's step momentum there, the exact end rates by the end factor.
        twist, pose1 = end_poses_lanes(m, j, pose0, pose1, S0, vmid, n, pl, depth, levels, lanes, q0, origin, dt, q1)
        shift = wp.transform_point(lane_value(pose1, 0, lanes), m.body_com[root])
        if not idle:
            body_q1[c] = wp.transform(wp.transform_get_translation(pose1) + origin, wp.transform_get_rotation(pose1))
        moved = relative(pose1, shift)
        Mb = wrench_shift(step_momentum(m, c, pose0, pose1, dt), wp.transform_point(moved, com))
        parent_moved = lane_value(moved, wp.max(pl, 0), lanes)
        if not idle:
            columns(m, j, joint_base(m, j, parent_moved, origin + shift), q1, qd0, w.S1)
        S1 = rows(w.S1, d0, n)
        factor_lanes(
            body_inertia(m, c, moved),
            S1,
            n,
            d0,
            parent,
            children,
            depth,
            levels,
            families,
            lanes,
            m.armature,
            w.U,
            w.Dinv,
        )
        total = subtree_sum(Mb, children, depth, levels, families, lanes)
        rhs = momentum(S1, total, n, d0, m.armature, vmid)
        x, twist = solve_lanes(rhs, S1, n, d0, pl, children, depth, levels, families, lanes, w.U, w.Dinv)
        if not idle:
            store(qd1, d0, n, x)
            body_qd1[c] = wp.spatial_vector(
                point_velocity(twist, wp.transform_point(moved, com)), wp.spatial_bottom(twist)
            )
        if lane == 0:
            cache_valid[art] = 0

    kernels = (drift_test, midpoint_step, drift_test_lanes, midpoint_step_lanes)
    return key, {kernel.__name__: kernel for kernel in kernels}


def schedule_kernels(counts: tuple[int, ...]) -> tuple[wp.Kernel, ...]:
    """:func:`schedule_laws`' kernels (serial test and step, lane test and step), each a module of its own compiled
    with this module's options (its fused multiply-adds among them): one built again under equal options is the one
    built before."""
    key, kernels = schedule_laws(counts)
    options = dict(wp.get_module_options(__name__))
    return tuple(python_kernel(kernel, f"{name}_{key}", module_options=options) for name, kernel in kernels.items())


# ---------------------------------------------------------------------------------------------------------------------
# The trees and their schedules
# ---------------------------------------------------------------------------------------------------------------------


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
    # A coordinate's actuator (its target mode, JointTargetMode.NONE = 0, and drive gains) and passive spring or damper.
    drives = [
        getattr(model, name, None)
        for name in ("joint_target_mode", "joint_target_ke", "joint_target_kd", "joint_stiffness", "joint_damping")
    ]
    drives = [zeros if drive is None else drive.numpy() for drive in drives]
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
        if any(np.any(drive[dofs] != 0) for drive in drives):
            continue
        trees.append(art)
    return np.asarray(trees, dtype=np.int32)


class Schedule(NamedTuple):
    """One schedule's kernels, its trees, the lanes a tree takes (1: a thread a tree) and its first sub-step's length
    in ``dt / UNITS``."""

    test: Any
    step: Any
    switch: EnergySwitch
    count: int
    lanes: int
    block: int
    units: int


class VariationalStep:
    """The energy-keeping step of one solver's tree factor (the module docstring): its tables, its scratch, its
    schedules and their launches."""

    def __init__(self, factor):
        model = factor.model
        device = model.device
        self.device = device
        arts = eligible_trees(model)
        self.count = int(arts.size)
        self.schedules = self.steps = self.counts = ()
        if not self.count:
            return
        bodies, dofs, joint_count = (
            max(1, int(n)) for n in (model.body_count, model.joint_dof_count, model.joint_count)
        )
        start = model.articulation_start.numpy()
        parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
        # Each joint's lane facts and each tree's deepest level and most children.
        depth = np.zeros(joint_count, dtype=np.int32)
        parent_lane = np.full(joint_count, -1, dtype=np.int32)
        children = np.zeros(joint_count, dtype=np.uint32)
        levels, families = np.zeros(arts.size, dtype=np.int32), np.zeros(arts.size, dtype=np.int32)
        for t, art in enumerate(arts):
            js, je = int(start[art]), int(start[art + 1])
            joint_of = {int(child[j]): j for j in range(js, je)}
            for j in range(js + 1, je):
                above = joint_of[int(parent[j])]
                depth[j] = depth[above] + 1
                parent_lane[j] = above - js
                if j - js < LANES:
                    children[above] |= np.uint32(1 << (j - js))
            levels[t] = depth[js:je].max()
            families[t] = max(int(np.count_nonzero(parent[js:je] == child[j])) for j in range(js, je))
        zeros = wp.zeros(dofs, dtype=wp.float32, device=device)
        m = EnergyTrees()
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
        m.depth = wp.array(depth, dtype=int, device=device)
        m.parent_lane = wp.array(parent_lane, dtype=int, device=device)
        m.children = wp.array(children, dtype=wp.uint32, device=device)
        w = EnergyWork()

        def z(n, dtype):
            return wp.zeros(n, dtype=dtype, device=device)

        w.pose0, w.pose1 = z(bodies, wp.transform), z(bodies, wp.transform)
        w.S0, w.S1, w.U = z(dofs, wp.spatial_vector), z(dofs, wp.spatial_vector), z(dofs, wp.spatial_vector)
        w.inertia, w.articulated = z(bodies, wp.spatial_matrix), z(bodies, wp.spatial_matrix)
        w.Dinv = wp.zeros((dofs, 6), dtype=wp.float32, device=device)
        w.Fb, w.Tw, w.Ab, w.kk, w.Mb = (z(bodies, wp.spatial_vector) for _ in range(5))
        w.reduced, w.target, w.vmid, w.rhs, w.dx, w.vs = (z(dofs, wp.float32) for _ in range(6))
        w.qs = z(max(1, int(model.joint_coord_count)), wp.float32)
        w.iterations = z(1, wp.int32)
        w.kept = z(max(1, int(model.articulation_count)), wp.int32)
        self.trees, self.work = m, w
        # A tree up to a warp's joints takes the lane schedule on CUDA, four trees a warp at least; the others, and
        # every tree on the CPU, the serial one.
        joints = start[arts + 1] - start[arts]
        laned = (joints <= LANES) & device.is_cuda
        width = 4
        while width < joints[laned].max(initial=0):
            width *= 2
        # The kernels at the coordinate counts the trees' joints hold.
        held = np.concatenate([np.arange(start[art], start[art + 1]) for art in arts])
        self.counts = tuple(int(n) for n in np.unique(np.diff(model.joint_qd_start.numpy())[held]))
        drift_test, midpoint_step, drift_test_lanes, midpoint_step_lanes = schedule_kernels(self.counts)
        kinds = [
            k
            for k in (
                (laned, drift_test_lanes, midpoint_step_lanes, width, 64),
                (~laned, drift_test, midpoint_step, 1, 256),
            )
            if k[0].any()
        ]
        # The schedules' on counts and the retry list's count in one array: one clear a substep.
        self.on_counts = z(len(kinds) + 1, wp.int32)
        schedules = []
        for k, (chosen, test, step, lanes, block) in enumerate(kinds):
            s = EnergySwitch()
            s.arts = wp.array(arts[chosen], dtype=int, device=device)
            s.levels = wp.array(levels[chosen], dtype=int, device=device)
            s.families = wp.array(families[chosen], dtype=int, device=device)
            s.latched, s.on = z(int(chosen.sum()), wp.int32), z(int(chosen.sum()), wp.int32)
            s.over = z(int(chosen.sum()), wp.int32)
            s.on_count = self.on_counts[k : k + 1]
            schedules.append(Schedule(test, step, s, int(chosen.sum()), lanes, block, UNITS))
        self.schedules = tuple(schedules)
        # The lane schedule's stalled trees (its retry list, the list's count the on counts' last): its whole step
        # already stalled, the serial kernel steps them in halves from dt / 2, after it.
        lane = self.schedules[0]
        w.retry, w.retry_count = z(lane.count, wp.int32), self.on_counts[len(kinds) :]
        self.steps = self.schedules
        if lane.lanes > 1:
            retry = EnergySwitch()
            retry.arts, retry.on, retry.on_count = lane.switch.arts, w.retry, w.retry_count
            self.steps += (Schedule(None, midpoint_step, retry, lane.count, 1, 256, UNITS // 2),)

    def test(self, state_in, control, dt: float, v_hat: wp.array, first: bool) -> None:
        """The drift test of every eligible tree; ``first``: the call's first substep."""
        joint_f = control.joint_f if control is not None and control.joint_f is not None else self.no_force
        self.on_counts.zero_()
        for s in self.schedules:
            wp.launch(
                s.test,
                dim=s.count * s.lanes,
                inputs=[
                    self.trees,
                    self.work,
                    s.switch,
                    s.lanes,
                    state_in.joint_q,
                    state_in.joint_qd,
                    state_in.body_q,
                    joint_f,
                    v_hat,
                    dt,
                    first,
                ],
                block_dim=s.block,
                device=self.device,
            )

    def step(self, factor, state_in, state_out, dt: float, v_hat: wp.array) -> None:
        """The midpoint step of the trees that are on, then the lane schedule's stalled ones: their output state."""
        for s in self.steps:
            wp.launch(
                s.step,
                dim=s.count * s.lanes,
                inputs=[
                    self.trees,
                    self.work,
                    s.switch,
                    s.lanes,
                    s.units,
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
                block_dim=s.block,
                device=self.device,
            )
