# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A free body's laws on its words, written once (:data:`FREE_LAW`): Warp kernels call the functions, native code
``FreeLaw::law(...)``.

A free body (a free rigid body: one body on a free joint, or a welded composite as the one rigid body it is) has
coordinates its centre of mass's velocity and its angular velocity along its anchor's axes ``A``; its mass matrix is
block diagonal and its factor is its words (:data:`free_words`).
"""

import warp as wp

from .law_source import LawFamily

free_words = wp.types.vector(length=13, dtype=wp.float32)
"""A free body's words (a tree of :data:`FREE_BODY_WALK`): its factor, 1/sqrt of each linear coordinate's mass (3) and
the inverse of the upper (reverse-order) Cholesky root ``U`` of its angular block (``I = U U^T``, its inertia about its
centre of mass in its coordinates' axes with their added diagonal; ``U^-1``'s upper triangle 00 01 02 11 12 22, 6),
then its coordinates' axes, the anchor's rotation ``A`` (a quaternion, 4). A free body's coordinates are its centre of
mass's velocity and its angular velocity along ``A``'s axes, and its tree's origin is its centre of mass
(:attr:`WalkTrees.origin`), so its factor ``L`` is block diagonal and these words are all of it: a row's whitened
response ``z = L^-1 S^T J^T`` is ``(s * A^T d, U^-1 A^T (r x d))``, ``r`` the lever from the origin (:func:`free_row`;
natively ``FREE_ROW``), a change ``du`` leaves as ``L^-T du`` (:func:`free_leave`), a wrench about the origin enters as
``L^-1 S^T Q`` (``FREE_ROW``) and coordinate velocities ``v`` are the twist ``S v`` about the origin
(:func:`free_twist`)."""


@wp.func
def free_words_of(
    X: wp.transform,
    mass: float,
    inertia: wp.mat33,
    axes: wp.quat,
    added_lin: wp.vec3,
    added_ang: wp.vec3,
) -> free_words:
    """A free body's words at pose ``X`` (:data:`free_words`): its mass and body-frame inertia about its centre of
    mass, its coordinates' ``axes``, and each coordinate's added diagonal (armature and drive
    stiffness, ``added_lin``, ``added_ang``)."""
    R = wp.quat_to_matrix(wp.quat_inverse(axes) * wp.transform_get_rotation(X))
    I = R * inertia * wp.transpose(R)
    # The upper root of I (I = U U^T, U upper), last axis first.
    u22 = wp.sqrt(I[2, 2] + added_ang[2])
    u12 = I[1, 2] / u22
    u02 = I[0, 2] / u22
    u11 = wp.sqrt(I[1, 1] + added_ang[1] - u12 * u12)
    u01 = (I[0, 1] - u02 * u12) / u11
    u00 = wp.sqrt(I[0, 0] + added_ang[0] - u01 * u01 - u02 * u02)
    n00 = 1.0 / u00
    n11 = 1.0 / u11
    n22 = 1.0 / u22
    w = free_words()
    w[0] = 1.0 / wp.sqrt(mass + added_lin[0])
    w[1] = 1.0 / wp.sqrt(mass + added_lin[1])
    w[2] = 1.0 / wp.sqrt(mass + added_lin[2])
    w[3] = n00
    w[4] = -u01 * n00 * n11
    w[5] = (u01 * u12 * n11 - u02) * n00 * n22
    w[6] = n11
    w[7] = -u12 * n11 * n22
    w[8] = n22
    w[9] = axes[0]
    w[10] = axes[1]
    w[11] = axes[2]
    w[12] = axes[3]
    return w


FREE_LAW = LawFamily("FreeLaw")
"""A free body's laws on its words (:data:`free_words`), written once: Warp kernels call the functions, native code
``FreeLaw::law(...)`` (``FREE_ROW``, the leave's, the seed's and the enter's free branches, the forest's words case)."""


@FREE_LAW.law
def free_upper(w: free_words, x: wp.vec3) -> wp.vec3:
    """``U^-1 x`` of a free body's words."""
    return wp.vec3(w[3] * x[0] + w[4] * x[1] + w[5] * x[2], w[6] * x[1] + w[7] * x[2], w[8] * x[2])


@FREE_LAW.law
def free_upper_t(w: free_words, x: wp.vec3) -> wp.vec3:
    """``U^-T x`` of a free body's words."""
    return wp.vec3(w[3] * x[0], w[4] * x[0] + w[6] * x[1], w[5] * x[0] + w[7] * x[1] + w[8] * x[2])


@FREE_LAW.law
def free_cover(w: free_words, wrench: wp.spatial_vector) -> wp.spatial_vector:
    """``S^T Q`` of a wrench ``Q`` about a free body's centre of mass (force first): its force and moment along its
    coordinates' axes ``A`` (words 9-12)."""
    axes = wp.quat(w[9], w[10], w[11], w[12])
    return wp.spatial_vector(
        wp.quat_rotate_inv(axes, wp.spatial_top(wrench)), wp.quat_rotate_inv(axes, wp.spatial_bottom(wrench))
    )


@FREE_LAW.law
def free_down(w: free_words, x: wp.spatial_vector) -> wp.spatial_vector:
    """``L^-1 x`` of a free body's words: a covector on its coordinates whitened (``s x_lin``, ``U^-1 x_ang``)."""
    a = free_upper(w, wp.spatial_bottom(x))
    return wp.spatial_vector(wp.vec3(w[0] * x[0], w[1] * x[1], w[2] * x[2]), a)


@FREE_LAW.law
def free_leave(w: free_words, du: wp.spatial_vector) -> wp.spatial_vector:
    """A free body's change in its coordinates of a change ``du`` in the walk's, ``L^-T du`` (linear first)."""
    a = free_upper_t(w, wp.spatial_bottom(du))
    return wp.spatial_vector(wp.vec3(w[0] * du[0], w[1] * du[1], w[2] * du[2]), a)


@FREE_LAW.law
def free_solve(w: free_words, x: wp.spatial_vector) -> wp.spatial_vector:
    """``H^-1 x = L^-T L^-1 x`` of a free body's words: its response to coordinate forces ``x``."""
    return free_leave(w, free_down(w, x))


@FREE_LAW.law
def free_enter(w: free_words, v: wp.spatial_vector) -> wp.spatial_vector:
    """``L^T v`` of a free body's words: coordinate velocities ``v`` in the walk's coordinates (``free_leave``
    inverted: ``v_lin / s``, ``U^T v_ang`` by substitution on ``U^-T``)."""
    u3 = v[3] / w[3]
    u4 = (v[4] - w[4] * u3) / w[6]
    u5 = (v[5] - w[5] * u3 - w[7] * u4) / w[8]
    return wp.spatial_vector(wp.vec3(v[0] / w[0], v[1] / w[1], v[2] / w[2]), wp.vec3(u3, u4, u5))


@FREE_LAW.law
def free_twist(w: free_words, v: wp.spatial_vector) -> wp.spatial_vector:
    """A free body's twist about its centre of mass (its tree's origin; linear first) of coordinate velocities ``v``,
    ``S v``."""
    axes = wp.quat(w[9], w[10], w[11], w[12])
    return wp.spatial_vector(wp.quat_rotate(axes, wp.spatial_top(v)), wp.quat_rotate(axes, wp.spatial_bottom(v)))


@wp.func
def free_row(w: free_words, d: wp.vec3, lever: wp.vec3, torque: int):
    """A row's side on a free body (:data:`free_words`): the row along ``d`` at ``lever`` from its centre of mass (a
    ``torque`` about ``d``), its covector on the coordinates ``S^T J^T`` (linear, angular: ``A^T d`` and
    ``A^T (lever x d)``, :func:`free_cover`) and its whitened response ``z = L^-1 S^T J^T`` (:func:`free_down`)."""
    wrench = wp.spatial_vector(d, wp.cross(lever, d))
    if torque != 0:
        wrench = wp.spatial_vector(wp.vec3(0.0), d)
    j = free_cover(w, wrench)
    z = free_down(w, j)
    return wp.spatial_top(j), wp.spatial_bottom(j), wp.spatial_top(z), wp.spatial_bottom(z)
