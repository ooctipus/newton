# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A free body's integrate on its words (:data:`.factor.walk.free_words`): a free rigid body, one body on a free joint
or a welded composite (a free root holding all of its tree's coordinates, its other joints welds) as the one rigid body
it is.

A free body's solver coordinates are its centre of mass's velocity ``v`` and its angular velocity ``w`` along its
anchor's axes ``A``; its mass matrix is block diagonal, ``diag(m + R_lin, A^T I_w A + R_ang)``, and its factor is its
words (a composite's mass, centre of mass and inertia, :func:`free_composite`). So its step needs no tree: the begin
publishes its input poses (its welds placed on its root by the held tree's fixed-joint pose law); the predict
(:func:`free_predict`) forms the words at the step's pose and the predictor ``v_hat = qd + dt H^-1 (Q - c) + dt (w x
v)`` (the coordinate forces: its bodies' external wrenches and weights at its centre of mass, its joint and control
forces, its velocity product and its turns' gyroscopic moment, :func:`.spatial_laws.turn_moment`; the free root's
transport, :func:`.spatial_laws.free_root_transport`); and the finish (:func:`free_finish`) leaves the sweeps' change
(``v = v_hat + L^-T du``; under the audit the step's one leave does, as for a held group's tree), integrates its centre
of mass and its turn (:func:`.factor.kernels.free_root_integrate`) and publishes its poses, its twists and its tree's
origin. The public ``joint_qd`` is its root's, ``v_root = v + w x (x_root - x)``, converted only at the predict and the
finish; for a one-body free body every conversion is the identity. Every term is the held tree's own law, taken at one
rigid body.
"""

from __future__ import annotations

import warp as wp

from ...sim import BodyFlags
from . import cached_state_binding, field_group
from .factor.kernels import free_root_integrate
from .factor.walk import WalkTrees, leave_free_body
from .free_laws import free_solve, free_twist, free_words, free_words_of
from .publication_data import PublicationData
from .spatial_laws import free_root_transport, joint_frame_pose, transform_compose, turn_moment, weight_fraction
from .tree_kinetic_owner import publish_twists
from .tree_kinetic_state import ForceInput


@wp.func
def _coordinates(values: wp.array[float], d0: int) -> wp.spatial_vector:
    """A free body's six coordinate values from ``d0``."""
    return wp.spatial_vector(values[d0], values[d0 + 1], values[d0 + 2], values[d0 + 3], values[d0 + 4], values[d0 + 5])


@wp.func
def free_composite(
    joint: int,
    end: int,
    joint_child: wp.array[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
):
    """A free body's mass, the offset of its centre of mass from its root body's and its inertia about it, both in
    its root body's frame: its root joint ``joint``'s child and the bodies its welds ``joint + 1 .. end`` hold at
    their poses ``body_q`` (a one-body free body's own, exactly)."""
    root = joint_child[joint]
    X = wp.transform_inverse(body_q[root])
    mass = body_mass[root]
    first = wp.vec3(0.0)
    inertia = body_inertia[root]
    for j in range(joint + 1, end):
        b = joint_child[j]
        T = wp.transform_multiply(X, body_q[b])
        m = body_mass[b]
        d = wp.transform_point(T, body_com[b]) - body_com[root]
        R = wp.quat_to_matrix(wp.transform_get_rotation(T))
        mass += m
        first += m * d
        inertia += R * body_inertia[b] * wp.transpose(R) + m * (wp.dot(d, d) * wp.identity(3, float) - wp.outer(d, d))
    offset = first / mass
    inertia -= mass * (wp.dot(offset, offset) * wp.identity(3, float) - wp.outer(offset, offset))
    return mass, offset, inertia


@wp.func
def _place_welds(
    joint: int,
    end: int,
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
):
    """A free body's welded bodies placed on its root's pose by the held tree's fixed-joint pose law."""
    for j in range(joint + 1, end):
        body_q[joint_child[j]] = transform_compose(
            body_q[joint_parent[j]], joint_frame_pose(joint_X_p[j], wp.transform_identity(), joint_X_c[j])
        )


@wp.func
def _lever(axes: wp.quat, rotation: wp.quat, offset: wp.vec3) -> wp.vec3:
    """The lever from a free body's root's centre of mass to its own, along its coordinates' axes: its solver
    coordinates' linear velocity is its public one's plus ``w x lever`` (zero for a one-body free body)."""
    return wp.quat_rotate_inv(axes, wp.quat_rotate(rotation, offset))


@wp.func
def free_predict(
    art: int,
    joint: int,
    end: int,
    d0: int,
    dt: float,
    joint_child: wp.array[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_flags: wp.array[int],
    body_f: wp.array[wp.spatial_vector],
    body_gravity_compensation: wp.array[float],
    body_world: wp.array[int],
    gravity: wp.array[wp.vec3],
    joint_X_p: wp.array[wp.transform],
    armature: wp.array[float],
    joint_qd: wp.array[float],
    joint_f: wp.array[float],
    u0: wp.array[float],
    words: wp.array[free_words],
    origin: wp.array[wp.vec3],
    v_hat: wp.array[float],
) -> wp.vec3:
    """Free body ``art`` (its root joint ``joint``, its welds to ``end``, coordinates from ``d0``) at the step's input
    state: its words into ``words[art]``, its centre of mass as its tree's origin into ``origin[art]`` and its
    predictor, in its solver coordinates (its centre of mass's velocity and its spin), into ``v_hat``. Returns the
    offset of its centre of mass from its root body's (:func:`free_composite`)."""
    body = joint_child[joint]
    X = body_q[body]
    rotation = wp.transform_get_rotation(X)
    axes = wp.transform_get_rotation(joint_X_p[joint])
    mass, offset, inertia = free_composite(joint, end, joint_child, body_q, body_com, body_mass, body_inertia)
    added = _coordinates(armature, d0)
    w_words = free_words_of(X, mass, inertia, axes, wp.spatial_top(added), wp.spatial_bottom(added))
    words[art] = w_words
    centre = wp.transform_point(X, body_com[body] + offset)
    origin[art] = centre
    qd = _coordinates(joint_qd, d0)
    w = wp.spatial_bottom(qd)
    v = wp.spatial_top(qd) + wp.cross(w, _lever(axes, rotation, offset))
    linear = wp.quat_rotate(axes, v)
    angular = wp.quat_rotate(axes, w)
    # Each body's external wrench and weight, at the centre of mass.
    force = wp.vec3(0.0)
    torque = wp.vec3(0.0)
    for j in range(joint, end):
        b = joint_child[j]
        external = body_f[b]
        if (body_flags[b] & int(BodyFlags.KINEMATIC)) != 0:
            external = wp.spatial_vector()
        f = (
            wp.spatial_top(external)
            + body_mass[b] * weight_fraction(body_gravity_compensation[b]) * gravity[body_world[b]]
        )
        force += f
        torque += wp.spatial_bottom(external) + wp.cross(wp.transform_point(body_q[b], body_com[b]) - centre, f)
    # The turns' gyroscopic moment (factor.kernels._turn_moment at a free joint: no lever, its three turns along A).
    R = wp.quat_to_matrix(wp.quat_inverse(rotation) * axes)
    rotors = wp.mat33(0.0)
    for k in range(3):
        column = wp.vec3(R[0, k], R[1, k], R[2, k])
        rotors += added[3 + k] * wp.outer(column, column)
    moment = -turn_moment(mass, rotation, inertia, angular, wp.vec3(0.0), rotors, R, w, dt)
    # The velocity product about the centre of mass, against the wrenches, the joint's and the control's forces.
    force -= mass * wp.cross(angular, linear)
    spin = wp.quat_rotate(rotation, inertia * wp.quat_rotate_inv(rotation, angular))
    torque += moment - wp.cross(angular, spin)
    Q = wp.spatial_vector(wp.quat_rotate_inv(axes, force), wp.quat_rotate_inv(axes, torque))
    Q += _coordinates(joint_f, d0) + _coordinates(u0, d0)
    # H^-1 Q on the words (free_solve); the free root's transport.
    a = free_solve(w_words, Q)
    transport = free_root_transport(v, w)
    for k in range(3):
        v_hat[d0 + k] = v[k] + dt * a[k] + transport[k] * dt
        v_hat[d0 + 3 + k] = w[k] + dt * a[3 + k]
    return offset


@wp.func
def free_finish(
    art: int,
    joint: int,
    end: int,
    q0: int,
    d0: int,
    dt: float,
    offset: wp.vec3,
    walk: WalkTrees,
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    body_com: wp.array[wp.vec3],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    kinematic: bool,
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    v_out: wp.array[float],
    joint_qdd: wp.array[float],
    joint_q_new: wp.array[float],
    joint_qd_new: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    articulation_origin: wp.array[wp.vec3],
    leaves: int,
    holds: int,
    dof_slot: wp.array[wp.int32],
    tree_asleep: wp.array[wp.int32],
):
    """Free body ``art``'s end of substep: where it ``leaves``, the sweeps' change left onto ``v_out`` (``L^-T du``, its
    solver coordinates, by the step's leave's own text, :func:`.factor.walk.leave_free_body`) and its hold (``holds``: the rest law's), else the step's leave and hold took them; its
    acceleration there (less the free root's transport, which the integration adds back), its centre
    of mass and its turn integrated (:func:`.factor.kernels.free_root_integrate`) into its root joint's next bank (a
    ``kinematic`` one keeps its own coordinates, as the held tree keeps a kinematic joint's) and its root's public
    velocity, and its poses, twists and tree's origin published, its welds placed on its root."""
    if leaves != 0:
        leave_free_body(art, walk, v_out)
    asleep = False
    if leaves != 0 and holds != 0:
        slot = dof_slot[d0]
        if slot >= 0:
            asleep = tree_asleep[slot] >= 0
    body = joint_child[joint]
    axes = wp.transform_get_rotation(joint_X_p[joint])
    p = wp.vec3(joint_q[q0], joint_q[q0 + 1], joint_q[q0 + 2])
    r = wp.quat(joint_q[q0 + 3], joint_q[q0 + 4], joint_q[q0 + 5], joint_q[q0 + 6])
    rotation = wp.transform_get_rotation(joint_frame_pose(joint_X_p[joint], wp.transform(p, r), joint_X_c[joint]))
    qd = _coordinates(joint_qd, d0)
    w = wp.spatial_bottom(qd)
    v = wp.spatial_top(qd) + wp.cross(w, _lever(axes, rotation, offset))
    solved = wp.spatial_vector(v, w)
    for k in range(6):
        dof = d0 + k
        if asleep:
            v_out[dof] = 0.0
        if kinematic:
            v_out[dof] = solved[k]
    motion = wp.transform(p, r)
    if kinematic:
        for k in range(6):
            joint_qdd[d0 + k] = 0.0
            joint_qd_new[d0 + k] = joint_qd[d0 + k]
        for k in range(7):
            joint_q_new[q0 + k] = joint_q[q0 + k]
        v_new = v
        w_new = w
    else:
        a = (wp.vec3(v_out[d0], v_out[d0 + 1], v_out[d0 + 2]) - v) / dt - free_root_transport(v, w)
        alpha = (wp.vec3(v_out[d0 + 3], v_out[d0 + 4], v_out[d0 + 5]) - w) / dt
        r_ac = wp.transform_point(wp.transform_inverse(joint_X_c[joint]), body_com[body] + offset)
        p_new, r_new, v_new, w_new = free_root_integrate(p, r, r_ac, v, w, a, alpha, dt)
        motion = wp.transform(p_new, r_new)
        for k in range(3):
            joint_qdd[d0 + k] = a[k]
            joint_qdd[d0 + 3 + k] = alpha[k]
            joint_q_new[q0 + k] = p_new[k]
        for k in range(4):
            joint_q_new[q0 + 3 + k] = r_new[k]
    X = joint_frame_pose(joint_X_p[joint], motion, joint_X_c[joint])
    body_q[body] = X
    _place_welds(joint, end, joint_parent, joint_child, joint_X_p, joint_X_c, body_q)
    centre = wp.transform_point(X, body_com[body] + offset)
    articulation_origin[art] = centre
    if not kinematic:
        v_root = v_new - wp.cross(w_new, _lever(axes, wp.transform_get_rotation(X), offset))
        for k in range(3):
            joint_qd_new[d0 + k] = v_root[k]
            joint_qd_new[d0 + 3 + k] = w_new[k]
    linear = wp.quat_rotate(axes, v_new)
    angular = wp.quat_rotate(axes, w_new)
    for j in range(joint, end):
        b = joint_child[j]
        body_qd[b] = wp.spatial_vector(
            linear + wp.cross(angular, wp.transform_point(body_q[b], body_com[b]) - centre), angular
        )


@wp.func
def _input_pose(data: PublicationData, joint: int, q0: int) -> wp.transform:
    """A free body's pose at its joint's coordinates (``joint_X_p * T(q) * joint_X_c^-1``)."""
    motion = wp.transform(
        wp.vec3(data.joint_q[q0], data.joint_q[q0 + 1], data.joint_q[q0 + 2]),
        wp.quat(data.joint_q[q0 + 3], data.joint_q[q0 + 4], data.joint_q[q0 + 5], data.joint_q[q0 + 6]),
    )
    return joint_frame_pose(data.joint_X_p[joint], motion, data.joint_X_c[joint])


@wp.kernel(enable_backward=False)
def free_begin(arts: wp.array[int], articulation_start: wp.array[int], ends: wp.array[int], data: PublicationData):
    """Each free body's input poses (its root's from its coordinates, its welds' on it) and its tree's origin published,
    before any reader, and its cache marked valid as a tree's published root is (:func:`.coordinate_trees._publish_root`):
    the coordinates are the state, so no cache stands between them and the poses."""
    art = arts[wp.tid()]
    joint = articulation_start[art]
    end = ends[art]
    body = data.joint_child[joint]
    X = _input_pose(data, joint, data.joint_q_start[joint])
    data.body_q[body] = X
    _place_welds(joint, end, data.joint_parent, data.joint_child, data.joint_X_p, data.joint_X_c, data.body_q)
    _mass, offset, _inertia = free_composite(
        joint, end, data.joint_child, data.body_q, data.body_com, data.body_mass, data.body_inertia
    )
    data.articulation_origin[art] = wp.transform_point(X, data.body_com[body] + offset)
    data.fk_id_cache_valid[art] = 1


@wp.kernel(enable_backward=False)
def free_predict_kernel(
    arts: wp.array[int],
    articulation_start: wp.array[int],
    ends: wp.array[int],
    data: PublicationData,
    force: ForceInput,
    walk: WalkTrees,
    offsets: wp.array[wp.vec3],
):
    """Each free body's words and predictor (:func:`free_predict`), its centre of mass's offset for its finish, and
    its bodies' predicted twist where the contacts read it."""
    tid = wp.tid()
    art = arts[tid]
    joint = articulation_start[art]
    end = ends[art]
    d0 = data.joint_qd_start[joint]
    offsets[tid] = free_predict(
        art,
        joint,
        end,
        d0,
        data.dt,
        data.joint_child,
        data.body_q,
        data.body_com,
        data.body_mass,
        data.body_inertia,
        force.body_flags,
        force.body_f,
        data.body_gravity_compensation,
        data.body_world,
        data.gravity,
        data.joint_X_p,
        data.armature,
        data.joint_qd,
        force.joint_f,
        force.u0,
        walk.words,
        walk.origin,
        force.vhat,
    )
    if force.publish_twists != 0:
        twist = free_twist(walk.words[art], _coordinates(force.vhat, d0))
        for j in range(joint, end):
            force.predicted_twist[data.joint_child[j]] = twist


@wp.kernel(enable_backward=False)
def free_finish_kernel(
    arts: wp.array[int],
    articulation_start: wp.array[int],
    ends: wp.array[int],
    data: PublicationData,
    walk: WalkTrees,
    offsets: wp.array[wp.vec3],
    leaves: int,
    holds: int,
    dof_slot: wp.array[wp.int32],
    tree_asleep: wp.array[wp.int32],
):
    """Each free body's end of substep (:func:`free_finish`), where it leaves its hold first where the rest law holds
    it asleep (an asleep tree's solved velocity is zero)."""
    tid = wp.tid()
    art = arts[tid]
    joint = articulation_start[art]
    d0 = data.joint_qd_start[joint]
    free_finish(
        art,
        joint,
        ends[art],
        data.joint_q_start[joint],
        d0,
        data.dt,
        offsets[tid],
        walk,
        data.joint_parent,
        data.joint_child,
        data.body_com,
        data.joint_X_p,
        data.joint_X_c,
        data.kinematic_joint_mask[joint] != 0,
        data.joint_q,
        data.joint_qd,
        data.v_out,
        data.joint_qdd,
        data.joint_q_new,
        data.joint_qd_new,
        data.body_q,
        data.body_qd,
        data.articulation_origin,
        leaves,
        holds,
        dof_slot,
        tree_asleep,
    )


class FreeBodies:
    """The held tree's free class: every free body (:attr:`.forest_plan.ForestPlan.free_body_host`, a welded composite
    as the one rigid body it is) on its words, with the held-tree owner's group interface. ``begin`` publishes the input poses, ``predict`` forms the words and
    the predictor, ``finish`` leaves and holds (where the class ends in one, :meth:`ends_in_one`; else the step's one
    leave and hold do), integrates and publishes: three launches a substep, a thread a body, and no walk record, link
    word or motion column (every reader takes the words)."""

    def __init__(self, solver, group):
        self.solver = solver
        self.plan = group
        # The group's kind, its plan's (HeldGroupPlan.kind), as every held group declares it.
        self.kind = group.kind
        self.size = 6
        self.sparse = self
        self.step_leaves = True
        device = solver.model.device
        self.group_count = int(group.trees.size)
        self.arts = wp.array(group.trees.astype("int32"), dtype=int, device=device)
        self.joint_ends = solver.forest.articulation_joint_end
        # Each free body's centre of mass less its root body's (root frame), formed by its predict for its finish.
        self.offsets = wp.zeros(max(self.group_count, 1), dtype=wp.vec3, device=device)
        self._no_slots = wp.zeros(1, dtype=wp.int32, device=device)
        self._asleep = None if solver.sleep is None else solver.sleep.tree_asleep.flatten()
        # Every free body's predicted twist is its words' (free_predict_kernel): the contacts' verdict may read them.
        publish_twists(solver, group.trees)

    def launch_variants(self):
        """Each kernel the class launches, at Warp's default launch block."""
        yield free_begin, 256
        yield free_predict_kernel, 256
        yield free_finish_kernel, 256

    def record(self) -> dict:
        """The class's record in the tree groups' schema (``routes.held_tree.groups``)."""
        return {
            "operator": "free",
            "size": 6,
            "group_count": self.group_count,
            "bodies": 1,
            "dofs": 6,
            "lanes": 1,
            "trees_per_block": None,
            "block_dim": None,
            "roots": [0],
            "root_coordinates": [0],
            "free_roots": [True],
            "root_families": [6],
            "schedules": None,
            "response": "words",
            "input_validation": "none",
            "publishes_twists": True,
            "drive_dofs": None,
            "kernels": {"begin": "free_begin", "predict": "free_predict", "finish": "free_finish"},
        }

    def validate_model(self, flags=None):
        """Nothing to prove: the class reads every model array live, and its trees are fixed by the plan."""
        return True

    def invalidate(self, world_mask=None):
        """Nothing to invalidate: every substep publishes the input poses from the coordinates."""

    def ends_in_one(self) -> bool:
        """Whether the class's finish leaves and holds its bodies, as a held group's end of substep in one launch does
        (:meth:`.tree_kinetic_owner.TreeKineticState.ends_in_one`): where the step leaves (``step_leaves``), but not under
        the audit, which reads the solved velocities between the step's leave and the finish."""
        return self.step_leaves and not self.solver.options.diagnostics.audit

    def ends(self):
        """The class's trees and coordinates where its finish leaves and holds them (:meth:`ends_in_one`), none where
        the step's one leave and hold take them."""
        import numpy as np  # noqa: PLC0415

        if not self.ends_in_one():
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        first = self.solver.forest.articulation_dof_start.numpy()[self.plan.trees]
        dofs = (first[:, None] + np.arange(6)).ravel().astype(np.int32)
        return self.plan.trees.astype(np.int32), dofs

    def begin(self, state_in, state_aug, dt, *, state_out=None):
        """Publish every free body's input pose and its tree's origin from its coordinates."""
        del state_out
        solver = self.solver
        wp.launch(
            free_begin,
            dim=self.group_count,
            inputs=[
                self.arts,
                solver.model.articulation_start,
                self.joint_ends,
                cached_state_binding.publication(solver, state_in, state_aug, state_in, dt),
            ],
            device=solver.model.device,
        )

    def refresh(self, state_aug):
        """Nothing to do here: ``predict`` forms the words at every substep's pose."""

    def predict(self, state_in, state_aug, control, dt):
        """Form every free body's words and predictor."""
        solver = self.solver
        twists = getattr(solver, "_predicted_twist", None)
        force = field_group.bind(
            ForceInput,
            solver=solver,
            factor=solver.factor,
            model=solver.model,
            state_in=state_in,
            state_aug=state_aug,
            control=control,
            dt=dt,
            stage_clocks=cached_state_binding.stage_clocks(solver),
            predicted_twist=solver._arrays.placeholder(wp.spatial_vector) if twists is None else twists,
            publish_twists=int(twists is not None and solver.placement.acts_twists.shape[0] > 0),
        )
        wp.launch(
            free_predict_kernel,
            dim=self.group_count,
            inputs=[
                self.arts,
                solver.model.articulation_start,
                self.joint_ends,
                cached_state_binding.publication(solver, state_in, state_aug, state_in, dt),
                force,
                solver.factor.walk_view(),
                self.offsets,
            ],
            device=solver.model.device,
        )

    def finish(self, state_in, state_aug, state_out, dt):
        """Leave and hold (where the class ends in one, :meth:`ends_in_one`), integrate and publish every free body."""
        solver = self.solver
        rest = solver.sleep
        leaves = self.ends_in_one()
        wp.launch(
            free_finish_kernel,
            dim=self.group_count,
            inputs=[
                self.arts,
                solver.model.articulation_start,
                self.joint_ends,
                cached_state_binding.publication(solver, state_in, state_aug, state_out, dt),
                solver.factor.walk_view(),
                self.offsets,
                int(leaves),
                int(rest is not None),
                self._no_slots if rest is None else rest.dof_slot,
                self._no_slots if rest is None else self._asleep,
            ],
            device=solver.model.device,
        )
