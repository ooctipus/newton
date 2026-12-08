# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sleeping, the rest law of FeatherPGS: a tree at rest is held, and its contacts with what holds it are not made.

**The law.** The law decides once a step, on its last substep, as PhoenX decides activity once a frame: what it reads
there (the published velocities, the last substep's contact forces, the step's control) stands for each of the step's
substeps, so a quiet test after a quiet one counts the step's substeps, and the first quiet test after a moving one
counts one (the only substep known quiet): a tree turning quiet within a step counts no more than that step's last
substep. A tree (a coordinate tree of the forest plan: a free body, or
the moving part of an articulation) is *quiet* in a substep when its kinetic energy is under ``M V^2 / 2`` (``M`` its
mass, ``V`` the rest speed, the solver's ``sleep_velocity_threshold``, so the mass-weighted RMS speed of its material
points is under ``V``), its contacts stick (the friction force of its contacts within :data:`STICK` of their cone,
lumped over the tree), and no *agent* touches it: a body of a tree that never rests (a robot) while that tree is
commanded or moves, a moving kinematic body, or a tree that moved at the last test. A tree that never rests is an
agent (:data:`~newton._src.geometry.sleep_filter.AGENT`) while it is commanded (a coordinate's drive targets or joint
force differ from the last test's) or moves (its own rest test: its RMS speed at ``V`` or past it), else it is still
(:data:`~newton._src.geometry.sleep_filter.STILL`): resting load, which joins no island, so what rests on a still robot
may sleep, and an asleep tree is a static side in its contacts with it (:mod:`.row_slots`). A tree a joint force or
a body wrench acts on is *acted on* (:data:`~newton._src.geometry.sleep_filter.ACTED`); an island sleeps as a whole
and an acted-on member never rests, so every other tree of an island that held an acted-on tree at the last pass is
*loaded* and counts no quiet substep until a pass finds its island free of one. After :data:`QUIET_SUBSTEPS` quiet
substeps a tree is *ready*. At the next collision pass an island of ready trees (trees joined by candidate pairs whose
grown boxes overlap) falls asleep, and
an asleep tree whose island holds an awake tree that is not ready, or that an agent reaches, wakes, before the narrow
phase makes its contacts
(:mod:`newton._src.geometry.sleep_filter`, which the collision pipeline runs on :meth:`Sleep.collision_sleep_filter`'s
arrays). An asleep tree's solved velocity is zero (:meth:`Sleep.hold`), so its coordinates stay bit for bit; no contact
is made between two held sides, so it holds no row. A reset or a notified state write wakes the trees of its worlds,
a model change every tree. The law's per-contact load runs only for contacts of trees that can count: a scene whose
free bodies are held by robots pays a per-tree test. Each world's trees count on that world's data alone.

A tree never rests where a row joins it to another tree (a loop's link, a mimic), a coordinate of it is kinematic,
carries a drive gain or has an actuator (``Model.joint_target_mode``: MuJoCo's rule, an actuated tree never sleeps); a
model notification reads these again. A model in which no tree can rest builds none of this.

**Why these numbers.** ``V`` = 3 mm/s, the default, is under one substep of free fall at the 1.25 ms substeps of the
tasks (``g h`` = 12 mm/s), so a body that loses its support leaves rest within a substep, and above what an unconverged
solve leaves on a resting part; a scene may ask for its own (the warehouse example asks 0.05 m/s). 16 quiet substeps
(two collision passes at 8 substeps a pass) is MuJoCo's order (10 steps) and rejects the apex of a flight, under ``V``
for less than a substep. The sticking test keeps a body that creeps from rest (friction at its cone, any speed) awake.
The agent rule is NIST's measured need: a part a gripper holds still in its seat was quiet, so the moment the gripper's
boxes left it, it slept where the gripper left it, before settling its last millimetre (0.12 fewer such seatings a world
on 1,024 worlds than without sleeping); a gripper that opens is commanded, so it holds the part awake while it lets go.
A robot that stands still with its drives holding is resting load, as in the warehouse example, where the stock beside
still robots sleeps.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ...geometry.sleep_filter import ACTED, AGENT, LOADED, STILL
from ...sim.enums import BodyFlags, JointTargetMode
from .contact_forces import contact_linear_force
from .contact_input import ContactRoutes, bind_routes
from .contact_laws import contact_friction
from .device_preludes import lane_any, lane_index, lane_read, lane_stride

wp.set_module_options({"enable_backward": False})

QUIET_SUBSTEPS = 16
"""Quiet substeps before a tree is ready to sleep."""
STICK = 0.9
"""A tree's contacts stick while their friction force stays within this share of their cone."""

HELD_SUBSTEPS = wp.constant(2)
"""Substeps since an asleep tree fell asleep (``asleep_substeps``) after which its held repair, force, walk and
predictor pass it (:func:`.tree_kinetic_state.rest_exit`): its velocity is held at zero and every one of them would
write what it holds. Its finish runs on: it writes the caller's output bank, which need not hold the input's words
(the PhoenX runner steps through three banks), and the first finish after it falls asleep rounds its velocity
``qd + (0 - qd) / dt * dt`` to a residual (1.8e-15 m/s measured)."""


READY = wp.constant(-1)
AWAKE = wp.constant(-(QUIET_SUBSTEPS + 1))
"""An awake tree's state with no quiet substep counted (``tree_asleep``)."""
_KINEMATIC = wp.constant(int(BodyFlags.KINEMATIC))


@wp.func
def _agent(
    body: int,
    body_flags: wp.array[wp.int32],
    body_slot: wp.array[wp.int32],
    body_qd: wp.array[wp.spatial_vector],
    moving: wp.array[wp.int32],
) -> bool:
    """Whether ``body`` acts on what it touches: a kinematic body with a velocity, or a body of a tree that moved in
    the last substep (a tree that never rests: was commanded or moved, :func:`_rest_test`)."""
    if body < 0:
        return False
    if (body_flags[body] & _KINEMATIC) != 0:
        v = body_qd[body]
        return v[0] != 0.0 or v[1] != 0.0 or v[2] != 0.0 or v[3] != 0.0 or v[4] != 0.0 or v[5] != 0.0
    s = body_slot[body]
    return s >= 0 and moving[s] != 0


@wp.func
def _counting(s: int, trees: int, tree_asleep: wp.array2d[wp.int32]) -> int:
    """``s`` where its tree can count a quiet substep (awake, not acted on, not loaded, not one that never rests), else
    -1."""
    if s < 0:
        return -1
    state = tree_asleep[s // trees, s % trees]
    if state >= 0 or state == ACTED or state == LOADED or state == AGENT or state == STILL:
        return -1
    return s


LOAD_BITS = 61
"""The bits of a tree's lumped load (:func:`_lump_contact_load`): its sums are int64 multiples of a power-of-two unit
sized from the substep's own bound (:func:`_load_unit`), two bits below int64's range."""
_LOAD_CEILING = wp.constant(float(2**LOAD_BITS))


@wp.func
def _load_unit(count: wp.array[int], load_bound: wp.array[float]) -> wp.vec2:
    """The substep's load unit ``2**e`` [N] and its inverse: no tree's sum of its contacts' loads exceeds ``count``
    (the substep's contacts) times ``load_bound`` (the largest load one contact carries, :func:`_contact_load`), so
    ``e``, the least exponent with that product under ``2**LOAD_BITS`` units, keeps every sum in range whatever the
    order the contacts add it in. Powers of two scale a float exactly, and every thread that forms it forms the same
    bits."""
    total = float(wp.max(count[0], 1)) * load_bound[0]
    unit = float(1.0)
    inverse = float(1.0)
    ceiling = _LOAD_CEILING
    for _ in range(240):
        if total <= ceiling * unit * 0.5 and unit > 1.0e-30:
            unit *= 0.5
            inverse *= 2.0
        elif total > ceiling * unit:
            unit *= 2.0
            inverse *= 0.5
        else:
            break
    return wp.vec2(unit, inverse)


@wp.func
def _contact_trees(
    c: int,
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    body_slot: wp.array[wp.int32],
    trees: int,
    tree_asleep: wp.array2d[wp.int32],
):
    """Contact ``c``'s bodies and the slots of its trees that can count (:func:`_counting`; -1 otherwise):
    ``(body_a, body_b, a, b)``."""
    sa = shape0[c]
    sb = shape1[c]
    body_a = int(-1)
    body_b = int(-1)
    if sa >= 0:
        body_a = shape_body[sa]
    if sb >= 0:
        body_b = shape_body[sb]
    a = int(-1)
    b = int(-1)
    if body_a >= 0:
        a = _counting(body_slot[body_a], trees, tree_asleep)
    if body_b >= 0:
        b = _counting(body_slot[body_b], trees, tree_asleep)
    return body_a, body_b, a, b


@wp.func
def _contact_cone(
    c: int,
    routes: ContactRoutes,
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    shape_mu: wp.array[float],
    rigid_contact_force: wp.array[wp.vec3],
):
    """Contact ``c``'s cone capacity ``mu f_n`` and friction force ``f_t`` (on its first side) from its exported
    force."""
    f = rigid_contact_force[c]
    n = routes.normal[c]
    f_n = -wp.dot(f, n)
    f_t = f + f_n * n
    return contact_friction(shape0[c], shape1[c], shape_mu) * wp.max(f_n, 0.0), f_t


@wp.kernel
def _contact_load(
    dense_first: wp.array[int],
    body_base: wp.array[int],
    routes: ContactRoutes,
    impulses: wp.array2d[wp.float32],
    constraint_count: wp.array[wp.int32],
    mf_constraint_count: wp.array[wp.int32],
    row_type: wp.array2d[wp.int32],
    row_parent: wp.array2d[wp.int32],
    enable_friction: int,
    inv_dt: float,
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    shape_mu: wp.array[float],
    body_slot: wp.array[wp.int32],
    body_flags: wp.array[wp.int32],
    body_qd: wp.array[wp.spatial_vector],
    moving: wp.array[wp.int32],
    trees: int,
    tree_asleep: wp.array2d[wp.int32],
    rigid_contact_force: wp.array[wp.vec3],
    load_bound: wp.array[float],
    pressed: wp.array[wp.int32],
):
    """Export the force of each contact a tree that can count touches (the solver's export), bound its load (the
    largest cone capacity or friction component one contact carries: ``load_bound``, zeroed before, a maximum and so
    order-free) and say whether an agent (:func:`_agent`) touches such a tree. Nothing for a contact between trees
    that cannot count (acted on, loaded, or never resting). A load that is not finite keeps its trees awake, as an
    agent's touch does; :func:`_lump_contact_load` lumps the others."""
    c = wp.tid()
    if c >= routes.count[0]:
        return
    body_a, body_b, a, b = _contact_trees(c, shape0, shape1, shape_body, body_slot, trees, tree_asleep)
    if a < 0 and b < 0:
        return
    contact_linear_force(
        dense_first,
        body_base,
        routes,
        c,
        impulses,
        constraint_count,
        mf_constraint_count,
        row_type,
        row_parent,
        enable_friction,
        inv_dt,
        rigid_contact_force,
    )
    capacity, f_t = _contact_cone(c, routes, shape0, shape1, shape_mu, rigid_contact_force)
    finite = wp.isfinite(capacity) and wp.isfinite(f_t)
    if a >= 0 and (not finite or _agent(body_b, body_flags, body_slot, body_qd, moving)):
        pressed[a] = 1
    if b >= 0 and (not finite or _agent(body_a, body_flags, body_slot, body_qd, moving)):
        pressed[b] = 1
    if finite:
        wp.atomic_max(load_bound, 0, wp.max(capacity, wp.max(wp.abs(f_t))))


@wp.kernel
def _lump_contact_load(
    routes: ContactRoutes,
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    shape_mu: wp.array[float],
    body_slot: wp.array[wp.int32],
    trees: int,
    tree_asleep: wp.array2d[wp.int32],
    rigid_contact_force: wp.array[wp.vec3],
    load_bound: wp.array[float],
    load_unit: wp.array[float],
    load_n: wp.array[wp.int64],
    load_t: wp.array2d[wp.int64],
):
    """Lump each finite contact load (:func:`_contact_load`) on its trees that can count: each tree's cone capacity
    ``sum mu f_n`` and its friction force ``sum f_t``, in whole units of the substep's bound (:func:`_load_unit`, which
    each lumping thread forms and the first publishes in ``load_unit`` for :func:`_rest_test`). Integer sums are exact,
    so a tree's load is the same whatever the order its contacts add in, and they cannot overflow."""
    c = wp.tid()
    if c == 0:
        unit = _load_unit(routes.count, load_bound)
        load_unit[0] = unit[0]
        load_unit[1] = unit[1]
    if c >= routes.count[0]:
        return
    _body_a, _body_b, a, b = _contact_trees(c, shape0, shape1, shape_body, body_slot, trees, tree_asleep)
    if a < 0 and b < 0:
        return
    capacity, f_t = _contact_cone(c, routes, shape0, shape1, shape_mu, rigid_contact_force)
    if not (wp.isfinite(capacity) and wp.isfinite(f_t)):
        return
    scale = _load_unit(routes.count, load_bound)[1]
    q_n = wp.int64(wp.round(capacity * scale))
    for k in range(3):
        q_t = wp.int64(wp.round(f_t[k] * scale))
        if a >= 0:
            wp.atomic_add(load_t, a, k, q_t)
        if b >= 0:
            wp.atomic_add(load_t, b, k, -q_t)
    if a >= 0:
        wp.atomic_add(load_n, a, q_n)
    if b >= 0:
        wp.atomic_add(load_n, b, q_n)


@wp.func
def _twice_energy(
    i: int,
    lane: int,
    lanes: int,
    slot_body_start: wp.array[wp.int32],
    slot_bodies: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
) -> float:
    """Twice the kinetic energy of slot ``i``'s tree, on every lane of its group: under ``M V^2`` its mass-weighted RMS
    speed is under ``V``. Each lane forms its own bodies' terms; the group adds them in body order (one serial sum)."""
    twice_energy = float(0.0)
    end = slot_body_start[i + 1]
    for base in range(slot_body_start[i], end, lanes):
        term = float(0.0)
        k = base + lane
        if k < end:
            b = slot_bodies[k]
            v = body_qd[b]
            linear = wp.spatial_top(v)
            angular = wp.quat_rotate_inv(wp.transform_get_rotation(body_q[b]), wp.spatial_bottom(v))
            term = body_mass[b] * wp.dot(linear, linear) + wp.dot(angular, body_inertia[b] * angular)
        for j in range(wp.min(lanes, end - base)):
            twice_energy += lane_read(term, j, lanes)
    return twice_energy


@wp.kernel
def _rest_test(
    test_order: wp.array[wp.int32],
    rest_count: int,
    rest_threads: int,
    agent_lanes: int,
    slot_never: wp.array[wp.int32],
    slot_mass: wp.array[float],
    slot_body_start: wp.array[wp.int32],
    slot_bodies: wp.array[wp.int32],
    slot_dof_start: wp.array[wp.int32],
    slot_dofs: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    joint_f: wp.array[float],
    joint_target_q: wp.array[float],
    joint_target_qd: wp.array[float],
    target_index: wp.array[wp.int32],
    trees: int,
    speed_squared: float,
    stick: float,
    substeps: int,
    load_n: wp.array[wp.int64],
    load_t: wp.array2d[wp.int64],
    load_unit: wp.array[float],
    pressed: wp.array[wp.int32],
    moving: wp.array[wp.int32],
    tree_asleep: wp.array2d[wp.int32],
    command: wp.array2d[float],
    asleep_substeps: wp.array[wp.int32],
):
    """Count each awake tree's quiet substeps, ``substeps`` a step after a quiet test and one after a moving one (the
    test runs on a step's last substep, see the module docstring); consume its contact load; say whether it moved (for the next step's :func:`_agent`). A tree that
    can count had its contacts' load this substep, so every counted step is checked. A tree that never rests is an
    agent where it is commanded (a coordinate's drive target, velocity target or joint force differs from the last
    test's, kept in ``command``) or moves (twice its energy at ``M V^2`` or past it): it acts on what it touches in the
    next step, and on what it reaches at the next pass. A lane group tests a tree (``lanes`` lanes, its coordinates and
    bodies a lane each)."""
    # One launch of two shapes: the trees that can rest a thread each (whole warps), then the agents a lane group each.
    t = wp.tid()
    lanes = int(1)
    i = int(-1)
    if t < rest_threads:
        if t < rest_count:
            i = test_order[t]
    else:
        lanes = agent_lanes
        i = test_order[rest_count + (t - rest_threads) // lane_stride(lanes)]
    if i < 0:
        return
    group = lane_stride(lanes)
    lane = lane_index(lanes)
    first = lane == 0
    capacity = float(0.0)
    friction = wp.vec3(0.0)
    touched = bool(False)
    if first:
        unit = load_unit[0]
        capacity = float(load_n[i]) * unit
        friction = wp.vec3(float(load_t[i, 0]), float(load_t[i, 1]), float(load_t[i, 2])) * unit
        touched = pressed[i] != 0
        load_n[i] = wp.int64(0)
        for k in range(3):
            load_t[i, k] = wp.int64(0)
        pressed[i] = 0
        moving[i] = 0
    w = i // trees
    t = i % trees
    never = slot_never[i] != 0
    state = tree_asleep[w, t]
    if first and not never:
        # Substeps since it fell asleep, up to HELD_SUBSTEPS (the held tree's passes read them).
        asleep_substeps[i] = wp.where(state >= 0, wp.min(asleep_substeps[i] + substeps, HELD_SUBSTEPS), 0)
    if never and state == AGENT:
        # Acting since the last pass: an agent until the pass reads it, so nothing to test.
        if first:
            moving[i] = 1
        return
    if not never:
        if state >= 0:
            return
        if first:
            moving[i] = 1
        if state == LOADED:
            # Its island held an acted-on tree at the last pass: it counts nothing until the pass releases it.
            return
    # A coordinate a lane: commanded (a tree that never rests) or under a joint force (any other tree).
    flag = bool(False)
    for k in range(slot_dof_start[i] + lane, slot_dof_start[i + 1], group):
        d = slot_dofs[k]
        if never:
            q = float(0.0)
            qd = float(0.0)
            f = float(0.0)
            if target_index.shape[0] > 0 and joint_target_q.shape[0] > 0:
                if target_index[d] >= 0:
                    q = joint_target_q[target_index[d]]
            if joint_target_qd.shape[0] > 0:
                qd = joint_target_qd[d]
            if joint_f.shape[0] > 0:
                f = joint_f[d]
            if q != command[d, 0] or qd != command[d, 1] or f != command[d, 2]:
                flag = True
                command[d, 0] = q
                command[d, 1] = qd
                command[d, 2] = f
        elif joint_f.shape[0] > 0:
            if joint_f[d] != 0.0:
                flag = True
    flag = lane_any(flag, lanes)
    if never:
        twice_energy = _twice_energy(
            i, lane, group, slot_body_start, slot_bodies, body_q, body_qd, body_mass, body_inertia
        )
        if first and (flag or not (twice_energy < slot_mass[i] * speed_squared)):
            # An agent until the next pass has read it (the filter then writes it still).
            moving[i] = 1
            tree_asleep[w, t] = AGENT
        return
    acted = flag
    twice_energy = float(0.0)
    if not acted:
        twice_energy = _twice_energy(
            i, lane, group, slot_body_start, slot_bodies, body_q, body_qd, body_mass, body_inertia
        )
        if body_f.shape[0] > 0:
            wrenched = bool(False)
            for k in range(slot_body_start[i] + lane, slot_body_start[i + 1], group):
                b = slot_bodies[k]
                if wp.length_sq(wp.spatial_top(body_f[b])) + wp.length_sq(wp.spatial_bottom(body_f[b])) != 0.0:
                    wrenched = True
            acted = lane_any(wrenched, lanes)
    if not first:
        return
    if acted:
        # A joint force or a body wrench acts on it: it never rests while one does, nor does its island.
        tree_asleep[w, t] = ACTED
        return
    still = wp.length(friction) <= stick * capacity and twice_energy < slot_mass[i] * speed_squared
    moving[i] = wp.where(still, 0, 1)
    # A tree an agent touches is loaded by it, not at rest: its count restarts until the agent lets go. The first quiet
    # test after a moving one counts one substep (the only one known quiet); a quiet test after a quiet one, the step's.
    if still and not touched:
        tree_asleep[w, t] = wp.min(wp.max(state, AWAKE) + wp.where(state > AWAKE, substeps, 1), READY)
    else:
        tree_asleep[w, t] = AWAKE


@wp.kernel
def _hold(dof_slot: wp.array[wp.int32], trees: int, tree_asleep: wp.array2d[wp.int32], v_out: wp.array[float]):
    """An asleep tree's solved velocity is zero: its coordinates stay as they are."""
    d = wp.tid()
    s = dof_slot[d]
    if s >= 0:
        if tree_asleep[s // trees, s % trees] >= 0:
            v_out[d] = 0.0


@wp.func
def _awake(i: int, slot_never: wp.array[wp.int32]) -> int:
    """A tree's state when it wakes with its count restarted: an agent where it never rests."""
    if slot_never[i] != 0:
        return AGENT
    return AWAKE


@wp.kernel
def _wake_worlds(
    world_mask: wp.array[wp.bool], slot_never: wp.array[wp.int32], trees: int, tree_asleep: wp.array2d[wp.int32]
):
    i = wp.tid()
    w = i // trees
    if world_mask.shape[0] == 0 or world_mask[w]:
        tree_asleep[w, i % trees] = _awake(i, slot_never)


@wp.kernel
def _wake_changed_worlds(
    changed: wp.array[wp.int32], slot_never: wp.array[wp.int32], trees: int, tree_asleep: wp.array2d[wp.int32]
):
    i = wp.tid()
    if changed[i // trees] != 0:
        tree_asleep[i // trees, i % trees] = _awake(i, slot_never)


@wp.kernel
def _wake_articulation_worlds(
    articulations: wp.array[wp.int32],
    art_to_world: wp.array[wp.int32],
    slot_never: wp.array[wp.int32],
    trees: int,
    tree_asleep: wp.array2d[wp.int32],
):
    w = art_to_world[articulations[wp.tid()]]
    if w >= 0:
        for t in range(trees):
            tree_asleep[w, t] = _awake(w * trees + t, slot_never)


class Sleep:
    """The rest law's state and launches of one solver (see the module docstring); ``solver.sleep``, built by
    :meth:`build` where a tree can rest."""

    def __init__(self, solver, layout: dict):
        model = solver.model
        device = model.device
        self.solver = solver
        self.world_count, self.trees = layout["shape"]
        with wp.ScopedDevice(device):
            never = layout["slot_never"].reshape(layout["shape"]) != 0
            self.tree_asleep = wp.array(np.where(never, int(AGENT), int(AWAKE)).astype(np.int32), dtype=wp.int32)
            self._every_world = wp.zeros(0, dtype=wp.bool)
            self.shape_sleep_index = wp.array(layout["shape_sleep_index"], dtype=wp.vec2i)
            self.slot_never = wp.array(layout["slot_never"], dtype=wp.int32)
            self.slot_mass = wp.array(layout["slot_mass"], dtype=wp.float32)
            self.slot_body_start = wp.array(layout["slot_body_start"], dtype=wp.int32)
            self.slot_bodies = wp.array(layout["slot_bodies"], dtype=wp.int32)
            self.slot_dof_start = wp.array(layout["slot_dof_start"], dtype=wp.int32)
            self.slot_dofs = wp.array(layout["slot_dofs"], dtype=wp.int32)
            self.test_order = wp.array(layout["test_order"], dtype=wp.int32)
            self.test_split = layout["test_split"]
            self.body_slot = wp.array(layout["body_slot"], dtype=wp.int32)
            self.dof_slot = wp.array(layout["dof_slot"], dtype=wp.int32)
            # The slots the hold reads (hold): every coordinate's but those its held group holds (pass_held).
            self.hold_slot = self.dof_slot
            self._held_dofs = np.zeros(0, np.int32)
            slots = int(self.world_count * self.trees)
            # The last substep's control of each coordinate (drive target, velocity target, joint force), which a
            # tree that never rests is commanded by where it differs.
            self.command = wp.zeros((max(int(model.joint_dof_count), 1), 3), dtype=wp.float32)
            self.load_n = wp.zeros(slots, dtype=wp.int64)
            self.load_t = wp.zeros((slots, 3), dtype=wp.int64)
            self.load_bound = wp.zeros(1, dtype=wp.float32)
            self.load_unit = wp.ones(2, dtype=wp.float32)
            self.pressed = wp.zeros(slots, dtype=wp.int32)
            self.moving = wp.zeros(slots, dtype=wp.int32)
            # Substeps since each tree fell asleep, up to HELD_SUBSTEPS: the held tree's passes but the finish pass it.
            self.asleep_substeps = wp.zeros(slots, dtype=wp.int32)
            self._no_forces = wp.zeros(0, dtype=wp.float32)
            self._no_index = wp.zeros(0, dtype=wp.int32)
            self._no_wrenches = wp.zeros(0, dtype=wp.spatial_vector)
        # Whether a collision pipeline filters by the law (:meth:`collision_sleep_filter` handed its arrays out): a tree
        # falls asleep only at a pass that filters by it, so without one the law neither holds nor counts.
        self.filtered = False

    @classmethod
    def build(cls, solver) -> Sleep | None:
        """The law's state over ``solver``'s forest, or ``None`` where no tree can rest."""
        layout = cls.layout(solver)
        return None if layout is None or layout["slot_never"].all() else cls(solver, layout)

    def refresh(self) -> None:
        """Take a model change: the trees that never rest (drive gains, kinematic flags) and the shapes' sleep index
        are read again into the same arrays, and every tree wakes. A model built with no tree that can rest keeps
        none."""
        layout = self.layout(self.solver)
        for name in ("shape_sleep_index", "slot_never", "body_slot", "dof_slot", "test_order"):
            getattr(self, name).assign(layout[name])
        self.test_split = layout["test_split"]
        self.pass_held(self._held_dofs)
        self.wake(None)

    @staticmethod
    def layout(solver) -> dict | None:
        """Each tree's slot ``(world, index in its world)``, the trees that never rest, each shape's sleep index and
        the slots' bodies, coordinates and masses (host), or ``None`` without trees."""
        model, forest, cut = solver.model, solver.forest, solver.cut
        trees = forest.tree_root.size
        if trees == 0 or model.shape_count == 0:
            return None
        body_tree = forest.body_tree
        kinematic_body = (model.body_flags.numpy() & int(BodyFlags.KINEMATIC)) != 0
        joint_child = model.joint_child.numpy()
        qd_start = model.joint_qd_start.numpy()
        joint_tree = np.where(joint_child >= 0, body_tree[np.maximum(joint_child, 0)], -1)
        dof_tree = np.repeat(joint_tree, np.diff(qd_start))
        never = np.zeros(trees, dtype=bool)
        np.logical_or.at(never, body_tree[kinematic_body & (body_tree >= 0)], True)
        kinematic_dofs = solver.factor.kinematic_dof_mask_host
        if kinematic_dofs is not None:
            np.logical_or.at(never, dof_tree[(np.asarray(kinematic_dofs) != 0) & (dof_tree >= 0)], True)
        # A drive acts on these trees: a coordinate with a drive gain never rests.
        driven = (model.joint_target_ke.numpy() != 0.0) | (model.joint_target_kd.numpy() != 0.0)
        if model.joint_target_mode is not None:
            # An actuated coordinate (a target or an effort actuator, JointTargetMode): MuJoCo's rule, an actuated
            # tree never sleeps.
            driven |= model.joint_target_mode.numpy() != int(JointTargetMode.NONE)
        np.logical_or.at(never, dof_tree[driven & (dof_tree >= 0)], True)
        # A row joins these trees to another: a loop's link (its primary piece and its shadow) or a mimic.
        linked = np.concatenate(
            (cut.primary, cut.shadow, joint_child[forest.mimics.follower], joint_child[forest.mimics.reference])
        )
        linked = body_tree[linked[linked >= 0].astype(np.int64)]
        never[linked[linked >= 0]] = True
        # Each tree's slot: its world and its index among its world's trees.
        world = forest.articulation_world[forest.tree_articulation].astype(np.int64)
        world_count = int(max(forest.world_count, world.max() + 1))
        order = np.lexsort((np.arange(trees), world))
        rank = np.empty(trees, dtype=np.int64)
        starts = np.searchsorted(world[order], np.arange(world_count))
        rank[order] = np.arange(trees) - starts[world[order]]
        width = int(rank.max() + 1)
        slot = world * width + rank
        slots = world_count * width
        slot_never = np.ones(slots, dtype=np.int32)
        slot_never[slot] = never.astype(np.int32)

        def members(of_tree):
            keep = of_tree >= 0
            index = np.flatnonzero(keep)
            owner = slot[of_tree[keep]]
            order = np.argsort(owner, kind="stable")
            start = np.zeros(slots + 1, dtype=np.int32)
            np.add.at(start, owner + 1, 1)
            return np.cumsum(start).astype(np.int32), index[order].astype(np.int32)

        slot_body_start, slot_bodies = members(body_tree)
        slot_dof_start, slot_dofs = members(dof_tree)
        mass = model.body_mass.numpy()
        slot_mass = np.zeros(slots, dtype=np.float32)
        np.add.at(slot_mass, slot[body_tree[body_tree >= 0]], mass[body_tree >= 0])
        # Each shape: its tree's slot, (world, -1) static, (world, -2) on a body never held (kinematic).
        shape_body = model.shape_body.numpy()
        shape_world = model.shape_world.numpy()
        index = np.stack((shape_world, np.full_like(shape_world, -1)), axis=1).astype(np.int32)
        on_body = shape_body >= 0
        index[on_body & kinematic_body[np.maximum(shape_body, 0)], 1] = -2
        tree_of = np.where(on_body, body_tree[np.maximum(shape_body, 0)], -1)
        on_tree = (tree_of >= 0) & ~(on_body & kinematic_body[np.maximum(shape_body, 0)])
        index[on_tree, 0] = world[tree_of[on_tree]]
        index[on_tree, 1] = rank[tree_of[on_tree]]
        body_slot = np.where(body_tree >= 0, slot[np.maximum(body_tree, 0)], -1).astype(np.int32)
        # The rest test's one launch of two shapes, by the law's own split (``test_order``, every slot once): the trees
        # that can rest a thread each, then the trees that never rest (agents) a lane group each, its lanes the widest
        # agent's coordinates or bodies (a power of two up to a warp; one on the CPU), then the empty slots.
        bodies, dofs = np.diff(slot_body_start), np.diff(slot_dof_start)
        rest, agents = slot_never == 0, (slot_never != 0) & (bodies > 0)
        widest = int(max(bodies[agents].max(initial=1), dofs[agents].max(initial=1)))
        lanes = min(1 << max(widest - 1, 0).bit_length(), 32) if wp.get_device(model.device).is_cuda else 1
        test_order = np.concatenate([np.flatnonzero(m) for m in (rest, agents, ~rest & ~agents)]).astype(np.int32)
        return {
            "test_order": test_order,
            "test_split": (int(rest.sum()), int(agents.sum()), lanes),
            "shape": (world_count, width),
            "shape_sleep_index": index,
            "slot_never": slot_never,
            "slot_mass": slot_mass,
            "slot_body_start": slot_body_start,
            "slot_bodies": slot_bodies,
            "slot_dof_start": slot_dof_start,
            "slot_dofs": slot_dofs,
            "body_slot": body_slot,
            "dof_slot": np.where(dof_tree >= 0, slot[np.maximum(dof_tree, 0)], -1).astype(np.int32),
        }

    def collision_sleep_filter(self) -> tuple[wp.array, wp.array]:
        """The shapes' sleep index and the live sleep state, for :meth:`~newton.CollisionPipeline.configure_sleep_filter`:
        from here on the law holds and counts (``filtered``)."""
        self.filtered = True
        return self.shape_sleep_index, self.tree_asleep

    @staticmethod
    def sides(solver) -> tuple[wp.array, wp.array]:
        """The contact admission's view of the law (:func:`.row_slots._admit_contact`: a side on an asleep tree is a
        static side): the shapes' sleep index and the live sleep state where a pipeline filters by the law, else empty
        arrays (no tree is asleep)."""
        rest = solver.sleep
        if rest is not None and rest.filtered:
            return rest.shape_sleep_index, rest.tree_asleep
        return solver.no_sleep_sides

    def pass_held(self, dofs: np.ndarray) -> None:
        """Pass the coordinates ``dofs`` in the hold (:meth:`hold`): their held group's end of substep holds them
        (:meth:`.tree_kinetic_owner.TreeKineticState.finish`)."""
        self._held_dofs = np.asarray(dofs, np.int32)
        if not self._held_dofs.size:
            self.hold_slot = self.dof_slot
            return
        slot = self.dof_slot.numpy().copy()
        slot[self._held_dofs] = -1
        self.hold_slot = wp.array(slot, dtype=wp.int32, device=self.dof_slot.device) if (slot >= 0).any() else None

    def hold(self, v_out: wp.array) -> None:
        """Zero the solved velocity of every asleep tree (after the sweep, before the finish), where a pipeline filters
        by the law: elsewhere no tree is asleep. A held group that ends its substep in one launch holds its own
        (:meth:`pass_held`)."""
        if not self.filtered or self.hold_slot is None:
            return
        wp.launch(
            _hold,
            dim=self.hold_slot.shape[0],
            inputs=[self.hold_slot, self.trees, self.tree_asleep],
            outputs=[v_out],
            device=self.solver.model.device,
        )

    def test(self, state_in, state_out, control, contacts, dt: float) -> None:
        """After a step's last finish: lump the substep's contact forces on the trees, then count each tree's quiet
        substeps (the step's), where a pipeline filters by the law: elsewhere no count is read."""
        if not self.filtered:
            return
        solver = self.solver
        model, placement = solver.model, solver.placement
        device = model.device
        if contacts is not None and contacts.rigid_contact_count is not None and placement.contact_pool is not None:
            pool = placement.contact_pool
            routes = bind_routes(placement, contacts)
            self.load_bound.zero_()
            pool.launch(
                _contact_load,
                pool.launch_rows(),
                inputs=[
                    placement.dense_first,
                    placement.body_base,
                    routes,
                    placement.impulses,
                    placement.constraint_count,
                    placement.mf_constraint_count,
                    placement.row_type,
                    placement.row_parent,
                    int(solver.options.enable_contact_friction),
                    1.0 / dt,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    model.shape_body,
                    solver.laws.shape_material_mu,
                    self.body_slot,
                    model.body_flags,
                    state_out.body_qd,
                    self.moving,
                    self.trees,
                    self.tree_asleep,
                ],
                outputs=[contacts.rigid_contact_force, self.load_bound, self.pressed],
                extent=contacts.rigid_contact_count,
                max_blocks=placement.contact_capacity_blocks,
            )
            pool.launch(
                _lump_contact_load,
                pool.launch_rows(),
                inputs=[
                    routes,
                    contacts.rigid_contact_shape0,
                    contacts.rigid_contact_shape1,
                    model.shape_body,
                    solver.laws.shape_material_mu,
                    self.body_slot,
                    self.trees,
                    self.tree_asleep,
                    contacts.rigid_contact_force,
                    self.load_bound,
                ],
                outputs=[self.load_unit, self.load_n, self.load_t],
                extent=contacts.rigid_contact_count,
                max_blocks=placement.contact_capacity_blocks,
            )
        joint_f, target_q, target_qd = (
            (None, None, None)
            if control is None
            else (control.joint_f, control.joint_target_q, control.joint_target_qd)
        )
        target_index = solver.factor.drive_target_index_by_dof
        body_f = state_in.body_f
        rest, agents, lanes = self.test_split
        rest_threads = (rest + 31) // 32 * 32 if wp.get_device(device).is_cuda else rest
        if rest + agents > 0:
            wp.launch(
                _rest_test,
                dim=rest_threads + agents * lanes,
                inputs=[
                    self.test_order,
                    rest,
                    rest_threads,
                    lanes,
                    self.slot_never,
                    self.slot_mass,
                    self.slot_body_start,
                    self.slot_bodies,
                    self.slot_dof_start,
                    self.slot_dofs,
                    state_out.body_q,
                    state_out.body_qd,
                    self._no_wrenches if body_f is None else body_f,
                    model.body_mass,
                    model.body_inertia,
                    self._no_forces if joint_f is None else joint_f,
                    self._no_forces if target_q is None else target_q,
                    self._no_forces if target_qd is None else target_qd,
                    self._no_index if target_index is None else target_index,
                    self.trees,
                    solver.options.sleep_velocity_threshold**2,
                    STICK,
                    solver.options.substeps,
                ],
                outputs=[
                    self.load_n,
                    self.load_t,
                    self.load_unit,
                    self.pressed,
                    self.moving,
                    self.tree_asleep,
                    self.command,
                    self.asleep_substeps,
                ],
                device=device,
            )

    def wake(self, world_mask: wp.array | None) -> None:
        """Wake every tree of the worlds ``world_mask`` selects (``None``: every tree), its quiet count restarted."""
        wp.launch(
            _wake_worlds,
            dim=self.world_count * self.trees,
            inputs=[self._every_world if world_mask is None else world_mask, self.slot_never, self.trees],
            outputs=[self.tree_asleep],
            device=self.solver.model.device,
        )

    def wake_changed_worlds(self, changed: wp.array) -> None:
        """Wake every tree of the worlds whose entry of ``changed`` (an int a world, as the factor marks the worlds
        whose gravity changed) is not zero, its quiet count restarted."""
        wp.launch(
            _wake_changed_worlds,
            dim=self.world_count * self.trees,
            inputs=[changed, self.slot_never, self.trees],
            outputs=[self.tree_asleep],
            device=self.solver.model.device,
        )

    def wake_articulations(self, articulations: wp.array | None) -> None:
        """Wake every tree of the worlds of ``articulations`` (``None``: every tree)."""
        if articulations is None:
            self.wake(None)
            return
        wp.launch(
            _wake_articulation_worlds,
            dim=articulations.shape[0],
            inputs=[articulations, self.solver.forest.art_to_world, self.slot_never, self.trees],
            outputs=[self.tree_asleep],
            device=self.solver.model.device,
        )
