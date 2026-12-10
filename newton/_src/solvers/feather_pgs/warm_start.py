# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The sweep's warm start: the impulses' initialization, the carry a step keeps by contact identity
(:data:`ContactCarry`, written by :func:`carry_contacts`), and the next step's one gather of it
(:func:`gather_carried_normals`).

It runs wherever the steps' contacts carry identity (the collision pipeline matches each contact to one of its last
pass: ``contact_matching="latest"`` or ``"sticky"``), and a carried contact starts from the share of its last normal
impulse its own row law keeps stable (:func:`carry_share`): the whole of it where it touches a multi-body tree.
Contacts without identity start every step cold.

The warm start carries the contact normals only. A contact's friction (its tangent pair and spin row) starts every step
cold: under the friction law its history is the anchor, whose displacement the rows' targets already carry
(:mod:`.friction_patches`). A carried friction impulse would be a second history of the same stick, and on a stance
with more anchors than the bodies' motions (two feet of one rigid shin, four feet of one torso) part of what the stick
asks is out of every motion's reach: a cold step answers that part with a bounded impulse, a carried one adds it up
step after step along the stance's indeterminate force modes until the feet reach their Coulomb cones and slip.
"""

import warp as wp

from ...core.execution import fill_lanes
from . import field_group
from .contact_input import ContactFrame, ContactInput, ContactRoutes, contact_frame, contact_free_bodies
from .factor.kernels import Clock, clock_dt_ratio
from .factor.walk import CARRY_UNIT, WALK_FRAME, WalkTrees
from .field_group import Field
from .friction_patches import PatchRowLaw
from .row_build import contact_gap_rate, contact_normal_beta
from .row_laws import ROW_CONTACT

# FeatherPGS takes no gradients: its kernels compile no adjoints.
wp.set_module_options({"enable_backward": False})


PREPARE_LANES = 32
"""Lanes a world of :func:`prepare_world_impulses` at least: they stride over the world's rows, so its stores coalesce."""


def row_lanes(worlds: int, rows: int, device) -> int:
    """Lanes a world of a launch whose lanes stride over the world's ``rows`` rows, a row each (:func:`prepare_world_impulses`,
    :func:`reset_world_impulses`): :data:`PREPARE_LANES`, at most the rows, and where a few worlds of many rows would idle
    the GPU, the lanes that fill it (:func:`.core.execution.fill_lanes`, up to the rows)."""
    least = 1 << (max(min(PREPARE_LANES, int(rows)), 1) - 1).bit_length()
    return fill_lanes(worlds, device, least=least, most=max(1 << (max(int(rows), 1) - 1).bit_length(), least))


@wp.kernel
def prepare_world_impulses(
    dense_first: wp.array[int],
    world_constraint_count: wp.array[int],
    max_constraints: int,
    free_count: wp.array[int],
    free_base: wp.array[int],
    free_max: int,
    lanes: int,
    # in/out
    world_impulses: wp.array2d[float],
):
    """Cold-initialize each world's rows before identity-gathering contact impulses, ``lanes`` lanes a world striding
    over its rows: its dense rows, then its free bodies' rows (``free_count`` of them from the line's body base
    ``free_base``, at most ``free_max``: zero where no free body keeps rows).

    No row holds an impulse from one step to the next (the warm start carries a contact's by its identity, and no other
    row family has a cross-step identity contract: limits are activation-allocated, while mimic and link rows can be
    enabled dynamically and allocated atomically), and no reader takes a row past the world's counts, so a world's
    live rows are the ones cleared: a row that becomes live on a later step is cleared then. The clear stays within the
    world's line or run of the row store, whatever its capacity.
    """
    world, lane = wp.tid()
    line = dense_first[world]
    clear_count = wp.min(world_constraint_count[world], max_constraints)
    free_clear = wp.min(free_count[world], free_max)

    for i in range(lane, clear_count, lanes):
        world_impulses[line, i] = 0.0
    for i in range(lane, free_clear, lanes):
        world_impulses[line, free_base[line] + i] = 0.0


ContactCarry = field_group.struct(
    "ContactCarry",
    (
        Field("normal", wp.vec3, ("contact",), attr="carry_normal", owner="placement"),
        Field("impulse", wp.float32, ("contact",), attr="carry_impulse", owner="placement"),
    ),
    __name__,
)
"""What a step keeps for the next, by contact identity: each contact's normal and its converged normal impulse (zero
where it held no normal row: a carried zero is the cold start). One record, written once a step by
:func:`carry_contacts` at each contact's index in the step's contact set. The contact pool's rows hold it
(``carry_normal``, ``carry_impulse``). FeatherPGS consumes the sorted contacts, so a contact's index is its sorted
index: the next step reads a contact's record at that index while the contact set is the same (the steps that share a
collision pass), and through ``rigid_contact_match_index``, which names it by its index in the last pass, after a
collision pass (:func:`gather_carried_normals`)."""


def bind_carry(placement):
    """Bind the placement's :data:`ContactCarry`."""
    return field_group.bind(ContactCarry, placement=placement)


@wp.kernel
def carry_contacts(
    routes: ContactRoutes,
    first: wp.array[int],
    row_type: wp.array2d[int],
    impulses: wp.array2d[float],
    carry: ContactCarry,
):
    """Write the carry: each contact's normal and the impulse of its normal row, read at its slot of its world's line
    (one row index for both classes); zero past the contacts, over every row the stream used."""
    c = wp.tid()
    impulse = float(0.0)
    if c < routes.count[0]:
        carry.normal[c] = routes.normal[c]
        slot = routes.slot[c]
        if slot >= 0:
            line = first[routes.world[c]]
            if row_type[line, slot] == ROW_CONTACT:
                impulse = impulses[line, slot]
    carry.impulse[c] = impulse


@wp.kernel
def forget_carried_contacts(world: wp.array[int], world_mask: wp.array[wp.bool], carry: ContactCarry):
    """Forget the carried impulses of the selected worlds' contacts (every contact without a mask), each contact's
    world the allocator's of the carried step (``contact_world``; a contact the allocator placed in no world carries
    nothing)."""
    c = wp.tid()
    if world_mask:
        w = world[c]
        if w < 0 or w >= world_mask.shape[0] or not world_mask[w]:
            return
    carry.impulse[c] = 0.0


@wp.kernel
def reset_world_impulses(
    first: wp.array[int],
    world_mask: wp.array[wp.bool],
    counts: wp.array2d[int],
    free_base: wp.array[int],
    lanes: int,
    impulses: wp.array2d[float],
):
    """Clear the selected worlds' live rows of the row store (``counts``: by class and world), both classes' (the free
    bodies' from the line's body base), ``lanes`` lanes a world striding over them (:func:`row_lanes`)."""
    world, lane = wp.tid()
    if world_mask and not world_mask[world]:
        return
    line = first[world]
    for row in range(lane, counts[0, world], lanes):
        impulses[line, row] = 0.0
    base = free_base[line]
    for row in range(lane, counts[1, world], lanes):
        impulses[line, base + row] = 0.0


@wp.func
def carried_normal(impulse: float, normal: wp.vec3, previous_normal: wp.vec3):
    """A carried normal impulse on the current contact: zero where it is not finite or the normal turned over, never
    negative."""
    if not wp.isfinite(impulse) or wp.dot(normal, previous_normal) <= 0.0:
        return 0.0
    return wp.max(impulse, 0.0)


@wp.func
def carry_wrench(wrench: wp.array2d[wp.int64], joint: int, f: wp.vec3, t: wp.vec3):
    """Add the wrench ``(f, t)`` into ``joint``'s sum, in :data:`.factor.walk.CARRY_UNIT` integers: exact, so the sum
    does not depend on the order its contacts add in."""
    scale = wp.static(1.0 / CARRY_UNIT)
    for k in range(3):
        wp.atomic_add(wrench, joint, k, wp.int64(wp.round(f[k] * scale)))
        wp.atomic_add(wrench, joint, 3 + k, wp.int64(wp.round(t[k] * scale)))


@wp.func
def responds(art: int, walk: WalkTrees, response_dofs: wp.array[int]) -> bool:
    """Whether a contact's side on articulation ``art`` takes a carried wrench: a walking tree that responds."""
    if art < 0:
        return False
    return response_dofs[art] > 0 and walk.cls[art] >= 0


@wp.func
def carry_side(wrench: wp.array2d[wp.int64], walk: WalkTrees, art: int, body: int, point: wp.vec3, force: wp.vec3):
    """Add the force at the world ``point`` to ``body``'s carried wrench at its frame (the walk's: its frame point is
    the articulation's, relative to the factor's origin), as a row's seed forms it (``WALK_WRENCH``)."""
    joint = walk.body_joint[body]
    frame_point = wp.vec3(
        walk.link[joint, WALK_FRAME], walk.link[joint, WALK_FRAME + 1], walk.link[joint, WALK_FRAME + 2]
    )
    carry_wrench(wrench, joint, force, wp.cross((point - walk.origin[art]) - frame_point, force))


@wp.func
def carry_share(data: ContactInput, c: int, frame: ContactFrame, free: bool) -> float:
    """The share ``r = 1 / (1 + dt rho)`` of its last normal impulse contact ``c`` starts the step from, ``rho`` the
    rate at which its normal row's push-out undoes a carried impulse (:func:`.row_build.contact_gap_rate` at its
    capped beta, :func:`.row_build.contact_normal_beta`, and the push-out's scale): a material row's from its
    spring's rate; a contact that touches a multi-body tree (not ``free``, :func:`.contact_input.contact_free_bodies`)
    takes no push-out, ``r = 1``: it starts from its whole last impulse, the reference solver's warm start, whose growth the soft
    law's own leak ``g`` bounds; a free-body contact ``1 / (1 + beta)``.

    A warm-started Gauss-Seidel substep keeps ``r`` of the push-out the carried impulse was driving (``r beta`` of the
    gap) and lets ``1 - r`` go. Along a structure's slow motions (a mode a row's correction reaches by a small share
    ``d``: a column, a stack, a pile) a hard row's amplitude changes by ``d K (r beta - (1 - r)) / (2 (1 - r)^2)`` a
    substep over ``K`` sweeps, so it grows exactly when ``r beta > 1 - r``: ``1 / (1 + beta)`` is the largest share a
    hard row holds (a 20-box column, 4 sweeps, 1/480 s, bounced with the whole carry under the rigid law). A soft row
    leaks ``g`` of its impulse a visit, which bounds the whole carry: the reference solver carries every matched
    contact's whole impulse (``phoenx.contact_ingest``) and keeps its reduced-coordinate contacts at the Nyquist
    spring. Measured on the 64-ragdoll pile (8 perturbed runs): the whole carry rests it 21% shallower than the share
    and calms its fall."""
    phi = frame.phi
    beta = contact_normal_beta(data, c, frame.body_a, frame.body_b, phi)
    push = wp.where(free, 1.0, 0.0)
    return 1.0 / (1.0 + data.dt * contact_gap_rate(data, c, wp.min(phi, 0.0), beta, push, False))


@wp.kernel
def gather_carried_normals(
    routes: ContactRoutes,
    match_index: wp.array[int],  # rigid_contact_match_index (sorted-current -> prev-sorted idx)
    kept: wp.array[int],
    carry: ContactCarry,
    first: wp.array[int],
    world_acts: wp.array[int],
    clock: wp.array[Clock],
    data: ContactInput,
    law: PatchRowLaw,
    walk: WalkTrees,
    response_dofs: wp.array[int],
    is_free_rigid: wp.array[int],
    # in-out
    impulses: wp.array2d[float],
    wrench: wp.array2d[wp.int64],
):
    """Seed this step's contact normal rows from the previous step's carry (:data:`ContactCarry`), matched by contact
    identity: one thread a contact, which writes only its normal row, at its slot of its world's line (one row index
    for both row classes), and adds the carried impulse's wrench on each side's body into the body's sum (``wrench``,
    a joint's six :data:`.factor.walk.CARRY_UNIT` integers at the body's frame, the walk's): the row's own direction
    and point (:func:`.contact_input.contact_frame`), each side that responds (a walking tree's body), the first side
    ``+n``, the second ``-n``. The seed pass walks the sums up each tree (:func:`.factor.walk.walk_seed_kernel`): every
    sweep starts from the carried rows' response.

    A contact's record is at its own index where the contact set is the last step's (``kept[0]``, the step's word
    :meth:`.friction_patches.FrictionPatchState.kept_frame`: no collision pass wrote the contacts since, so the carry
    was written in this set's order), else at its match index (the carry is the last pass's). The match index names
    a contact of the last collision pass, not of the last step: read on a step that shares its pass, it would hand
    each contact whatever contact the carry holds at that index.

    Runs after the clear zeroed every row of the line, so fresh contacts and every friction row stay cold (a carried zero
    writes the zero there), beside the one writer, which writes the rows' kinds: it reads the route the row pass wrote,
    not the kind. A contact with a slot holds its normal row there wherever the writer writes its world's rows (the
    world acts, :data:`.placement.WORLD_ACTS`). An accepted contact's slot lies below its class's count
    (:func:`.device_preludes.reserve`), and a matched contact keeps its class (the matcher matches within a shape pair,
    whose articulations fix the class): the map needs no class.

    The step clock's ratio (:func:`.factor.kernels.clock_dt_ratio`, dt_now / dt_prev) rescales carried impulses across
    step-size changes (impulse is proportional to dt for quasi-static loads); 1.0 at fixed dt. A row starts from its
    law's share of its carried impulse (:func:`carry_share`).
    """
    c = wp.tid()
    if c >= routes.count[0]:
        return
    slot = routes.slot[c]
    mi = c
    if kept[0] == 0:
        mi = match_index[c]
    if slot < 0 or mi < 0:
        return
    world = routes.world[c]
    if world_acts.shape[0] > 0 and world_acts[world] == 0:
        return
    line = first[world]
    frame = contact_frame(data, law, c)
    impulse = carried_normal(
        carry_share(data, c, frame, contact_free_bodies(data.art0[c], data.art1[c], response_dofs, is_free_rigid))
        * clock_dt_ratio(clock[0])
        * carry.impulse[mi],
        routes.normal[c],
        carry.normal[mi],
    )
    impulses[line, slot] = impulse
    if impulse == 0.0:
        return
    takes_a = responds(data.art0[c], walk, response_dofs)
    takes_b = responds(data.art1[c], walk, response_dofs)
    if not (takes_a or takes_b):
        return
    if takes_a and frame.body_a >= 0:
        carry_side(wrench, walk, data.art0[c], frame.body_a, frame.point, impulse * frame.normal)
    if takes_b and frame.body_b >= 0:
        carry_side(wrench, walk, data.art1[c], frame.body_b, frame.point, -impulse * frame.normal)
