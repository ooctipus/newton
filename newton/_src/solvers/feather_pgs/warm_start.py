# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The sweep's warm start: the impulses' initialization, the carry a step keeps by contact identity
(:data:`ContactCarry`, written by :func:`carry_contacts`), and the next step's one gather of it
(:func:`gather_carried_contacts`), which reads the carry only where a world does not hold its contacts' slots: after
a collision pass, or by a world that re-reserves its rows within one.

It runs wherever the steps' contacts carry identity (the collision pipeline matches each contact to one of its last
pass: ``contact_matching="latest"`` or ``"sticky"``), and a carried contact starts from the share of its last normal
impulse its own row law keeps stable (:func:`carry_share`): the whole of it, a material contact its spring's share.
Contacts without identity start every step cold.

Every contact row starts from its last impulse where it has one: a step that shares its collision pass with the last (a
world that holds its contacts' slots, :data:`.placement.CONTACT_PASS`'s ``world_held``) keeps its contacts' friction and
spin rows as the last step left them; after a collision pass they start from the impulse their region's stored anchor
carried (:attr:`.friction_patches.FrictionPatches.impulse`: identity is the anchors', one history of displacement and
impulse; a new region starts cold). The gather adds their response to the normal's. A resting pile carries the same
friction load from one substep to the next; started cold, the sweeps rebuild the whole load every substep, a sweep
moving it only a few contacts along the pile's chains, and what they leave unbuilt is slip: the reference solver with
its tangent impulses zeroed every substep creeps as this one did cold (2.1 against 0.3 mm over 0.5 s at 4 iterations on
a 4,096-ragdoll pile), and with them carried this one rests calmer than it. The friction's anchor
(:mod:`.friction_patches`) and its carried impulse are two memories that do different work: the anchor moves the rows'
target, the carried impulse the sweeps' start (without the anchors the carried friction creeps 3.8 mm and a house of
cards falls).
"""

import warp as wp

from ...core.execution import fill_lanes
from . import field_group
from .contact_input import ContactFrame, ContactInput, ContactRoutes, contact_frame
from .contact_laws import contact_tangent_basis
from .factor.kernels import Clock, clock_dt_ratio
from .factor.walk import CARRY_UNIT, WALK_FRAME, WalkTrees, walks_free
from .field_group import Field
from .friction_patches import PatchRowLaw, patch_friction_location
from .row_build import contact_gap_rate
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
    keep: int,
    world_held: wp.array[int],
    topology_rows: wp.array[int],
    world_acts: wp.array[int],
    lanes: int,
    # in/out
    world_impulses: wp.array2d[float],
):
    """Start each world's rows before the gather of the carried contacts, ``lanes`` lanes a world striding over its
    rows: its dense rows, then its free bodies' rows (``free_count`` of them from the line's body base ``free_base``, at
    most ``free_max``: zero where no free body keeps rows).

    Under the warm start (``keep``) a world that holds its contacts' slots (``world_held``: no collision pass since the
    last step, its topology rows end where they ended, :data:`.placement.CONTACT_PASS`) and whose rows can act
    (``world_acts``; empty: every world) keeps its contact rows' impulses, the last step's, at the rows that hold the
    same contacts: it clears only its topology rows, ``[0, topology_rows)`` of its dense line (the layout is
    [mimic][link][limit][contact]), and none of its free run, whose rows are contacts'. The gather writes every normal
    row of it; its friction and spin rows start where the last step left them. Every other world is cleared whole: no
    other row has a cross-step identity contract (limits are activation-allocated, while mimic and link rows can be
    enabled dynamically and allocated atomically), and the warm start carries a contact's normal by its identity across
    collision passes. No reader takes a row past the world's counts, so a world's live rows are the ones cleared: a row
    that becomes live on a later step is cleared then. The clear stays within the world's line or run of the row store,
    whatever its capacity.
    """
    world, lane = wp.tid()
    line = dense_first[world]
    clear_count = wp.min(world_constraint_count[world], max_constraints)
    free_clear = wp.min(free_count[world], free_max)
    if keep != 0 and world_held[world] != 0 and (world_acts.shape[0] == 0 or world_acts[world] != 0):
        clear_count = wp.min(clear_count, topology_rows[world])
        free_clear = 0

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
collision pass (:func:`gather_carried_contacts`)."""


def bind_carry(placement):
    """Bind the placement's :data:`ContactCarry`."""
    return field_group.bind(ContactCarry, placement=placement)


@wp.kernel
def carry_contacts(
    routes: ContactRoutes,
    first: wp.array[int],
    row_type: wp.array2d[int],
    world_held: wp.array[int],
    world_gated_rows: wp.array[int],
    early: int,
    impulses: wp.array2d[float],
    carry: ContactCarry,
):
    """Write the carry: each contact's normal and the impulse of its normal row, read at its slot of its world's line
    (one row index for both classes); zero past the contacts, over every row the stream used.

    The carry is read where a world does not hold its contacts' slots (:func:`gather_carried_contacts`): after a
    collision pass, or on a later substep of the step where the world stopped holding them, which only its rows that
    come and go within a step can make it do (``world_gated_rows``: its joint limits' under a finite activation gap,
    :func:`.placement._bound_topology`). On a substep before its step's last (``early``) a contact whose world holds
    its slots (``world_held``) and holds no such row is read by no one before the step's last substep carries it
    again: it is skipped."""
    c = wp.tid()
    impulse = float(0.0)
    if c < routes.count[0]:
        if early != 0:
            world = routes.world[c]
            if world >= 0 and world_held[world] != 0 and world_gated_rows[world] == 0:
                return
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
def carried_normal(impulse: float):
    """A carried normal impulse: zero where it is not finite, never negative (zero where the normal turned over)."""
    if not wp.isfinite(impulse):
        return 0.0
    return wp.max(impulse, 0.0)


@wp.func
def kept_row(impulses: wp.array2d[float], line: int, row: int) -> float:
    """A kept row's impulse, where the last step left it: zero (and zeroed there) where it is not finite."""
    lam = impulses[line, row]
    if not wp.isfinite(lam):
        impulses[line, row] = 0.0
        return 0.0
    return lam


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
def carry_side(
    wrench: wp.array2d[wp.int64],
    walk: WalkTrees,
    art: int,
    body: int,
    point: wp.vec3,
    force: wp.vec3,
    friction_point: wp.vec3,
    friction: wp.vec3,
    spin: wp.vec3,
):
    """Add a contact's carried wrench on ``body`` into its sum at its frame (the walk's: its frame point is the
    articulation's, relative to the factor's origin), as its rows' seeds form it (``WALK_WRENCH``), in one sum: the
    normal ``force`` at the world ``point``, the ``friction`` force at the world ``friction_point`` and the ``spin``
    torque; a free body's at its root's, about its centre of mass (its frame point zero: the seed's, ``FREE_ROW``),
    whichever of its bodies."""
    joint = walk.body_joint[body]
    if walks_free(walk, art):
        joint = walk.joint_start[art]
    frame_point = wp.vec3(
        walk.link[joint, WALK_FRAME], walk.link[joint, WALK_FRAME + 1], walk.link[joint, WALK_FRAME + 2]
    )
    origin = walk.origin[art]
    torque = wp.cross((point - origin) - frame_point, force) + wp.cross(
        (friction_point - origin) - frame_point, friction
    )
    carry_wrench(wrench, joint, force + friction, torque + spin)


@wp.func
def carry_share(data: ContactInput, c: int, frame: ContactFrame) -> float:
    """The share ``r = 1 / (1 + dt rho)`` of its last normal impulse contact ``c`` starts the step from, ``rho`` the
    rate at which its normal row's law undoes a carried impulse (:func:`.row_build.contact_gap_rate`): a material row's
    from its spring's rate; every other row takes no push-out's rate, ``r = 1``: it starts from its whole last impulse,
    the reference solver's warm start (``phoenx.contact_ingest``).

    A warm-started Gauss-Seidel substep keeps ``r`` of the push-out the carried impulse was driving (``r beta`` of the
    gap) and lets ``1 - r`` go. Along a structure's slow motions (a mode a row's correction reaches by a small share
    ``d``: a column, a stack, a pile) a hard row's amplitude changes by ``d K (r beta - (1 - r)) / (2 (1 - r)^2)`` a
    substep over ``K`` sweeps, so it grows exactly when ``r beta > 1 - r``: ``1 / (1 + beta)`` was the largest share a
    hard row held (a 20-box column, 4 sweeps, 1/480 s, bounced with the whole carry under the rigid law). The same
    bound, ``r`` a soft row's kept share ``(1 / (1 + g))^K``, caps the free contact rows' spring by the sweep count
    (:func:`.row_laws.contact_omega_dt`). A soft row leaks ``g`` of its impulse a visit, which bounds the whole carry;
    the share's dropped ``1 - r`` was rebuilt by the sweeps every substep and fed a moment error back along the slow
    modes. Measured (8 perturbed runs an arm): a
    warm column of 16 boxes holds within 6 mm where the share let it drift past 74 mm and growing, a column of 32
    stands where the share dropped it within 6 s, and the 64-ragdoll pile rests 21% shallower."""
    return 1.0 / (1.0 + data.dt * contact_gap_rate(data, c, wp.min(frame.phi, 0.0), 0.0, 0.0, False))


@wp.kernel
def gather_carried_contacts(
    routes: ContactRoutes,
    match_index: wp.array[int],  # rigid_contact_match_index (sorted-current -> prev-sorted idx)
    kept: wp.array[int],
    carry: ContactCarry,
    first: wp.array[int],
    world_acts: wp.array[int],
    world_held: wp.array[int],
    clock: wp.array[Clock],
    data: ContactInput,
    law: PatchRowLaw,
    walk: WalkTrees,
    response_dofs: wp.array[int],
    # in-out
    impulses: wp.array2d[float],
    wrench: wp.array2d[wp.int64],
):
    """Seed this step's contact rows from the previous step's (:data:`ContactCarry`), matched by contact identity: one
    thread a contact, which writes its normal row at its slot of its world's line (one row index for both row classes),
    and adds its rows' carried wrench on each side's body into the body's sum (``wrench``, a joint's six
    :data:`.factor.walk.CARRY_UNIT` integers at the body's frame, the walk's) in one sum (:func:`carry_side`): the
    normal's along the row's own direction at its point (:func:`.contact_input.contact_frame`), and where its world
    holds its contacts' slots (``world_held``, :func:`prepare_world_impulses` kept them) its friction rows' along the
    tangents at the friction point and its spin row's about the normal, read in place at the rows that follow its
    normal (its pass's row count, ``slots_needed``), or after a collision pass written there from the impulse its
    region took with its stored anchor (:attr:`.friction_patches.FrictionPatches.impulse`, at the step clock's ratio),
    each side that responds (a walking tree's body), the first side
    ``+``, the second ``-``. The seed pass walks the sums up each tree (:func:`.factor.walk.walk_seed_kernel`): every
    sweep starts from the carried rows' response; the other routes seed every row's impulse.

    In a world that holds its contacts' slots the last step's normal impulse is read in place, at the row the clear
    kept, which is the carry's record at the contact's own index on the same normal. Elsewhere a contact's record is at
    its own index where the contact set is the last step's (``kept[0]``, the step's word
    :meth:`.friction_patches.FrictionPatchState.kept_frame`: no collision pass wrote the contacts since, so the carry
    was written in this set's order), else at its match index (the carry is the last pass's). The match index names
    a contact of the last collision pass, not of the last step: read on a step that shares its pass, it would hand
    each contact whatever contact the carry holds at that index. The friction's identity is its anchor's, the normal's
    the contact's: a contact without a match starts its normal cold and its friction and spin rows still from the
    impulse its region took with its stored anchor.

    Runs after the clear, so fresh contacts start cold (a carried zero writes the zero there), beside the one writer,
    which writes the rows' kinds: it reads the route the row pass wrote and the pass's row count, not the kind. A
    contact with a slot holds its normal row there wherever the writer writes its world's rows (the world acts,
    :data:`.placement.WORLD_ACTS`). An accepted contact's slot lies below its class's count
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
    if slot < 0:
        return
    world = routes.world[c]
    if world_acts.shape[0] > 0 and world_acts[world] == 0:
        return
    line = first[world]
    # A held world's rows hold the last step's impulses in place (the clear kept them): its normal row's is the carry's
    # at the contact's own index, on its own normal; elsewhere the carry's record by identity.
    held = world_held[world] != 0
    last = float(0.0)
    turned = False
    if held:
        last = impulses[line, slot]
    else:
        mi = c
        if kept[0] == 0:
            mi = match_index[c]
        if mi >= 0:
            last = carry.impulse[mi]
            turned = wp.dot(routes.normal[c], carry.normal[mi]) <= 0.0
        else:
            turned = True
    frame = contact_frame(data, law, c)
    impulse = float(0.0)
    if not turned:
        impulse = carried_normal(carry_share(data, c, frame) * clock_dt_ratio(clock[0]) * last)
    impulses[line, slot] = impulse
    # A held world's friction and spin rows start where the last step left them (a value that is not finite: zero);
    # after a collision pass, from the impulse their region took with its stored anchor. Both act along the rows'
    # tangents (the frame's: its normal's basis) at the region's friction location, formed only for a contact with
    # friction rows: the location's record and the basis are read where the rows are.
    friction = wp.vec3(0.0)
    spin = wp.vec3(0.0)
    fp = wp.vec3(0.0)
    rows = int(0)
    if held or kept[0] == 0:
        rows = data.slots_needed[c]
    if rows >= 3:
        start = wp.vec3(0.0)
        if held:
            start = wp.vec3(kept_row(impulses, line, slot + 1), kept_row(impulses, line, slot + 2), 0.0)
            if rows > 3:
                start[2] = kept_row(impulses, line, slot + 3)
        else:
            start = clock_dt_ratio(clock[0]) * law.patches.impulse[c]
            if not (wp.isfinite(start[0]) and wp.isfinite(start[1]) and wp.isfinite(start[2])):
                start = wp.vec3(0.0)
            impulses[line, slot + 1] = start[0]
            impulses[line, slot + 2] = start[1]
            if rows > 3:
                impulses[line, slot + 3] = start[2]
        tangent0, tangent1 = contact_tangent_basis(frame.normal)
        friction = start[0] * tangent0 + start[1] * tangent1
        spin = start[2] * frame.normal
        fp = patch_friction_location(law.patches, c)
    takes_a = responds(data.art0[c], walk, response_dofs)
    takes_b = responds(data.art1[c], walk, response_dofs)
    if not (takes_a or takes_b):
        return
    force = impulse * frame.normal
    if impulse == 0.0 and wp.length_sq(friction) == 0.0 and wp.length_sq(spin) == 0.0:
        return
    if takes_a and frame.body_a >= 0:
        carry_side(wrench, walk, data.art0[c], frame.body_a, frame.point, force, fp, friction, spin)
    if takes_b and frame.body_b >= 0:
        carry_side(wrench, walk, data.art1[c], frame.body_b, frame.point, -force, fp, -friction, -spin)
