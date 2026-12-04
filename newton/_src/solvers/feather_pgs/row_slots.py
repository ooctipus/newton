# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The row store's slots: each contact's admission and its rows' reservation, the contact runs that order a
world's rows under sorted contacts, and the counts with their capacity status."""

import math
from functools import cache

import numpy as np
import warp as wp

from ...core import union_find
from ...core.execution import fill_lanes
from ...sim import BodyFlags
from .contact_filters import contact_normal_gap_limit
from .contact_input import ContactInput
from .contact_laws import (
    contact_authored,
    contact_endpoints,
    contact_materials,
    contact_point,
    contact_points,
    contact_responds,
    contact_tracked,
    jacobian_entry,
)
from .device_preludes import (
    lane_any,
    lane_ballot,
    lane_below,
    lane_count,
    lane_first,
    lane_index,
    lane_last,
    lane_match,
    lane_maximum,
    lane_read,
    lane_scan,
    lane_stride,
    lane_sum,
    lane_sync,
)
from .friction_patches import FrictionPatches, patch_spin_rows, region_normal
from .row_laws import (
    authored_contact_law,
    contact_capped_beta,
    contact_depenetration_cap,
    contact_material_rhs,
    contact_restitution_rhs,
    contact_rhs,
    separates,
)
from .row_records import UNIT_CONTACT, row_sides, unit_source

# FeatherPGS takes no gradients: its kernels compile no adjoints.
wp.set_module_options({"enable_backward": False})

# =============================================================================
# Multi-Articulation Contact Building Kernels
# =============================================================================
# These kernels enable contacts between multiple articulations within the same
# world. The constraint system becomes world-level instead of per-articulation.


@wp.func
def _endpoint_speed(
    data: ContactInput,
    twists: wp.array[wp.spatial_vector],
    body_has_response_dofs: wp.array[int],
    body_flags: wp.array[wp.int32],
    body: int,
    art: int,
    free: bool,
    normal: wp.vec3,
    lever: wp.vec3,
):
    """A contact endpoint's speed along ``normal`` at the predictor, its point ``lever`` from its tree's origin, and
    whether its twist is known: a prescribed tree's body velocity, a free body's coordinates where the contact takes the
    free bodies' law (``free``), a responding body's published twist, a welded body's zero. A kinematic body of a tree
    with coordinates moves at a velocity the publication does not hold."""
    if body < 0 or art < 0:
        return 0.0, True
    twist = wp.spatial_vector()
    known = True
    if data.prescribed[art] != 0:
        twist = data.body_v[body]
    else:
        if body_has_response_dofs[body] != 0:
            known = (body_flags[body] & BodyFlags.KINEMATIC) == 0
            twist = twists[body]
        if free and data.response_dofs[art] > 0:
            s = data.dof_start[art]
            v = data.incident
            twist = wp.spatial_vector(v[s], v[s + 1], v[s + 2], v[s + 3], v[s + 4], v[s + 5])
    return jacobian_entry(twist, normal, lever, wp.vec3(0.0)), known


@wp.func
def _admit_contact(
    c: int,
    data: ContactInput,
    body_to_articulation: wp.array[int],
    art_to_world: wp.array[int],
    body_flags: wp.array[wp.int32],
    body_has_response_dofs: wp.array[int],
    is_free_rigid: wp.array[int],
    contact_gap_gate: float,
    same_articulation_contact_gap_gate: float,
    articulation_pair_contact_gap_gate: float,
    patches: FrictionPatches,
    twists: wp.array[wp.spatial_vector],
    kept: int,
    shape_sleep_index: wp.array[wp.vec2i],
    tree_asleep: wp.array2d[wp.int32],
):
    """Return whether a contact gets rows, whether its rows keep zero impulse at the predictor, and its articulations,
    world and gap: ``(admitted, separates, art_a, art_b, world, phi)``. A contact its collision pass admitted
    (``kept``: a later step of the pass, :func:`admit_world_contacts`) stays admitted whatever its gap.

    A side on an asleep tree (its shape's tree ``shape_sleep_index`` and ``tree_asleep``, the rest law's, empty where
    no pipeline filters by it: :meth:`.sleep.Sleep.sides`) is a static side, no articulation: it takes no impulse and
    its coordinates stay. The pass makes such a contact only with a still tree that never rests (resting load).

    A contact needs an endpoint that responds to its impulses, one world (not
    two, nor none without an articulation) and a gap within the normal gap limit. A contact without a responding
    endpoint has no world (-1): its body pair never takes rows. Nor does a contact on a tracking volume
    (:func:`.contact_laws.contact_tracked`): it is made and reported, and exerts nothing.
    Its normal row separates where its residual at the predictor (the body ``twists`` it publishes; none: never) does
    (:func:`.row_laws.separates`), read in the row's own frame (:func:`.contact_input.contact_frame`): at its point and
    along its direction, its region's normal (``patches``); its friction and spin rows, bounded by a finite
    non-negative coefficient of its ring's load, keep zero with it. The residual's bias is the row's law: an authored material's rhs
    (:func:`.row_laws.authored_contact_law`, no restitution) where a shape authors one, else the hard law's.
    """
    body_a, body_b, art_a, art_b, world = contact_endpoints(
        data.shape0[c], data.shape1[c], data.shape_body, body_to_articulation, art_to_world
    )
    if tree_asleep.shape[0] > 0:
        index_a = shape_sleep_index[data.shape0[c]]
        index_b = shape_sleep_index[data.shape1[c]]
        if index_a[1] >= 0 and tree_asleep[index_a[0], index_a[1]] >= 0:
            art_a = -1
        if index_b[1] >= 0 and tree_asleep[index_b[0], index_b[1]] >= 0:
            art_b = -1
    responds_a = contact_responds(art_a, body_a, data.response_dofs, body_has_response_dofs, body_flags)
    responds_b = contact_responds(art_b, body_b, data.response_dofs, body_has_response_dofs, body_flags)
    phi = float(0.0)
    if not (responds_a or responds_b) or contact_tracked(data.shape0[c], data.shape1[c], data.tracking):
        world = -1
    admitted = world >= 0
    separating = False
    if admitted:
        normal, translation_a, offset_a, _translation_b, _offset_b, separation, phi = contact_points(
            data.normal[c],
            data.point0[c],
            data.point1[c],
            data.margin0[c],
            data.margin1[c],
            body_a,
            body_b,
            data.body_q,
        )
        a_non_free = art_a >= 0 and is_free_rigid[art_a] == 0
        b_non_free = art_b >= 0 and is_free_rigid[art_b] == 0
        normal_gap_limit = contact_normal_gap_limit(
            a_non_free,
            b_non_free,
            art_a == art_b,
            contact_gap_gate,
            articulation_pair_contact_gap_gate,
            same_articulation_contact_gap_gate,
        )
        admitted = kept != 0 or not (phi > normal_gap_limit)
        if admitted and twists.shape[0] > 0:
            # The free bodies' law where neither side has coordinates of a tree that is not a free body.
            free = (not (art_a >= 0 and data.response_dofs[art_a] > 0) or not a_non_free) and (
                not (art_b >= 0 and data.response_dofs[art_b] > 0) or not b_non_free
            )
            # The normal row's own frame (.contact_input.contact_frame): its point, B's share of the separation from
            # A's surface point (contact_point), and its direction, its region's normal where it is a region's member.
            point = contact_point(translation_a, offset_a, separation, data.point_share[c])
            direction = region_normal(patches, c, normal)
            lever_a = point
            lever_b = point
            if art_a >= 0:
                lever_a = point - data.origin[art_a]
            if art_b >= 0:
                lever_b = point - data.origin[art_b]
            speed_a, known_a = _endpoint_speed(
                data, twists, body_has_response_dofs, body_flags, body_a, art_a, free, direction, lever_a
            )
            speed_b, known_b = _endpoint_speed(
                data, twists, body_has_response_dofs, body_flags, body_b, art_b, free, direction, lever_b
            )
            incident = speed_a - speed_b
            cap = contact_depenetration_cap(
                wp.where(responds_a, body_a, -1), wp.where(responds_b, body_b, -1), data.max_depenetration_velocity
            )
            beta = contact_capped_beta(phi, data.beta, cap, data.dt)
            bias, _row_w = contact_rhs(phi, beta, 0.0, 1.0 / data.dt, 1.0, data.speculative_scale, 1.0)
            mu, restitution = contact_materials(
                data.shape0[c], data.shape1[c], data.material_mu, data.material_restitution
            )
            if data.authored != 0 and contact_authored(data.shape0[c], data.shape1[c], data.shape_flags):
                s0 = data.shape0[c]
                s1 = data.shape1[c]
                kappa, damping = authored_contact_law(
                    data.material_ke[s0], data.material_kd[s0], data.material_ke[s1], data.material_kd[s1], phi, data.dt
                )
                bias, _rho = contact_material_rhs(phi, 0.0, kappa, damping, data.dt)
            elif restitution > 0.0:
                fires, bounce = contact_restitution_rhs(
                    phi, incident, 0.0, restitution, data.dt, data.restitution_threshold
                )
                if fires:
                    bias = bounce
            separating = known_a and known_b and wp.isfinite(mu) and mu >= 0.0
            separating = separating and separates(incident + bias, wp.abs(speed_a) + wp.abs(speed_b) + wp.abs(bias))
    return admitted, separating, art_a, art_b, world, phi


@wp.func_native(
    """
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // The warp's lanes hold ascending positions; the lanes of one world form a group whose lowest lane records the
    // group's first and last position.
    const unsigned active = __activemask();
    const unsigned group = __match_any_sync(active, world);
    const int leader = __ffs(group) - 1;
    const int top = 31 - __clz(group);
    const int low = __shfl_sync(active, contact, leader);
    const int high = __shfl_sync(active, contact, top);
    if (world >= 0 && (int)(threadIdx.x & 31) == leader) {
        if (atomicMin(&first.data[world], low) == 0x7fffffff)
            worlds.data[atomicAdd(&listed.data[0], 1)] = world;
        atomicMax(&last.data[world], high);
    }
#elif defined(__CUDA_ARCH__)
    if (world >= 0) {
        if (atomicMin(&first.data[world], contact) == 0x7fffffff)
            worlds.data[atomicAdd(&listed.data[0], 1)] = world;
        atomicMax(&last.data[world], contact);
    }
#else
    if (world >= 0) {
        if (first.data[world] == 0x7fffffff)
            worlds.data[listed.data[0]++] = world;
        if (contact < first.data[world])
            first.data[world] = contact;
        if (contact > last.data[world])
            last.data[world] = contact;
    }
#endif
"""
)
def _record_world_span(
    world: int, contact: int, first: wp.array[int], last: wp.array[int], worlds: wp.array[int], listed: wp.array[int]
):
    """Merge position ``contact`` into ``world``'s span (-1: none), once per world and warp on CUDA, and list the world
    (``worlds``, counted in ``listed[0]``) where its span starts. Every lane of the warp that reaches the launch calls
    it, with ascending positions."""
    ...


@wp.func
def _admit_world_contact(
    c: int,
    data: ContactInput,
    body_to_articulation: wp.array[int],
    art_to_world: wp.array[int],
    body_flags: wp.array[wp.int32],
    body_has_response_dofs: wp.array[int],
    is_free_rigid: wp.array[int],
    has_free_rigid: int,
    contact_gap_gate: float,
    same_articulation_contact_gap_gate: float,
    articulation_pair_contact_gap_gate: float,
    enable_friction: int,
    contact_friction_gap_threshold: float,
    friction_patches: FrictionPatches,
    twists: wp.array[wp.spatial_vector],
    kept: int,
    shape_sleep_index: wp.array[wp.vec2i],
    tree_asleep: wp.array2d[wp.int32],
    # outputs
    acts: wp.array[int],
) -> int:
    """Admit, classify and size contact ``c`` (:func:`admit_world_contacts`); returns its world (-1 for none:
    :func:`_admit_contact`), written for every contact, admitted or not. On a later step of its collision pass
    (``kept``) the pass's admission, class and size stand, and only the verdict is the step's."""
    if kept != 0:
        # No verdict read (no acts word, no contact verdicts): nothing of the step's own.
        if data.path[c] < 0 or (acts.shape[0] == 0 and data.acts.shape[0] == 0):
            if data.acts.shape[0] > 0:
                data.acts[c] = 0
            return data.world[c]
    admitted, separating, art_a, art_b, world, phi = _admit_contact(
        c,
        data,
        body_to_articulation,
        art_to_world,
        body_flags,
        body_has_response_dofs,
        is_free_rigid,
        contact_gap_gate,
        same_articulation_contact_gap_gate,
        articulation_pair_contact_gap_gate,
        friction_patches,
        twists,
        kept,
        shape_sleep_index,
        tree_asleep,
    )
    if data.acts.shape[0] > 0:
        data.acts[c] = wp.where(admitted and not separating, 1, 0)
    if kept != 0:
        if not separating and acts.shape[0] > 0:
            acts[world] = 1
        return world
    # Its articulations, admitted or not: its body pair's trees join the world's islands (reserve_world_rows).
    data.art0[c] = art_a
    data.art1[c] = art_b
    if not admitted:
        # Its world still names the run of frame positions it lies in (_heads_pair).
        data.world[c] = world
        data.slot[c] = -1
        data.path[c] = -1
        return world
    if not separating and acts.shape[0] > 0:
        acts[world] = 1
    a_has_dofs = art_a >= 0 and data.response_dofs[art_a] > 0
    b_has_dofs = art_b >= 0 and data.response_dofs[art_b] > 0
    # Classify: MF path if both sides are free rigid or ground.
    is_mf = 0
    if has_free_rigid != 0:
        a_is_mf_compatible = not a_has_dofs or is_free_rigid[art_a] != 0
        b_is_mf_compatible = not b_has_dofs or is_free_rigid[art_b] != 0
        if a_is_mf_compatible and b_is_mf_compatible:
            is_mf = 1

    # Every normal survives; only the selected patch anchors receive tangent rows.
    slots_needed = 1
    add_friction = (
        enable_friction != 0 and phi <= contact_friction_gap_threshold and friction_patches.record[c].weight > 0.0
    )
    if add_friction:
        slots_needed = 3 + patch_spin_rows(friction_patches, c, data.spin)
    data.slots_needed[c] = slots_needed
    data.world[c] = world
    data.path[c] = is_mf
    return world


@wp.kernel
def admit_world_contacts(
    data: ContactInput,
    body_to_articulation: wp.array[int],
    art_to_world: wp.array[int],
    body_flags: wp.array[wp.int32],
    body_has_response_dofs: wp.array[int],
    is_free_rigid: wp.array[int],
    has_free_rigid: int,
    contact_gap_gate: float,
    same_articulation_contact_gap_gate: float,
    articulation_pair_contact_gap_gate: float,
    enable_friction: int,
    contact_friction_gap_threshold: float,
    friction_patches: FrictionPatches,
    twists: wp.array[wp.spatial_vector],
    pass_words: wp.array[int],
    world_held: wp.array[int],
    shape_sleep_index: wp.array[wp.vec2i],
    tree_asleep: wp.array2d[wp.int32],
    # outputs
    acts: wp.array[int],
    world_contact_first: wp.array[int],
    world_contact_last: wp.array[int],
    contact_worlds: wp.array[int],
    contact_worlds_listed: wp.array[int],
):
    """Classify every active contact and size its rows, a thread a contact in the frame's order (``data`` binds the
    frame's records), so its records and allocation are read and written where every later kernel reads them; its
    rows are reserved after, in the same order (:func:`reserve_world_rows`), from the range of positions each
    world's contacts with a responding endpoint span, admitted or not (``world_contact_first``, ``world_contact_last``),
    for the worlds listed where their span starts (``contact_worlds``, counted in ``contact_worlds_listed[0]``).

    A contact admitted by :func:`_admit_contact` needs 1 row for its normal and, when enabled below the friction gap
    threshold (and, under persistent patches, for a loaded anchor), 2 adjacent rows for its friction, and a third for
    its spin row where the plan lets it carry one (``data.spin``: its region has a footprint, or contact torsion gives
    every friction contact one) (:func:`.friction_patches.patch_spin_rows`). Contacts where both sides are free rigid
    bodies (or ground) take matrix-free rows (``path`` 1), the others world-level dense rows (``path`` 0); a contact
    without rows has ``slot`` and ``path`` -1. A positive contact gap gate excludes wider speculative contacts before
    any route reserves rows; zero disables the gate.

    Each contact's verdict (``data.acts``) is 1 where it is admitted and its rows may act at the predictor (its normal
    does not separate, :func:`.row_laws.separates`, or the predictor publishes no twist), else 0 (empty: no verdict);
    such a contact marks its world's ``acts`` word (:data:`.placement.WORLD_ACTS`; empty: no word).

    The contact set is a collision pass's: on a later step of the pass (``pass_words[0]``,
    :data:`.placement.CONTACT_PASS`) each contact keeps the pass's admission, class and size, and only its verdict is
    the step's (a contact the pass gated out waits for the next pass); only the worlds that do not keep their rows
    (``world_held``) list their span for the reservation.
    """
    c = wp.tid()
    world = int(-1)
    kept = pass_words[0]
    if c < data.count[0]:
        world = _admit_world_contact(
            c,
            data,
            body_to_articulation,
            art_to_world,
            body_flags,
            body_has_response_dofs,
            is_free_rigid,
            has_free_rigid,
            contact_gap_gate,
            same_articulation_contact_gap_gate,
            articulation_pair_contact_gap_gate,
            enable_friction,
            contact_friction_gap_threshold,
            friction_patches,
            twists,
            kept,
            shape_sleep_index,
            tree_asleep,
            acts,
        )
        if kept != 0 and world >= 0:
            if world_held[world] != 0:
                world = -1
    # The world's range of frame positions, whose rows reserve_world_rows reserves in order: one atomic pair
    # per world and warp.
    _record_world_span(world, c, world_contact_first, world_contact_last, contact_worlds, contact_worlds_listed)


@wp.func
def _immovable_side(data: ContactInput, c: int) -> bool:
    """Whether contact ``c`` has a side without a body (a static shape)."""
    s0 = data.shape0[c]
    s1 = data.shape1[c]
    if s0 < 0 or s1 < 0:
        return True
    return data.shape_body[s0] < 0 or data.shape_body[s1] < 0


ROW_SLOT_UNBOUNDED = wp.constant(2**31 - 1)
"""First rejected slot of a row family that rejected none this step."""

# A world's first contact position before it held any.
_NO_CONTACT = wp.constant(2**31 - 1)

RESERVE_LANES = wp.constant(32)
"""The lanes of a world's reservation (:func:`reserve_world_rows`): a warp on CUDA, one thread on the CPU."""

RESERVE_BLOCK = 64
"""Threads of a block of :func:`reserve_world_rows` at a warp a world: two worlds' lanes."""

RESERVE_WARPS = 8
"""Warps a world of :func:`reserve_world_rows` at most (:func:`reserve_warps`): a block of them, one world."""


@wp.struct
class RowOrder:
    """The row order's records over the frame's positions (:func:`reserve_world_rows`), each world's over its own run of
    positions: each position's body-pair key; the world's span of positions (``world_contact_first``,
    ``world_contact_last``, which the admission records); at each of its contacts the admitted contacts' rows of the
    four lists before it in the world's frame order (``rows_frame``) and its body pair's index among the world's
    (``pairs_before``); its ``j``-th pair's head at ``first + j`` (``pairs``), the trees it touches (``pair_sides``,
    :func:`.row_records.row_sides`), its island and its rank there (``pair_island``, ``pair_rank``), and the index of
    the pair the row order visits ``q``-th at ``first + q`` (``row_pairs``); at each pair's head the rows of each list
    of the pairs before it in the row order
    (``rows_before``); and by articulation, the islands' union-find parents, sizes, and first places in the row order
    with their strides' inverses (``island_parent``, ``island_size``, ``island_base``), each tree its own root and
    size zero between reservations; over a world's group of blocks each block's counts of each island's pairs in its
    share (``island_counts``, a row of the trees a block, zero between reservations); whether the contact frame is the
    last build's (``frame_kept``, the patch builder's word), whose islands' order the last reservation left in
    ``row_pairs``; and by world, what a batch of the frame order leaves the next in a world's block of warps
    (``turns``: the rows of the lists and the pairs before it, :func:`_frame_turns`)."""

    pair_keys: wp.array[wp.int64]
    world_contact_first: wp.array[int]
    world_contact_last: wp.array[int]
    rows_frame: wp.array[wp.vec4i]
    pairs_before: wp.array[int]
    pairs: wp.array[int]
    pair_sides: wp.array[wp.vec2i]
    pair_island: wp.array[int]
    pair_rank: wp.array[int]
    row_pairs: wp.array[int]
    rows_before: wp.array[wp.vec4i]
    island_parent: wp.array[wp.int32]
    island_size: wp.array[int]
    island_base: wp.array[wp.vec2i]
    island_counts: wp.array[int]
    frame_kept: wp.array[int]
    turns: wp.array2d[int]


GROUP_MEMBERS = wp.constant(4)
"""The body pairs of a group (:class:`RowGroups`) at most: a unit of rows between the same two trees."""

CONTACT_ROWS = 4
"""The most rows a contact takes (its ``slots_needed``: a normal, its pair and a spin row, :func:`.friction_patches.patch_spin_rows`),
the placement's bound (:meth:`.placement.Placement.arena_cover`)."""


def group_row_bound(model) -> int:
    """The most rows a group (:class:`RowGroups`) can hold: :data:`GROUP_MEMBERS` body pairs, each :data:`CONTACT_ROWS`
    a contact times the most contacts the collision pipeline gives a body pair, the sum of its shape pairs' bounds (the
    convex narrow phase's, a pair with a mesh, heightfield, gaussian or hydroelastic shape contact reduction's), over the
    model's two bodies of the most shapes (its static shapes one side): a bound by construction, from the model."""
    from ...geometry.flags import ShapeFlags  # noqa: PLC0415
    from ...geometry.types import GeoType  # noqa: PLC0415
    from ...sim.collide import _CONVEX_PAIR_MAX_CONTACTS, _HYDRO_PAIR_MAX_CONTACTS  # noqa: PLC0415

    bodies = model.shape_body.numpy()
    if bodies.size == 0:
        return 0
    kinds = model.shape_type.numpy()
    reduced = np.isin(kinds, (int(GeoType.MESH), int(GeoType.HFIELD), int(GeoType.GAUSSIAN))) | (
        (model.shape_flags.numpy() & int(ShapeFlags.HYDROELASTIC)) != 0
    )
    pair = _HYDRO_PAIR_MAX_CONTACTS if reduced.any() else _CONVEX_PAIR_MAX_CONTACTS
    shapes = np.sort(np.bincount(bodies + 1))[::-1]
    contacts = int(shapes[0]) * int(shapes[1] if shapes.size > 1 else 1) * pair
    return int(GROUP_MEMBERS) * CONTACT_ROWS * contacts


GROUP_COLORS = wp.constant(64)
"""A grouped world's colors at most (:class:`RowGroups`): a tree's used colors are one 64-bit word."""

_NO_KEY = wp.constant(wp.int64(-1))


@wp.struct
class RowGroups:
    """The dense line of a world of many trees by colors of groups (:func:`_group_rows`), each world's at its slot
    (``slot``, -1 for a world that cannot take it; the slots' tables row-major at their capacities).

    A group is up to :data:`GROUP_MEMBERS` body pairs of one list (with an immovable side, or the others) that touch
    the same trees, their rows together; its color the first-fit color with the largest groups first (their rows
    descending, a size's groups by their leaders, its first pairs, in the row order, the lists in turn): the least color
    no group before it on one of its trees holds (:func:`_group_rows`; groups re-form at every reservation, so none
    keeps a last color as its tier). Groups
    of one color share no tree, so a sweep steps them at once, a warp a group, their rows in order; the colors in
    turn. A world takes it at a reservation where its groups meet the rule (``min_units`` groups and ``need`` groups a
    color, the colored mapping's :class:`.sweep_units.ColoredRule`) and its colors fit a word: its contact rows are
    then placed color-major (each color's groups in their leaders' order, each group's pairs in the row order), else
    as the row order places them.

    The tables a grouped world's sweep reads: its colors (``colors``, 0 where it is not grouped), each color's first
    group (``offsets``, the colors' count after), each group's first row (``rows``, its end after the last), rows of
    the line, and each group's places on its trees (``follows``: on its first tree, bits 0-7, and on its second, bits
    8-15, the groups before it in the colors' order, plus 64 where one follows it), which a sweep runs it after.

    The reservation's scratch (:func:`_group_rows`, over the world's group of blocks): each pair of the sequence's
    head, list, leader and place among its group's (``pairs``), each leader's members' rows (``members``) and its color
    with its place in it (``places``), each color's groups and rows (``totals``); a key table over the groups' trees
    and lists (``keys``, each key's pairs ``key_count`` and its bucket's first entry ``key_first``), each warp's range's
    pairs (``ranges``), each pair's item, key, rank among its key's and rows (``sequence``), the keys' buckets
    (``bucket``); the sizes present, then their ranks (``starts``), the keys' buckets in the sequence's order, then the
    groups in the coloring's order (``order``), the counting sorts' rows of the blocks (``sorts``, a count and a weight
    a key) and keys' totals, then first places (``bins``); each tree's places in the order (``tree_count``, zero between
    reservations, ``tree_first``, ``tree_order``), each place's latest earlier place on each tree and whether it is the
    tree's last (``after``), and its trees' colors in use after it (``masks``: zero until it takes its color, then its
    own color with the earlier places' on the tree, never zero, so a mask is its own mark), each
    tree's colors in use (``used``, zero between reservations), and the group's counters (``cells``: the buckets'
    entries, the leaders, the largest size, the sizes, the trees' entries, the colors)."""

    slot: wp.array[int]
    colors: wp.array[int]
    offsets: wp.array2d[int]
    rows: wp.array2d[int]
    follows: wp.array2d[int]
    pairs: wp.array2d[wp.vec4i]
    members: wp.array2d[int]
    places: wp.array2d[wp.vec4i]
    totals: wp.array2d[wp.vec2i]
    keys: wp.array2d[wp.int64]
    key_count: wp.array2d[int]
    key_first: wp.array2d[int]
    ranges: wp.array2d[int]
    sequence: wp.array2d[wp.vec4i]
    bucket: wp.array2d[int]
    starts: wp.array2d[int]
    order: wp.array2d[int]
    sorts: wp.array2d[int]
    bins: wp.array2d[wp.vec2i]
    tree_count: wp.array[int]
    tree_first: wp.array[int]
    tree_order: wp.array2d[int]
    after: wp.array2d[wp.vec4i]
    masks: wp.array2d[wp.int64]
    used: wp.array[wp.int64]
    cells: wp.array2d[int]
    min_units: int
    need: float


def row_groups(slot, slots: int, rows: int, trees: int, group: int, min_units: int, need: float, device) -> RowGroups:
    """The tables of :class:`RowGroups` for ``slots`` worlds (``slot``: each world's, -1 for none) of ``rows`` dense
    rows a line and ``trees`` trees, a world's reservation over a ``group`` of blocks (:func:`reserve_group`), by the
    rule's ``min_units`` and ``need``; none for no slots. A counting sort's keys are the colors or the groups' sizes,
    distinct sizes of rows that fit the line: at most the square root of twice its rows."""
    groups = RowGroups()
    groups.slot = wp.array(np.asarray(slot, dtype=np.int32), dtype=int, device=device)
    groups.colors = wp.zeros(slots, dtype=int, device=device)
    groups.offsets = wp.zeros((slots, int(GROUP_COLORS) + 1), dtype=int, device=device)
    groups.rows = wp.zeros((slots, rows + 1), dtype=int, device=device)
    groups.follows = wp.zeros((slots, rows), dtype=int, device=device)
    groups.pairs = wp.zeros((slots, rows), dtype=wp.vec4i, device=device)
    groups.members = wp.zeros((slots, int(GROUP_MEMBERS) * rows), dtype=int, device=device)
    groups.places = wp.zeros((slots, rows), dtype=wp.vec4i, device=device)
    groups.totals = wp.zeros((slots, int(GROUP_COLORS)), dtype=wp.vec2i, device=device)
    groups.keys = wp.zeros((slots, 2 * rows), dtype=wp.int64, device=device)
    groups.key_count = wp.zeros((slots, 2 * rows), dtype=int, device=device)
    groups.key_first = wp.zeros((slots, 2 * rows), dtype=int, device=device)
    groups.ranges = wp.zeros((slots, max(int(group), 1) * RESERVE_WARPS), dtype=int, device=device)
    groups.sequence = wp.zeros((slots, rows), dtype=wp.vec4i, device=device)
    groups.bucket = wp.zeros((slots, rows), dtype=int, device=device)
    groups.starts = wp.zeros((slots, rows + 1), dtype=int, device=device)
    groups.order = wp.zeros((slots, rows), dtype=int, device=device)
    width = max(int(GROUP_COLORS), math.isqrt(2 * rows) + 2)
    groups.sorts = wp.zeros((slots, 2 * max(int(group), 1) * width), dtype=int, device=device)
    groups.bins = wp.zeros((slots, width), dtype=wp.vec2i, device=device)
    groups.tree_count = wp.zeros(trees, dtype=int, device=device)
    groups.tree_first = wp.zeros(trees, dtype=int, device=device)
    groups.tree_order = wp.zeros((slots, 2 * rows), dtype=int, device=device)
    groups.after = wp.zeros((slots, rows), dtype=wp.vec4i, device=device)
    groups.masks = wp.zeros((slots, 2 * rows), dtype=wp.int64, device=device)
    groups.used = wp.zeros(trees, dtype=wp.int64, device=device)
    groups.cells = wp.zeros((slots, 8), dtype=int, device=device)
    groups.min_units = int(min_units)
    groups.need = float(need)
    return groups


@wp.func
def _contact_rows(data: ContactInput, c: int) -> wp.vec4i:
    """World contact ``c``'s rows in the reservation's four lists: (dense, free bodies') with an immovable side
    (:func:`_immovable_side`), then (dense, free bodies') of the others; none where it is not admitted (``path`` -1).
    """
    rows = wp.vec4i(0)
    if data.path[c] >= 0:
        k = int(0)
        if data.path[c] != 0:
            k = 1
        if not _immovable_side(data, c):
            k += 2
        rows[k] = data.slots_needed[c]
    return rows


@wp.func
def _lane_scan4(value: wp.vec4i) -> wp.vec4i:
    """Each list's sum of ``value`` over the group's lower lanes."""
    return wp.vec4i(
        lane_scan(value[0], RESERVE_LANES),
        lane_scan(value[1], RESERVE_LANES),
        lane_scan(value[2], RESERVE_LANES),
        lane_scan(value[3], RESERVE_LANES),
    )


@wp.func
def _lane_sum4(value: wp.vec4i) -> wp.vec4i:
    """Each list's sum of ``value`` over the group."""
    return wp.vec4i(
        lane_sum(value[0], RESERVE_LANES),
        lane_sum(value[1], RESERVE_LANES),
        lane_sum(value[2], RESERVE_LANES),
        lane_sum(value[3], RESERVE_LANES),
    )


@wp.func
def _row_stride(n: int) -> int:
    """The stride of an island's row order over its ``n`` body pairs: the golden ratio's share of ``n`` (``n`` times
    ``2**32 / phi``, 2654435769, over ``2**32``, in integers), raised to the first value coprime with ``n``, so
    ``j -> j * stride mod n`` visits every pair once."""
    stride = wp.max(int((wp.int64(n) * wp.int64(2654435769)) >> wp.int64(32)), 1)
    while True:
        a = stride
        b = n
        while b != 0:
            t = a % b
            a = b
            b = t
        if a == 1:
            break
        stride += 1
    return stride


@wp.func
def _row_inverse(n: int) -> int:
    """The place of rank 1 in an island's row order over its ``n`` pairs: the inverse of :func:`_row_stride` modulo
    ``n`` (extended Euclid), so the pair of rank ``j`` takes place ``j * inverse mod n`` and place ``q`` holds rank
    ``q * stride mod n``."""
    t = int(0)
    t_next = int(1)
    r = n
    r_next = _row_stride(n)
    while r_next != 0:
        q = r // r_next
        t_new = t - q * t_next
        t = t_next
        t_next = t_new
        r_new = r - q * r_next
        r = r_next
        r_next = r_new
    if t < 0:
        t += n
    return t


@wp.func
def _world_sync(lanes: int, warps: int):
    """Synchronize a world's threads: its block of ``warps`` warps, or its warp."""
    if warps > 1:
        lane_sync(lanes * warps)
    else:
        lane_sync(RESERVE_LANES)


@wp.func
def _island_ranks(
    data: ContactInput,
    order: RowOrder,
    world: int,
    first: int,
    lo: int,
    hi: int,
    size: wp.array[int],
    base: int,
    carry: int,
    lanes: int,
    lane: int,
    warp: int,
    warps: int,
) -> int:
    """Each of the world's body pairs ``lo`` to ``hi`` (``order.pairs`` from ``first``) its island and its rank there
    among those pairs in frame order, by its group's ``lanes``; each island's count of them in ``size`` from ``base``
    (zero before), the warps' turns carrying the pairs in islands in ``turns`` word ``carry``. Returns the pairs in
    islands. Over all the world's pairs (with ``order.island_size``) it gives the world's row order
    (:func:`_order_islands`): ``order.row_pairs[first + q]`` the index of the pair the order visits ``q``-th.

    An island is a component of the world's pairs joined by the trees they touch (:func:`.row_records.row_sides`, the
    sweeps' resources): the frame's pass joined each pair's trees (:mod:`~newton._src.core.union_find`), so each
    island's root is its lowest tree. The islands take the row order in the frame order of their first pairs, each a
    run of its own pairs at a golden-ratio stride over their ranks in frame order (place ``q`` holds rank
    ``q * stride mod n``, :func:`_row_stride` of its own count ``n``). A pair that touches no tree with coordinates
    holds no rows: those follow the islands, in frame order. Every place depends only on the pair's island, so a pair
    of another island never moves it; the islands' places among each other are free (they share no tree). A world that
    is one island takes the order of a stride over all its pairs. Each tree starts as its own root with an empty island,
    as the reservation leaves it after the slots.

    Both passes go a batch of the lanes at a time, over a block of ``warps`` warps in turns as :func:`_frame_turns`
    does (a batch's loads before its turn; the islands' sizes, the pairs placed and the loose ones carried through the
    turns, ``turns``), every place the one warp's."""
    parent = order.island_parent
    batches = (hi - lo + lanes - 1) // lanes
    # Each pair's island and its rank there in frame order; each island's size.
    grouped = int(0)
    for g in range(warp, batches, warps):
        j = lo + g * lanes + lane
        island = int(-2)
        if j < hi:
            island = order.pair_sides[first + j][0]
            if island >= 0:
                island = union_find.root_now(parent, island)
        peers = lane_match(island, RESERVE_LANES)
        if warps > 1 and g > 0:
            _turn_wait(_turn(warp, warps))
            grouped = order.turns[world, carry]
        held = int(0)
        if island >= 0:
            held = size[base + island]
        lane_sync(RESERVE_LANES)
        if island >= 0:
            order.pair_island[first + j] = island
            order.pair_rank[first + j] = held + lane_below(peers, RESERVE_LANES)
            if lane_last(peers, RESERVE_LANES) == lane:
                size[base + island] = held + lane_count(peers, RESERVE_LANES)
        elif island == -1:
            order.pair_island[first + j] = -1
        grouped += lane_sum(wp.where(island >= 0, 1, 0), RESERVE_LANES)
        lane_sync(RESERVE_LANES)
        if warps > 1:
            if lane == 0:
                order.turns[world, carry] = grouped
            if g + 1 < batches:
                _turn_pass(_turn(warp + 1, warps))
    if warps > 1:
        lane_sync(lanes * warps)
        if batches > 0:
            grouped = order.turns[world, carry]
    return grouped


@wp.func
def _island_ranks_before(
    order: RowOrder,
    first: int,
    lo: int,
    hi: int,
    rank: int,
    spread: int,
    threads: int,
    lanes: int,
    lane: int,
    warp: int,
):
    """A block's share of the islands' pairs (pairs ``lo`` to ``hi``, which :func:`_island_ranks` ranked among the
    share): each pair's rank among its island's pairs of the world, its rank in the share after its island's pairs of
    the shares before it (``order.island_counts``, a row of trees a block of the ``spread``); an island's first pair
    of the world its island's size, its pairs of every share."""
    trees = order.island_size.shape[0]
    for j in range(lo + warp * lanes + lane, hi, threads):
        island = order.pair_island[first + j]
        if island >= 0:
            own = order.pair_rank[first + j]
            before = int(0)
            for r in range(rank):
                before += order.island_counts[r * trees + island]
            order.pair_rank[first + j] = before + own
            if before + own == 0:
                size = int(0)
                for r in range(spread):
                    size += order.island_counts[r * trees + island]
                order.island_size[island] = size


@wp.func
def _rank_blocks(pairs: int, spread: int, threads: int) -> int:
    """The blocks of a world's group that take its passes over its pairs (the islands' ranks, the grouped rows): as
    many as its pairs give a thread each (a block more pays each pass's meet)."""
    return wp.min(spread, wp.max((pairs + threads - 1) // threads, 1))


@wp.func
def _island_counts_clear(
    order: RowOrder, first: int, lo: int, hi: int, rank: int, threads: int, lanes: int, lane: int, warp: int
):
    """A block's row of ``order.island_counts`` back to zero at its share's islands (pairs ``lo`` to ``hi``), once every
    block read it (:func:`_island_ranks_before`)."""
    trees = order.island_size.shape[0]
    for j in range(lo + warp * lanes + lane, hi, threads):
        island = order.pair_island[first + j]
        if island >= 0:
            order.island_counts[rank * trees + island] = 0


@wp.func
def _island_places(
    order: RowOrder,
    world: int,
    first: int,
    pairs: int,
    grouped: int,
    lo: int,
    hi: int,
    placed: int,
    loose: int,
    carry: int,
    defer: bool,
    lanes: int,
    lane: int,
    warp: int,
    warps: int,
):
    """Each pair's place in the row order (:func:`_island_ranks` ranked them): an island's first pair takes the
    island's first place (its base and stride's inverse), then every pair its own; the pairs without rows after the
    islands (``grouped`` pairs in islands). Its pairs ``lo`` to ``hi``, after the ``placed`` places and ``loose`` pairs
    before them, its turns' carries in ``turns`` from word ``carry``; ``defer`` leaves the islands' pairs' places to
    :func:`_island_rows` (an island's first pair may be another block's)."""
    size = order.island_size
    batches = (hi - lo + lanes - 1) // lanes
    for g in range(warp, batches, warps):
        j = lo + g * lanes + lane
        island = int(-2)
        rank = int(0)
        if j < hi:
            island = order.pair_island[first + j]
            rank = order.pair_rank[first + j]
        span = int(0)
        if island >= 0 and rank == 0:
            span = size[island]
        lone = wp.where(island == -1, 1, 0)
        if warps > 1 and g > 0:
            _turn_wait(_turn(warp, warps))
            placed = order.turns[world, carry]
            loose = order.turns[world, carry + 1]
        start = placed + lane_scan(span, RESERVE_LANES)
        lone_rank = loose + lane_scan(lone, RESERVE_LANES)
        if span > 0:
            order.island_base[island] = wp.vec2i(start, _row_inverse(span))
        placed += lane_sum(span, RESERVE_LANES)
        loose += lane_sum(lone, RESERVE_LANES)
        lane_sync(RESERVE_LANES)
        if warps > 1:
            if lane == 0:
                order.turns[world, carry] = placed
                order.turns[world, carry + 1] = loose
            if g + 1 < batches:
                _turn_pass(_turn(warp + 1, warps))
        if island >= 0:
            if not defer:
                at = order.island_base[island]
                q = at[0] + int((wp.int64(rank) * wp.int64(at[1])) % wp.int64(size[island]))
                order.row_pairs[first + q] = j
        elif island == -1:
            order.row_pairs[first + grouped + lone_rank] = j
    _world_sync(lanes, warps)


@wp.func
def _place_sums(
    order: RowOrder,
    world: int,
    first: int,
    lo: int,
    hi: int,
    sums: int,
    threads: int,
    lanes: int,
    lane: int,
    warp: int,
):
    """A block's share of the pairs' places (pairs ``lo`` to ``hi``): its islands' places (their first pairs' islands'
    sizes) and its pairs without rows, added into ``turns`` from word ``sums`` (cleared before)."""
    span = int(0)
    lone = int(0)
    for j in range(lo + warp * lanes + lane, hi, threads):
        island = order.pair_island[first + j]
        if island >= 0 and order.pair_rank[first + j] == 0:
            span += order.island_size[island]
        elif island == -1:
            lone += 1
    span = lane_sum(span, RESERVE_LANES)
    lone = lane_sum(lone, RESERVE_LANES)
    if lane == 0:
        if span != 0:
            wp.atomic_add(order.turns, world, sums, span)
        if lone != 0:
            wp.atomic_add(order.turns, world, sums + 1, lone)


@wp.func
def _island_rows(order: RowOrder, first: int, lo: int, hi: int, threads: int, lanes: int, lane: int, warp: int):
    """The places of a block's share of the islands' pairs (pairs ``lo`` to ``hi``), once every island's base is known
    (:func:`_island_places` deferred them)."""
    for j in range(lo + warp * lanes + lane, hi, threads):
        island = order.pair_island[first + j]
        if island >= 0:
            at = order.island_base[island]
            q = at[0] + int(
                (wp.int64(order.pair_rank[first + j]) * wp.int64(at[1])) % wp.int64(order.island_size[island])
            )
            order.row_pairs[first + q] = j


@wp.func
def _order_islands(
    data: ContactInput,
    order: RowOrder,
    world: int,
    first: int,
    pairs: int,
    lanes: int,
    lane: int,
    warp: int,
    warps: int,
):
    """The world's row order over its ``pairs`` body pairs on one block or warp: its islands' ranks
    (:func:`_island_ranks`), then each pair's place (:func:`_island_places`)."""
    grouped = _island_ranks(data, order, world, first, 0, pairs, order.island_size, 0, 5, lanes, lane, warp, warps)
    _island_places(order, world, first, pairs, grouped, 0, pairs, 0, 0, 6, False, lanes, lane, warp, warps)


@wp.func
def _pair_sums(
    order: RowOrder,
    world: int,
    first: int,
    pairs: int,
    rows: wp.vec4i,
    lo: int,
    hi: int,
    sums: int,
    threads: int,
    lanes: int,
    lane: int,
    warp: int,
):
    """A block's share of the row order's pairs (places ``lo`` to ``hi``): their rows of the four lists, added into
    ``turns`` from word ``sums`` (cleared before, integers: any order of the adds gives the same sums)."""
    own = wp.vec4i(0)
    for q in range(lo + warp * lanes + lane, hi, threads):
        own = own + _pair_rows(order, first, pairs, rows, order.row_pairs[first + q])
    own = _lane_sum4(own)
    if lane == 0:
        for k in range(4):
            if own[k] != 0:
                wp.atomic_add(order.turns, world, sums + k, own[k])


@wp.func
def _rows_before(
    order: RowOrder,
    world: int,
    first: int,
    pairs: int,
    rows: wp.vec4i,
    lo: int,
    hi: int,
    seen: wp.vec4i,
    carry: int,
    lanes: int,
    lane: int,
    warp: int,
    warps: int,
):
    """The row order's rows before each pair (``rows_before`` at its head), the pairs in the row order a batch of the
    lanes at a time, over a block of ``warps`` warps in turns as :func:`_frame_turns` does (the rows seen carried
    through the turns, ``turns`` from word ``carry``): its places ``lo`` to ``hi``, after the ``seen`` rows before
    them."""
    batches = (hi - lo + lanes - 1) // lanes
    for g in range(warp, batches, warps):
        q = lo + g * lanes + lane
        own = wp.vec4i(0)
        head = int(-1)
        if q < hi:
            j = order.row_pairs[first + q]
            head = order.pairs[first + j]
            own = _pair_rows(order, first, pairs, rows, j)
        lower = _lane_scan4(own)
        if warps > 1 and g > 0:
            _turn_wait(_turn(warp, warps))
            seen = wp.vec4i(
                order.turns[world, carry],
                order.turns[world, carry + 1],
                order.turns[world, carry + 2],
                order.turns[world, carry + 3],
            )
        if head >= 0:
            order.rows_before[head] = seen + lower
        seen = seen + _lane_sum4(own)
        if warps > 1:
            lane_sync(RESERVE_LANES)
            if lane == 0:
                for k in range(4):
                    order.turns[world, carry + k] = seen[k]
            if g + 1 < batches:
                _turn_pass(_turn(warp + 1, warps))
    _world_sync(lanes, warps)


@wp.func
def _pair_rows(order: RowOrder, first: int, pairs: int, rows: wp.vec4i, j: int) -> wp.vec4i:
    """Pair ``j``'s rows in the four lists: its contacts' (frame order), to the next pair's head or the world's end."""
    after = rows
    if j + 1 < pairs:
        after = order.rows_frame[order.pairs[first + j + 1]]
    return after - order.rows_frame[order.pairs[first + j]]


@wp.func
def _group_key_place(groups: RowGroups, slot: int, key: wp.int64, size: int) -> int:
    """The place of ``key`` in the slot's key table of ``size`` places, claimed where it is new (open addressing), or
    -1 where the table is full: a probe a place at most. The table holds twice the rows a line, so only a world past
    its rows fills it (a key a pair, each pair at least a row)."""
    mixed = wp.uint64(key) * wp.uint64(11400714819323198485)
    place = int(wp.int64(mixed >> wp.uint64(33)) % wp.int64(size))
    for _probe in range(size):
        held = groups.keys[slot, place]
        if held == key:
            return place
        if held == _NO_KEY:
            old = wp.atomic_cas(groups.keys, slot, place, _NO_KEY, key)
            if old == _NO_KEY or old == key:
                return place
        place += 1
        if place == size:
            place = 0
    return -1


@wp.func
def _first_free_color(used: wp.int64) -> int:
    """The least color ``used`` does not hold, :data:`GROUP_COLORS` where it holds every one."""
    color = int(0)
    while color < GROUP_COLORS:
        if (used >> wp.int64(color)) & wp.int64(1) == wp.int64(0):
            break
        color += 1
    return color


@wp.func_native("""
    const unsigned long long held = (unsigned long long)used, below = (1ull << color) - 1ull;
#if defined(__CUDA_ARCH__)
    const int before = __popcll(held & below);
#else
    const int before = __builtin_popcountll(held & below);
#endif
    return before | ((held & ~below & ~(1ull << color)) != 0ull ? 64 : 0);
""")
def _tree_place(used: wp.int64, color: int) -> int:
    """A group's place on a tree whose colors are ``used``, its own ``color`` (``< 64``): the colors below it, plus 64
    where a color above it follows."""


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    asm volatile("bar.sync %0, 64;" ::"r"(barrier) : "memory");
#else
    (void)barrier;  // one thread runs the world: every turn is its own
#endif
""")
def _turn_wait(barrier: int):
    """Wait for this warp's turn: the warp before it arrived at the named barrier ``barrier`` (its two warps, 64
    threads), its stores fenced at the block's scope (:func:`_turn_pass`). On the CPU one thread runs the world."""


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __threadfence_block();
    asm volatile("bar.arrive %0, 64;" ::"r"(barrier) : "memory");
#else
    (void)barrier;  // one thread runs the world: every turn is its own
#endif
""")
def _turn_pass(barrier: int):
    """Pass the turn to the warp waiting at the named barrier ``barrier``, after this warp's stores (a block fence).
    On the CPU one thread runs the world."""


@wp.func
def _turn(warp: int, warps: int) -> int:
    """The named barrier at which warp ``warp`` of ``warps`` takes its turns (1 + its warp; 0 is the block's)."""
    return 1 + warp % warps


def reserve_warps(worlds: int, device) -> int:
    """Warps a world of the reservation (:func:`reserve_world_rows_kernel`'s ``warps``): one where the worlds fill the
    device at a warp each, else as many as fill it (:func:`~newton._src.core.execution.fill_lanes`), at most a block's
    :data:`RESERVE_WARPS`; one on the CPU."""
    lanes = int(RESERVE_LANES)
    return fill_lanes(worlds, device, least=lanes, most=lanes * RESERVE_WARPS) // lanes


def reserve_group(worlds: int, device) -> int:
    """Blocks a world of the reservation where a world takes a block (:func:`reserve_warps` past one): as many as the
    device's multiprocessors hold over the worlds, a block each, so a group's blocks are resident together; one where
    worlds take a warp, and on the CPU. A world takes as many of its group's blocks as its contacts give a thread each
    (:func:`reserve_world_rows_kernel`)."""
    device = wp.get_device(device)
    if not device.is_cuda or reserve_warps(worlds, device) == 1:
        return 1
    return max(int(device.sm_count) // max(int(worlds), 1), 1)


TURN_MEETS = 8
"""A world's ``RowOrder.turns`` words of its group's meets (eleven): its other blocks' unions and shares of the frame's
order done, its slots open, its other blocks' slots done, every block's frame sums in, the ranking blocks' counts of
their shares in, every block's sums of its places in, every island's base known, every pair placed, every block's sums
of the rows before each pair in, its other blocks' shares of them done, the islands' ranks done (the places open)
(counts from zero; the first block clears them once its group met)."""

GROUP_MEET = TURN_MEETS + 11
"""A world's ``RowOrder.turns`` word that counts its group's meets of the grouped rows (:func:`_group_meet`): every
block counts in at each, so the ``n``-th holds once it counts ``n`` times the group's blocks."""

TURN_MEET_WORDS = 12
"""The meets' words (:data:`TURN_MEETS`, then :data:`GROUP_MEET`)."""

TURN_CHUNKS = TURN_MEETS + TURN_MEET_WORDS
"""A world's ``RowOrder.turns`` words from which each block of its group keeps its share of an ordered pass
(:data:`CHUNK_WORDS` a block): its sums (the frame order's rows of the four lists and pairs, then the rows before
each pair's), then its turns' carries."""

CHUNK_WORDS = 10
"""Words of a block's share of an ordered pass in ``RowOrder.turns`` (:data:`TURN_CHUNKS`): five sums, five carries."""


def turn_words(group: int) -> int:
    """Words of a world's ``RowOrder.turns`` for a group of ``group`` blocks (:func:`reserve_group`): its turns'
    carries (eight), its group's meets (:data:`TURN_MEETS`) and its blocks' shares of the ordered passes
    (:data:`TURN_CHUNKS`)."""
    return TURN_CHUNKS + CHUNK_WORDS * max(int(group), 1)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(&words.data[world * (words.strides[0] / sizeof(int)) + word], 1);
    }
#else
    (void)words, (void)world, (void)word;  // one thread runs the world: no group
#endif
""")
def _meet_arrive(words: wp.array2d[int], world: int, word: int):
    """A block of a world's group counts in at the meet ``word`` of its ``words``, after its threads' stores."""


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    if (threadIdx.x == 0 && count > 0) {
        const volatile int* const met = &words.data[world * (words.strides[0] / sizeof(int)) + word];
        while (*met < count) { }
        __threadfence();
    }
    __syncthreads();
#else
    (void)words, (void)world, (void)word, (void)count;  // one thread runs the world: no group
#endif
""")
def _meet_wait(words: wp.array2d[int], world: int, word: int, count: int):
    """A block of a world's group waits until ``count`` blocks counted in at the meet ``word`` of its ``words``; what
    they stored before is visible to its threads after. A world of one block waits for none and fences nothing."""


@wp.func
def _frame_sums(
    data: ContactInput,
    order: RowOrder,
    world: int,
    first: int,
    lo: int,
    hi: int,
    sums: int,
    threads: int,
    lanes: int,
    lane: int,
    warp: int,
):
    """A block's share of the frame's order (positions ``lo`` to ``hi`` of the world's from its ``first``): its
    contacts' rows of the four lists and its pairs (heads), added into ``turns`` from word ``sums`` (cleared before,
    integers: any order of the adds gives the same sums)."""
    own = wp.vec4i(0)
    heads = int(0)
    for c in range(lo + warp * lanes + lane, hi, threads):
        if data.world[c] == world:
            own = own + _contact_rows(data, c)
            if c == first or order.pair_keys[c] != order.pair_keys[c - 1]:
                heads += 1
    own = _lane_sum4(own)
    heads = lane_sum(heads, RESERVE_LANES)
    if lane == 0:
        for k in range(4):
            if own[k] != 0:
                wp.atomic_add(order.turns, world, sums + k, own[k])
        if heads != 0:
            wp.atomic_add(order.turns, world, sums + 4, heads)


@wp.func
def _frame_turns(
    data: ContactInput,
    order: RowOrder,
    world: int,
    first: int,
    lo: int,
    hi: int,
    rows: wp.vec4i,
    pairs: int,
    carry: int,
    kept: int,
    lanes: int,
    lane: int,
    warp: int,
    warps: int,
):
    """The frame's order: each contact's rows before it and its pair (``rows_frame``, ``pairs_before``), each pair's
    head and, where the frame is new, its trees (``pairs``, ``pair_sides``), a batch of the world's lanes at a time;
    the frame's rows and pairs in ``turns`` after it. It takes the world's positions ``lo`` to ``hi`` (from its
    ``first``), after ``rows`` and ``pairs`` before them, its carries in ``turns`` from word ``carry`` (a block of the
    world's group its own: :func:`_frame_sums`).

    Over a block of ``warps`` warps, warp ``w`` takes the batches ``w``, ``w + warps``, ...: a batch's loads and its own
    sums come before its turn (the warp before it passed it, :func:`_turn_wait`), which reads what the batches before it
    left (the rows of the lists and the pairs before it, ``turns``), writes the batch's places, leaves its own, and
    passes it on: every place is the one warp's. A world's one warp carries them itself and joins each new pair's trees
    (:func:`_order_islands`; a block's warps joined them before)."""
    batches = (hi - lo + lanes - 1) // lanes
    for g in range(warp, batches, warps):
        c = lo + g * lanes + lane
        mine = bool(False)
        heads = bool(False)
        own = wp.vec4i(0)
        sides = wp.vec2i(-1, -1)
        if c < hi:
            if data.world[c] == world:
                mine = True
                heads = c == first or order.pair_keys[c] != order.pair_keys[c - 1]
                own = _contact_rows(data, c)
                if heads and kept == 0:
                    sides = row_sides(data.art0[c], data.art1[c], data.response_dofs)
                    if warps == 1 and sides[1] >= 0:
                        union_find.union(order.island_parent, sides[0], sides[1])
        votes = lane_ballot(heads, RESERVE_LANES)
        lower = _lane_scan4(own)
        if warps > 1 and g > 0:
            _turn_wait(_turn(warp, warps))
            rows = wp.vec4i(
                order.turns[world, carry],
                order.turns[world, carry + 1],
                order.turns[world, carry + 2],
                order.turns[world, carry + 3],
            )
            pairs = order.turns[world, carry + 4]
        if mine:
            pair = pairs + lane_below(votes, RESERVE_LANES) + wp.where(heads, 1, 0) - 1
            order.pairs_before[c] = pair
            order.rows_frame[c] = rows + lower
            if heads:
                order.pairs[first + pair] = c
                if kept == 0:
                    order.pair_sides[first + pair] = sides
        rows = rows + _lane_sum4(own)
        pairs += lane_count(votes, RESERVE_LANES)
        if warps > 1:
            lane_sync(RESERVE_LANES)
            if lane == 0:
                for k in range(4):
                    order.turns[world, carry + k] = rows[k]
                order.turns[world, carry + 4] = pairs
            if g + 1 < batches:
                _turn_pass(_turn(warp + 1, warps))
    if warps == 1 and lane == 0:
        for k in range(4):
            order.turns[world, carry + k] = rows[k]
        order.turns[world, carry + 4] = pairs


@wp.func
def _line_extent(dense: int, free: int, dense_capacity: int, free_capacity: int) -> int:
    """The rows a world's line holds of its ``dense`` rows and its ``free`` rows (which start at the dense rows' end):
    each class's rows up to its capacity. A world that asks past a capacity claims the run its capacities fill, so only
    the rows past the capacity are rejected, never the rows the capacity holds."""
    return wp.min(dense, dense_capacity) + wp.min(free, free_capacity)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
    const wp::int64* const at = &masks.data[slot * (masks.strides[0] / sizeof(wp::int64)) + k];
    wp::int64 value;
    do {
        asm volatile("ld.relaxed.gpu.s64 %0, [%1];" : "=l"(value) : "l"(at) : "memory");
    } while (value == 0);
    return value;
#else
    return masks.data[slot * (masks.strides[0] / sizeof(wp::int64)) + k];  // one thread runs the world, in order
#endif
""")
def _mask_wait(masks: wp.array2d[wp.int64], slot: int, k: int) -> wp.int64:
    """Wait until the mask ``k`` of the slot's ``masks`` is set (not zero: a set mask holds its place's own color) and
    return it. The mask is its own mark, a single word: no other store is ordered before it, so neither its post nor
    its wait fences (a release and acquire pair a place took the 64-figure piles' colors 2.5 times as long)."""


@wp.func_native("""
    wp::int64* const at = &masks.data[slot * (masks.strides[0] / sizeof(wp::int64)) + k];
#if defined(__CUDA_ARCH__)
    asm volatile("st.relaxed.gpu.s64 [%0], %1;" ::"l"(at), "l"(value) : "memory");
#else
    *at = value;
#endif
""")
def _mask_post(masks: wp.array2d[wp.int64], slot: int, k: int, value: wp.int64):
    """Set the mask ``k`` of the slot's ``masks`` (never zero) for :func:`_mask_wait`."""


@wp.func
def _group_meet(order: RowOrder, world: int, met: int, spread: int, lanes: int, warps: int) -> int:
    """The world's group of ``spread`` blocks meets once more (the meets before: ``met``): what each block stored
    before is visible to every block after; the meets passed. One word counts them (:data:`GROUP_MEET`), cleared with
    the world's other meets."""
    if spread > 1:
        _meet_arrive(order.turns, world, GROUP_MEET)
        _meet_wait(order.turns, world, GROUP_MEET, (met + 1) * spread)
    else:
        _world_sync(lanes, warps)
    return met + 1


@wp.func
def _group_item(order: RowOrder, first: int, pairs: int, rows: wp.vec4i, i: int) -> wp.vec4i:
    """Item ``i`` of a grouped world's sequence (the pairs of the list with an immovable side, then of the others, each
    in the row order): its pair's index in the frame, its list (0 or 2), its rows of the list, and its row order's
    place."""
    half = int(0)
    if i >= pairs:
        half = int(1)
    q = i - half * pairs
    j = order.row_pairs[first + q]
    return wp.vec4i(j, 2 * half, _pair_rows(order, first, pairs, rows, j)[2 * half], q)


@wp.func
def _group_key(order: RowOrder, first: int, item: wp.vec4i) -> wp.int64:
    """A sequence item's key: its list and its pair's trees (its group's)."""
    sides = order.pair_sides[first + item[0]]
    key = (wp.int64(item[1] // 2) << wp.int64(62)) | (wp.int64(sides[0]) << wp.int64(31))
    return key | wp.int64(sides[1] + 1)


@wp.func
def _group_sort(groups: RowGroups, slot: int, key: int, weight: int, rank: int, lanes: int, lane: int) -> wp.vec2i:
    """A counting sort's place, and weight before it, of a block's item of ``key`` (negative: none, a distinct value a
    lane) and ``weight``, on the block's first warp walking its share of the sequence in order, a batch of the lanes a
    turn: its key's first place and weight (``bins``, :func:`_group_firsts`), the block's items of the key before it
    (its row of ``sorts``, :func:`_group_bins`) and the batch's lower lanes'. The block's row advances by the batch's."""
    peers = lane_match(key, lanes)
    below = int(0)
    for k in range(lanes):
        peer_weight = lane_read(weight, k, lanes)
        if k < lane and (peers >> wp.uint32(k)) & wp.uint32(1) != wp.uint32(0):
            below += peer_weight
    word = 2 * (rank * groups.bins.shape[1] + key)
    held = wp.vec2i(0, 0)
    first_of = wp.vec2i(0, 0)
    if key >= 0:
        held = wp.vec2i(groups.sorts[slot, word], groups.sorts[slot, word + 1])
        first_of = groups.bins[slot, key]
    lane_sync(lanes)
    if key >= 0 and lane_last(peers, lanes) == lane:
        groups.sorts[slot, word] = held[0] + lane_count(peers, lanes)
        groups.sorts[slot, word + 1] = held[1] + below + weight
    lane_sync(lanes)
    return wp.vec2i(first_of[0] + held[0] + lane_below(peers, lanes), first_of[1] + held[1] + below)


@wp.func
def _group_bins(groups: RowGroups, slot: int, keys: int, spread: int, gt: int, stride: int):
    """A counting sort's second pass over the world's group (thread ``gt`` of ``stride``): each of the ``keys`` keys'
    count and weight in each block's row of ``sorts`` (the first pass's) becomes the blocks' before it, and the key's
    totals its ``bins``."""
    width = groups.bins.shape[1]
    for k in range(gt, keys, stride):
        run = wp.vec2i(0, 0)
        for r in range(spread):
            word = 2 * (r * width + k)
            held = wp.vec2i(groups.sorts[slot, word], groups.sorts[slot, word + 1])
            groups.sorts[slot, word] = run[0]
            groups.sorts[slot, word + 1] = run[1]
            run = run + held
        groups.bins[slot, k] = run


@wp.func
def _group_firsts(groups: RowGroups, slot: int, keys: int, lanes: int, lane: int):
    """The keys' first places and weights: the ``keys`` totals' exclusive scan in key order, in place in ``bins``, on
    one warp."""
    carry = wp.vec2i(0, 0)
    for base in range(0, keys, lanes):
        k = base + lane
        total = wp.vec2i(0, 0)
        if k < keys:
            total = groups.bins[slot, k]
        below = wp.vec2i(lane_scan(total[0], lanes), lane_scan(total[1], lanes))
        lane_sync(lanes)
        if k < keys:
            groups.bins[slot, k] = carry + below
        carry = carry + wp.vec2i(lane_sum(total[0], lanes), lane_sum(total[1], lanes))
    lane_sync(lanes)


@wp.func
def _tree_after(groups: RowGroups, slot: int, tree: int, k: int) -> wp.vec2i:
    """Place ``k``'s latest earlier place on ``tree`` (-1 for none, or for no tree) and whether it is the tree's last
    (1), from the tree's bucket of places (``tree_order``)."""
    latest = int(-1)
    last = int(0)
    if tree >= 0:
        start = groups.tree_first[tree]
        last = int(1)
        for e in range(groups.tree_count[tree]):
            other = groups.tree_order[slot, start + e]
            if other < k:
                latest = wp.max(latest, other)
            if other > k:
                last = int(0)
    return wp.vec2i(latest, last)


@wp.func
def _group_rows(
    order: RowOrder,
    groups: RowGroups,
    slot: int,
    first: int,
    pairs: int,
    rows: wp.vec4i,
    line_first: int,
    world: int,
    rank: int,
    spread: int,
    lanes: int,
    lane: int,
    warp: int,
    warps: int,
):
    """Group the world's dense pairs, color the groups, and where the world takes the colors (:class:`RowGroups`)
    place its dense contact rows color-major (each pair's ``rows_before``) and write its tables; else its colors
    are 0 and the row order's places stand. ``line_first`` is the line's row of the world's first contact row.

    Every pass takes ``spread`` blocks of the world's group, of ``warps`` warps each (block ``rank``; a warp where a
    warp is the world's; as many blocks as its pairs give a thread each, :func:`_rank_blocks`), the blocks meeting
    between passes (:func:`_group_meet`), so no pass is one block's walk while the others wait. A world whose contact
    rows pass its line cannot take the colors and forms no group. The sequence (the pairs with dense rows, the list
    with an immovable side, then the others, each in the row order): each warp counts its range's pairs and places
    them after the ranges before it. A pair's key (its trees and list) takes a place in
    the key table (open addressing), each key's pairs a bucket, and a pair's rank among its key's is its bucket's pairs
    before it in the sequence: a group every :data:`GROUP_MEMBERS` of them, its leader the first. The groups' order,
    their rows descending and the sequence's order: a counting sort over the blocks by the sizes' ranks
    (:func:`_group_sort`). Each group's latest earlier group in that order on each of its trees (each tree's groups a
    bucket); then the first-fit colors in that order, a thread a group: a group takes the least color its trees'
    earlier groups leave once its latest earlier groups took theirs (their masks, each its own mark,
    :func:`_mask_wait`), the colors each tree holds after a group carried in the group's words, so every group's color
    is the one-by-one walk's. Then each group's places on its trees, its place among its color's groups and rows (a
    counting sort by colors, weighed by rows) and each pair's rows."""
    threads = lanes * warps
    tid = warp * lanes + lane
    gt = rank * threads + tid
    stride = spread * threads
    capacity = groups.pairs.shape[1]
    width = groups.bins.shape[1]
    met = _group_meet(order, world, 0, spread, lanes, warps)
    if line_first + rows[0] + rows[2] > capacity:
        if gt == 0:
            groups.colors[slot] = 0
        return
    # A key a pair at most: twice the pairs' places, within the table's twice the rows a line.
    keys = wp.min(2 * pairs, groups.keys.shape[1])
    for h in range(gt, keys, stride):
        groups.keys[slot, h] = _NO_KEY
        groups.key_count[slot, h] = 0
    if gt < 8:
        groups.cells[slot, gt] = 0
    met = _group_meet(order, world, met, spread, lanes, warps)
    # The sequence: each warp's range of the items, its pairs' keys claimed and counted.
    items = 2 * pairs
    ranges = spread * warps
    range_ = rank * warps + warp
    per = (items + ranges - 1) // ranges
    lo = wp.min(range_ * per, items)
    hi = wp.min(lo + per, items)
    found = int(0)
    for base in range(lo, hi, lanes):
        i = base + lane
        place = int(-1)
        if i < hi:
            item = _group_item(order, first, pairs, rows, i)
            if item[2] > 0:
                place = _group_key_place(groups, slot, _group_key(order, first, item), keys)
        found += lane_count(lane_ballot(place >= 0, lanes), lanes)
    if lane == 0:
        groups.ranges[slot, range_] = found
    met = _group_meet(order, world, met, spread, lanes, warps)
    # Each pair's place in the sequence, after the ranges before its own, and its place in its key's bucket.
    before = int(0)
    count = int(0)
    for r in range(lane, ranges, lanes):
        held = groups.ranges[slot, r]
        count += held
        if r < range_:
            before += held
    before = lane_sum(before, lanes)
    count = lane_sum(count, lanes)
    for base in range(lo, hi, lanes):
        i = base + lane
        place = int(-1)
        own = int(0)
        if i < hi:
            item = _group_item(order, first, pairs, rows, i)
            own = item[2]
            if own > 0:
                place = _group_key_place(groups, slot, _group_key(order, first, item), keys)
        votes = lane_ballot(place >= 0, lanes)
        if place >= 0:
            s = before + lane_below(votes, lanes)
            groups.sequence[slot, s] = wp.vec4i(i, place, wp.atomic_add(groups.key_count, slot, place, 1), own)
            for m in range(GROUP_MEMBERS):
                groups.members[slot, GROUP_MEMBERS * s + m] = 0
        before += lane_count(votes, lanes)
    met = _group_meet(order, world, met, spread, lanes, warps)
    # Each key's bucket, then its pairs in it.
    for h in range(gt, keys, stride):
        held = groups.key_count[slot, h]
        if held > 0:
            groups.key_first[slot, h] = wp.atomic_add(groups.cells, slot, 0, held)
    met = _group_meet(order, world, met, spread, lanes, warps)
    for s in range(gt, count, stride):
        entry = groups.sequence[slot, s]
        groups.bucket[slot, groups.key_first[slot, entry[1]] + entry[2]] = s
    met = _group_meet(order, world, met, spread, lanes, warps)
    # Each pair's rank among its key's: its bucket's pairs before it in the sequence; the bucket in that order.
    for s in range(gt, count, stride):
        entry = groups.sequence[slot, s]
        bucket_first = groups.key_first[slot, entry[1]]
        before_s = int(0)
        for k in range(groups.key_count[slot, entry[1]]):
            if groups.bucket[slot, bucket_first + k] < s:
                before_s += 1
        groups.order[slot, bucket_first + before_s] = s
        groups.sequence[slot, s] = wp.vec4i(entry[0], entry[1], before_s, entry[3])
    met = _group_meet(order, world, met, spread, lanes, warps)
    # Each pair's group (its leader the key's pair at its rank less its member's place); the leaders' trees.
    leaders = int(0)
    for s in range(gt, count, stride):
        entry = groups.sequence[slot, s]
        member = entry[2] % GROUP_MEMBERS
        leader = groups.order[slot, groups.key_first[slot, entry[1]] + entry[2] - member]
        item = _group_item(order, first, pairs, rows, entry[0])
        groups.pairs[slot, s] = wp.vec4i(order.pairs[first + item[0]], item[1], leader, member)
        groups.members[slot, GROUP_MEMBERS * leader + member] = entry[3]
        vertex = wp.vec4i(-1, -1, -1, -1)
        if member == 0:
            sides = order.pair_sides[first + item[0]]
            vertex = wp.vec4i(-1, sides[0], sides[1], 0)
            leaders += 1
        groups.places[slot, s] = vertex
    leaders = lane_sum(leaders, lanes)
    if lane == 0 and leaders > 0:
        wp.atomic_add(groups.cells, slot, 1, leaders)
    met = _group_meet(order, world, met, spread, lanes, warps)
    # The groups as the coloring's vertices: each leader's trees and rows, and the sizes present.
    largest = int(0)
    for s in range(gt, count, stride):
        if groups.pairs[slot, s][3] == 0:
            size = int(0)
            for m in range(GROUP_MEMBERS):
                size += groups.members[slot, GROUP_MEMBERS * s + m]
            lead = groups.places[slot, s]
            groups.places[slot, s] = wp.vec4i(-1, lead[1], lead[2], size)
            groups.starts[slot, size] = 1
            largest = wp.max(largest, size)
    largest = int(lane_maximum(float(largest), lanes))
    if lane == 0:
        wp.atomic_max(groups.cells, slot, 2, largest)
    met = _group_meet(order, world, met, spread, lanes, warps)
    leaders = groups.cells[slot, 1]
    largest = groups.cells[slot, 2]
    # The sizes' ranks, the largest first (the order's keys), on the first block's first warp.
    if rank == 0 and warp == 0:
        ranked = int(0)
        for base in range(0, largest + 1, lanes):
            k = base + lane
            present = bool(False)
            if k <= largest:
                present = groups.starts[slot, largest - k] != 0
            votes = lane_ballot(present, lanes)
            if present:
                groups.starts[slot, largest - k] = ranked + lane_below(votes, lanes)
            ranked += lane_count(votes, lanes)
        if lane == 0:
            groups.cells[slot, 3] = ranked
    met = _group_meet(order, world, met, spread, lanes, warps)
    sizes = groups.cells[slot, 3]
    # The order: the leaders by their sizes' ranks, a rank's in the sequence's order (a counting sort over the blocks'
    # shares of the sequence).
    share = (count + spread - 1) // spread
    s_lo = wp.min(rank * share, count)
    s_hi = wp.min(s_lo + share, count)
    for s in range(s_lo + tid, s_hi, threads):
        if groups.pairs[slot, s][3] == 0:
            key = groups.starts[slot, groups.places[slot, s][3]]
            wp.atomic_add(groups.sorts, slot, 2 * (rank * width + key), 1)
    met = _group_meet(order, world, met, spread, lanes, warps)
    _group_bins(groups, slot, sizes, spread, gt, stride)
    met = _group_meet(order, world, met, spread, lanes, warps)
    if rank == 0 and warp == 0:
        _group_firsts(groups, slot, sizes, lanes, lane)
    met = _group_meet(order, world, met, spread, lanes, warps)
    if warp == 0:
        for base in range(s_lo, s_hi, lanes):
            s = base + lane
            key = int(-1 - lane)
            if s < s_hi:
                if groups.pairs[slot, s][3] == 0:
                    key = groups.starts[slot, groups.places[slot, s][3]]
            at = _group_sort(groups, slot, key, 0, rank, lanes, lane)
            if key >= 0:
                groups.order[slot, at[0]] = s
        for k in range(lane, 2 * sizes, lanes):
            groups.sorts[slot, 2 * rank * width + k] = 0
    met = _group_meet(order, world, met, spread, lanes, warps)
    # Each place of the order on its trees: each tree's places a bucket (its count, then its first entry).
    for k in range(gt, leaders, stride):
        lead = groups.places[slot, groups.order[slot, k]]
        took_a = int(-1)
        took_b = int(-1)
        if lead[1] >= 0:
            took_a = wp.atomic_add(groups.tree_count, lead[1], 1)
        if lead[2] >= 0:
            took_b = wp.atomic_add(groups.tree_count, lead[2], 1)
        groups.after[slot, k] = wp.vec4i(took_a, took_b, 0, 0)
    met = _group_meet(order, world, met, spread, lanes, warps)
    for k in range(gt, leaders, stride):
        lead = groups.places[slot, groups.order[slot, k]]
        took = groups.after[slot, k]
        for side in range(2):
            tree = lead[1 + side]
            if tree >= 0 and took[side] == 0:
                groups.tree_first[tree] = wp.atomic_add(groups.cells, slot, 4, groups.tree_count[tree])
    met = _group_meet(order, world, met, spread, lanes, warps)
    for k in range(gt, leaders, stride):
        lead = groups.places[slot, groups.order[slot, k]]
        took = groups.after[slot, k]
        for side in range(2):
            tree = lead[1 + side]
            if tree >= 0:
                groups.tree_order[slot, groups.tree_first[tree] + took[side]] = k
    met = _group_meet(order, world, met, spread, lanes, warps)
    # Each place's latest earlier place on each of its trees (-1 for none) and whether it is the tree's last (its
    # colors then the tree's); its color not yet known.
    for k in range(gt, leaders, stride):
        lead = groups.places[slot, groups.order[slot, k]]
        on_a = _tree_after(groups, slot, lead[1], k)
        on_b = _tree_after(groups, slot, lead[2], k)
        groups.after[slot, k] = wp.vec4i(on_a[0], on_b[0], on_a[1], on_b[1])
        groups.masks[slot, 2 * k] = wp.int64(0)
        groups.masks[slot, 2 * k + 1] = wp.int64(0)
    met = _group_meet(order, world, met, spread, lanes, warps)
    # The first-fit colors in order: a thread a place, each thread's places in order, every block of the group
    # resident, so the least place not colored has its latest earlier places colored; a place waits on their masks
    # on its trees (each its own mark) and posts its own.
    colors = int(0)
    for k in range(gt, leaders, stride):
        v = groups.order[slot, k]
        lead = groups.places[slot, v]
        after = groups.after[slot, k]
        held_a = wp.int64(0)
        held_b = wp.int64(0)
        if after[0] >= 0:
            other = groups.places[slot, groups.order[slot, after[0]]]
            side = int(1)
            if other[1] == lead[1]:
                side = int(0)
            held_a = _mask_wait(groups.masks, slot, 2 * after[0] + side)
        if after[1] >= 0:
            other = groups.places[slot, groups.order[slot, after[1]]]
            side = int(1)
            if other[1] == lead[2]:
                side = int(0)
            held_b = _mask_wait(groups.masks, slot, 2 * after[1] + side)
        color = _first_free_color(held_a | held_b)
        # A set mask is never zero: past the colors (the world then takes none) it holds every color.
        bit = wp.int64(-1)
        if color < GROUP_COLORS:
            bit = wp.int64(1) << wp.int64(color)
        groups.places[slot, v] = wp.vec4i(color, lead[1], lead[2], lead[3])
        _mask_post(groups.masks, slot, 2 * k, held_a | bit)
        _mask_post(groups.masks, slot, 2 * k + 1, held_b | bit)
        colors = wp.max(colors, color + 1)
    colors = int(lane_maximum(float(colors), lanes))
    if lane == 0:
        wp.atomic_max(groups.cells, slot, 5, colors)
    met = _group_meet(order, world, met, spread, lanes, warps)
    colors = groups.cells[slot, 5]
    # Each tree's colors in use: its last place's.
    for k in range(gt, leaders, stride):
        lead = groups.places[slot, groups.order[slot, k]]
        after = groups.after[slot, k]
        for side in range(2):
            if after[2 + side] != 0:
                groups.used[lead[1 + side]] = groups.masks[slot, 2 * k + side]
    met = _group_meet(order, world, met, spread, lanes, warps)
    takes = colors <= GROUP_COLORS and leaders >= groups.min_units and float(leaders) >= groups.need * float(colors)
    if takes:
        # Each group's places on its trees, the groups before it on each in the colors' order (its tree's colors below
        # its own), in its vertex's last word (its size is the members'); its block's count and rows by color.
        for s in range(s_lo + tid, s_hi, threads):
            if groups.pairs[slot, s][3] == 0:
                lead = groups.places[slot, s]
                follow = _tree_place(groups.used[lead[1]], lead[0])
                if lead[2] >= 0:
                    follow = follow | (_tree_place(groups.used[lead[2]], lead[0]) << 8)
                groups.places[slot, s] = wp.vec4i(lead[0], lead[1], lead[2], follow)
                size = int(0)
                for m in range(GROUP_MEMBERS):
                    size += groups.members[slot, GROUP_MEMBERS * s + m]
                wp.atomic_add(groups.sorts, slot, 2 * (rank * width + lead[0]), 1)
                wp.atomic_add(groups.sorts, slot, 2 * (rank * width + lead[0]) + 1, size)
    elif gt == 0:
        groups.colors[slot] = 0
    met = _group_meet(order, world, met, spread, lanes, warps)
    # The trees' colors and places and the sizes' ranks free for the next reservation.
    for k in range(gt, leaders, stride):
        lead = groups.places[slot, groups.order[slot, k]]
        for side in range(2):
            tree = lead[1 + side]
            if tree >= 0:
                groups.used[tree] = wp.int64(0)
                groups.tree_count[tree] = 0
    for size in range(gt, largest + 1, stride):
        groups.starts[slot, size] = 0
    if not takes:
        return
    _group_bins(groups, slot, colors, spread, gt, stride)
    met = _group_meet(order, world, met, spread, lanes, warps)
    if rank == 0 and warp == 0:
        # The colors' groups and rows, then their first groups and rows: the tables' heads.
        for c in range(lane, colors, lanes):
            groups.totals[slot, c] = groups.bins[slot, c]
        lane_sync(lanes)
        _group_firsts(groups, slot, colors, lanes, lane)
        for c in range(lane, colors, lanes):
            start = groups.bins[slot, c]
            groups.offsets[slot, c] = start[0]
            if c == colors - 1:
                end = start + groups.totals[slot, c]
                groups.offsets[slot, colors] = end[0]
                groups.rows[slot, end[0]] = line_first + end[1]
            groups.totals[slot, c] = start
        if lane == 0:
            groups.colors[slot] = colors
    met = _group_meet(order, world, met, spread, lanes, warps)
    # Each group's place among its color's groups and rows (a counting sort by colors, weighed by their rows).
    if warp == 0:
        for base in range(s_lo, s_hi, lanes):
            s = base + lane
            key = int(-1 - lane)
            size = int(0)
            lead = wp.vec4i(0)
            if s < s_hi:
                if groups.pairs[slot, s][3] == 0:
                    lead = groups.places[slot, s]
                    key = lead[0]
                    for m in range(GROUP_MEMBERS):
                        size += groups.members[slot, GROUP_MEMBERS * s + m]
            at = _group_sort(groups, slot, key, size, rank, lanes, lane)
            if key >= 0:
                start = groups.totals[slot, key]
                groups.places[slot, s] = wp.vec4i(key, at[0] - start[0], at[1] - start[1], lead[3])
        for k in range(lane, 2 * colors, lanes):
            groups.sorts[slot, 2 * rank * width + k] = 0
    met = _group_meet(order, world, met, spread, lanes, warps)
    # Each pair's rows before it in the line's contact rows (the slot pass adds the list with an immovable side's rows
    # to the others'), each group's first row.
    for s in range(gt, count, stride):
        pair = groups.pairs[slot, s]
        lead = groups.places[slot, pair[2]]
        start = groups.totals[slot, lead[0]]
        offset = start[1] + lead[2]
        for m in range(GROUP_MEMBERS):
            if m < pair[3]:
                offset += groups.members[slot, GROUP_MEMBERS * pair[2] + m]
        if pair[3] == 0:
            groups.rows[slot, start[0] + lead[1]] = line_first + offset
            groups.follows[slot, start[0] + lead[1]] = lead[3]
        b = order.rows_before[pair[0]]
        if pair[1] == 0:
            b[0] = offset
        else:
            b[2] = offset - rows[0]
        order.rows_before[pair[0]] = b
    met = _group_meet(order, world, met, spread, lanes, warps)


@cache
def reserve_world_rows_kernel(grouped: bool, warps: int = 1):
    """The reservation kernel (:func:`reserve_world_rows`, its body below): ``grouped`` where the model holds worlds
    that can take the dense line by colors of groups (a slot of :class:`RowGroups`), whose reservations group them;
    without, the kernel holds none of the grouping's code (a one-warp walk over a world's pairs that the others never
    take, whose code alone cost the cube pile's one-world reservation 70% more time). ``warps`` (:func:`reserve_warps`)
    a world, a world a block of them past one: the passes whose contacts are their threads' own (the heads' unions,
    the slots) take every warp, the ordered passes the first. A world of a block takes its group's (``group``,
    :func:`reserve_group`) for the passes whose contacts are their threads' own, as many of its blocks as its
    contacts give a thread each."""

    @wp.kernel(enable_backward=False, module="unique")
    def reserve_world_rows(
        data: ContactInput,
        max_constraints: int,
        mf_max_constraints: int,
        row_capacity_telemetry: int,
        group: int,
        lines: wp.vec2i,
        arena_lines: wp.array[int],
        order: RowOrder,
        groups: RowGroups,
        world_slot_counter: wp.array[int],
        mf_slot_counter: wp.array[int],
        contact_worlds: wp.array[int],
        # outputs
        arena_cursor: wp.array[int],
        world_run: wp.array[wp.vec2i],
        body_base: wp.array[int],
        contact_worlds_listed: wp.array[int],
        dense_dropped_contact_rows: wp.array[int],
        mf_dropped_contact_rows: wp.array[int],
        dense_first_rejected_slot: wp.array[int],
        mf_first_rejected_slot: wp.array[int],
        units: wp.array2d[int],
        contact_rows_kept: wp.array2d[int],
    ):
        """Reserve the rows of every admitted contact (:func:`admit_world_contacts`) in its world's row order, so a world's
        rows follow its contacts' geometry (the frame's pair and contact keys), never the order the collision's threads
        wrote them in: a listed world (``contact_worlds``, the admission's, counted in ``contact_worlds_listed[0]``) a lane
        group (:data:`RESERVE_LANES`), one launch, which a replay runs at the contact count's lane groups, at most a
        world's (none on a step without contacts): every listed world holds a contact, and the list's own count is written
        after the replay's updater, so it cannot size the launch. The groups past the list return; the last listed group to
        finish clears the list for the next step (``contact_worlds_listed[1]`` counts them).

        A world's contacts lie in one run of the frame's positions (``order.world_contact_first`` to
        ``order.world_contact_last``, which the admission recorded; a contact of no world may lie between them). The
        lanes take it in passes. In the frame's order, each contact's rows of the four lists before it and its body pair
        (a pair heads at the run's first position or at a change of the frame's pair key, admitted or not: a pair's
        contacts share their bodies, so they respond alike), each pair's head, which joins the trees it touches. Then the
        world's islands (:func:`_order_islands`), each island's pairs at a golden-ratio stride over their own ranks. In
        that row order, each pair's rows before it (each pair's contacts together in frame order). Then each contact's
        slot, each pair's head restoring its trees. The islands' order is a function of the frame's pairs alone, so a
        build that keeps the last build's frame (``order.frame_kept``) reads the order the last reservation left and
        joins no trees.

        The row order is the Gauss-Seidel order, so a body's rows must not move with rows it does not share an island
        with: two bodies that never touch must not change each other's motion. An island's order is a function of its own
        pairs' keys alone, and pairs of different islands share no tree, so whatever else the world holds leaves every
        island's sweep as it was. Within an island the stride spreads the pairs: a sorted frame lays a body's pairs side
        by side, and their rows in that order chain through shared bodies into a deep trace for the colored sweeps, while
        a pair's own contacts, which share both bodies, chain whatever their order and converge best together. It reads
        only the frame's keys and the bodies' response, so a contact's admission moves no other's rows, and nor does a
        contact that can never take rows.

        A contact takes the next rows of its family in its world's line: the dense rows, or the free bodies' (``path`` 1),
        which follow the dense class's (one row index for both classes); the contacts with an immovable side first
        (:func:`_immovable_side`), then the others, each in the world's row order. Supports first is the order a sweep
        propagates a stack's load in from the ground up. A contact's slot is its first row. A world of many trees with a
        slot of ``groups`` places its dense contact rows by colors of groups instead where its groups meet the rule
        (:class:`RowGroups`, :func:`_group_rows`), each pair's rows still together.

        Counters only grow (each world's lane 0 adds every contact's rows once its slots are taken, and clears the world's
        run for the next step): a contact whose rows do not fit records its slot in the family's ``*_first_rejected_slot``
        (per world, preset to a large value), and every later contact's rows start past it, so the finalize kernels
        truncate the row count there; such a contact has no rows (``slot`` and ``path`` -1). Where the one writer takes the
        rows (``units`` holds the placement's unit sources; empty otherwise), each dense row's unit source is written with
        its slot.

        Each listed world records the rows its contacts added by class (``contact_rows_kept``; -1 in the dense class where
        a row was rejected), which a later step of the collision pass that keeps the world's slots adds instead
        (:func:`.placement._bound_topology`): only the worlds that do not keep them are listed, and on a step where none
        reserves the lane groups find no listed world.
        """
        lanes = lane_stride(RESERVE_LANES)
        lane = lane_index(RESERVE_LANES)
        listed = contact_worlds_listed[0]
        item = wp.tid() // lanes
        warp = int(0)
        threads = lanes
        rank = int(0)
        if wp.static(warps > 1):
            # A world a block of warps, a group of blocks a world.
            threads = lanes * warps
            block = wp.tid() // threads
            item = block // group
            rank = block - item * group
            warp = (wp.tid() // lanes) % warps
        if item >= listed:
            return
        world = contact_worlds[item]
        # A kept frame's islands are ordered: the last reservation, of the same frame, left their order in row_pairs.
        kept = order.frame_kept[0]
        first = order.world_contact_first[world]
        end = wp.min(order.world_contact_last[world] + 1, data.count[0])
        # The passes whose contacts are their threads' own take the world's blocks its contacts give a thread each, at
        # most its group (``spread``); the others return. Its first block takes the ordered passes between.
        spread = int(1)
        if wp.static(warps > 1):
            spread = wp.min(group, wp.max((end - first + threads - 1) // threads, 1))
            if rank >= spread:
                return
        own = first + rank * threads + warp * lanes + lane
        stride = spread * threads
        if wp.static(warps > 1):
            # Each pair's head joins its trees' islands (_order_islands), a contact a thread of the group: the union
            # by lowest id gives every island the same root whatever order the unions run in.
            if kept == 0:
                for c in range(own, end, stride):
                    if data.world[c] == world:
                        if c == first or order.pair_keys[c] != order.pair_keys[c - 1]:
                            sides = row_sides(data.art0[c], data.art1[c], data.response_dofs)
                            if sides[1] >= 0:
                                union_find.union(order.island_parent, sides[0], sides[1])
        # The frame's order (_frame_turns: each contact's rows before it and its pair, each pair's head): over the
        # world's group each block takes a share of its positions in turn order after the shares before it (their
        # sums, _frame_sums, met by every block), the world's rows and pairs their sums; on one block its turns.
        rows = wp.vec4i(0)
        pairs = int(0)
        if wp.static(warps > 1):
            if spread > 1:
                share = (end - first + spread - 1) // spread
                lo = wp.min(first + rank * share, end)
                hi = wp.min(lo + share, end)
                sums = TURN_CHUNKS + rank * CHUNK_WORDS
                if warp == 0 and lane < 5:
                    order.turns[world, sums + lane] = 0
                lane_sync(threads)
                _frame_sums(data, order, world, first, lo, hi, sums, threads, lanes, lane, warp)
                _meet_arrive(order.turns, world, TURN_MEETS + 3)
                _meet_wait(order.turns, world, TURN_MEETS + 3, spread)
                before = wp.vec4i(0)
                before_pairs = int(0)
                for r in range(lane, spread, lanes):
                    at = TURN_CHUNKS + r * CHUNK_WORDS
                    held = wp.vec4i(
                        order.turns[world, at],
                        order.turns[world, at + 1],
                        order.turns[world, at + 2],
                        order.turns[world, at + 3],
                    )
                    rows = rows + held
                    pairs += order.turns[world, at + 4]
                    if r < rank:
                        before = before + held
                        before_pairs += order.turns[world, at + 4]
                rows = _lane_sum4(rows)
                pairs = lane_sum(pairs, RESERVE_LANES)
                before = _lane_sum4(before)
                before_pairs = lane_sum(before_pairs, RESERVE_LANES)
                _frame_turns(
                    data, order, world, first, lo, hi, before, before_pairs, sums + 5, kept, lanes, lane, warp, warps
                )
            elif end > first:
                _frame_turns(data, order, world, first, first, end, rows, pairs, 0, kept, lanes, lane, warp, warps)
                lane_sync(threads)
                rows = wp.vec4i(
                    order.turns[world, 0], order.turns[world, 1], order.turns[world, 2], order.turns[world, 3]
                )
                pairs = order.turns[world, 4]
            # Every block's unions and share of the frame's order in: the first block and the blocks that rank the
            # islands' pairs (as many as the pairs give a thread each; each share's pairs read heads other blocks
            # wrote) wait for them.
            if spread > 1:
                _meet_arrive(order.turns, world, TURN_MEETS)
                if rank == 0 or (kept == 0 and rank < _rank_blocks(pairs, spread, threads)):
                    _meet_wait(order.turns, world, TURN_MEETS, spread)
        else:
            _frame_turns(data, order, world, first, first, end, rows, pairs, 0, kept, lanes, lane, warp, warps)
            lane_sync(RESERVE_LANES)
            if end > first:
                rows = wp.vec4i(
                    order.turns[world, 0], order.turns[world, 1], order.turns[world, 2], order.turns[world, 3]
                )
                pairs = order.turns[world, 4]
        # The row order (_order_islands) and each pair's rows before it (_rows_before). Over the world's group each
        # block takes a share of the pairs: their ranks in their islands among the share's (_island_ranks, its counts
        # its row of island_counts), then once every share's counts are in, their ranks among the world's
        # (_island_ranks_before: after the shares before it); the pairs' places (_island_places, after the shares' sums
        # before it, _place_sums; the islands' pairs once every island's base is known, _island_rows), then a share of
        # the pairs in the row order (after the sums before it, _pair_sums); every share's sums met by every block. On
        # one block its turns.
        if wp.static(warps > 1):
            if spread > 1:
                share = (pairs + spread - 1) // spread
                lo = wp.min(rank * share, pairs)
                hi = wp.min(lo + share, pairs)
                sums = TURN_CHUNKS + rank * CHUNK_WORDS
                if kept == 0:
                    trees = order.island_size.shape[0]
                    ranking = _rank_blocks(pairs, spread, threads)
                    ranks_share = (pairs + ranking - 1) // ranking
                    rank_lo = wp.min(rank * ranks_share, pairs)
                    rank_hi = wp.min(rank_lo + ranks_share, pairs)
                    if rank < ranking:
                        ranked = _island_ranks(
                            data,
                            order,
                            world,
                            first,
                            rank_lo,
                            rank_hi,
                            order.island_counts,
                            rank * trees,
                            sums + 5,
                            lanes,
                            lane,
                            warp,
                            warps,
                        )
                        if warp == 0 and lane == 0:
                            order.turns[world, sums + 9] = ranked
                        # The ranking blocks' counts in, then each its share's ranks among the world's; the places
                        # (every block's share of the pairs) open once every rank is done.
                        if ranking > 1:
                            _meet_arrive(order.turns, world, TURN_MEETS + 4)
                            _meet_wait(order.turns, world, TURN_MEETS + 4, ranking)
                        _island_ranks_before(order, first, rank_lo, rank_hi, rank, ranking, threads, lanes, lane, warp)
                        _meet_arrive(order.turns, world, TURN_MEETS + 10)
                    if rank >= ranking or ranking > 1:
                        _meet_wait(order.turns, world, TURN_MEETS + 10, ranking)
                    islanded = int(0)
                    for r in range(lane, ranking, lanes):
                        islanded += order.turns[world, TURN_CHUNKS + r * CHUNK_WORDS + 9]
                    islanded = lane_sum(islanded, RESERVE_LANES)
                    lane_sync(threads)
                    if warp == 0 and lane < 2:
                        order.turns[world, sums + lane] = 0
                    lane_sync(threads)
                    _place_sums(order, world, first, lo, hi, sums, threads, lanes, lane, warp)
                    _meet_arrive(order.turns, world, TURN_MEETS + 5)
                    _meet_wait(order.turns, world, TURN_MEETS + 5, spread)
                    if rank < ranking:
                        _island_counts_clear(order, first, rank_lo, rank_hi, rank, threads, lanes, lane, warp)
                    placed = int(0)
                    loose = int(0)
                    for r in range(lane, rank, lanes):
                        at = TURN_CHUNKS + r * CHUNK_WORDS
                        placed += order.turns[world, at]
                        loose += order.turns[world, at + 1]
                    placed = lane_sum(placed, RESERVE_LANES)
                    loose = lane_sum(loose, RESERVE_LANES)
                    _island_places(
                        order,
                        world,
                        first,
                        pairs,
                        islanded,
                        lo,
                        hi,
                        placed,
                        loose,
                        sums + 5,
                        True,
                        lanes,
                        lane,
                        warp,
                        warps,
                    )
                    _meet_arrive(order.turns, world, TURN_MEETS + 6)
                    _meet_wait(order.turns, world, TURN_MEETS + 6, spread)
                    _island_rows(order, first, lo, hi, threads, lanes, lane, warp)
                    _meet_arrive(order.turns, world, TURN_MEETS + 7)
                    _meet_wait(order.turns, world, TURN_MEETS + 7, spread)
                if warp == 0 and lane < 4:
                    order.turns[world, sums + lane] = 0
                lane_sync(threads)
                _pair_sums(order, world, first, pairs, rows, lo, hi, sums, threads, lanes, lane, warp)
                _meet_arrive(order.turns, world, TURN_MEETS + 8)
                _meet_wait(order.turns, world, TURN_MEETS + 8, spread)
                before = wp.vec4i(0)
                for r in range(lane, rank, lanes):
                    at = TURN_CHUNKS + r * CHUNK_WORDS
                    before = before + wp.vec4i(
                        order.turns[world, at],
                        order.turns[world, at + 1],
                        order.turns[world, at + 2],
                        order.turns[world, at + 3],
                    )
                before = _lane_sum4(before)
                _rows_before(order, world, first, pairs, rows, lo, hi, before, sums + 5, lanes, lane, warp, warps)
                if rank > 0:
                    _meet_arrive(order.turns, world, TURN_MEETS + 9)
                else:
                    _meet_wait(order.turns, world, TURN_MEETS + 9, spread - 1)
        if spread == 1 and rank == 0 and kept == 0:
            _order_islands(data, order, world, first, pairs, lanes, lane, warp, warps)
        if spread == 1 and rank == 0:
            _rows_before(order, world, first, pairs, rows, 0, pairs, wp.vec4i(0), 0, lanes, lane, warp, warps)
        # A world of many trees' dense contact rows by colors of groups (RowGroups), over as many of its group's
        # blocks as its pairs give a thread each (a block more pays every pass's meet); then its first block's line;
        # its group's slots open after.
        if wp.static(grouped):
            group_slot = groups.slot[world]
            grouping = _rank_blocks(pairs, spread, threads)
            if group_slot >= 0 and rank < grouping:
                _group_rows(
                    order,
                    groups,
                    group_slot,
                    first,
                    pairs,
                    rows,
                    world_slot_counter[world],
                    world,
                    rank,
                    grouping,
                    lanes,
                    lane,
                    warp,
                    warps,
                )
        if rank == 0:
            if wp.static(warps > 1):
                lane_sync(threads)
        # The world's line (``lines``: the store's line length and its home lines; ``arena_lines``, the arena's lines
        # mapped): its home where its rows fit the line, else a run of the arena's lines as long as its capacities hold
        # (_line_extent), one claim (the run it holds this frame where that holds them), which it keeps while it holds
        # its slots; its free rows from its body base, its dense rows' end. Where the arena holds no run, the rows past
        # its home line are rejected (the capacity status). The claims count in device memory (``arena_cursor``: the
        # lines taken, then the claims refused), which the arena's one writer publishes (:func:`.placement._take_runs`):
        # an atomic a claim on the pinned record would cross the host bus once a world.
        dense_total = world_slot_counter[world] + rows[0] + rows[2]
        free_total = mf_slot_counter[world] + rows[1] + rows[3]
        extent = _line_extent(dense_total, free_total, max_constraints, mf_max_constraints)
        if rank == 0:
            if extent > lines[0]:
                if warp == 0 and lane == 0:
                    need = (extent + lines[0] - 1) // lines[0]
                    held_run = world_run[world]
                    if held_run[0] < 0 or held_run[1] < need:
                        held_run = wp.vec2i(-1, 0)
                        # A store without an arena (lines as long as the capacities) has no run to claim.
                        if arena_lines[0] > 0:
                            claim = wp.atomic_add(arena_cursor, 0, need)
                            if claim + need <= arena_lines[0]:
                                held_run = wp.vec2i(lines[1] + claim, need)
                            else:
                                wp.atomic_add(arena_cursor, 1, 1)
                        world_run[world] = held_run
            elif warp == 0 and lane == 0:
                world_run[world] = wp.vec2i(-1, 0)
            if wp.static(warps > 1):
                # The slots open (each block of the group holds the world's rows: their sums).
                if spread > 1:
                    _meet_arrive(order.turns, world, TURN_MEETS + 1)
                else:
                    lane_sync(threads)
            else:
                lane_sync(RESERVE_LANES)
        else:
            _meet_wait(order.turns, world, TURN_MEETS + 1, 1)
            dense_total = world_slot_counter[world] + rows[0] + rows[2]
            free_total = mf_slot_counter[world] + rows[1] + rows[3]
            extent = _line_extent(dense_total, free_total, max_constraints, mf_max_constraints)
        base = wp.min(dense_total, max_constraints)
        line = data.first[world]
        dense_cap = max_constraints
        free_cap = mf_max_constraints
        if extent > lines[0]:
            run = world_run[world][0]
            if run >= 0:
                line = run
            else:
                dense_cap = wp.min(max_constraints, lines[0])
                base = wp.min(base, dense_cap)
                free_cap = wp.min(mf_max_constraints, wp.max(lines[0] - base, 0))
        if rank == 0 and warp == 0 and lane == 0:
            body_base[line] = base
        # Each admitted contact's slot, a contact a thread of the group; each pair's head restores its trees
        # (_order_islands' starting state).
        for c in range(own, end, stride):
            if data.world[c] != world:
                continue
            pair = first + order.pairs_before[c]
            head = order.pairs[pair]
            if kept == 0 and head == c:
                sides = order.pair_sides[pair]
                for side in range(2):
                    if sides[side] >= 0:
                        order.island_parent[sides[side]] = sides[side]
                        order.island_size[sides[side]] = 0
            path = data.path[c]
            if path < 0:
                continue
            before = order.rows_before[head] + order.rows_frame[c] - order.rows_frame[head]
            k = int(0)
            if path != 0:
                k = 1
            offset = before[k]
            if not _immovable_side(data, c):
                # Past the world's rows of the family with an immovable side.
                offset = rows[k] + before[k + 2]
            n = data.slots_needed[c]
            if path != 0:
                slot = mf_slot_counter[world] + offset
                if slot + n > free_cap:
                    wp.atomic_min(mf_first_rejected_slot, world, slot)
                    if row_capacity_telemetry != 0:
                        wp.atomic_add(mf_dropped_contact_rows, world, n)
                    data.slot[c] = -1
                    data.path[c] = -1
                else:
                    data.slot[c] = slot + base
            else:
                slot = world_slot_counter[world] + offset
                if slot + n > dense_cap:
                    wp.atomic_min(dense_first_rejected_slot, world, slot)
                    if row_capacity_telemetry != 0:
                        wp.atomic_add(dense_dropped_contact_rows, world, n)
                    data.slot[c] = -1
                    data.path[c] = -1
                else:
                    data.slot[c] = slot
                    if units.shape[0] > 0:
                        for r in range(n):
                            units[line, slot + r] = unit_source(UNIT_CONTACT, 4 * c + r)
        if wp.static(warps > 1):
            # The other blocks count in and return; the first waits for them.
            if rank > 0:
                _meet_arrive(order.turns, world, TURN_MEETS + 2)
                return
            _meet_wait(order.turns, world, TURN_MEETS + 2, spread - 1)
        else:
            lane_sync(RESERVE_LANES)
        if warp == 0 and lane == 0:
            # The world's counters, rejected rows included, and its run cleared for the next step (its group's meets
            # too); the last listed world to finish clears the list (every listed world read its count before).
            world_slot_counter[world] += rows[0] + rows[2]
            mf_slot_counter[world] += rows[1] + rows[3]
            dense = rows[0] + rows[2]
            rejected = dense_first_rejected_slot[world] != ROW_SLOT_UNBOUNDED
            if rejected or mf_first_rejected_slot[world] != ROW_SLOT_UNBOUNDED:
                dense = -1
            contact_rows_kept[0, world] = dense
            contact_rows_kept[1, world] = rows[1] + rows[3]
            order.world_contact_first[world] = _NO_CONTACT
            order.world_contact_last[world] = -1
            if wp.static(warps > 1):
                for m in range(TURN_MEET_WORDS):
                    order.turns[world, TURN_MEETS + m] = 0
            if wp.atomic_add(contact_worlds_listed, 1, 1) == listed - 1:
                contact_worlds_listed[0] = 0
                contact_worlds_listed[1] = 0

    return reserve_world_rows
