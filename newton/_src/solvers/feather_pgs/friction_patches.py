# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Solver-owned friction regions, independent of collision contact identities.

Normal contacts are never reduced here. A region is one friction wrench (core-docs/WRENCH/VERDICT.md): one anchor, a
tangent pair and a spin row on the ball ``|(t1 / mu, t2 / mu, s / mu_t)| <= lambda_n`` of the region's pooled normal
impulse, with ``mu_t = mu rho`` and ``rho`` 0.94 times the polar radius of gyration of the members' convex hull (a
uniform patch's mean radius). The anchor sits at the region's centre of pressure, carried from the last solve, or at
the hull's centroid; the region's last eligible member in contact order carries its rows, so a Gauss-Seidel sweep
reaches them after every normal of the region. A one-contact region has no footprint: its friction is a pair, and a
spin row only under contact torsion, with the authored torsional coefficient (:func:`patch_spin_rows`).
Regions require matching friction materials, nearly aligned normals, nearby
contact planes, and connected shape bounding spheres on each body. The latter
is a conservative test across convex seams, not an exact surface-connectivity
query. Length tolerances scale with the smaller body's bounding radius; angular
tolerance is about six degrees. Normals remain individual unilateral rows.

Tangential and twist displacement persist across frames: they are the friction's
history, and a warm-started solve carries no friction impulse beside them
(:mod:`.warm_start`). Friction locations follow the current contact region.
Displacement accumulates incremental rigid motion at those locations, using the
pose increment's SE(3) logarithm rather than a rotating material point's chord.
Saved poses also capture externally imposed motion and position-only solver
passes. Pair identity and geometric compatibility correlate history without a
collision matcher or shape-type rules. Unloaded regions and saturated friction
with opposing slip release history; saturation alone does not. All matching
tolerances are internal so correction strength is the only new user control.

The collision pipeline's order, by body pair then contact key, makes construction
local to a pair. All buffers have a fixed capacity, the ready rows of the
solver's contact pool, which only change between captures.
Growth keeps the frames' contents and gives the new slots the empty record.
Launches
stride over the live contacts and the slots earlier frames used, so their work
follows the live contact count rather than the capacity. A build whose contact
frame the slots already hold, as on every solver substep that shares a
collision pass, keeps it: the device decides it from the stream's
``contact_generation`` word (see :class:`_FrictionPatchState`).

Regions are made with their contacts. A collision pass makes a contact frame
and the substeps that share the pass hold it; a region is a grouping of that
frame's contacts, so it is made and placed at the frame's first build, from the
poses of that build (:func:`_build` makes them, one thread a body pair or a
warp a long one; :func:`_place` places them, one thread a region). What the
pass decides: which contacts each region has, the ring in which their normal
impulses pool, each contact's eligibility, each region's carrier (its last
eligible member) and weight, its footprint and spin arm, and the stored
history it takes: a new frame's region, which has no identity across collision
passes, takes the nearest stored anchor and centre of pressure of its body pair
that no region before it in the order the flood made them took. What every
later substep of the pass moves, a thread a contact (:func:`_rebase_contact`):
each contact's centre, and each carrier's anchor, placed where the settle
places it (a region of one contact at its contact's centre, of several at the
last solve's centre of pressure), with its tangential and twist displacement
carried through the bodies' pose increments by the take's own transport; and,
at the finish, its release. A substep before its step's last moves the frame right
after its finish, to the poses the next substep starts from, and stores none of a
held frame's history (:meth:`_FrictionPatchState.finish`): the next substep builds
nothing, as a step that holds its contacts rebuilds no structure.
"""

import itertools
import weakref

import numpy as np
import warp as wp

from ...core.contact_pool import ContactField, ContactPool
from ...geometry.contact_data import NORMAL_SURFACE_BOTH_ROUNDED, NORMAL_SURFACE_SHAPE0, NORMAL_SURFACE_SHAPE1
from ...geometry.contact_sort import body_pair_codes, pair_key_stride
from ...sim.contacts import GENERATION_SENTINEL
from . import field_group
from .contact_filters import contact_normal_gap_limit
from .contact_laws import contact_bodies, contact_point, contact_points, contact_tangent_basis, contact_tracked
from .device_preludes import (
    lane_ballot,
    lane_below,
    lane_count,
    lane_first,
    lane_index,
    lane_read,
    lane_stride,
    lane_sum,
    lane_sync,
)
from .field_group import Field
from .spatial_laws import point_velocity

# Grids are fixed at construction so CUDA graphs replay them. Their sizes count
# _BLOCK_THREADS threads per SM (one SM on the CPU); launches stride over the
# live slots, so no grid changes any output.
_BLOCK_THREADS = 256
# The light launches (prepare, link, finish and store, reset) handle one
# slot per loop iteration at 40 to 48 registers, which fit five or six blocks
# per SM, and their reads through slots and rings wait on memory; blocks past
# the live slots only read the counts.
_LIGHT_BLOCKS_PER_SM = 6
# A _build thread walks one body pair's run, a chain of dependent loads, and a
# _place thread one region's members and stored history, at the same registers.
# One-warp blocks fit 21 warps per SM instead of two 256-thread blocks' 16, free
# each warp's slot when it finishes rather than with its slowest block-mate, and
# spread a short frame's runs over every SM; the wider grid leaves no thread a
# second run below 8 * SMs * 256 live slots.
_BUILD_BLOCK_DIM = 32
_BUILD_BLOCKS_PER_SM = 8
# The lanes that build a long body pair together: the build's one-warp block (_build_pair_lanes).
_PAIR_LANES = wp.constant(_BUILD_BLOCK_DIM)
# The register line that keeps those one-warp blocks resident: CUDA 13.4's NVVM output takes 104 registers unbound
# (19 warps); at 80 (the RTX PRO 6000's 24-block limit) it spills 112 B a thread, and on hardware at 128 worlds the
# build runs 28.6 ms a frame against 30.8 unbound (CUDA 12.9's: 96 registers, 29.7 ms). A register cap, not a launch
# bound: it binds no block size, so _build and _place launch in any block their modules are compiled for, and ptxas
# emits the same code on sm_120 and sm_103 as under a (32, 21) launch bound.
_BUILD_REGISTERS = 80
# The patch extent: the slots to visit, the live slots, then the slots a build that makes the frame's regions visits
# (none for a held frame), then the regions a held frame's build carries (none unless the frame is held).
_BUILD_EXTENT = wp.constant(2)
_CARRY_EXTENT = wp.constant(3)
# Then whether the frame is kept (its keys written) and whether it is held.
_KEPT_EXTENT = wp.constant(4)
_HELD_EXTENT = wp.constant(5)
# Then the placement's work (_place's step 0): the slots of a new frame's build, or one thread for a held frame's
# word that no store followed its build.
_PLACE_EXTENT = wp.constant(6)
# The positions a warp lists together: _count_regions counts a chunk's region starts, _list_regions lists them in order
# after the chunks before it.
_LIST_CHUNK = wp.constant(1024)


# Contact paths 0 and 1 hold dense and matrix-free rows, and -1 holds none.
# A region's spin arm over the polar radius of gyration of its contacts' hull: the mean radius of a convex patch under
# uniform pressure over its gyration radius is 0.937 on a square, 0.943 on a disc and 0.866 on a line, and 0.94 holds
# every convex footprint within 4% of quadrature (core-docs/WRENCH/VERDICT.md section 6).
_SPIN_ARM = wp.constant(0.94)
# The second word of a region's claim once it settled in the placement's first step (_place): it holds no proposal.
_SETTLED = wp.constant(-2)
# The contact generation no stream takes: contacts without a generation, and a forgotten record.
_NO_GENERATION = wp.constant(wp.int32(GENERATION_SENTINEL))


@wp.struct
class FrictionRecord:
    """What a contact's friction gives the row pass, in one 32-byte record a contact: written whole by its region's
    carrier where it carries the region's friction, and empty (zero) elsewhere. A carrier's slot is one of the frame's
    sparse set of carriers, so a record a slot fills its sectors where five arrays would each fill a part of one."""

    point: wp.vec3
    """The region's friction location, in world coordinates."""
    weight: float
    """1 where the contact carries its region's friction rows, 0 elsewhere (a member, or a carrier of history only)."""
    phi: wp.vec2
    """The anchor's tangential displacement along the contact's tangent basis: its tangent rows' phi."""
    spin_arm: float
    """The region's spin arm (0 without a footprint)."""
    spin_phi: float
    """The anchor's twist displacement: its spin row's phi."""


@wp.struct
class FrictionPatches:
    """Per-contact view consumed by the existing contact row builders."""

    record: wp.array[FrictionRecord]
    next_contact: wp.array[int]
    carrier: wp.array[wp.int32]
    """Each contact's region carrier, whose record normal every member's normal row acts along (the region law's one
    normal: :func:`region_normal`): ``2 k + s`` names carrier ``k``, ``s`` 1 where the member's orientation (from
    body B to body A, as its rows see it) is the carrier's negated record (its own pair order), 0 its record; -1
    where a side of the pair is articulated, whose rows keep their own normals. Empty where no body of the model is
    free: no contact then holds one, and none is written or read."""
    impulse: wp.array[wp.vec3]
    """Each carrier's friction impulse at a new frame's build, its rows' start after the collision pass (the warm
    start's gather, :func:`.warm_start.gather_carried_contacts`): its two tangent rows' and its spin row's, the stored
    anchor's its region took (:func:`_settle_region`), zero for a region that took none. Written with the record of
    every contact a new frame's record gives friction rows."""


PATCH_ROW_LAW = (
    Field("patches", FrictionPatches, owner="friction_patches", attr="view"),
    Field("beta", wp.float32, owner="laws", attr="friction_anchor_beta"),
)

PatchRowLaw = field_group.struct("PatchRowLaw", PATCH_ROW_LAW, __name__)
"""The friction row law, for producers that write their own friction rows.

A tangent row acts at its region's friction location, carries the anchor's tangential displacement as phi and
corrects it with ``beta`` (``friction_anchor_beta``, the stick's gain, positive). Producers write the undivided friction
coefficient and each normal row's ring parent (:func:`ring_parent`); the patch link (``_FrictionPatchState.link``,
which launches ``link_patch_routes``) links the rings whose normal rows no producer writes before the rings are read
(the free bodies' regions, which their fill writes after the listing). The Warp producers apply the law through
:func:`.contact_input.contact_frame` and :func:`patch_tangent_row`.
"""


def patch_row_law(solver) -> "PatchRowLaw":
    """The solver's patch row law for this step. Bound every step: contact-pool growth replaces the patch view."""
    return field_group.bind(PatchRowLaw, laws=solver.laws, friction_patches=solver.laws.friction_patches)


@wp.func
def patch_friction_location(patches: FrictionPatches, c: int):
    """Return contact ``c``'s friction location, in world coordinates."""
    return patches.record[c].point


@wp.func
def region_normal(patches: FrictionPatches, c: int, normal: wp.vec3, records: wp.array[wp.vec3]) -> wp.vec3:
    """Contact ``c``'s normal row's direction: its region carrier's record normal (``records``, the contacts'
    ``rigid_contact_normal``) in ``c``'s orientation (:attr:`FrictionPatches.carrier`), or its own ``normal`` where
    its region holds none. A region's members act along one normal on every route: its candidates in the region law
    (:mod:`.region_laws`) and its rows, so a converged row sweep and the region visit solve one law; a held carrier's
    record that follows its surface (:func:`_rebase_contact`) turns its region's rows with it."""
    if patches.carrier.shape[0] == 0:
        return normal
    code = patches.carrier[c]
    if code < 0:
        return normal
    shared = records[code >> 1]
    if (code & 1) != 0:
        return -shared
    return shared


@wp.func
def patch_tangent_row(law: PatchRowLaw, c: int, row: int):
    """Return contact ``c``'s tangent row ``row`` (1 or 2): its phi and beta. Its coefficient is the contact's ``mu``,
    whole: a region has one anchor."""
    return law.patches.record[c].phi[row - 1], law.beta


@wp.func
def patch_spin_rows(patches: FrictionPatches, c: int, spin: int):
    """Return the spin rows (0 or 1) of contact ``c``'s friction where the plan lets ``spin`` contacts carry one (0
    none, 1 those whose region has a footprint, 2 every one: :attr:`.rows.RowLaws.spin_rows_where`): one where its
    region has a footprint (a positive spin arm) or contact torsion gives every friction contact one, none on a
    one-contact region otherwise, and none where the model admits no footprint (contacts it cannot make carry none)."""
    rows = int(0)
    if spin == 2 or (spin == 1 and patches.record[c].spin_arm > 0.0):
        rows = 1
    return rows


@wp.func
def patch_spin_row(law: PatchRowLaw, c: int, mu: float, authored: float):
    """Return contact ``c``'s spin row law: its phi (the region's twist displacement), beta and coefficient ``mu_t``,
    the friction coefficient ``mu`` times the region's spin arm, or the ``authored`` torsional coefficient where that
    is larger (contact torsion; 0 without it)."""
    record = law.patches.record[c]
    return record.spin_phi, law.beta, wp.max(authored, mu * record.spin_arm)


@wp.struct
class StoredAnchor:
    """A stored anchor's history, what the next build's anchor gates and carry read of it, in one 112-byte record a
    slot: its normal and displacement in body a's frame at the stored pose, its anchors and surface witnesses in their
    bodies' frames, its twist, its friction's last impulse (the force on body a in body a's frame and the spin row's
    impulse), and the fixed part its gates compare (friction coefficients, body a, shapes). The store writes it whole
    for each anchor it keeps, a sparse set of the frame's slots."""

    normal: wp.vec3
    displacement: wp.vec3
    anchor_a: wp.vec3
    anchor_b: wp.vec3
    surface_a: wp.vec3
    surface_b: wp.vec3
    twist: float
    impulse: wp.vec3
    spin: float
    mu: wp.vec2
    body_a: int
    shape_a: int
    shape_b: int


@wp.struct
class _PatchFrame:
    keys: wp.array[wp.int64]
    indices: wp.array[int]
    center: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    displacement: wp.array[wp.vec3]
    mu: wp.array[wp.vec2]
    radius: wp.array[float]
    body_a: wp.array[int]
    body_b: wp.array[int]
    shape_a: wp.array[int]
    shape_b: wp.array[int]
    # The normal's word: bit 0 the flip (the pair's order against its collision record's); above it the held normal's
    # turn (_held_word, _held_normal): bits 1-2 the surface that turns it, bit 3 turned past the held rows' bound since
    # the build, bits 4-29 a one-side surface's normal in its body's frame at the build.
    normal_word: wp.array[int]
    owner: wp.array[int]
    anchor_a: wp.array[wp.vec3]
    anchor_b: wp.array[wp.vec3]
    surface_a: wp.array[wp.vec3]
    surface_b: wp.array[wp.vec3]
    valid: wp.array[int]
    used: wp.array[int]
    source: wp.array[int]
    eligible: wp.array[int]
    # Scratch indices: patch members in the current frame, the contacts that hold a valid anchor in the previous
    # frame.
    members: wp.array[int]
    # Scratch of the previous frame: a pair's stored centres of pressure, gathered in the pair's own positions.
    centres: wp.array[wp.vec3]
    # The frame's regions, which a held frame's builds carry: the position each region's members start at in
    # ``members``, those of one contact from the list's front and the others from its back below the live count,
    # each in any order; where they stop and the member that carries the region's friction, both at that position.
    regions: wp.array[int]
    region_stop: wp.array[int]
    carrier: wp.array[int]
    # Scratch of a new frame's placement, at each region's member start: its pair's stored history (the anchors from
    # the first word to the second in ``prev.members``, the centres from the first to the third in ``prev.centres``),
    # its claim (the stored anchor it takes and the next nearest, or _SETTLED once it settled: _place) and its proposal
    # (its location and spin arm).
    history: wp.array[wp.vec3i]
    claim: wp.array[wp.vec2i]
    proposal: wp.array[wp.vec4]
    # Scratch: a region's footprint points, in its members' positions.
    foot: wp.array[wp.vec2]
    support_gap_limit: wp.array[float]
    pressure: wp.array[wp.vec3]
    pressured: wp.array[int]
    twist: wp.array[float]
    # The stored frame's anchors (StoredAnchor); empty in the current frame.
    stored: wp.array[StoredAnchor]


@wp.func
def _listed_region(regions: wp.array[int], live: int, region: int):
    """The listed position of a frame's ``region``-th region (:func:`_list_regions`): those of several contacts first
    (listed from the list's back below the live count), then those of one contact (from its front), each part in the
    frame's order.

    A region of several contacts holds its thread through member loops, a footprint's hull and a longer ring; one of
    a single contact does not. Visited first, the long ones start in the launch's first wave and the short ones fill
    the SMs behind them, while a warp's 32 regions still lie together in the frame's order: a carry or finish that
    sorted the regions by size would read every member from a line of its own (35% slower on NIST)."""
    several = regions[1]
    listed = live - 1 - region
    if region >= several:
        listed = region - several
    return listed


@wp.func
def _region_starts(frame: _PatchFrame, j: int, live: int):
    """Whether a region of one contact and whether one of several starts at live position ``j`` (its build marks
    each region where its members start: ``region_stop``)."""
    stop = int(0)
    if j < live:
        stop = frame.region_stop[j]
    return stop == j + 1, stop > j + 1


@wp.func
def _world_point(q: wp.array[wp.transform], body: int, point: wp.vec3):
    result = point
    if body >= 0:
        result = wp.transform_point(q[body], point)
    return result


@wp.func
def _local_point(q: wp.array[wp.transform], body: int, point: wp.vec3):
    result = point
    if body >= 0:
        result = wp.transform_point(wp.transform_inverse(q[body]), point)
    return result


@wp.func
def _surface_gap(q: wp.array[wp.transform], a: int, point_a: wp.vec3, b: int, point_b: wp.vec3, normal: wp.vec3):
    """The gap along ``normal`` between two points held in their bodies' frames (a static shape's in world
    coordinates), formed as :func:`.contact_laws.contact_points` forms a contact's: translations apart from the rotated
    points, so it carries no rounding of world points."""
    translation_a = point_a
    offset_a = wp.vec3(0.0)
    translation_b = point_b
    offset_b = wp.vec3(0.0)
    if a >= 0:
        translation_a = wp.transform_get_translation(q[a])
        offset_a = wp.quat_rotate(wp.transform_get_rotation(q[a]), point_a)
    if b >= 0:
        translation_b = wp.transform_get_translation(q[b])
        offset_b = wp.quat_rotate(wp.transform_get_rotation(q[b]), point_b)
    return wp.dot(normal, (translation_a - translation_b) + (offset_a - offset_b))


@wp.func
def _local_surface(q: wp.array[wp.transform], body: int, translation: wp.vec3, offset: wp.vec3):
    """A contact's surface point, ``translation + offset`` (:func:`.contact_laws.contact_points`), in its body's frame
    (a static shape's in world coordinates): the offset rotated back, which carries no rounding of the translation."""
    result = translation + offset
    if body >= 0:
        result = wp.quat_rotate_inv(wp.transform_get_rotation(q[body]), offset)
    return result


@wp.struct
class _PatchContacts:
    """The contacts a frame build reads and the gates it applies, which :func:`_prepare` reads (the host's
    :meth:`_FrictionPatchState._prepare_inputs`)."""

    shape0: wp.array[int]
    shape1: wp.array[int]
    point0: wp.array[wp.vec3]
    point1: wp.array[wp.vec3]
    normal: wp.array[wp.vec3]
    normal_surface: wp.array[wp.int32]
    margin0: wp.array[float]
    margin1: wp.array[float]
    shape_body: wp.array[int]
    shape_mu: wp.array[float]
    shape_gap: wp.array[float]
    body_radius: wp.array[float]
    body_code: wp.array[int]
    q: wp.array[wp.transform]
    body_to_articulation: wp.array[int]
    is_free_rigid: wp.array[int]
    contact_gap_gate: float
    same_articulation_gap_gate: float
    articulation_pair_gap_gate: float
    friction_gap: float
    # The cosine of the turn [rad] a held contact's normal holds within (``contact_row_turn``, :func:`_rebase_contact`).
    row_turn_cosine: float
    key_stride: int
    # Each shape's tracking word (:func:`.contact_laws.contact_tracked`), empty where no shape tracks: a contact on a
    # tracking volume takes no rows, so it neither joins a region's friction nor carries it.
    tracking: wp.array[int]


@wp.func
def _pair_code(body: int, shape: int, inputs: _PatchContacts):
    """A contact side's code in its pair key: its body's (:func:`.contact_sort.body_pair_codes`), or for a static or
    missing shape a code above every body's (:func:`.contact_sort.contact_pair_key`'s)."""
    if body < 0:
        return inputs.q.shape[0] + (shape if shape >= 0 else inputs.shape_body.shape[0]) + 1
    return inputs.body_code[body]


@wp.func
def _pair_key(c: int, live: int, inputs: _PatchContacts):
    """Contact ``c``'s pair key, the empty key past ``live``: its sides' codes (:func:`_pair_code`) in order. Both are
    below key_stride, so the key orders pairs as the codes do: the collision pipeline's order
    (:func:`.contact_sort.contact_pair_key`)."""
    if c >= live:
        return wp.int64(0x7FFFFFFFFFFFFFFF)
    sa = inputs.shape0[c]
    sb = inputs.shape1[c]
    a, b = contact_bodies(sa, sb, inputs.shape_body)
    ka = _pair_code(a, sa, inputs)
    kb = _pair_code(b, sb, inputs)
    return wp.int64(wp.min(ka, kb)) * wp.int64(inputs.key_stride) + wp.int64(wp.max(ka, kb))


@wp.func
def _prepare_contact_fields(
    c: int, live: int, kept: int, inputs: _PatchContacts, frame: _PatchFrame, patches: FrictionPatches
):
    """Prepare contact ``c``'s frame record, all but its pair key and index (:func:`_prepare`), from its collision
    record in ``inputs``: the frame's copy, in the frame's order, for a build that makes the frame's regions.

    Past ``live`` the record is empty. A ``kept`` frame's live contacts keep what their records alone decide, which an
    earlier prepare of the frame wrote: their bodies and shapes in pair order, the flip, the normal, the friction
    coefficients, the radius and the support gap limit.
    """
    frame.owner[c] = -1
    patches.next_contact[c] = -1
    frame.valid[c] = 0
    frame.source[c] = -1
    frame.eligible[c] = 0
    frame.pressured[c] = 0
    # A kept frame keeps the pass's rows (the admission sizes a contact once a pass), and with them the location and
    # arm the contact's last settle gave it: a carrier this build's settle does not reach (no anchor to carry past the
    # friction gap) acts there with no anchor displacement. Only the weight and the displacements are this build's.
    record = patches.record[c]
    record.weight = 0.0
    record.phi = wp.vec2(0.0)
    record.spin_phi = 0.0
    patches.record[c] = record
    if c >= live:
        return
    sa = inputs.shape0[c]
    sb = inputs.shape1[c]
    a, b = contact_bodies(sa, sb, inputs.shape_body)
    ka = _pair_code(a, sa, inputs)
    kb = _pair_code(b, sb, inputs)
    n, translation_a, offset_a, translation_b, offset_b, separation, gap = contact_points(
        inputs.normal[c], inputs.point0[c], inputs.point1[c], inputs.margin0[c], inputs.margin1[c], a, b, inputs.q
    )
    surface_a = _local_surface(inputs.q, a, translation_a, offset_a)
    surface_b = _local_surface(inputs.q, b, translation_b, offset_b)
    # The held normal's word (_held_word): which surface turns it, and a one-side surface's normal in its body's frame.
    word = int(0)
    if kept == 0:
        word = _held_word(inputs.normal_surface[c], a, b, inputs.q, -n)
    art_a = int(-1)
    art_b = int(-1)
    if a >= 0 and a < inputs.body_to_articulation.shape[0]:
        art_a = inputs.body_to_articulation[a]
    if b >= 0 and b < inputs.body_to_articulation.shape[0]:
        art_b = inputs.body_to_articulation[b]
    a_non_free = art_a >= 0 and inputs.is_free_rigid[art_a] == 0
    b_non_free = art_b >= 0 and inputs.is_free_rigid[art_b] == 0
    # The region law's domain: a pair of free bodies or immovable sides; its region normal is placed with its carrier
    # (_propose_region), one of its own until then.
    if patches.carrier.shape[0] > 0:
        patches.carrier[c] = -1
        if not (a_non_free or b_non_free):
            patches.carrier[c] = 2 * c + 1
    normal_gap_limit = contact_normal_gap_limit(
        a_non_free,
        b_non_free,
        art_a == art_b,
        inputs.contact_gap_gate,
        inputs.articulation_pair_gap_gate,
        inputs.same_articulation_gap_gate,
    )
    eligible = gap <= normal_gap_limit and gap <= inputs.friction_gap and not contact_tracked(sa, sb, inputs.tracking)
    # Friction-only filters suppress rows without ending contact support;
    # filtered regions must still be able to carry their anchor history.
    if kept == 0:
        support_gap_limit = float(0.0)
        if sa >= 0:
            support_gap_limit += inputs.shape_gap[sa]
        if sb >= 0:
            support_gap_limit += inputs.shape_gap[sb]
        support_gap_limit = wp.min(support_gap_limit, normal_gap_limit)
        frame.support_gap_limit[c] = wp.max(support_gap_limit, 0.0)
    frame.eligible[c] = int(eligible)
    flip = int(ka > kb)
    if flip != 0:
        t = a
        a = b
        b = t
        t = ka
        ka = kb
        kb = t
        t = sa
        sa = sb
        sb = t
        n = -n
    frame.surface_a[c] = surface_b if flip != 0 else surface_a
    frame.surface_b[c] = surface_a if flip != 0 else surface_b
    frame.center[c] = contact_point(translation_a, offset_a, separation, 0.5)
    if kept == 0:
        frame.normal[c] = n
        frame.body_a[c] = a
        frame.body_b[c] = b
        frame.shape_a[c] = sa
        frame.shape_b[c] = sb
        frame.normal_word[c] = flip | word
        mu_a = float(0.0)
        mu_b = float(0.0)
        if sa >= 0:
            mu_a = inputs.shape_mu[sa]
        if sb >= 0:
            mu_b = inputs.shape_mu[sb]
        frame.mu[c] = wp.vec2(mu_a, mu_b)
        r = float(1.0e10)
        if a >= 0:
            r = wp.min(r, inputs.body_radius[a])
        if b >= 0:
            r = wp.min(r, inputs.body_radius[b])
        frame.radius[c] = wp.max(r, 1.0e-4)


@wp.func
def _publish_extent(extent: wp.array[int], end: int, live: int, held: int, regions: int):
    """Publish the slots to visit, the live slots, then the build's.

    ``extent[0]`` holds the slots to visit, ``extent[1]`` the live count. The build's launches follow their work:
    ``extent[_BUILD_EXTENT]`` holds the slots of a build that makes the frame's regions (none for a ``held`` frame),
    ``extent[_CARRY_EXTENT]`` the ``regions`` a held frame's build carries (none for any other), and
    ``extent[_PLACE_EXTENT]`` the placement's: a new frame's slots, or the one thread of a held frame's
    (:func:`_place`).
    """
    extent[0] = end
    extent[1] = live
    extent[_BUILD_EXTENT] = end * (1 - held)
    extent[_CARRY_EXTENT] = regions * held
    extent[_PLACE_EXTENT] = end * (1 - held) + held


@wp.func
def frame_kept(generation: wp.array[wp.int32], live: int, stream: wp.int64, built_frame: wp.array[wp.int64]) -> int:
    """1 where the contact frame (the stream ``stream`` at ``generation[0]`` with ``live`` contacts) is the one the last
    build recorded (``built_frame``, :func:`_build`): no collision pass wrote the contacts since; else 0. Read before
    a step's build, it is the step's word "the contact set is the last step's", which :func:`_prepare` publishes
    (:meth:`FrictionPatches.kept_frame`) for the row pass (:func:`.placement._bound_topology`)."""
    kept = int(0)
    if (
        generation[0] != _NO_GENERATION
        and built_frame[0] == wp.int64(generation[0])
        and built_frame[1] == wp.int64(live)
        and built_frame[2] == stream
    ):
        kept = 1
    return kept


@wp.kernel(enable_backward=False)
def _prepare(
    count: wp.array[int],
    inputs: _PatchContacts,
    stored: wp.array[int],
    built: wp.array[int],
    threads: int,
    frame: _PatchFrame,
    generation: wp.array[wp.int32],
    stream: wp.int64,
    built_frame: wp.array[wp.int64],
    fresh: wp.array[int],
    patches: FrictionPatches,
    previous_q: wp.array[wp.transform],
    extent: wp.array[int],
    regions: wp.array[int],
):
    """Decide this frame, give a new frame's contacts their pair keys and prepare every slot it visits
    (:func:`_prepare_contact_fields`), or move a held frame's anchors with their bodies (:func:`_rebase_contact`),
    in the frame's order: the collision
    pipeline's (``inputs``; by body pair, then contact key, :meth:`.ContactSorter.sort_full`), so a body pair's
    contacts, and with them each of its regions' members, lie together.

    A collision pass clamps the count to the rows it wrote, so every slot below
    it is live. Slots past the stored and the last built frame already hold the empty
    record. ``built_frame`` names the frame the slots hold (its generation, live
    count and contact stream; :func:`_build` records it). That frame is kept: its
    live slots keep their keys and indices; any other writes them. A kept frame
    whose last build the stored frame holds (``fresh``: a store followed that
    build) is held: its contacts keep their regions, placed by the frame's
    first build, and each live slot moves with its bodies from the stored poses
    (``previous_q``), where any other build makes the regions anew and empties
    their list (:func:`_build`, :func:`_place`). Thread 0 publishes the extent, whether the frame is kept
    and held, and the empty list, which this launch reads nowhere. A new
    frame's build lists its regions in the frame's order (:func:`_list_regions`),
    which every later build of the frame carries. Each thread decides the frame as thread 0 publishes it, so its slots'
    preparation reads no published word; every later kernel of the frame reads a contact at its index.
    """
    thread = wp.tid()
    live = count[0]
    if live < 0:
        live = 0
    end = wp.max(live, wp.max(stored[0], built[0]))
    kept = frame_kept(generation, live, stream, built_frame)
    held = kept * fresh[0]
    if thread == 0:
        _publish_extent(extent, end, live, held, regions[0] + regions[1])
        extent[_KEPT_EXTENT] = kept
        extent[_HELD_EXTENT] = held
        if held == 0:
            regions[0] = 0
            regions[1] = 0
    if held != 0:
        # The frame's regions and its empty slots are its first build's; each live slot moves with its bodies.
        for c in range(thread, live, threads):
            _rebase_contact(c, inputs, previous_q, frame, patches)
        return
    # A kept frame's live slots hold its keys.
    for c in range(live * kept + thread, end, threads):
        frame.indices[c] = c
        frame.keys[c] = _pair_key(c, live, inputs)
    # Every slot this frame visits, prepared in the frame's order (_prepare_contact_fields); a warp's lanes take
    # consecutive slots. A build that makes the regions marks each one where its members start (``region_stop``), so
    # the prepare clears the marks first.
    for j in range(thread, end, threads):
        frame.region_stop[j] = 0
        _prepare_contact_fields(j, live, kept, inputs, frame, patches)


@wp.kernel(enable_backward=False)
def _count_regions(extent: wp.array[int], threads: int, frame: _PatchFrame, chunks: wp.array[wp.vec2i]):
    """Count a new frame's regions, marked where their members start (``region_stop``, :func:`_build`), of one contact
    and of several, a warp a chunk of positions (``chunks``; ``threads`` is a whole number of warps)."""
    if extent[_BUILD_EXTENT] == 0:
        return
    thread = wp.tid()
    live = extent[1]
    lane = lane_index(_PAIR_LANES)
    warps = threads // lane_stride(_PAIR_LANES)
    for chunk in range(thread // lane_stride(_PAIR_LANES), (live + _LIST_CHUNK - 1) // _LIST_CHUNK, warps):
        singles = int(0)
        others = int(0)
        for base in range(
            chunk * _LIST_CHUNK, wp.min(chunk * _LIST_CHUNK + _LIST_CHUNK, live), lane_stride(_PAIR_LANES)
        ):
            single, several = _region_starts(frame, base + lane, live)
            singles += lane_count(lane_ballot(single, _PAIR_LANES), _PAIR_LANES)
            others += lane_count(lane_ballot(several, _PAIR_LANES), _PAIR_LANES)
        if lane == 0:
            chunks[chunk] = wp.vec2i(singles, others)


@wp.kernel(enable_backward=False)
def _list_regions(
    extent: wp.array[int], threads: int, frame: _PatchFrame, chunks: wp.array[wp.vec2i], regions: wp.array[int]
):
    """List a new frame's regions in the frame's order, a warp a chunk of positions after the regions counted in the
    chunks before it (:func:`_count_regions`): those of one contact from the list's front, those of several from its
    back below the live count, each part in the frame's order; the warp of the last chunk records the two parts'
    sizes (``regions``). Every later build of the frame carries the list (:func:`_listed_region`), so the regions a
    warp of the placement or the carry takes lie together, and no result follows the order the build's threads made
    the regions in."""
    if extent[_BUILD_EXTENT] == 0:
        return
    thread = wp.tid()
    live = extent[1]
    chunks_live = (live + _LIST_CHUNK - 1) // _LIST_CHUNK
    lane = lane_index(_PAIR_LANES)
    warps = threads // lane_stride(_PAIR_LANES)
    for chunk in range(thread // lane_stride(_PAIR_LANES), chunks_live, warps):
        before = wp.vec2i(0, 0)
        for k in range(lane, chunk, lane_stride(_PAIR_LANES)):
            before += chunks[k]
        first = lane_sum(before[0], _PAIR_LANES)
        last = lane_sum(before[1], _PAIR_LANES)
        for base in range(
            chunk * _LIST_CHUNK, wp.min(chunk * _LIST_CHUNK + _LIST_CHUNK, live), lane_stride(_PAIR_LANES)
        ):
            j = base + lane
            single, several = _region_starts(frame, j, live)
            singles = lane_ballot(single, _PAIR_LANES)
            others = lane_ballot(several, _PAIR_LANES)
            if single:
                frame.regions[first + lane_below(singles, _PAIR_LANES)] = j
            if several:
                frame.regions[live - 1 - last - lane_below(others, _PAIR_LANES)] = j
            first += lane_count(singles, _PAIR_LANES)
            last += lane_count(others, _PAIR_LANES)
        if chunk == chunks_live - 1 and lane == 0:
            regions[0] = first
            regions[1] = last


@wp.func
def _starts_pair(keys: wp.array[wp.int64], position: int):
    """Whether a body pair's sorted run starts at live ``position``: its key differs from the one before."""
    return position == 0 or keys[position - 1] != keys[position]


@wp.func
def _compatible(frame: _PatchFrame, center: wp.vec3, normal: wp.vec3, mu: wp.vec2, r: float, c: int):
    """Whether contact ``c`` may join the region of a seed with ``center``, ``normal``, friction ``mu`` and radius
    ``r``: the seed's fields are its caller's, read once per seed, not once per contact tested."""
    d = frame.center[c] - center
    return (
        wp.dot(normal, frame.normal[c]) >= 0.995
        and mu[0] == frame.mu[c][0]
        and mu[1] == frame.mu[c][1]
        and wp.abs(wp.dot(d, normal)) <= 0.02 * r
        and wp.length_sq(d) <= 4.0 * r * r
    )


@wp.func
def _shapes_adjacent(a: int, b: int, transforms: wp.array[wp.transform], radii: wp.array[float]):
    if a == b:
        return True
    if a < 0 or b < 0:
        return False
    radius = radii[a] + radii[b]
    delta = wp.transform_get_translation(transforms[a]) - wp.transform_get_translation(transforms[b])
    return wp.length_sq(delta) <= (1.0 + 1.0e-5) * radius * radius


@wp.func
def _geometry_adjacent(sa: int, sb: int, ta: int, tb: int, transforms: wp.array[wp.transform], radii: wp.array[float]):
    """Conservative adjacency in each body's local frame, including convex seams."""
    return _shapes_adjacent(sa, ta, transforms, radii) and _shapes_adjacent(sb, tb, transforms, radii)


@wp.func
def _pose_motion(q: wp.array[wp.transform], previous_q: wp.array[wp.transform], body: int, point: wp.vec3):
    """Evaluate the rigid pose increment's SE(3) logarithm at a world point.

    The midpoint form avoids subtracting large world-origin moments. It is
    exact for a constant screw motion: a fixed pivot has zero displacement,
    and rolling does not mistake a material point's chord for tangential slip.
    """
    motion = wp.vec3(0.0)
    if body >= 0:
        current = q[body]
        previous = previous_q[body]
        x0 = wp.transform_get_translation(previous)
        x1 = wp.transform_get_translation(current)
        rotation = wp.transform_get_rotation(current) * wp.quat_inverse(wp.transform_get_rotation(previous))
        if rotation[3] < 0.0:
            rotation = -rotation
        vector = wp.vec3(rotation[0], rotation[1], rotation[2])
        sine = wp.length(vector)
        angular = 2.0 * vector
        translation = x1 - x0
        linear = translation
        if sine > 1.0e-6:
            half_angle = wp.atan2(sine, rotation[3])
            axis = vector / sine
            angular = (2.0 * half_angle) * axis
            scale = half_angle * rotation[3] / sine
            linear = scale * translation + (1.0 - scale) * wp.dot(axis, translation) * axis
        motion = linear + wp.cross(angular, point - 0.5 * (x0 + x1))
    return motion


@wp.func
def _pose_twist(q: wp.array[wp.transform], previous_q: wp.array[wp.transform], body: int, normal: wp.vec3):
    """The pose increment's rotation about ``normal``: a body's twist since the stored pose, as the carried spin
    displacement reads it."""
    twist = float(0.0)
    if body >= 0:
        rotation = wp.transform_get_rotation(q[body]) * wp.quat_inverse(wp.transform_get_rotation(previous_q[body]))
        if rotation[3] < 0.0:
            rotation = -rotation
        twist = 2.0 * wp.dot(wp.vec3(rotation[0], rotation[1], rotation[2]), normal)
    return twist


_OCTAHEDRAL_STEP = wp.constant(1.0 / 4095.0)
"""One step of a 13-bit octahedral coordinate (:func:`_octahedral`)."""


@wp.func
def _octahedral(n: wp.vec3):
    """A unit vector's octahedral code in bits 4-29 (13 bits a coordinate, axes exact, :func:`_from_octahedral`)."""
    r = 1.0 / (wp.abs(n[0]) + wp.abs(n[1]) + wp.abs(n[2]))
    x = n[0] * r
    y = n[1] * r
    if n[2] < 0.0:
        ox = x
        x = (1.0 - wp.abs(y)) * wp.where(ox >= 0.0, 1.0, -1.0)
        y = (1.0 - wp.abs(ox)) * wp.where(y >= 0.0, 1.0, -1.0)
    u = int(wp.round((x + 1.0) * 4095.0))
    v = int(wp.round((y + 1.0) * 4095.0))
    return (u << 4) | (v << 17)


@wp.func
def _from_octahedral(word: int):
    """A vector along the unit vector bits 4-29 of ``word`` code (:func:`_octahedral`), of length up to 1."""
    x = float((word >> 4) & 8191) * _OCTAHEDRAL_STEP - 1.0
    y = float((word >> 17) & 8191) * _OCTAHEDRAL_STEP - 1.0
    z = 1.0 - wp.abs(x) - wp.abs(y)
    t = wp.max(-z, 0.0)
    x += wp.where(x >= 0.0, -t, t)
    y += wp.where(y >= 0.0, -t, t)
    return wp.vec3(x, y, z)


@wp.func
def _held_word(surface: int, a: int, b: int, q: wp.array[wp.transform], normal: wp.vec3):
    """A new frame's normal word above its flip bit (:attr:`_PatchFrame.normal_word`) for a contact between bodies
    ``a`` and ``b`` whose normal ``surface`` declares (Contacts.rigid_contact_normal_surface): that declaration in bits
    1-2 where its surface turns the held normal (two rounded sides', or one side's on a body; else 0, held whole), and
    one side's ``normal`` (the record's orientation) in that body's frame (:func:`_octahedral`)."""
    if surface == NORMAL_SURFACE_BOTH_ROUNDED:
        return surface << 1
    body = wp.where(surface == NORMAL_SURFACE_SHAPE0, a, b)
    if (surface == NORMAL_SURFACE_SHAPE0 or surface == NORMAL_SURFACE_SHAPE1) and body >= 0:
        return (surface << 1) | _octahedral(wp.quat_rotate_inv(wp.transform_get_rotation(q[body]), normal))
    return 0


@wp.func
def _held_normal(
    q: wp.array[wp.transform],
    word: int,
    line: wp.vec3,
    a: int,
    b: int,
    record: wp.vec3,
    row_turn_cosine: float,
):
    """A held contact's unit record normal at the poses ``q`` and its word (:func:`_held_word`): the record's (the
    build's until the first turn) while the surface that gives it turns within the held rows' bound
    (``row_turn_cosine``) since the build; once past it, the surface's for the rest of the hold. One side's surface
    carries it (its normal in its body's frame, in the word); two rounded sides' lies along ``line``, their centres'
    (A's less B's), in the record's orientation. ``a`` and ``b`` are its shapes' bodies."""
    surface = (word >> 1) & 3
    turned = record
    if surface == NORMAL_SURFACE_BOTH_ROUNDED:
        turned = -line
        if wp.dot(turned, record) < 0.0:
            turned = line
    else:
        body = wp.where(surface == NORMAL_SURFACE_SHAPE0, a, b)
        turned = wp.quat_rotate(wp.transform_get_rotation(q[body]), _from_octahedral(word))
    length = wp.length(turned)
    if (word & 8) == 0:
        if wp.dot(turned, record) >= row_turn_cosine * length:
            return record, word
        word = word | 8
    if length > 0.0:
        return turned * (1.0 / length), word
    return record, word


@wp.func
def _carried_displacement(
    q: wp.array[wp.transform], a: int, displacement: wp.vec3, old_normal: wp.vec3, normal: wp.vec3
):
    """Rotate a stored spring displacement into the current tangent plane: ``displacement`` and the ``old_normal`` it
    was stored with, both in body ``a``'s frame (in world coordinates where ``a`` is static), moved with the body to
    its pose in ``q`` and turned from the old normal's plane to ``normal``'s."""
    error = displacement
    if a >= 0:
        error = wp.transform_vector(q[a], error)
        old_normal = wp.transform_vector(q[a], old_normal)
    # Parallel transport preserves spring length when the tangent plane turns;
    # projection alone would dissipate history on every small rocking motion.
    cosine = wp.dot(old_normal, normal)
    if cosine > 0.0:
        axis = wp.cross(old_normal, normal)
        cross_error = wp.cross(axis, error)
        error += cross_error + wp.cross(axis, cross_error) / (1.0 + cosine)
    return error


@wp.func
def _rebase_contact(
    c: int,
    inputs: _PatchContacts,
    previous_q: wp.array[wp.transform],
    frame: _PatchFrame,
    patches: FrictionPatches,
):
    """Move live slot ``c`` of a held frame with its bodies, from the poses of the last store (``previous_q``) to this
    substep's (``inputs.q``): its centre, which the finish's centre of pressure reads, and, where it carries an anchor
    or its region's friction, the anchor, its displacement and twist, and its record.

    The anchor sits where the region's settle places it (:func:`_settle_region`): a region of one contact, whose
    footprint is its contact, at the contact's centre; a region of several at the last solve's centre of pressure, or
    where it was where that solve gave it no load. Its displacement is carried by the take's transport
    (:func:`_carried_displacement`, :func:`_pose_motion`) and its twist by :func:`_pose_twist`; the take's gates that
    read only these numbers (the normal turned past 0.995, the slip past a tenth of the radius) anchor it anew, as a
    released carrier that carries the region's friction is. The region's members, carrier, footprint and history are
    the pass's: its first build placed them (:func:`_place`)."""
    sa = inputs.shape0[c]
    sb = inputs.shape1[c]
    body_a, body_b = contact_bodies(sa, sb, inputs.shape_body)
    q = inputs.q
    # A held contact is one linearization at its pass's build, with one normal, its record: held whole while the
    # surface that gives that normal turns within the held rows' bound since the build; past it, the normal follows
    # that surface (:func:`_held_normal`), and all that reads it with it: the rows' gap, point and direction (a
    # region's rows read their carrier's record) and the frame's normal, the anchor's plane, whose transport turns
    # from the normal the last store kept.
    record_normal = inputs.normal[c]
    word = frame.normal_word[c]
    margin0 = inputs.margin0[c]
    margin1 = inputs.margin1[c]
    stored_normal = frame.normal[c]
    _normal, translation_a, offset_a, _translation_b, _offset_b, separation, _gap = contact_points(
        record_normal, inputs.point0[c], inputs.point1[c], margin0, margin1, body_a, body_b, q
    )
    if ((word >> 1) & 3) != 0:
        # The centres' line is the separation less the margins along the record normal.
        normal, turned_word = _held_normal(
            q,
            word,
            separation - (margin0 + margin1) * record_normal,
            body_a,
            body_b,
            record_normal,
            inputs.row_turn_cosine,
        )
        if turned_word != word:
            frame.normal_word[c] = turned_word
        if (turned_word & 8) != 0:
            # The surface points' margins lie along the record normal: moved with it, not recomputed.
            delta = normal - record_normal
            offset_a += margin0 * delta
            separation += (margin0 + margin1) * delta
            inputs.normal[c] = normal
            # The frame's normal in the frame's order.
            if (word & 1) != 0:
                frame.normal[c] = normal
            else:
                frame.normal[c] = -normal
    centre = contact_point(translation_a, offset_a, separation, 0.5)
    frame.center[c] = centre
    # The last solve's centre of pressure, which its finish recorded: this substep's finish records its own.
    pressured = frame.pressured[c]
    if pressured != 0:
        frame.pressured[c] = 0
    record = patches.record[c]
    valid = frame.valid[c]
    if valid == 0 and record.weight <= 0.0:
        return
    a = frame.body_a[c]
    b = frame.body_b[c]
    pa = centre
    if record.spin_arm > 0.0:
        if pressured != 0:
            pa = _world_point(q, a, frame.pressure[c])
        else:
            pa = 0.5 * (_world_point(q, a, frame.anchor_a[c]) + _world_point(q, b, frame.anchor_b[c]))
    frame.anchor_a[c] = _local_point(q, a, pa)
    frame.anchor_b[c] = _local_point(q, b, pa)
    record.point = pa
    error = wp.vec3(0.0)
    twist = float(0.0)
    # The stored anchor it carries: its own, or none where it anchors anew.
    carried = int(-1)
    n = frame.normal[c]
    if valid != 0:
        old_normal = stored_normal
        if a >= 0:
            old_normal = wp.transform_vector(wp.transform_inverse(previous_q[a]), stored_normal)
        error = _carried_displacement(q, a, frame.displacement[c], old_normal, n)
        error += _pose_motion(q, previous_q, a, pa) - _pose_motion(q, previous_q, b, pa)
        error -= n * wp.dot(error, n)
        r = frame.radius[c]
        if a >= 0:
            old_normal = wp.transform_vector(q[a], old_normal)
        if wp.dot(old_normal, n) >= 0.995 and wp.length_sq(error) <= 0.01 * r * r:
            twist = frame.twist[c] + _pose_twist(q, previous_q, a, n) - _pose_twist(q, previous_q, b, n)
            carried = c
        else:
            error = wp.vec3(0.0)
    stored_error = error
    if a >= 0:
        stored_error = wp.transform_vector(wp.transform_inverse(q[a]), error)
    frame.displacement[c] = stored_error
    frame.twist[c] = twist
    frame.source[c] = carried
    frame.valid[c] = 1
    if (word & 1) != 0:
        n = -n
        error = -error
    t0, t1 = contact_tangent_basis(n)
    record.phi = wp.vec2(wp.dot(t0, error), wp.dot(t1, error))
    record.spin_phi = twist
    patches.record[c] = record


@wp.func
def _footprint_point(frame: _PatchFrame, c: int, origin: wp.vec3, t0: wp.vec3, t1: wp.vec3, normal: wp.vec3):
    """Member ``c``'s contact centre relative to ``origin``: in the region's tangent plane, and its height along
    ``normal``."""
    d = frame.center[c] - origin
    return wp.dot(d, t0), wp.dot(d, t1), wp.dot(d, normal)


@wp.func
def _region_footprint(
    frame: _PatchFrame,
    member_start: int,
    member_stop: int,
    carry_only: int,
    origin: wp.vec3,
    t0: wp.vec3,
    t1: wp.vec3,
    normal: wp.vec3,
):
    """The region's footprint in its tangent plane: the centroid of its members' convex hull relative to ``origin``,
    and its spin arm, :data:`_SPIN_ARM` times the hull's polar radius of gyration (core-docs/WRENCH/VERDICT.md U6);
    and the sum of its members' heights along ``normal`` with their count, for the region's mean height.

    The hull is gift-wrapped over the members' points, and its moments accumulate over a triangle fan from the first
    hull vertex. Every step of the wrap scans the points, so the first pass over the members leaves them in the
    region's own positions of ``frame.foot``, one contiguous run: a step then reads one line of points where it
    would chase each member's index, its eligibility and its centre. A hull of no area is a line: its arm is a
    uniform segment's. The first pass sums the heights, which the region would otherwise read its members again
    for. Returns ``(x, y, arm, height, count)``; a region of one point has arm 0.
    """
    count = int(0)
    sum_x = float(0.0)
    sum_y = float(0.0)
    sum_rr = float(0.0)
    height = float(0.0)
    start_x = float(1.0e30)
    start_y = float(1.0e30)
    for j in range(member_start, member_stop):
        c = frame.members[j]
        if carry_only != 0 or frame.eligible[c] != 0:
            x, y, z = _footprint_point(frame, c, origin, t0, t1, normal)
            frame.foot[member_start + count] = wp.vec2(x, y)
            height += z
            count += 1
            sum_x += x
            sum_y += y
            sum_rr += x * x + y * y
            if x < start_x or (x == start_x and y < start_y):
                start_x = x
                start_y = y
    mean_x = sum_x / float(wp.max(count, 1))
    mean_y = sum_y / float(wp.max(count, 1))
    spread = wp.max(sum_rr / float(wp.max(count, 1)) - mean_x * mean_x - mean_y * mean_y, 0.0)
    if count < 2 or spread <= 0.0:
        return mean_x, mean_y, 0.0, height, count
    tolerance = 1.0e-10 * spread
    x_now = start_x
    y_now = start_y
    area = float(0.0)
    moment_x = float(0.0)
    moment_y = float(0.0)
    polar = float(0.0)
    perimeter = float(0.0)
    far_x = float(0.0)
    far_y = float(0.0)
    far = float(0.0)
    for _step in range(count + 1):
        # The next hull vertex: the member every other lies left of (the farther one on a tie). Each point's test is
        # a select, not a branch: the scan is a chain through the running best, and a branch a point held each step
        # of it to its reconvergence.
        best_x = float(0.0)
        best_y = float(0.0)
        found = int(0)
        for j in range(member_start, member_start + count):
            point = frame.foot[j]
            x = point[0] - x_now
            y = point[1] - y_now
            length = x * x + y * y
            cross = best_x * y - best_y * x
            best_length = best_x * best_x + best_y * best_y
            take = int(length > tolerance) * (
                int(found == 0) | int(cross < 0.0) | (int(cross == 0.0) * int(length > best_length))
            )
            best_x = wp.where(take != 0, x, best_x)
            best_y = wp.where(take != 0, y, best_y)
            found = wp.where(take != 0, 1, found)
        if found == 0:
            break
        next_x = x_now + best_x
        next_y = y_now + best_y
        perimeter += wp.sqrt(best_x * best_x + best_y * best_y)
        ax = x_now - start_x
        ay = y_now - start_y
        bx = next_x - start_x
        by = next_y - start_y
        triangle = 0.5 * (ax * by - ay * bx)
        area += triangle
        moment_x += triangle * (ax + bx) / 3.0
        moment_y += triangle * (ay + by) / 3.0
        polar += triangle * (ax * ax + ay * ay + bx * bx + by * by + ax * bx + ay * by) / 6.0
        if bx * bx + by * by > far:
            far = bx * bx + by * by
            far_x = bx
            far_y = by
        x_now = next_x
        y_now = next_y
        if bx * bx + by * by <= tolerance:
            break
    span = 0.5 * perimeter
    if wp.abs(area) <= 1.0e-6 * span * span:
        # A line: the walk goes out and back.
        return start_x + 0.5 * far_x, start_y + 0.5 * far_y, _SPIN_ARM * span / wp.sqrt(12.0), height, count
    centre_x = moment_x / area
    centre_y = moment_y / area
    gyration = wp.max(polar / area - centre_x * centre_x - centre_y * centre_y, 0.0)
    return start_x + centre_x, start_y + centre_y, _SPIN_ARM * wp.sqrt(gyration), height, count


@wp.func
def _region_carrier(member_start: int, member_stop: int, frame: _PatchFrame):
    """The member that carries the region's friction rows this build, and whether it carries history only.

    The region's members lie in ``frame.members[member_start:member_stop]`` in contact order. Its carrier is the last
    that may carry friction rows (a scan from the region's end stops at the first it meets), so a Gauss-Seidel sweep
    reaches its rows after every normal row of the region, and contact order alone picks it. Where none may this step
    (gap filters), the last member carries the region's anchor history with zero weight, so a single filtered step does
    not forget the accumulated positional correction. Returns ``(carrier, carry_only)``.
    """
    first = int(-1)
    j = member_stop - 1
    while j >= member_start and first < 0:
        c = frame.members[j]
        if frame.eligible[c] != 0:
            first = c
        j -= 1
    carry_only = int(0)
    if first < 0:
        carry_only = int(1)
        first = frame.members[member_stop - 1]
    return first, carry_only


@wp.func
def _region_location(seed: int, first: int, carry_only: int, member_start: int, member_stop: int, frame: _PatchFrame):
    """The region's friction location and spin arm: its footprint's hull centroid in the tangent plane of its seed's
    normal, at its members' mean height, measured from its carrier ``first`` (:func:`_region_footprint`)."""
    normal = frame.normal[seed]
    plane_t0, plane_t1 = contact_tangent_basis(normal)
    origin = frame.center[first]
    foot_x, foot_y, spin_arm, height, height_count = _region_footprint(
        frame, member_start, member_stop, carry_only, origin, plane_t0, plane_t1, normal
    )
    location = origin + foot_x * plane_t0 + foot_y * plane_t1 + normal * (height / float(wp.max(height_count, 1)))
    return location, spin_arm


@wp.func
def _region_anchor(
    first: int,
    member_start: int,
    member_stop: int,
    anchor_start: int,
    anchor_stop: int,
    location: wp.vec3,
    q: wp.array[wp.transform],
    previous_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    frame: _PatchFrame,
    prev: _PatchFrame,
):
    """The stored anchor the region at ``location``, carried by ``first``, takes, and the next: of the stored anchors
    ``prev.members[anchor_start:anchor_stop]`` in sorted order that pass its gates and no region has taken
    (``prev.used``), the nearest, the first of equal ones, and the nearest after it in that order; -1 for none.

    Every gate but the distance's reads only the region and the anchor, so the choice is the nearest of the passing
    set: where that is untaken, it is also the nearest of the untaken passing set, and where an earlier region took
    it, the next is, if untaken (:func:`_claim_pair`). Stored history moves with the bodies' pose increments since
    the stored poses.
    """
    c = first
    chosen = int(-1)
    following = int(-1)
    if anchor_stop <= anchor_start:
        # No stored anchor to gate: the carrier's gap and motion are read only for one.
        return chosen, following
    a = frame.body_a[c]
    b = frame.body_b[c]
    n = frame.normal[c]
    r = frame.radius[c]
    current_gap = _surface_gap(q, a, frame.surface_a[c], b, frame.surface_b[c], n)
    nearest = float(1.0e30)
    next_nearest = float(1.0e30)
    motion = _pose_motion(q, previous_q, a, location) - _pose_motion(q, previous_q, b, location)
    for j in range(anchor_start, anchor_stop):
        p = prev.members[j]
        if prev.valid[p] == 0 or prev.used[p] != 0:
            continue
        stored = prev.stored[p]
        if stored.mu[0] != frame.mu[c][0] or stored.mu[1] != frame.mu[c][1]:
            continue
        old_n = stored.normal
        if a >= 0:
            old_n = wp.transform_vector(q[a], old_n)
        # Reject incompatible normals and positions before transporting
        # the spring or evaluating support witnesses. These are the same
        # gates as below, ordered to avoid work for rejected history.
        if not (wp.dot(old_n, n) >= 0.995):
            continue
        pa = _world_point(q, a, stored.anchor_a)
        pb = _world_point(q, b, stored.anchor_b)
        offset = 0.5 * (pa + pb) - location
        distance = wp.length_sq(offset)
        if not (
            distance < next_nearest
            and distance <= 4.0 * r * r
            and wp.abs(_surface_gap(q, a, stored.anchor_a, b, stored.anchor_b, n)) <= 0.1 * r
            and wp.abs(wp.dot(offset, n)) <= 0.05 * r
        ):
            continue
        # Honor the existing contact envelope: a zero-gap test drops
        # valid speculative contacts during a squeeze. Surface
        # witnesses retain penetration during decompression and
        # reject rocking beyond the same envelope as fresh contacts.
        support_gap = _surface_gap(q, a, stored.surface_a, b, stored.surface_b, n)
        if not (support_gap <= wp.max(current_gap, frame.support_gap_limit[c]) + 1.0e-5 * r):
            continue
        error = _carried_displacement(q, stored.body_a, stored.displacement, stored.normal, n)
        error += motion
        tangent_delta = error - n * wp.dot(error, n)
        # The tangential gate bounds uncorrected slip of a carried pair at a
        # tenth of the smaller body's radius, about three times the measured
        # Baumgarte equilibrium separation of a held box at 60 Hz. Tighter
        # gates re-anchor below that equilibrium and turn the correction
        # into creep; genuine sliding is released by ``finish_patch_impulses``.
        if not (wp.length_sq(tangent_delta) <= 0.01 * r * r):
            continue
        connected = _geometry_adjacent(
            stored.shape_a, stored.shape_b, frame.shape_a[c], frame.shape_b[c], shape_transform, shape_radius
        )
        if not connected:
            for k in range(member_start, member_stop):
                member = frame.members[k]
                if _geometry_adjacent(
                    stored.shape_a,
                    stored.shape_b,
                    frame.shape_a[member],
                    frame.shape_b[member],
                    shape_transform,
                    shape_radius,
                ):
                    connected = True
                    break
        if connected:
            if distance < nearest:
                following = chosen
                next_nearest = nearest
                chosen = p
                nearest = distance
            else:
                following = p
                next_nearest = distance
    return chosen, following


@wp.func
def _settle_region(
    first: int,
    carry_only: int,
    member_start: int,
    member_stop: int,
    centre_start: int,
    centre_stop: int,
    location: wp.vec3,
    spin_arm: float,
    chosen: int,
    q: wp.array[wp.transform],
    previous_q: wp.array[wp.transform],
    frame: _PatchFrame,
    prev: _PatchFrame,
    patches: FrictionPatches,
):
    """Place the region's anchor and write its friction's record on its carrier ``first``: the anchor sits at the
    nearest stored centre of pressure ``prev.centres[centre_start:centre_stop]`` kept on the footprint, or at
    ``location``, and carries the ``chosen`` stored anchor's displacement and twist (none for -1), moved by the bodies'
    pose increments at the anchor. Which anchor a region may take is the claims' (:func:`_claim_pair`)."""
    c = first
    a = frame.body_a[c]
    b = frame.body_b[c]
    n = frame.normal[c]
    pa = location
    # The anchor sits at the region's centre of pressure, carried from the last solve: the nearest stored one of
    # this pair, sliding or stuck, since the anchor may have released.
    nearest_pressure = float(1.0e30)
    shift = wp.vec3(0.0)
    for j in range(centre_start, centre_stop):
        candidate = _world_point(q, a, prev.centres[j]) - location
        candidate -= n * wp.dot(candidate, n)
        if wp.length_sq(candidate) < nearest_pressure:
            nearest_pressure = wp.length_sq(candidate)
            shift = candidate
    if nearest_pressure < 1.0e29:
        # A stale centre stays on the footprint: no further along its direction than the footprint's support.
        shift_length = wp.length(shift)
        if shift_length > 0.0:
            direction = shift / shift_length
            support = float(0.0)
            for j in range(member_start, member_stop):
                member = frame.members[j]
                if carry_only != 0 or frame.eligible[member] != 0:
                    support = wp.max(support, wp.dot(frame.center[member] - location, direction))
            if shift_length > support:
                shift = direction * support
        pa = location + shift
    anchor_a = _local_point(q, a, pa)
    anchor_b = _local_point(q, b, pa)
    error = wp.vec3(0.0)
    stored = StoredAnchor()
    if chosen >= 0:
        stored = prev.stored[chosen]
        error = _carried_displacement(q, stored.body_a, stored.displacement, stored.normal, n)
        error += _pose_motion(q, previous_q, a, pa) - _pose_motion(q, previous_q, b, pa)
        error -= n * wp.dot(error, n)
    # The friction's last impulse travels with its anchor: the force on body a, turned into the current tangent plane.
    force = wp.vec3(0.0)
    if chosen >= 0:
        force = _carried_displacement(q, stored.body_a, stored.impulse, stored.normal, n)
        force -= n * wp.dot(force, n)
    stored_error = error
    if a >= 0:
        stored_error = wp.transform_vector(wp.transform_inverse(q[a]), error)
    frame.displacement[c] = stored_error
    # The twist displacement: the spin the anchor has turned through since it stuck, its spin row's phi.
    twist = float(0.0)
    if chosen >= 0:
        twist = stored.twist + _pose_twist(q, previous_q, a, n) - _pose_twist(q, previous_q, b, n)
    frame.twist[c] = twist
    frame.source[c] = chosen
    if carry_only != 0 and chosen < 0:
        # Filtered members only carry existing history; they never start
        # it, because no friction row held the pair during this step.
        return
    frame.anchor_a[c] = anchor_a
    frame.anchor_b[c] = anchor_b
    frame.pressure[c] = anchor_a
    frame.valid[c] = 1
    if (frame.normal_word[c] & 1) != 0:
        n = -n
    t0, t1 = contact_tangent_basis(n)
    if (frame.normal_word[c] & 1) != 0:
        error = -error
        force = -force
    patches.impulse[c] = wp.vec3(wp.dot(t0, force), wp.dot(t1, force), stored.spin)
    record = FrictionRecord()
    record.point = pa
    record.weight = wp.where(carry_only != 0, 0.0, 1.0)
    record.phi = wp.vec2(wp.dot(t0, error), wp.dot(t1, error))
    record.spin_arm = spin_arm
    record.spin_phi = twist
    patches.record[c] = record


@wp.func
def _list_region(
    member_start: int,
    member_stop: int,
    anchor_start: int,
    anchor_stop: int,
    centre_stop: int,
    frame: _PatchFrame,
):
    """Mark a new frame's region, whose members lie in ``frame.members[member_start:member_stop]``, for its listing
    (:func:`_list_regions`), its placement (:func:`_place`) and the frame's later builds: where its members stop, and
    its pair's stored history, the anchors ``prev.members[anchor_start:anchor_stop]`` and the centres
    ``prev.centres[anchor_start:centre_stop]``."""
    frame.region_stop[member_start] = member_stop
    frame.history[member_start] = wp.vec3i(anchor_start, anchor_stop, centre_stop)


@wp.func
def _build_pair(
    start: int,
    stop: int,
    end: int,
    previous_end: int,
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    frame: _PatchFrame,
    prev: _PatchFrame,
    patches: FrictionPatches,
):
    """Make the regions of the body pair whose sorted run is live positions ``[start, stop)`` on one thread and mark
    them, with the pair's stored history, for their listing and placement (:func:`_list_region`)."""
    key = frame.keys[start]

    # Binary search the previous pair, avoiding a scan over other worlds/pairs.
    # Positions from previous_end on hold no stored record.
    lo = int(0)
    hi = previous_end
    while lo < hi:
        mid = (lo + hi) // 2
        if prev.keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    prev_start = lo
    prev_stop = lo
    # Index the pair's history once rather than rescanning all its old contacts for every new friction location:
    # the stored contacts that hold a valid anchor, a few of a pair's many, and the stored centres of pressure
    # themselves, gathered one after another: every region looks for the nearest. Keep sorted order for matching
    # ties.
    prev_anchor_stop = prev_start
    prev_centre_stop = prev_start
    while prev_stop < previous_end and prev.keys[prev_stop] == key:
        p = prev.indices[prev_stop]
        prev.used[p] = 0
        if prev.valid[p] != 0:
            prev.members[prev_anchor_stop] = p
            prev_anchor_stop += 1
        if prev.pressured[p] != 0:
            prev.centres[prev_centre_stop] = prev.pressure[p]
            prev_centre_stop += 1
        prev_stop += 1

    member_stop = start
    remaining = stop - start
    for index in range(start, stop):
        seed = frame.indices[index]
        if frame.owner[seed] >= 0:
            continue
        frame.owner[seed] = seed
        remaining -= 1
        tail = seed
        cursor = seed
        expanded_a = int(-2)
        expanded_b = int(-2)
        # The region's members, in the order the flood meets them: the seed, then each sweep's in contact order.
        member_start = member_stop
        frame.members[member_stop] = seed
        member_stop += 1
        sweeps = int(0)
        # The seed's fields, read once: the flood stores owners and links, and a load after a store is a load again.
        seed_center = frame.center[seed]
        seed_normal = frame.normal[seed]
        seed_mu = frame.mu[seed]
        seed_radius = frame.radius[seed]
        # Flood through adjacent convex pieces. The queue is the contact list
        # itself; no allocation, atomics, or fixed patch-count limit is needed.
        while cursor >= 0 and remaining > 0:
            sa = frame.shape_a[cursor]
            sb = frame.shape_b[cursor]
            if sa != expanded_a or sb != expanded_b:
                sweeps += 1
                for j in range(index + 1, stop):
                    c = frame.indices[j]
                    # An owned contact is tested no further: its fields stay unread.
                    if frame.owner[c] < 0:
                        if _compatible(frame, seed_center, seed_normal, seed_mu, seed_radius, c):
                            if _geometry_adjacent(
                                sa, sb, frame.shape_a[c], frame.shape_b[c], shape_transform, shape_radius
                            ):
                                frame.owner[c] = seed
                                remaining -= 1
                                patches.next_contact[tail] = c
                                tail = c
                                frame.members[member_stop] = c
                                member_stop += 1
                expanded_a = sa
                expanded_b = sb
            cursor = patches.next_contact[cursor]
        patches.next_contact[tail] = seed
        # A flood of one sweep met its members in contact order; one of several sweeps (a region across shape pairs)
        # met them sweep by sweep: the pair's run is scanned for them in contact order.
        if sweeps > 1:
            member_stop = member_start
            for j in range(index, stop):
                c = frame.indices[j]
                if frame.owner[c] != seed:
                    continue
                frame.members[member_stop] = c
                member_stop += 1
        _list_region(member_start, member_stop, prev_start, prev_anchor_stop, prev_centre_stop, frame)


@wp.func(inline=False)
def _first_region_leaves(
    start: int,
    end: int,
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    frame: _PatchFrame,
):
    """The end of the body pair whose sorted run starts at live position ``start``, and the contacts its first region
    leaves: the run's contacts after its first that the first seed's first sweep does not take (the flood's own tests,
    :func:`_compatible` and :func:`_geometry_adjacent`, made by the warp's lanes a stride at a time). Nothing is
    written."""
    lane = lane_index(_PAIR_LANES)
    stride = lane_stride(_PAIR_LANES)
    key = frame.keys[start]
    stop = start
    inside_count = stride
    while inside_count == stride:
        j = stop + lane
        inside = False
        if j < end:
            inside = frame.keys[j] == key
        inside_count = lane_count(lane_ballot(inside, _PAIR_LANES), _PAIR_LANES)
        stop += inside_count
    seed = frame.indices[start]
    seed_center = frame.center[seed]
    seed_normal = frame.normal[seed]
    seed_mu = frame.mu[seed]
    seed_radius = frame.radius[seed]
    sa = frame.shape_a[seed]
    sb = frame.shape_b[seed]
    joined = int(0)
    for chunk in range(start + 1, stop, stride):
        j = chunk + lane
        joins = False
        if j < stop:
            c = frame.indices[j]
            if _compatible(frame, seed_center, seed_normal, seed_mu, seed_radius, c):
                joins = _geometry_adjacent(sa, sb, frame.shape_a[c], frame.shape_b[c], shape_transform, shape_radius)
        joined += lane_count(lane_ballot(joins, _PAIR_LANES), _PAIR_LANES)
    return stop, stop - start - 1 - joined


@wp.func(inline=False)
def _build_pair_lanes(
    start: int,
    end: int,
    previous_end: int,
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    frame: _PatchFrame,
    prev: _PatchFrame,
    patches: FrictionPatches,
):
    """Make the regions of the body pair whose sorted run starts at live position ``start`` with the lanes of the warp
    together and mark them: every region, member, link and record :func:`_build_pair` makes on one thread, the same.

    The lanes read the run, the stored run and its history a stride of positions at a time. The flood keeps its
    order: seed after seed in sorted order, and for each sweep of a seed the lanes test a stride of the later
    contacts at once; those that join take their places among the members in sorted order (a vote, then each its
    rank), as the one-thread sweep appends them. A region's ring links its members in flood order.
    """
    lane = lane_index(_PAIR_LANES)
    stride = lane_stride(_PAIR_LANES)
    key = frame.keys[start]
    stop = start
    inside_count = stride
    while inside_count == stride:
        j = stop + lane
        inside = False
        if j < end:
            inside = frame.keys[j] == key
        inside_count = lane_count(lane_ballot(inside, _PAIR_LANES), _PAIR_LANES)
        stop += inside_count

    # The stored run and its history, as _build_pair indexes them.
    lo = int(0)
    hi = previous_end
    while lo < hi:
        mid = (lo + hi) // 2
        if prev.keys[mid] < key:
            lo = mid + 1
        else:
            hi = mid
    prev_start = lo
    prev_stop = lo
    anchor_stop = prev_start
    centre_stop = prev_start
    inside_count = stride
    while inside_count == stride:
        position = prev_stop + lane
        inside = False
        valid = False
        pressured = False
        p = int(-1)
        if position < previous_end:
            if prev.keys[position] == key:
                inside = True
                p = prev.indices[position]
                prev.used[p] = 0
                valid = prev.valid[p] != 0
                pressured = prev.pressured[p] != 0
        valid_bits = lane_ballot(valid, _PAIR_LANES)
        pressured_bits = lane_ballot(pressured, _PAIR_LANES)
        if valid:
            prev.members[anchor_stop + lane_below(valid_bits, _PAIR_LANES)] = p
        if pressured:
            prev.centres[centre_stop + lane_below(pressured_bits, _PAIR_LANES)] = prev.pressure[p]
        anchor_stop += lane_count(valid_bits, _PAIR_LANES)
        centre_stop += lane_count(pressured_bits, _PAIR_LANES)
        inside_count = lane_count(lane_ballot(inside, _PAIR_LANES), _PAIR_LANES)
        prev_stop += inside_count
    lane_sync(_PAIR_LANES)

    member_stop = start
    remaining = stop - start
    index = start
    while index < stop:
        # The next seed: the first position from index whose contact no region owns.
        j = index + lane
        free = False
        if j < stop:
            free = frame.owner[frame.indices[j]] < 0
        free_bits = lane_ballot(free, _PAIR_LANES)
        if free_bits == wp.uint32(0):
            index += stride
            continue
        index += lane_first(free_bits, _PAIR_LANES)
        seed = frame.indices[index]
        member_start = member_stop
        if lane == 0:
            frame.owner[seed] = seed
            frame.members[member_start] = seed
        member_stop += 1
        remaining -= 1
        seed_center = frame.center[seed]
        seed_normal = frame.normal[seed]
        seed_mu = frame.mu[seed]
        seed_radius = frame.radius[seed]
        expanded_a = int(-2)
        expanded_b = int(-2)
        sweeps = int(0)
        cursor_at = member_start
        lane_sync(_PAIR_LANES)
        while cursor_at < member_stop and remaining > 0:
            cursor = frame.members[cursor_at]
            sa = frame.shape_a[cursor]
            sb = frame.shape_b[cursor]
            if sa != expanded_a or sb != expanded_b:
                sweeps += 1
                for chunk in range(index + 1, stop, stride):
                    j = chunk + lane
                    c = int(-1)
                    joins = False
                    if j < stop:
                        c = frame.indices[j]
                        if frame.owner[c] < 0:
                            if _compatible(frame, seed_center, seed_normal, seed_mu, seed_radius, c):
                                joins = _geometry_adjacent(
                                    sa, sb, frame.shape_a[c], frame.shape_b[c], shape_transform, shape_radius
                                )
                    join_bits = lane_ballot(joins, _PAIR_LANES)
                    if join_bits != wp.uint32(0):
                        if joins:
                            frame.owner[c] = seed
                            frame.members[member_stop + lane_below(join_bits, _PAIR_LANES)] = c
                        joined = lane_count(join_bits, _PAIR_LANES)
                        member_stop += joined
                        remaining -= joined
                expanded_a = sa
                expanded_b = sb
                lane_sync(_PAIR_LANES)
            cursor_at += 1
        # The ring in flood order: each member links the next, the last the seed.
        for at in range(member_start + lane, member_stop, stride):
            following = seed
            if at + 1 < member_stop:
                following = frame.members[at + 1]
            patches.next_contact[frame.members[at]] = following
        if sweeps > 1:
            # A region across shape pairs: its members in contact order.
            lane_sync(_PAIR_LANES)
            member_stop = member_start
            for chunk in range(index, stop, stride):
                j = chunk + lane
                c = int(-1)
                mine = False
                if j < stop:
                    c = frame.indices[j]
                    mine = frame.owner[c] == seed
                mine_bits = lane_ballot(mine, _PAIR_LANES)
                if mine:
                    frame.members[member_stop + lane_below(mine_bits, _PAIR_LANES)] = c
                member_stop += lane_count(mine_bits, _PAIR_LANES)
        lane_sync(_PAIR_LANES)
        if lane == 0:
            _list_region(member_start, member_stop, prev_start, anchor_stop, centre_stop, frame)
        index += 1


# A module of its own: the build launches at its block (_BUILD_BLOCK_DIM), the module's other kernels at the default,
# and each compiles once at its own.
@wp.kernel(enable_backward=False, cuda_max_registers=_BUILD_REGISTERS, module="unique")
def _build(
    extent: wp.array[int],
    stored: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    threads: int,
    frame: _PatchFrame,
    prev: _PatchFrame,
    patches: FrictionPatches,
    generation: wp.array[wp.int32],
    stream: wp.int64,
    built: wp.array[int],
    built_frame: wp.array[wp.int64],
):
    """Make a new frame's regions and mark them, with their pairs' stored history, for their listing
    (:func:`_list_regions`) and placement (:func:`_place`); a held frame's build makes none (its extent is zero).

    The build strides over the live sorted positions and makes the regions of the body pair whose run starts at each;
    body pairs write disjoint current/previous records. A thread seeks its next pair before it builds it, so the
    threads of a warp, which run a statement together, seek together and then build together: a thread that built
    whatever its own position held would build while the others of its warp, on positions inside a run, waited
    for it, about one lane of a warp at a time on runs of tens of contacts. Where the frame has no more positions
    than the launch has threads, each thread has one position and seeks no further.

    The warp's lanes may build a pair together (:func:`_build_pair_lanes`), after the warp's other pairs, one such
    pair after another. What they share is the flood of each seed after the first: on one thread a seed tests every
    later contact, on the warp a seed is a pass of the lanes, but a shared pair holds the round while the lanes' own
    pairs would run side by side. It is bounded by the contacts the pair's first region leaves: at most as many
    further seeds, each testing at most as many contacts. So a pair takes the warp where those contacts outnumber the
    pairs the lanes found. A pair of no more contacts than that cannot, and builds on its lane; for a longer one the
    warp first makes the first seed's first sweep, a pass of the flood's own tests that writes nothing
    (:func:`_first_region_leaves`). NIST's tangles and seated parts take the warp; a coin's pair, one region, does
    not; the robot tasks' pairs (1 to 3 contacts, 15 to 17 found a round) never reach the pass.

    Thread 0 records the live count, so the next _prepare clears these slots even when no store follows this build,
    and the frame the slots now hold, which the next _prepare keeps; no _prepare thread reads them
    while they change.
    """
    if extent[_BUILD_EXTENT] == 0:
        return
    thread = wp.tid()
    live = extent[1]
    if thread == 0:
        built[0] = live
        built_frame[0] = wp.int64(generation[0])
        built_frame[1] = wp.int64(live)
        built_frame[2] = stream
    previous_end = stored[0]
    lane = lane_index(_PAIR_LANES)
    position = thread
    while True:
        while position < live:
            if _starts_pair(frame.keys, position):
                break
            position += threads
        found = position < live
        found_pairs = lane_count(lane_ballot(found, _PAIR_LANES), _PAIR_LANES)
        if found_pairs == 0:
            break
        # A pair the warp builds with every lane: one whose first region leaves more contacts than the pairs the lanes
        # found (_build's docstring).
        whole = False
        stop = position
        if found:
            key = frame.keys[position]
            stop = position + 1
            while stop < live and frame.keys[stop] == key and stop - position <= found_pairs:
                stop += 1
            whole = stop - position <= found_pairs
        longer = lane_ballot(found and not whole, _PAIR_LANES)
        while longer != wp.uint32(0):
            longest = lane_first(longer, _PAIR_LANES)
            run_stop, left = _first_region_leaves(
                lane_read(position, longest, _PAIR_LANES), live, shape_transform, shape_radius, frame
            )
            if lane == longest:
                stop = run_stop
                whole = left <= found_pairs
            longer = longer & (longer - wp.uint32(1))
        if found:
            if whole:
                _build_pair(
                    position,
                    stop,
                    live,
                    previous_end,
                    shape_transform,
                    shape_radius,
                    frame,
                    prev,
                    patches,
                )
        # The longer pairs the lanes found, one after another, each with every lane of the warp.
        shared = lane_ballot(found and not whole, _PAIR_LANES)
        while shared != wp.uint32(0):
            _build_pair_lanes(
                lane_read(position, lane_first(shared, _PAIR_LANES), _PAIR_LANES),
                live,
                previous_end,
                shape_transform,
                shape_radius,
                frame,
                prev,
                patches,
            )
            shared = shared & (shared - wp.uint32(1))
        position += threads


@wp.func
def _propose_region(
    member_start: int,
    q: wp.array[wp.transform],
    previous_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    frame: _PatchFrame,
    prev: _PatchFrame,
    patches: FrictionPatches,
):
    """Step 0 of the placement (:func:`_place`) for the region whose members start at ``member_start``: its carrier,
    its location and the stored anchor it takes where no region of its pair has taken one; then it settles, or, where
    another region of its pair may take that anchor first, holds its proposal. The history it may take is its
    pair's (:func:`_list_region`).
    """
    member_stop = frame.region_stop[member_start]
    first, carry_only = _region_carrier(member_start, member_stop, frame)
    history = frame.history[member_start]
    frame.carrier[member_start] = first
    # The region's one normal, its carrier's, on every member in its own orientation (region_normal).
    if patches.carrier.shape[0] > 0 and patches.carrier[first] >= 0:
        flip = frame.normal_word[first] & 1
        for j in range(member_start, member_stop):
            m = frame.members[j]
            patches.carrier[m] = 2 * first + int((frame.normal_word[m] & 1) == flip)
    location, spin_arm = _region_location(
        frame.members[member_start], first, carry_only, member_start, member_stop, frame
    )
    chosen, following = _region_anchor(
        first,
        member_start,
        member_stop,
        history[0],
        history[1],
        location,
        q,
        previous_q,
        shape_transform,
        shape_radius,
        frame,
        prev,
    )
    # A choice is final where no region before it can take the anchor: a pair's first region has none before it, and
    # a region that passes no anchor passes none of those left.
    if chosen < 0 or _starts_pair(frame.keys, member_start):
        _settle_region(
            first,
            carry_only,
            member_start,
            member_stop,
            history[0],
            history[2],
            location,
            spin_arm,
            chosen,
            q,
            previous_q,
            frame,
            prev,
            patches,
        )
        following = _SETTLED
    else:
        frame.proposal[member_start] = wp.vec4(location[0], location[1], location[2], spin_arm)
    frame.claim[member_start] = wp.vec2i(chosen, following)


@wp.func
def _claim_pair(
    start: int,
    live: int,
    q: wp.array[wp.transform],
    previous_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    frame: _PatchFrame,
    prev: _PatchFrame,
):
    """Step 1 of the placement (:func:`_place`): the regions of the body pair whose first region starts at live
    position ``start`` take their proposed anchors in the order the flood made them (their member starts ascending:
    each region's members stop where the next one's start), and mark each taken (``prev.used``): a settled region's
    is its own, as is an anchor no earlier region took. A region whose anchor an earlier one took takes the next
    nearest its search passed (none where it passed no other), and where an earlier region took that one too, looks
    again among those left."""
    key = frame.keys[start]
    if frame.history[start][1] == frame.history[start][0]:
        # The pair holds no stored anchor: no region proposed one.
        return
    member_start = start
    while member_start < live:
        if frame.keys[member_start] != key:
            break
        member_stop = frame.region_stop[member_start]
        claim = frame.claim[member_start]
        chosen = claim[0]
        if chosen >= 0 and claim[1] != _SETTLED:
            if prev.used[chosen] != 0:
                chosen = claim[1]
                if chosen >= 0:
                    if prev.used[chosen] != 0:
                        history = frame.history[member_start]
                        proposal = frame.proposal[member_start]
                        chosen, _following = _region_anchor(
                            frame.carrier[member_start],
                            member_start,
                            member_stop,
                            history[0],
                            history[1],
                            wp.vec3(proposal[0], proposal[1], proposal[2]),
                            q,
                            previous_q,
                            shape_transform,
                            shape_radius,
                            frame,
                            prev,
                        )
                frame.claim[member_start] = wp.vec2i(chosen, -1)
        if chosen >= 0:
            prev.used[chosen] = 1
        member_start = member_stop


@wp.kernel(enable_backward=False, cuda_max_registers=_BUILD_REGISTERS, module="unique")
def _place(
    extent: wp.array[int],
    q: wp.array[wp.transform],
    previous_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    shape_radius: wp.array[float],
    threads: int,
    frame: _PatchFrame,
    prev: _PatchFrame,
    patches: FrictionPatches,
    regions: wp.array[int],
    step: int,
    fresh: wp.array[int],
):
    """Place the anchors of the frame's regions, a thread a listed region (those of several contacts first:
    :func:`_listed_region`), in three steps, a launch each; regions write disjoint current records.

    0. Each region takes its carrier and location and the stored anchor it would take if no other region of its pair
       took one (:func:`_propose_region`). Where that choice is final it settles here: a pair's first region
       and those that find none.
    1. A thread a body pair, its first region's, walks the pair's regions in the order the flood made them, gives
       each its anchor and marks it taken (:func:`_claim_pair`): the one-thread placement's, which places them in
       that order.
    2. Each region that held a proposal settles (:func:`_settle_region`).

    A held frame's regions are its first build's, placed then, and its preparation moved them with their bodies
    (:func:`_rebase_contact`): its step 0 is one thread, and its steps 1 and 2 have no work (their extent is a new
    frame's). Thread 0 of step 0 records that no store has followed this build, so a step that ends before its store
    does not move the same anchors twice: its next build is a new frame's.
    """
    work = extent[_PLACE_EXTENT]
    if step != 0:
        work = extent[_BUILD_EXTENT]
    if work == 0:
        return
    thread = wp.tid()
    live = extent[1]
    if step == 0 and thread == 0:
        fresh[0] = 0
    if extent[_HELD_EXTENT] != 0:
        return
    for region in range(thread, regions[0] + regions[1], threads):
        member_start = frame.regions[_listed_region(regions, live, region)]
        if step == 0:
            _propose_region(member_start, q, previous_q, shape_transform, shape_radius, frame, prev, patches)
        elif step == 1:
            if _starts_pair(frame.keys, member_start):
                _claim_pair(member_start, live, q, previous_q, shape_transform, shape_radius, frame, prev)
        else:
            claim = frame.claim[member_start]
            if claim[1] != _SETTLED:
                first = frame.carrier[member_start]
                history = frame.history[member_start]
                proposal = frame.proposal[member_start]
                _settle_region(
                    first,
                    int(frame.eligible[first] == 0),
                    member_start,
                    frame.region_stop[member_start],
                    history[0],
                    history[2],
                    wp.vec3(proposal[0], proposal[1], proposal[2]),
                    proposal[3],
                    claim[0],
                    q,
                    previous_q,
                    frame,
                    prev,
                    patches,
                )


@wp.func
def _store_contact(
    c: int,
    carried: int,
    q: wp.array[wp.transform],
    body_world: wp.array[int],
    frame: _PatchFrame,
    prev: _PatchFrame,
    previous_world: wp.array[int],
    previous_q: wp.array[wp.transform],
    friction: wp.vec4,
):
    """Carry contact history and input poses, independent of solver velocity passes, and the anchor's ``friction``
    impulse (:func:`_finish_contact`: the force on body a, stored in body a's frame, and the spin row's). A ``carried``
    build (a held frame's) kept the frame's sorted index, which the store after the frame's earlier build already
    holds. It also kept the record's fixed part (bodies, shapes, owner, friction coefficients: a held frame never
    rewrites them), which the last store holds where it kept the slot's anchor (``prev.valid``), so a held slot
    stores it only otherwise.

    The slot's record is read whole before any of it is written: a read after a write to an array that may alias it
    waits for its own load, so a copy that interleaves them pays a memory latency a field."""
    valid = frame.valid[c]
    pressured = frame.pressured[c]
    key = wp.int64(0)
    index = int(0)
    fixed = int(0)
    if carried == 0:
        key = frame.keys[c]
        index = frame.indices[c]
    elif valid != 0:
        fixed = prev.valid[c]
    pressure = wp.vec3(0.0)
    if pressured != 0:
        pressure = frame.pressure[c]
    if valid == 0:
        # Pair searches need the complete sorted index, but only live anchors own
        # geometric history. Retire stale validity and reset ownership before exit.
        if carried == 0:
            prev.keys[c] = key
            prev.indices[c] = index
        prev.valid[c] = valid
        previous_world[c] = -1
        # The centre of pressure of the last solve, in body a's frame, sliding or stuck: the next build's anchor.
        prev.pressured[c] = pressured
        if pressured != 0:
            prev.pressure[c] = pressure
        return
    a = frame.body_a[c]
    b = frame.body_b[c]
    normal = frame.normal[c]
    owner = int(0)
    if fixed == 0:
        owner = frame.owner[c]
    stored = StoredAnchor()
    stored.displacement = frame.displacement[c]
    stored.anchor_a = frame.anchor_a[c]
    stored.anchor_b = frame.anchor_b[c]
    stored.surface_a = frame.surface_a[c]
    stored.surface_b = frame.surface_b[c]
    stored.twist = frame.twist[c]
    stored.mu = frame.mu[c]
    stored.body_a = a
    stored.shape_a = frame.shape_a[c]
    stored.shape_b = frame.shape_b[c]
    pose_a = wp.transform_identity()
    pose_b = wp.transform_identity()
    world = int(-1)
    if a >= 0:
        pose_a = q[a]
        world = body_world[a]
    if b >= 0:
        pose_b = q[b]
    if world < 0 and b >= 0:
        world = body_world[b]
    if carried == 0:
        prev.keys[c] = key
        prev.indices[c] = index
    prev.valid[c] = valid
    prev.pressured[c] = pressured
    if pressured != 0:
        prev.pressure[c] = pressure
    force = wp.vec3(friction[0], friction[1], friction[2])
    if a >= 0:
        normal = wp.transform_vector(wp.transform_inverse(pose_a), normal)
        force = wp.transform_vector(wp.transform_inverse(pose_a), force)
    stored.normal = normal
    stored.impulse = force
    stored.spin = friction[3]
    prev.stored[c] = stored
    if fixed == 0:
        prev.body_b[c] = b
        prev.owner[c] = owner
    # The solver maps the default, unpartitioned world (-1) to world zero.
    previous_world[c] = wp.max(world, 0)
    # _place reads pose increments only through valid stored anchors, so only
    # their bodies need the input pose.
    if a >= 0:
        previous_q[a] = pose_a
    if b >= 0:
        previous_q[b] = pose_b


@wp.kernel(enable_backward=False)
def _invalidate_geometry_history(prev: _PatchFrame, bodies: wp.array[int], shapes: wp.array[int]):
    """Discard material points whose supporting geometry changed."""
    c = wp.tid()
    prev.pressured[c] = 0
    if prev.valid[c] == 0:
        return
    changed = bool(False)
    stored = prev.stored[c]
    if stored.shape_a >= 0:
        changed = shapes[stored.shape_a] != 0
    if stored.shape_b >= 0:
        changed = changed or shapes[stored.shape_b] != 0
    if stored.body_a >= 0:
        changed = changed or bodies[stored.body_a] != 0
    if prev.body_b[c] >= 0:
        changed = changed or bodies[prev.body_b[c]] != 0
    if changed:
        prev.valid[c] = 0


_BUILD_FIELDS = frozenset(
    (
        "regions",
        "region_stop",
        "carrier",
        "center",
        "radius",
        "support_gap_limit",
        "normal_word",
        "source",
        "eligible",
        "foot",
        "history",
        "claim",
        "proposal",
    )
)
"""Patch frame fields only a build reads: the stored frame (:attr:`_FrictionPatchState.previous`) holds none."""
_STORED_FIELDS = frozenset(("centres", "used"))
"""Patch frame fields only the stored frame holds: a build's scratch over the stored contacts, and which of them a
region took."""
_ANCHOR_FIELDS = frozenset(
    (
        "normal",
        "displacement",
        "anchor_a",
        "anchor_b",
        "surface_a",
        "surface_b",
        "twist",
        "mu",
        "body_a",
        "shape_a",
        "shape_b",
    )
)
"""Patch frame fields the stored frame holds in one record a slot (:class:`StoredAnchor`, its ``stored`` field)."""


class _FrictionPatchState:
    """Own preallocated patch frames; never read device counters on the host.

    The device decides whether a build keeps its frame, eager and captured builds
    alike. :func:`_build` records the contact frame the slots then hold, and
    :func:`_prepare` keeps that frame's keys and writes any other's. A frame is
    the stream's ``Contacts.contact_generation``, which every collision pass,
    :meth:`newton.Contacts.clear` and a coupled entry's contact filter advance,
    the live count, and the contact stream, a token of the generation counter
    array that is never reused (see :meth:`stream_token`). Contacts without a
    generation make a new frame every build, and :meth:`forget_frame` makes the
    next build's frame new.

    A frame's contacts are the collision pipeline's, in its order: by body pair,
    then by contact key (:meth:`.ContactSorter.sort_full`), so a body pair's
    contacts, and each of its regions' members, lie together, and every kernel
    of the frame reads a contact at its index. A kept frame keeps its first
    build's record of each contact (its bodies, normal, friction and support
    gap) and reads its points anew, so a writer that changes a contact's
    shapes or normal, or the contacts' order, under one generation and count
    must advance the generation or call :meth:`forget_frame`.

    A kept frame whose last build the stored frame holds (a store followed that
    build: ``fresh``) is held: its build carries the regions the frame's first
    build made and placed, and moves their anchors with their bodies (see the
    module docstring). A kept frame without that store is built as a new one
    is, its keys kept. A reset (:meth:`reset`) drops the stored anchors and
    centres of pressure of its worlds and forgets the frame, so the next build
    makes the regions anew and takes only the history the reset kept.
    """

    def __init__(self, model, capacity, *, pool=None, region_normals=True):
        self.view = FrictionPatches()
        # Without a free body no contact holds a region normal: the view's carriers stay empty, so no kernel writes or
        # reads one (region_normal).
        self.view.carrier = wp.empty(0, dtype=wp.int32, device=model.device)
        device = model.device
        if pool is None:
            pool = ContactPool(device=device, rows=capacity)
        self.pool = pool
        self._rows_used = None
        self.capacity = pool.ready
        self.device = device
        # The pair keys' stride (contact_sort.contact_pair_key).
        self.key_stride = pair_key_stride(model.body_count, model.shape_body.shape[0])
        self.body_world = model.body_world
        # Each body's code in a pair key: the worlds' bodies first (contact_sort.body_pair_codes).
        world = model.body_world.numpy() if model.body_count else np.zeros(0, dtype=np.int32)
        self.body_code = wp.array(body_pair_codes(world), dtype=int, device=device)
        self.body_radius = wp.zeros(model.body_count, dtype=float, device=device)
        # The contact frame the current slots hold, as (generation, live count,
        # contact stream); the sentinel generation makes the next build's frame
        # new. _build records it and _prepare compares it.
        self.built_frame = wp.full(3, GENERATION_SENTINEL, dtype=wp.int64, device=device)
        # The generation of contacts without one, which no record matches.
        self._no_generation = wp.full(1, GENERATION_SENTINEL, dtype=wp.int32, device=device)
        self._stream_tokens = weakref.WeakKeyDictionary()
        self._next_stream_token = itertools.count(1)
        # Per-contact slots hold the contact pool's ready rows and grow with it.
        self.current = _PatchFrame()
        self.previous = _PatchFrame()
        self._view_rows = pool.rows(
            (
                ContactField("next_contact", wp.int32, -1),
                ContactField("impulse", wp.vec3),
                *((ContactField("carrier", wp.int32, -1),) if region_normals else ()),
            ),
            on_rows=self._on_view_rows,
        )
        # The records a slot: the row pass's friction (the view's) and the stored anchor (the stored frame's).
        self._record_rows = pool.rows(
            (ContactField("record", FrictionRecord), ContactField("stored", StoredAnchor)),
            on_rows=self._on_record_rows,
        )
        # Per chunk of _LIST_CHUNK positions, the regions of one contact and of several that start in it.
        self._chunk_rows = pool.rows((ContactField("chunks", wp.vec2i),), on_rows=self._on_chunk_rows)
        self._current_rows = pool.rows(self._frame_fields(), on_rows=self._on_current_rows)
        self._previous_rows = pool.rows(
            (*self._frame_fields(stored=True), ContactField("previous_world", wp.int32, -1)),
            on_rows=self._on_previous_rows,
        )
        self.update_geometry(model)
        self.previous_q = wp.zeros(model.body_count, dtype=wp.transform, device=device)
        # Live contact counts on the device. The finish epilogue alone writes the
        # stored frame's count and _build the last built frame's; _prepare
        # publishes the slots this frame visits and its live count. No launch
        # reads a count it writes, so blocks never race on them.
        self.stored = wp.zeros(1, dtype=int, device=device)
        self.built = wp.zeros(1, dtype=int, device=device)
        # The regions of the frame, listed in current.regions, those of one contact from its front and the others
        # from its back below the live count (their two counts): a build that makes them fills the list _prepare
        # emptied, and a held frame's builds carry them.
        self.regions = wp.zeros(2, dtype=int, device=device)
        # Whether a finish followed the last build: the stored frame then holds that build (or the finish moves the
        # frame on: finish's ``moves``), and a build of the same contact frame is held. _finish_frame sets it and a
        # build clears it.
        self.fresh = wp.zeros(1, dtype=int, device=device)
        self.extent = wp.zeros(_PLACE_EXTENT + 1, dtype=int, device=device)

    def _on_view_rows(self, rows):
        rows.publish(self.view)

    def _on_record_rows(self, rows):
        self.view.record, self.previous.stored = rows.views["record"], rows.views["stored"]

    def _on_chunk_rows(self, rows):
        self.chunks = rows.views["chunks"]

    def _on_current_rows(self, rows):
        rows.publish(self.current)
        self.current.stored = wp.empty(0, dtype=StoredAnchor, device=self.device)

    def _on_previous_rows(self, rows):
        for field in rows.fields:
            if field.name != "previous_world":
                setattr(self.previous, field.name, rows.views[field.name])
        self.previous_world = rows.views["previous_world"]
        # The last rows to grow: the slots' grids follow the new capacity.
        self._set_capacity(rows.rows)

    def _set_capacity(self, capacity):
        """Hold the slots' capacity: the rows eager grids follow."""
        self.capacity = capacity
        self.build_block_dim = _BUILD_BLOCK_DIM
        self._grids(capacity)

    def _grids(self, rows):
        """Size the grids for ``rows`` slots, the ready rows or the bound of a capture whose launches bind; every
        launch strides over its device count, so a grid only has to fill the device."""
        blocks = self.device.sm_count if self.device.is_cuda else 1
        self.threads = max(1, min(rows, _LIGHT_BLOCKS_PER_SM * blocks * _BLOCK_THREADS))
        # The prepares' threads, whole warps: their warps count and list a chunk of positions each.
        self.warp_threads = -(-self.threads // _BUILD_BLOCK_DIM) * _BUILD_BLOCK_DIM
        self.build_threads = max(1, min(rows, _BUILD_BLOCKS_PER_SM * blocks * _BLOCK_THREADS))
        return self

    def update_geometry(self, model):
        """Refresh scales and retire affected history after explicit geometry edits."""
        geometry = {
            name: getattr(model, name).numpy().copy()
            for name in (
                "shape_body",
                "shape_transform",
                "shape_scale",
                "shape_type",
                "shape_source_ptr",
                "shape_margin",
                "shape_is_solid",
            )
        }
        # A body's radius bounds its shapes: the largest collision radius plus
        # offset from the body origin, zero for a body without shapes.
        shape_body = geometry["shape_body"]
        offset = geometry["shape_transform"][:, None, :3]
        # matmul takes each offset's dot product with BLAS, as np.linalg.norm does,
        # so the extents match per-shape norms bit for bit.
        extent = model.shape_collision_radius.numpy() + np.sqrt(np.matmul(offset, offset.swapaxes(1, 2))).reshape(-1)
        # Only a positive extent raises a radius from zero; NaN never does.
        reaching = (shape_body >= 0) & (extent > 0.0)
        radii = np.zeros(model.body_count, dtype=np.float32)
        np.maximum.at(radii, shape_body[reaching], extent[reaching])
        self.body_radius.assign(radii)
        if hasattr(self, "_geometry"):
            changed = np.zeros(len(geometry["shape_body"]), dtype=bool)
            for name, values in geometry.items():
                difference = values != self._geometry[name]
                if difference.ndim > 1:
                    difference = np.any(difference, axis=tuple(range(1, difference.ndim)))
                changed |= difference
            if np.any(changed):
                # An anchor may have crossed a convex seam since it was created.
                # Invalidate the affected body's history, including other carrier
                # shapes, while keeping unrelated bodies and static shapes intact.
                bodies = np.zeros(model.body_count, dtype=np.int32)
                for shape_body in (self._geometry["shape_body"], geometry["shape_body"]):
                    affected = shape_body[changed]
                    bodies[affected[affected >= 0]] = 1
                wp.launch(
                    _invalidate_geometry_history,
                    dim=self.capacity,
                    inputs=[
                        self.previous,
                        wp.array(bodies, dtype=int, device=model.device),
                        wp.array(changed, dtype=int, device=model.device),
                    ],
                    device=model.device,
                )
        self._geometry = geometry
        # Pair keys follow the shapes' bodies.
        self.forget_frame()

    def held_regions(self) -> wp.array:
        """The regions the last build carried: zero where it made the frame's regions anew (one word on the device,
        :func:`_publish_extent`)."""
        return self.extent[_CARRY_EXTENT : _CARRY_EXTENT + 1]

    def frame_of(self, contacts) -> tuple[wp.array, int]:
        """The words that name ``contacts``' frame (:func:`frame_kept`): its generation counter (a sentinel word where it
        has none, which no record matches) and the token of its contact stream, which also identifies it across graphs
        captured with other Contacts instances."""
        generation = getattr(contacts, "contact_generation", None)
        if generation is None:
            generation = self._no_generation
        return generation, self.stream_token(generation)

    def kept_frame(self) -> wp.array:
        """Whether the last build kept the frame of the build before it (one word on the device, :func:`_prepare`)."""
        return self.extent[_KEPT_EXTENT : _KEPT_EXTENT + 1]

    def frame_words(self) -> wp.array:
        """Whether the last build kept the frame of the build before it and whether it held the frame's regions (two
        words on the device, :func:`_prepare`)."""
        return self.extent[_KEPT_EXTENT : _HELD_EXTENT + 1]

    def forget_frame(self):
        """Make the next build write its keys and make its regions, as it does for a new contact frame: the record
        names no frame."""
        self.built_frame.fill_(GENERATION_SENTINEL)

    def stream_token(self, generation):
        """Return the token that names the contact stream whose generation counter is ``generation``.

        A token is never reused, unlike the address of a freed counter, which the
        allocator can hand to the next ``Contacts``: a stream allocated in its place
        is a new stream. Graphs bake the token of the stream they were captured with.
        """
        token = self._stream_tokens.get(generation)
        if token is None:
            token = self._stream_tokens[generation] = next(self._next_stream_token)
        return token

    @staticmethod
    def _frame_fields(stored=False):
        """Return the per-slot fields of a patch frame, or of the stored frame with ``stored``.

        Every slot starts as the empty record _prepare writes: the sentinel key,
        its own index, and no owner or source. Bounded launches never revisit
        slots that still hold it. The stored frame keeps what the next
        build reads (_build_pair, _seed_contact; _store_contact writes it): one
        key and index a slot, none of the fields only
        a build reads (:data:`_BUILD_FIELDS`), and the build's scratch over the
        stored contacts (:data:`_STORED_FIELDS`).
        """
        fields = [
            ContactField("keys", wp.int64, 0x7FFFFFFFFFFFFFFF),
            ContactField("indices", wp.int32, None),
            ContactField("mu", wp.vec2),
            ContactField("foot", wp.vec2),
            ContactField("history", wp.vec3i),
            ContactField("claim", wp.vec2i),
            ContactField("proposal", wp.vec4),
            ContactField("radius", wp.float32),
            ContactField("support_gap_limit", wp.float32),
            ContactField("twist", wp.float32),
        ]
        fields += [
            ContactField(name, wp.vec3)
            for name in (
                "center",
                "normal",
                "displacement",
                "anchor_a",
                "anchor_b",
                "surface_a",
                "surface_b",
                "pressure",
            )
        ]
        fields += [
            ContactField(name, wp.int32, -1 if name in ("owner", "source") else 0)
            for name in (
                "body_a",
                "body_b",
                "shape_a",
                "shape_b",
                "normal_word",
                "owner",
                "valid",
                "source",
                "eligible",
                "members",
                "regions",
                "region_stop",
                "carrier",
                "pressured",
            )
        ]
        if stored:
            fields = [field for field in fields if field.name not in _BUILD_FIELDS | _ANCHOR_FIELDS]
            fields += [ContactField("centres", wp.vec3), ContactField("used", wp.int32)]
        return fields

    def build(
        self,
        model,
        state,
        contacts,
        *,
        body_to_articulation=None,
        is_free_rigid=None,
        contact_gap_gate=0.0,
        same_articulation_gap_gate=0.0,
        articulation_pair_gap_gate=0.0,
        friction_gap=float("inf"),
        row_turn=np.pi,
        tracking=None,
        held=False,
    ):
        """Build the current patch frame from ``contacts``, in the collision pipeline's order (see
        :class:`_FrictionPatchState`); ``tracking`` is each shape's tracking word (``None`` where no shape tracks);
        ``row_turn`` [rad] the turn a held contact's normal holds within (``contact_row_turn``,
        :func:`_rebase_contact`; by default any: held whole).
        ``held``: a later substep of one collision pass, whose frame the last substep's finish moved to this
        substep's poses (:meth:`finish`): it builds nothing, and opens only the substep's own updater, so the
        substep's bound launches follow it rather than the collision substep's (it follows the moved frame's words:
        the move runs on the build's stream)."""
        if held:
            self.pool.begin_updates()
            return
        bodies = 0 if state.body_q is None else state.body_q.shape[0]
        if pair_key_stride(bodies, model.shape_body.shape[0]) != self.key_stride:
            raise ValueError(
                "Friction patch pair keys were sized for another model: "
                f"{bodies} body poses and {model.shape_body.shape[0]} shapes"
            )
        self._grids(self.pool.launch_rows())
        source = getattr(contacts, "_rigid_contact_pool", None)
        self._rows_used = source.rows_used if source is self.pool else None
        gates = {
            "body_to_articulation": body_to_articulation,
            "is_free_rigid": is_free_rigid,
            "contact_gap_gate": contact_gap_gate,
            "same_articulation_gap_gate": same_articulation_gap_gate,
            "articulation_pair_gap_gate": articulation_pair_gap_gate,
            "friction_gap": friction_gap,
            "row_turn": row_turn,
            "tracking": tracking,
        }
        # What the finish of a substep before the step's last moves the frame with (:meth:`finish`).
        self._built_from = (model, contacts, gates)
        self._launch_prepare(self._prepare_inputs(model, state, contacts, **gates), contacts, self.previous_q)
        self.pool.begin_updates()
        self._launch_build(model, state, *self.frame_of(contacts))

    def _launch_prepare(self, inputs, contacts, previous_q):
        """Prepare the slots, a pass over every slot an earlier frame used: a build's, from the stored poses
        (``previous_q``), or a moved frame's (:meth:`finish`), from the poses its substep started from.

        The pass visits the live slots and those of the stored and the last built
        frame, all among the rows the contact stream ever used (``rows_used``,
        when the slots share the stream's pool). It publishes the live count and
        the build's work (:func:`_publish_extent`); in a capture whose launches
        bind, the launches after a build's follow them through a new updater.
        """
        used = self._rows_used if self._rows_used is not None else self.pool.ready_rows
        self.pool.launch(
            _prepare,
            self.warp_threads,
            inputs=[*inputs, *self.frame_of(contacts), self.built_frame, self.fresh, self.view, previous_q],
            outputs=[self.extent, self.regions],
            extent=used,
            clamp=True,
        )

    def _launch_build(self, model, state, generation, stream):
        """Build the regions of the prepared, sorted slots and record their frame: ``generation``'s, of ``stream``.
        A new frame's are made (:func:`_build`) and listed in the frame's order (:func:`_count_regions`,
        :func:`_list_regions`), then every frame's placed (:func:`_place`); each launch follows its work's extent."""
        self._launch_new_frame(model, generation, stream)
        # The placement's steps: the first over every frame's regions, the others over a new frame's only.
        for step, work in ((0, _PLACE_EXTENT), (1, _BUILD_EXTENT), (2, _BUILD_EXTENT)):
            self.pool.launch(
                _place,
                self.build_threads,
                inputs=[
                    self.extent,
                    state.body_q,
                    self.previous_q,
                    model.shape_transform,
                    model.shape_collision_radius,
                    self.build_threads,
                    self.current,
                    self.previous,
                    self.view,
                    self.regions,
                    step,
                ],
                outputs=[self.fresh],
                extent=self.extent[work : work + 1],
                clamp=True,
                block_dim=self.build_block_dim,
            )

    def _launch_new_frame(self, model, generation, stream):
        """A new frame's regions (:func:`_build`), counted and listed in the frame's order."""
        self.pool.launch(
            _build,
            self.build_threads,
            inputs=[
                self.extent,
                self.stored,
                model.shape_transform,
                model.shape_collision_radius,
                self.build_threads,
                self.current,
                self.previous,
                self.view,
                generation,
                stream,
            ],
            outputs=[self.built, self.built_frame],
            # Any frame's slots to visit but a held one's, not the live ones: thread 0 publishes the live count, also
            # when it drops to zero.
            extent=self.extent[_BUILD_EXTENT : _BUILD_EXTENT + 1],
            clamp=True,
            block_dim=self.build_block_dim,
        )
        # A new frame's regions in the frame's order, a warp a chunk of positions: their launches follow the build's
        # work, as the build's own, so a held frame, which keeps its build's list, runs neither.
        self.pool.launch(
            _count_regions,
            self.warp_threads,
            inputs=[self.extent, self.warp_threads, self.current],
            outputs=[self.chunks],
            extent=self.extent[_BUILD_EXTENT : _BUILD_EXTENT + 1],
            clamp=True,
        )
        self.pool.launch(
            _list_regions,
            self.warp_threads,
            inputs=[self.extent, self.warp_threads, self.current, self.chunks],
            outputs=[self.regions],
            extent=self.extent[_BUILD_EXTENT : _BUILD_EXTENT + 1],
            clamp=True,
        )

    def _prepare_inputs(
        self,
        model,
        state,
        contacts,
        *,
        body_to_articulation=None,
        is_free_rigid=None,
        contact_gap_gate=0.0,
        same_articulation_gap_gate=0.0,
        articulation_pair_gap_gate=0.0,
        friction_gap=float("inf"),
        row_turn=np.pi,
        tracking=None,
    ):
        """Return the inputs of :func:`_prepare` that ``contacts`` and :meth:`build`'s gates give."""
        inputs = _PatchContacts()
        inputs.shape0, inputs.shape1 = contacts.rigid_contact_shape0, contacts.rigid_contact_shape1
        inputs.point0, inputs.point1 = contacts.rigid_contact_point0, contacts.rigid_contact_point1
        inputs.normal, inputs.normal_surface = contacts.rigid_contact_normal, contacts.rigid_contact_normal_surface
        inputs.margin0, inputs.margin1 = contacts.rigid_contact_margin0, contacts.rigid_contact_margin1
        inputs.shape_body, inputs.shape_mu, inputs.shape_gap = (
            model.shape_body,
            model.shape_material_mu,
            model.shape_gap,
        )
        inputs.body_radius, inputs.body_code, inputs.q = self.body_radius, self.body_code, state.body_q
        inputs.body_to_articulation, inputs.is_free_rigid = body_to_articulation, is_free_rigid
        inputs.contact_gap_gate = contact_gap_gate
        inputs.same_articulation_gap_gate = same_articulation_gap_gate
        inputs.articulation_pair_gap_gate = articulation_pair_gap_gate
        inputs.friction_gap = friction_gap
        inputs.row_turn_cosine = float(np.cos(row_turn))
        inputs.key_stride = self.key_stride
        inputs.tracking = tracking
        return [
            contacts.rigid_contact_count,
            inputs,
            self.stored,
            self.built,
            self.warp_threads,
            self.current,
        ]

    def link(self, world, slot, path, slots_needed, routes):
        """Link the normal rows of each patch and share its Coulomb budget on the enabled routes."""
        self._grids(self.pool.launch_rows())
        self.pool.launch(
            link_patch_routes,
            self.threads,
            inputs=[self.extent, self.view, world, slot, path, slots_needed, routes, self.threads],
            extent=self.extent[1:2],
            clamp=True,
        )

    def finish(
        self, state_in, state_out, com, world, slot, path, slots_needed, routes, dt, surface_velocity=None, moves=False
    ):
        """Place the next anchors at the solved centres of pressure and release sliding anchors on the enabled routes,
        then store the frame. ``surface_velocity`` is the contacts' (``rigid_contact_surface_velocity``), ``None``
        where no surface moves: an anchor's stuck pair is its surfaces', which slide past their bodies there.

        ``moves``: the next substep holds the built frame (a substep before its step's last): the finish stores only
        a new frame's slots (no build reads a held frame's store before the step's last substep stores it), then the
        frame moves to the next substep's poses, ``state_out``'s, from ``state_in``'s (which the store would have
        kept), as that substep's build would have moved it (:func:`_prepare`'s held branch)."""
        self._finish(
            state_in.body_q,
            state_out.body_q,
            state_out.body_qd,
            com,
            world,
            slot,
            path,
            slots_needed,
            routes,
            dt,
            surface_velocity,
            moves,
        )
        if moves:
            model, contacts, gates = self._built_from
            self._launch_prepare(self._prepare_inputs(model, state_out, contacts, **gates), contacts, state_in.body_q)

    def _finish(
        self, q, q_out, qd_out, com, world, slot, path, slots_needed, routes, dt, surface_velocity=None, moves=False
    ):
        self._grids(self.pool.launch_rows())
        # A thread a slot this frame visits.
        self.pool.launch(
            _finish_frame,
            self.threads,
            inputs=[
                self.extent,
                q,
                q_out,
                qd_out,
                com,
                world,
                slot,
                path,
                slots_needed,
                routes,
                self.view,
                dt,
                self.threads,
                self.current,
                surface_velocity,
                self.body_world,
                self.previous,
                self.previous_world,
                self.previous_q,
                int(moves),
            ],
            outputs=[self.stored, self.fresh],
            extent=self.extent[0:1],
            clamp=True,
        )

    def reset(self, world_mask):
        """Drop the stored anchors of the masked worlds (all worlds without a mask) and forget the frame: a held frame's
        anchors are its own, which its next build would move on, so that build makes the regions anew."""
        self.forget_frame()
        self._grids(self.pool.launch_rows())
        self.pool.launch(
            _reset_history,
            self.threads,
            inputs=[
                world_mask,
                self.stored,
                self.threads,
                self.previous_world,
                self.previous.valid,
                self.previous.pressured,
            ],
            extent=self.stored,
            clamp=True,
        )


@wp.func
def patch_normal_load(parents: wp.array2d[int], impulses: wp.array2d[float], world: int, first: int):
    """Sum a region's live normal impulses; -1 terminates ordinary point contacts.

    A contact row's parent field links the next normal in its region (a circular
    list). Friction rows still point to their adjacent normal row. Other row
    families retain their original parent semantics. The Warp form of the native
    ``RING_LOAD`` (:mod:`.device_preludes`): the same order, the same hop guard.
    """
    load = impulses[world, first]
    row = parents[world, first]
    hop = int(0)
    while row >= 0 and row != first and hop < parents.shape[1]:
        load += impulses[world, row]
        row = parents[world, row]
        hop += 1
    return load


@wp.struct
class _PatchRoutes:
    """Row arrays of the contact routes that hold patch rows; ``enabled`` gates each route. ``acts``: each world's acts
    word (:data:`.placement.WORLD_ACTS`; empty: every world's rows hold their solution)."""

    enabled: wp.vec3i
    parents0: wp.array2d[int]
    parents1: wp.array2d[int]
    parents2: wp.array2d[int]
    mu0: wp.array2d[float]
    mu1: wp.array2d[float]
    mu2: wp.array2d[float]
    impulses0: wp.array2d[float]
    impulses1: wp.array2d[float]
    impulses2: wp.array2d[float]
    first0: wp.array[int]
    first1: wp.array[int]
    first2: wp.array[int]
    acts: wp.array[int]


def patch_routes(rows):
    """Pack ``(route, parents, mu, impulses, first)`` rows into one launch argument.

    Routes absent from ``rows`` stay disabled, and no launch reads their arrays.
    """
    routes = _PatchRoutes()
    enabled = [0, 0, 0]
    for route, parents, mu, impulses, first in rows:
        enabled[route] = 1
        setattr(routes, f"parents{route}", parents)
        setattr(routes, f"mu{route}", mu)
        setattr(routes, f"impulses{route}", impulses)
        setattr(routes, f"first{route}", first)
    routes.enabled = wp.vec3i(*enabled)
    return routes


@wp.func
def _contact_route(routes: _PatchRoutes, slot: wp.array[int], path: wp.array[int], c: int):
    """Return the enabled route that holds contact ``c``'s rows, or -1 without rows."""
    route = int(-1)
    if routes.enabled[0] + routes.enabled[1] + routes.enabled[2] > 0 and slot[c] >= 0:
        route = path[c]
        if route < 0 or route > 2 or routes.enabled[route] == 0:
            route = -1
    return route


@wp.func
def _route_first(routes: _PatchRoutes, route: int):
    if route == 1:
        return routes.first1
    if route == 2:
        return routes.first2
    return routes.first0


@wp.func
def _route_parents(routes: _PatchRoutes, route: int):
    if route == 1:
        return routes.parents1
    if route == 2:
        return routes.parents2
    return routes.parents0


@wp.func
def _route_mu(routes: _PatchRoutes, route: int):
    if route == 1:
        return routes.mu1
    if route == 2:
        return routes.mu2
    return routes.mu0


@wp.func
def _route_impulses(routes: _PatchRoutes, route: int):
    if route == 1:
        return routes.impulses1
    if route == 2:
        return routes.impulses2
    return routes.impulses0


@wp.func
def ring_parent(
    patches: FrictionPatches, world: wp.array[int], slot: wp.array[int], path: wp.array[int], c: int, route: int
) -> int:
    """Contact ``c``'s normal row's parent in its region's ring: the row of the ring's next member with rows on
    ``route`` in ``c``'s world, ``c``'s own row where no other member has one, -1 without a patch (the row is its own
    ring's). Every slot is reserved before (the allocation), so the writer of a normal row forms its parent with its
    kind (:func:`.row_build.write_contact_row`).

    A region has one anchor, so its friction rows' coefficients are whole: the pooled normal load of the ring bounds
    them once.
    """
    row = patches.next_contact[c]
    if row < 0:
        return -1
    next_slot = slot[c]
    while row != c:
        if slot[row] >= 0 and path[row] == route and world[row] == world[c]:
            next_slot = slot[row]
            break
        row = patches.next_contact[row]
    return next_slot


@wp.func
def _link_contact(
    c: int,
    patches: FrictionPatches,
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    route: int,
    parents: wp.array2d[int],
    first: wp.array[int],
):
    """Link contact ``c``'s normal row into its region's ring (:func:`ring_parent`)."""
    parents[first[world[c]], slot[c]] = ring_parent(patches, world, slot, path, c, route)


@wp.kernel(enable_backward=False)
def link_patch_routes(
    extent: wp.array[int],
    patches: FrictionPatches,
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    routes: _PatchRoutes,
    threads: int,
):
    """Link the rows of every enabled route in one launch over the live contacts.

    A contact writes only its own rows, on the route that holds them, so this
    matches one launch per route.
    """
    thread = wp.tid()
    for c in range(thread, extent[1], threads):
        route = _contact_route(routes, slot, path, c)
        if route >= 0:
            parents = _route_parents(routes, route)
            first = _route_first(routes, route)
            _link_contact(c, patches, world, slot, path, route, parents, first)


@wp.func
def _point_velocity(
    q: wp.array[wp.transform], qd: wp.array[wp.spatial_vector], com: wp.array[wp.vec3], body: int, anchor: wp.vec3
):
    velocity = wp.vec3(0.0)
    if body >= 0:
        velocity = point_velocity(qd[body], wp.transform_vector(q[body], anchor - com[body]))
    return velocity


@wp.func
def _surface_slip(surface_velocity: wp.array[wp.vec3], frame: _PatchFrame, c: int) -> wp.vec3:
    """Contact ``c``'s surfaces' own relative velocity in its frame's order, side b's surface less side a's: the
    pipeline's ``u1 - u0`` (side a its shape0's), negated where the frame flips the pair; zero where none moves."""
    if surface_velocity.shape[0] == 0:
        return wp.vec3(0.0)
    if (frame.normal_word[c] & 1) != 0:
        return -surface_velocity[c]
    return surface_velocity[c]


@wp.func
def _surface_travel(c: int, frame: _PatchFrame, q: wp.array[wp.transform], slip: wp.vec3, dt: float):
    """Move anchor ``c``'s displacement by its surfaces' travel over the step: the stuck pair is the surfaces', which
    slide past their bodies at ``slip`` (side b's less side a's), so the bodies' pose increments, which the next build
    adds, overcount the pair's a-less-b motion by ``slip dt``. The displacement is stored in body a's frame at the build's pose ``q``."""
    travel = slip * dt
    a = frame.body_a[c]
    if a >= 0:
        travel = wp.transform_vector(wp.transform_inverse(q[a]), travel)
    frame.displacement[c] = frame.displacement[c] - travel


@wp.func
def _finish_contact(
    c: int,
    frame: _PatchFrame,
    patches: FrictionPatches,
    q: wp.array[wp.transform],
    q_out: wp.array[wp.transform],
    qd_out: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    parents: wp.array2d[int],
    mu: wp.array2d[float],
    impulses: wp.array2d[float],
    dt: float,
    first: wp.array[int],
    slip: wp.vec3,
):
    """Record the region's centre of pressure and release saturated anchors with tangential motion: the surfaces'
    relative motion, the bodies' less the surfaces' own ``slip`` (:func:`_surface_slip`). Return the region's
    friction impulse, which its anchor stores (:func:`_store_contact`): the force on body a in world coordinates and
    the spin row's impulse (zero without friction rows).

    The tolerance is relative to geometry and timestep. Merely resting at the
    Coulomb limit does not prove sliding, so it must not erase static history.
    """
    w = first[world[c]]
    s = slot[c]
    load = patch_normal_load(parents, impulses, w, s)
    if load <= 0.0:
        # A speculative region cannot accumulate a spring while unsupported
        # and apply that error when it later lands (common on curved meshes).
        frame.valid[c] = 0
        return wp.vec4(0.0)
    if slots_needed[c] < 3:
        # Friction was filtered, but its normal rows still prove support.
        return wp.vec4(0.0)
    n = frame.normal[c]
    t0, t1 = contact_tangent_basis(n)
    if (frame.normal_word[c] & 1) != 0:
        t0, t1 = contact_tangent_basis(-n)
    tangent = impulses[w, s + 1] * t0 + impulses[w, s + 2] * t1
    if (frame.normal_word[c] & 1) != 0:
        tangent = -tangent
    a = frame.body_a[c]
    b = frame.body_b[c]
    # The moment of the normal impulses is determinate even where they are not: the ring's centre of pressure, where
    # the next build places the anchor.
    moment = wp.vec3(0.0)
    moment_load = float(0.0)
    member = c
    hop = int(0)
    while hop < parents.shape[1]:
        if slot[member] >= 0 and path[member] == path[c] and world[member] == world[c]:
            weight = wp.max(impulses[w, slot[member]], 0.0)
            moment += weight * frame.center[member]
            moment_load += weight
        member = patches.next_contact[member]
        hop += 1
        if member == c or member < 0:
            break
    if moment_load > 0.0:
        frame.pressure[c] = _local_point(q, a, moment / moment_load)
        frame.pressured[c] = 1
    radius = wp.max(mu[w, s + 1] * load, 0.0)
    speed = (
        _point_velocity(q_out, qd_out, com, a, frame.anchor_a[c])
        - _point_velocity(q_out, qd_out, com, b, frame.anchor_b[c])
        - slip
    )
    # Check opposing motion to distinguish slipping from impending slip. The anchor saturates on the ball of the pair
    # and the spin row, not on the pair's disk; tangential slip releases it, and opposing spin its twist alone.
    spin = float(0.0)
    spin_impulse = float(0.0)
    if slots_needed[c] > 3:
        spin_impulse = impulses[w, s + 3]
        if mu[w, s + 3] > 0.0:
            spin = spin_impulse / mu[w, s + 3]
    tangent_load = float(0.0)
    if mu[w, s + 1] > 0.0:
        tangent_load = wp.length(tangent) / mu[w, s + 1]
    used = wp.sqrt(tangent_load * tangent_load + spin * spin)
    if radius > 0.0 and used >= (1.0 - 1.0e-5) * load:
        if wp.dot(speed, tangent) < -wp.length(tangent) * (1.0e-5 * frame.radius[c] / dt):
            frame.valid[c] = 0
        if spin != 0.0:
            rate = float(0.0)
            if a >= 0:
                rate += wp.dot(wp.spatial_bottom(qd_out[a]), frame.normal[c])
            if b >= 0:
                rate -= wp.dot(wp.spatial_bottom(qd_out[b]), frame.normal[c])
            if rate * spin < 0.0:
                # The spin slips: the twist at the step's end is zero. The next build adds this step's turn from the
                # stored pose, so the stored twist cancels it, as a released anchor carries no slip.
                frame.twist[c] = _pose_twist(q_out, q, b, frame.normal[c]) - _pose_twist(q_out, q, a, frame.normal[c])
    return wp.vec4(tangent[0], tangent[1], tangent[2], spin_impulse)


@wp.kernel(enable_backward=False)
def _finish_frame(
    extent: wp.array[int],
    q: wp.array[wp.transform],
    q_out: wp.array[wp.transform],
    qd_out: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3],
    world: wp.array[int],
    slot: wp.array[int],
    path: wp.array[int],
    slots_needed: wp.array[int],
    routes: _PatchRoutes,
    patches: FrictionPatches,
    dt: float,
    threads: int,
    frame: _PatchFrame,
    surface_velocity: wp.array[wp.vec3],
    body_world: wp.array[int],
    prev: _PatchFrame,
    previous_world: wp.array[int],
    previous_q: wp.array[wp.transform],
    moves: int,
    stored: wp.array[int],
    fresh: wp.array[int],
):
    """Finish each live anchor on its route, then store every slot this frame visits (:func:`_store_contact`), a thread
    a slot: where the frame then ``moves`` to the next substep (:meth:`_FrictionPatchState.finish`), a new frame's only. Only a region's carrier holds an anchor (``frame.valid``: its build sets it on the carrier alone), and
    finishing writes only the carrier's own validity, centre of pressure, twist and displacement: a slot that holds an
    anchor is finished by its own thread before it is stored, and no other slot's record is written here before its
    store. Thread 0 publishes the stored count and that the stored frame now holds the last build, which this launch
    never reads.

    Where the contacts' surfaces move (``surface_velocity``, empty where none does), an anchor's stuck pair is the
    surfaces': its slip is measured against their motion, and every anchor that holds its history carries the step's
    surface travel in its displacement (:func:`_surface_travel`), on any route.

    Finishing reads other contacts only through the row arrays and its region's ring, which no store writes, so the
    slots finish and store in any order. A contact on its route in a world none of whose rows can act (the routes'
    ``acts`` word: the sweeps left its rows unwritten at zero) releases its anchor, as its zero load does on the
    complete path. Other anchors without rows (capacity rejection, or a disabled route) keep their history.
    """
    thread = wp.tid()
    if thread == 0:
        stored[0] = extent[1]
        fresh[0] = 1
    carried = extent[_CARRY_EXTENT]
    finishing = routes.enabled[0] + routes.enabled[1] + routes.enabled[2] != 0
    for c in range(thread, extent[0], threads):
        friction = wp.vec4(0.0)
        if finishing and frame.valid[c] != 0:
            slip = _surface_slip(surface_velocity, frame, c)
            route = _contact_route(routes, slot, path, c)
            if route >= 0 and routes.acts.shape[0] > 0 and routes.acts[world[c]] == 0:
                frame.valid[c] = 0
            elif route >= 0:
                parents = _route_parents(routes, route)
                mu = _route_mu(routes, route)
                impulses = _route_impulses(routes, route)
                friction = _finish_contact(
                    c,
                    frame,
                    patches,
                    q,
                    q_out,
                    qd_out,
                    com,
                    world,
                    slot,
                    path,
                    slots_needed,
                    parents,
                    mu,
                    impulses,
                    dt,
                    _route_first(routes, route),
                    slip,
                )
            if frame.valid[c] != 0 and surface_velocity.shape[0] > 0:
                _surface_travel(c, frame, q, slip, dt)
        if moves == 0 or carried == 0:
            _store_contact(c, carried, q, body_world, frame, prev, previous_world, previous_q, friction)


@wp.kernel(enable_backward=False)
def _reset_history(
    world_mask: wp.array[wp.bool],
    stored: wp.array[int],
    threads: int,
    prev_world: wp.array[int],
    prev_valid: wp.array[int],
    prev_pressured: wp.array[int],
):
    """Drop the stored anchors of reset worlds (all worlds for an empty mask).

    Slots from the stored count on hold no anchor.
    """
    thread = wp.tid()
    for c in range(thread, stored[0], threads):
        if world_mask:
            w = prev_world[c]
            if w >= 0 and w < world_mask.shape[0] and not world_mask[w]:
                continue
        prev_valid[c] = 0
        prev_pressured[c] = 0
