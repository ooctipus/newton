# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The free bodies' regions as the sweep's units: a closed body's sweeps in one go, a lane a body.

A free body is *closed* when every region on it is against a partner that cannot move and no dense row touches it:
nothing but its own regions reads or writes its velocity, so its configured sweeps are an independent chain and run
in one go, a lane a body (:func:`sweep_closed_bodies`), which is the exact Gauss-Seidel order. The lane holds the
wrench its regions have put on the body about its origin and the twist that wrench gives (the body's inverse
inertia, :func:`.region_laws.frame_response`'s input); a region is visited by the one visit
(:func:`.region_laws.region_visit`).

The lanes of a warp take two kinds of step together:

- *scan*: the body's regions in their order. A region that holds a wrench and whose body's twist has the bits its
  last settled visit left is passed (the pass rule, in its exact form: a stamp against a version the lane raises
  whenever a visit changes a bit of the twist). A region that holds nothing is opened only if one of its candidates
  closes at the body's twist: its frame and closing bound are read, and where the bound cannot rule a closing out
  (:func:`.region_laws.stays_open`, exact) its candidates' records; nothing is written. A scan step's reads are issued
  together.
- *solve*: every lane that found a live region visits it now.

A lane leaves the sweeps when every region has been seen at the twist as it is: after a sweep in which no visit
changed a bit and no region slid, or on reaching again the last region whose visit changed one (both give the bits of
running every configured sweep: every later visit would be passed or idle).

A region that cannot act is *left out* (:data:`REGION_LEFT`, :func:`region_left`): no candidate of it closes at the
predictor, none of its contacts carried a load from the last substep, and it is no block's. Each is tested once a
sweep, as a region that holds nothing is (its closing bound, then the closing test). A closed body's lane reaches each
of its regions once a sweep, so its scan tests a left-out region in place, as any region that holds nothing. The
general sweep's region phase passes it, and the world's lanes test it at the sweep's end at the twist the sweep leaves
(:func:`.sweep_routes.region_verify`): one that closes joins the next sweep, at most one sweep after the sweep of every
region would have opened it, within the budget every route runs (one that closes after the last sweep waits for the
next step, as a row that closes after its last visit does).
"""

import dataclasses
import warnings
from textwrap import dedent, indent

import numpy as np
import warp as wp

from ...core import memory
from ...core.contact_pool import (
    ROW_QUANTUM,
    ContactField,
    ContactRows,
    _grow_rows,
    capturing,
    device_row_limit,
    grown_rows,
    sized_rows,
)
from ...core.execution import Work, shape
from ...core.ordered_reserve import OrderedTiles, ordered_scan, ordered_tile
from ...exceptions import NewtonWarning
from ...geometry.flags import ShapeFlags
from .contact_input import ContactFrame, ContactInput, contact_frame
from .device_preludes import (
    CPU_MATH,
    CPU_WORDS,
    LANE_WORDS,
    device_branches,
    dual_native,
    lane_any,
    lane_ballot,
    lane_below,
    lane_count,
    lane_first,
    lane_group,
    lane_index,
    lane_read,
    lane_scan,
    lane_stride,
    lane_sum,
    lane_sync,
)
from .factor.walk import FREE_BODY_WALK, WALK_COORDINATE, WalkTrees, leave_columns, walk_down_prelude
from .field_group import SolverArrays
from .friction_patches import PatchRowLaw, patch_friction_location
from .projection_laws import friction_ball_metric
from .region_laws import (
    REGION_SLIDE,
    VISIT_LINE,
    candidate_closes,
    candidate_row,
    frame_response,
    frame_twist,
    frame_wrench,
    idle_bound,
    region_visit,
    reread,
    stays_open,
    stick_terms,
)
from .row_build import contact_gap_rate, member_contact_row, member_row_law
from .row_kernels import RowBias, row_bias_words
from .row_laws import ROW_CONTACT, ROW_TORSION, contact_restitution_rhs
from .row_metadata import rhs_soft
from .row_records import DenseRows, row_sides
from .sweep_levels import level_pass
from .tree_scan import indent_text

REGION_IDLE = wp.constant(-2)
"""A region's state: it holds nothing."""
REGION_LOOSE = wp.constant(-1)
"""A region's state: it holds a wrench and its last visit did not settle it (it slid). A state of zero or more is the
lane's version at the region's last settled visit."""
REGION_LEFT = wp.constant(-3)
"""A region's state: it holds nothing and cannot act at the predictor (:func:`region_left`); the general sweep's region
phase passes it and tests it at each sweep's end (:func:`.sweep_routes.region_verify`), a closed body's scan as any
region that holds nothing."""

FRICTION_ROWS = wp.constant(3)
"""The bits of a region's kind that hold its friction unit's rows (0, 2 or 3)."""
KIND_SPRINGS = wp.constant(4)
# The lanes that share a warp's regions' candidates in the fill (fill_regions).
_FILL_LANES = wp.constant(32)
FILL_LINE = 128
"""The fill's register line (:func:`fill_regions`): four blocks of 128 a multiprocessor, 16 warps, where its unbounded
code (149 registers) kept one block of 256, 8 warps, and left two fifths of the register file idle. Measured alone on
NIST's replay at 8,192 worlds (every word equal): the RTX PRO 6000 299 -> 258 us a call, the GB300 305 -> 236; a line
of 112 or less spills on the PRO (104: 289 us)."""
_FILL_SHAPE = shape(
    Work(0, lanes=int(_FILL_LANES), block=128, registers=FILL_LINE), memory.built_for(memory.REFERENCE_ARCH)
)
CLOSED_WARP = wp.constant(32)
"""A closed body whose regions outnumber a warp's lanes takes a warp (:func:`sweep_closed_bodies`): its scan tests a
warp's width of regions at once. The rest take a thread each."""
_CLOSED_SHAPE_WORK = Work(0, lanes=1, block=32, registers=VISIT_LINE, persistent=True)
_CLOSED_SHAPE = shape(_CLOSED_SHAPE_WORK, memory.built_for(memory.REFERENCE_ARCH))
"""The closed bodies' sweeps' launch (:func:`sweep_closed_bodies`): at the visit's register line
(:data:`.region_laws.VISIT_LINE`), a warp a block, so a block takes a twelfth of a multiprocessor (the unbounded kernel's
blocks of 256 each held a whole one): the bodies' warps spread over every multiprocessor and start beside any other
launch's warps."""
# The lanes that list a world's blocks and levels together (form_blocks, level_regions): a world's serial passes over
# its regions taken a stride at a time.
_WORLD_LANES = wp.constant(32)
# Their block: two worlds' lane groups, so a frame's worlds spread over every multiprocessor (a thread a world filled 32
# blocks of 256).
_WORLD_BLOCK = 64
"""The bit of a region's kind that says a candidate of it is compliant."""
KIND_SECOND = wp.constant(8)
"""The bit of a region's kind that says its listed body is the pair's second (its twist enters with a minus)."""
KIND_BLOCK = wp.constant(16)
"""The bit of a region's kind that says it stands for its pair's block (:func:`form_blocks`): its visit is the pair's."""
KIND_MEMBER = wp.constant(32)
"""The bit of a region's kind that says it is visited by its pair's block, not on its own."""
BLOCK_SHIFT = wp.constant(8)
"""A block region's kind holds its block's place among its world's blocks from this bit on."""
PAIR_BLOCKS = wp.constant(2)
PAIR_SIDE = wp.constant(16)
"""The free bodies a world holds at most to form pair blocks (:func:`form_blocks`'s table of 16 x 16 cells): a world of
more takes none."""
"""Blocks a world holds at most (its table's slots); a group past them keeps its regions."""
STAGE_UNIT = wp.constant(44)
"""Words of a block member's staged record (:func:`stage_blocks`): its unit's whitened rows (18), right-hand sides
(3), ``mu``, ``mu_t``, rows (1), the cone law's block or metric (9 + 3), its candidates' count, its friction (state,
3) and its first candidate, three spare (words 24, 38, 43)."""
STAGE_CAND = wp.constant(12)
"""Words of a block candidate's staged record: its whitened row (6), right-hand side, compliance, impulse (state),
three spare. A block's members' records come first (``STAGE_UNIT`` words each), then its candidates'."""

_BIG = wp.constant(1 << 30)

BLOCK_CLOSING = 6
"""A group of regions (a pair of movable bodies, or a body against immovable partners) whose regions closing at the
predictor outnumber this, its relative coordinates, over-determines them: with every candidate compliant it is one
block (:func:`form_blocks`)."""

_THREAD_CAP = 1 << 20
"""Lanes of the kernels that stride over the contacts or the regions, at most."""


@wp.func
def twist_differs(v: wp.vec3, w: wp.vec3, v_old: wp.vec3, w_old: wp.vec3) -> bool:
    """Whether a bit of the twist changed."""
    return (
        v[0] != v_old[0]
        or v[1] != v_old[1]
        or v[2] != v_old[2]
        or w[0] != w_old[0]
        or w[1] != w_old[1]
        or w[2] != w_old[2]
    )


@wp.func
def region_closes(sn: wp.vec3, cand: wp.array[wp.vec4], cand_floor: wp.array[float], c0: int, c1: int) -> bool:
    """Whether a candidate of ``cand[c0:c1]`` closes at the region's velocity ``sn``: its residual below minus its
    floor, the rounding of its right-hand side ``cand_floor`` included (:func:`.region_laws.candidate_closes`), four
    loads a step."""
    closes = int(0)
    i = c0
    while i < c1:
        for k in range(4):
            at = wp.min(i + k, c1 - 1)
            if candidate_closes(cand[at], sn, cand_floor[at]):
                closes = 1
        i += 4
    return closes == 1


@wp.func
def region_left(
    kind: int,
    c0: int,
    c1: int,
    cand: wp.array[wp.vec4],
    cand_floor: wp.array[float],
    cand_contact: wp.array[int],
    anchored: wp.array[int],
    anchor_source: wp.array[int],
) -> bool:
    """Whether a region whose candidates are ``cand[c0:c1]`` (their contacts ``cand_contact``) and kind ``kind`` is
    left out of the sweeps until their end: no candidate closes at the predictor (its right-hand side, the residual
    there, is not below minus its floor: :func:`region_closes`), none of its contacts carried a load from the last
    substep (an
    anchor placed this build from a stored one, ``anchored`` and ``anchor_source`` of the patch frame: the finish keeps
    only a loaded region's anchor), and it is no block's (:func:`form_blocks`' marks)."""
    if (kind & (KIND_BLOCK | KIND_MEMBER)) != 0:
        return False
    if region_closes(wp.vec3(0.0, 0.0, 0.0), cand, cand_floor, c0, c1):
        return False
    for k in range(c0, c1):
        c = cand_contact[k]
        if anchored[c] != 0 and anchor_source[c] >= 0:
            return False
    return True


@wp.func
def publish_region(
    cand: wp.array[wp.vec4],
    cand_row: wp.array[int],
    c0: int,
    c1: int,
    velocity: wp.vec3,
    old: wp.vec3i,
    new: wp.vec3i,
    multipliers: wp.vec3,
    springs: bool,
    impulses: wp.array[float],
):
    """A region's candidates' impulses into their rows: the rigid set's multipliers (zero for a row that left it), and
    under ``springs`` every compliant candidate's ``max(0, -(a . velocity + b)) / eps``."""
    for k in range(3):
        if old[k] >= 0:
            impulses[cand_row[old[k]]] = 0.0
    for k in range(3):
        if new[k] >= 0:
            impulses[cand_row[new[k]]] = multipliers[k]
    if springs:
        for i in range(c0, c1):
            record = cand[i]
            if record[3] != 0.0:
                a = candidate_row(record)
                closing = wp.min(wp.dot(a, velocity) + record[2], 0.0)
                impulses[cand_row[i]] = -closing / record[3]


@wp.func
def closed_body(
    lane: int,
    b: int,
    member: int,
    group: int,
    body_regions: wp.array[wp.vec2i],
    body_inertia: wp.array2d[wp.mat33],
    body_basis: wp.array2d[wp.spatial_vector],
    reg_frame: wp.array[wp.mat33],
    reg_arm: wp.array[wp.vec3],
    reg_cand: wp.array[wp.vec2i],
    reg_law: wp.array[wp.vec2],
    reg_bf: wp.array[wp.vec3],
    reg_kind: wp.array[int],
    reg_row: wp.array[int],
    reg_wnn: wp.array[wp.mat33],
    reg_wnf: wp.array[wp.mat33],
    reg_wff: wp.array[wp.mat33],
    reg_ball_values: wp.array[wp.vec3],
    reg_ball_vectors: wp.array[wp.mat33],
    reg_ginv: wp.array[wp.mat33],
    reg_k: wp.array[wp.mat33],
    reg_lk: wp.array[wp.mat33],
    reg_lw: wp.array[wp.mat33],
    cand: wp.array[wp.vec4],
    cand_floor: wp.array[float],
    cand_row: wp.array[int],
    sweeps: int,
    cfm: float,
    reg_wrench: wp.array[wp.vec3],
    reg_phi: wp.array[wp.vec3],
    reg_set: wp.array[wp.vec3i],
    reg_spring: wp.array[wp.vec3],
    reg_state: wp.array[int],
    reg_bound: wp.array[wp.vec2],
    impulses: wp.array[float],
    lane_change: wp.array[wp.spatial_vector],
):
    """The sweeps of the closed free body ``b``, list place ``lane`` (:func:`sweep_closed_bodies`), by a group of
    ``group`` threads, this one its ``member``: the group scans ``group`` regions at once and every thread visits the
    first live one alike; its first thread stores."""
    span = body_regions[b]
    r0 = span[0]
    r1 = span[1]
    force = wp.vec3(0.0, 0.0, 0.0)
    torque = wp.vec3(0.0, 0.0, 0.0)
    v = wp.vec3(0.0, 0.0, 0.0)
    w = wp.vec3(0.0, 0.0, 0.0)
    version = int(0)
    quiet_at = int(r1)
    quiet_sweep = int(0)
    done = int(0)
    for sweep in range(sweeps):
        version_before = version
        sliding = int(0)
        # The sweep after the last visit that changed the twist ends where that visit was.
        limit = int(r1)
        if sweep == quiet_sweep + 1:
            limit = quiet_at
        g = r0
        while g < limit:
            # Scan: the first live region from g on, the group's regions g, g + 1, ... tested at once at the twist (a
            # test reads the twist and its region only, so each finds what the scan in order would). A step's reads
            # are issued together (none waits on another).
            found = int(_BIG)
            while g < limit and found == _BIG:
                at_g = g + member
                live = int(0)
                if at_g < limit:
                    state = reg_state[at_g]
                    frame = reg_frame[at_g]
                    arm = reg_arm[at_g]
                    kind = reg_kind[at_g]
                    span_c = reg_cand[at_g]
                    bound = reg_bound[at_g]
                    if state != version:
                        if state >= REGION_LOOSE:
                            live = 1
                        else:
                            # A region that holds nothing is opened only if a candidate closes at the body's twist;
                            # its closing bound passes it without the candidates' reads where none can (stays_open,
                            # exact).
                            at = v + wp.cross(w, arm)
                            sn = wp.vec3(wp.dot(frame[0], at), wp.dot(frame[1], w), wp.dot(frame[2], w))
                            if (kind & KIND_SECOND) != 0:
                                sn = -sn
                            if not stays_open(sn, bound):
                                if region_closes(sn, cand, cand_floor, span_c[0], span_c[1]):
                                    live = 1
                votes = lane_ballot(live != 0, group)
                if votes != wp.uint32(0):
                    found = g + lane_first(votes, group)
                else:
                    g += group
            if found == _BIG:
                if limit < r1:
                    done = 1
                break
            # Solve: every thread of the group, and every lane of the warp that found a live region, is here
            # together. The region's terms and the body's inertia are read where they are used
            # (region_laws.reread), not held across the visit.
            g = found + 1
            frame = reg_frame[found]
            arm = reg_arm[found]
            law = reg_law[found]
            kind = reg_kind[found]
            span_c = reg_cand[found]
            c0 = span_c[0]
            c1 = span_c[1]
            sign = float(1.0)
            if (kind & KIND_SECOND) != 0:
                sign = -1.0
            sn, sf = frame_twist(v, w, arm, frame[0], frame[1], frame[2])
            set_old = reg_set[found]
            wrench, phi, i0, i1, i2, multipliers, spring, velocity, outcome, _steps = region_visit(
                sn * sign,
                sf * sign,
                found,
                reg_wnn,
                reg_wnf,
                reg_wff,
                cfm,
                reg_bf[found],
                law[0],
                law[1],
                kind & FRICTION_ROWS,
                reg_ball_values,
                reg_ball_vectors,
                reg_ginv,
                reg_k,
                reg_lk,
                reg_lw,
                cand,
                cand_floor,
                c0,
                c1,
                reg_wrench[found],
                reg_phi[found],
                set_old[0],
                set_old[1],
                set_old[2],
                reg_spring[found],
            )
            again = reread(found)
            frame = reg_frame[again]
            kind = reg_kind[again]
            sign = float(1.0)
            if (kind & KIND_SECOND) != 0:
                sign = -1.0
            push, turn = frame_wrench(
                wrench - reg_wrench[again], phi - reg_phi[again], reg_arm[again], frame[0], frame[1], frame[2]
            )
            force += push * sign
            torque += turn * sign
            body = reread(b)
            Avw = body_inertia[body, 1]
            v_new = body_inertia[body, 0] * force + Avw * torque
            w_new = wp.transpose(Avw) * force + body_inertia[body, 2] * torque
            set_new = wp.vec3i(i0, i1, i2)
            span_c = reg_cand[again]
            set_held = reg_set[again]
            # The group's threads read alike and computed the same bits; its first stores them, after every read.
            lane_sync(group)
            if member == 0:
                publish_region(
                    cand,
                    cand_row,
                    span_c[0],
                    span_c[1],
                    velocity,
                    set_held,
                    set_new,
                    multipliers,
                    (kind & KIND_SPRINGS) != 0,
                    impulses,
                )
                row = reg_row[found]
                if row >= 0:
                    impulses[row] = phi[0]
                    impulses[row + 1] = phi[1]
                    if (kind & FRICTION_ROWS) == 3:
                        impulses[row + 2] = phi[2]
                reg_wrench[found] = wrench
                reg_phi[found] = phi
                reg_set[found] = set_new
                reg_spring[found] = spring
            if twist_differs(v_new, w_new, v, w):
                version += 1
                quiet_at = found
                quiet_sweep = sweep
                limit = r1
            v = v_new
            w = w_new
            state = int(REGION_IDLE)
            if outcome == REGION_SLIDE:
                state = REGION_LOOSE
                sliding = 1
                quiet_at = r1
                quiet_sweep = sweep
                limit = r1
            elif wrench[0] > 0.0:
                state = version
            if member == 0:
                reg_state[found] = state
            # The stores are seen by the group's next scan.
            lane_sync(group)
        if done == 1 or (version == version_before and sliding == 0):
            break
    # The body's change in walk coordinates: its wrench through its basis.
    if member == 0:
        change = (
            body_basis[b, 0] * force[0]
            + body_basis[b, 1] * force[1]
            + body_basis[b, 2] * force[2]
            + body_basis[b, 3] * torque[0]
            + body_basis[b, 4] * torque[1]
            + body_basis[b, 5] * torque[2]
        )
        lane_change[lane] = change


@wp.kernel(enable_backward=False, launch_bounds=_CLOSED_SHAPE.bounds, module="unique")
def sweep_closed_bodies(
    stride: int,
    cursor: wp.array[int],
    lanes: wp.array[int],
    body_regions: wp.array[wp.vec2i],
    body_inertia: wp.array2d[wp.mat33],
    body_basis: wp.array2d[wp.spatial_vector],
    reg_frame: wp.array[wp.mat33],
    reg_arm: wp.array[wp.vec3],
    reg_cand: wp.array[wp.vec2i],
    reg_law: wp.array[wp.vec2],
    reg_bf: wp.array[wp.vec3],
    reg_kind: wp.array[int],
    reg_row: wp.array[int],
    reg_wnn: wp.array[wp.mat33],
    reg_wnf: wp.array[wp.mat33],
    reg_wff: wp.array[wp.mat33],
    reg_ball_values: wp.array[wp.vec3],
    reg_ball_vectors: wp.array[wp.mat33],
    reg_ginv: wp.array[wp.mat33],
    reg_k: wp.array[wp.mat33],
    reg_lk: wp.array[wp.mat33],
    reg_lw: wp.array[wp.mat33],
    cand: wp.array[wp.vec4],
    cand_floor: wp.array[float],
    cand_row: wp.array[int],
    sweeps: int,
    cfm: float,
    reg_wrench: wp.array[wp.vec3],
    reg_phi: wp.array[wp.vec3],
    reg_set: wp.array[wp.vec3i],
    reg_spring: wp.array[wp.vec3],
    reg_state: wp.array[int],
    reg_bound: wp.array[wp.vec2],
    impulses: wp.array[float],
    lane_change: wp.array[wp.spatial_vector],
):
    """The closed bodies' sweeps (the module's statement) over the list ``lanes``: the bodies whose regions outnumber
    a warp's lanes (:data:`CLOSED_WARP`; ``cursor[4]`` of them, listed from the list's end) a warp each, then the others
    (``cursor[2]``, from its start) a thread each, at the grid's ``stride``; place ``k`` holds the free body
    ``lanes[k]``, whose regions are ``body_regions`` of the region stream (``reg_*``, their candidates ``cand``). A
    warp scans its body's regions a warp's width at a time (on the CPU, where a thread runs a group, one at a time).

    A region's frame is ``reg_frame`` (rows ``n``, ``t0``, ``t1``) at ``reg_arm`` from the body's origin; its law
    ``reg_law`` (``mu``, ``mu_t``) and its friction rows' right-hand sides ``reg_bf``; its
    kind ``reg_kind`` (:data:`FRICTION_ROWS`, :data:`KIND_SPRINGS`, :data:`KIND_SECOND`); ``reg_row`` its friction
    rows' first impulse row (-1: none) and ``cand_row`` each candidate's. The body writes the regions' state, their
    impulses, and its change in walk coordinates (``lane_change[k]``, through the body's basis), which
    :func:`add_closed_changes` adds to the walk's ``du`` once the other sweeps are done."""
    width = lane_stride(CLOSED_WARP)
    heavy = cursor[4]
    item = wp.tid()
    while item < width * heavy + cursor[2]:
        lane = item - width * heavy
        member = int(0)
        group = int(1)
        if lane < 0:
            lane = lanes.shape[0] - 1 - item / width
            member = item % width
            group = width
        closed_body(
            lane,
            lanes[lane],
            member,
            group,
            body_regions,
            body_inertia,
            body_basis,
            reg_frame,
            reg_arm,
            reg_cand,
            reg_law,
            reg_bf,
            reg_kind,
            reg_row,
            reg_wnn,
            reg_wnf,
            reg_wff,
            reg_ball_values,
            reg_ball_vectors,
            reg_ginv,
            reg_k,
            reg_lk,
            reg_lw,
            cand,
            cand_floor,
            cand_row,
            sweeps,
            cfm,
            reg_wrench,
            reg_phi,
            reg_set,
            reg_spring,
            reg_state,
            reg_bound,
            impulses,
            lane_change,
        )
        item += stride


@wp.kernel(enable_backward=False, module="unique")
def add_closed_changes(
    cursor: wp.array[int],
    lanes: wp.array[int],
    body_dof: wp.array[int],
    lane_change: wp.array[wp.spatial_vector],
    du: wp.array[float],
):
    """The closed bodies' changes (:func:`sweep_closed_bodies`'s ``lane_change``) into the walk's ``du``, a thread a
    listed body (``cursor[2]`` from the list's start, ``cursor[4]`` from its end). The other sweeps add zero at a closed
    body's coordinates (a world's sweep adds its whole span), so the sum is the change itself in either order."""
    tid = wp.tid()
    light = cursor[2]
    if tid >= light + cursor[4]:
        return
    lane = tid
    if tid >= light:
        lane = lanes.shape[0] - 1 - (tid - light)
    change = lane_change[lane]
    dof = body_dof[lanes[lane]]
    for k in range(6):
        du[dof + k] += change[k]


# ---------------------------------------------------------------------------------------------------------------------
# A free body's basis: its twist per unit of walk coordinates
# ---------------------------------------------------------------------------------------------------------------------

LEAVE_GROUP = 3
"""The columns of a free body's leave (:func:`free_body_leaves`) walked together, a pass over its records each."""

_LEAVES = dual_native(
    f"""
    const int d0 = walk.dof_start.data[art];
    const float* data = walk.data.data + (size_t)d0 * {WALK_COORDINATE};
    wp::spatial_matrix out;
{indent_text(leave_columns(FREE_BODY_WALK, LEAVE_GROUP), 4)}
    return out;
""",
    preludes=(walk_down_prelude((FREE_BODY_WALK,), ahead=0),),
)


@wp.func_native(_LEAVES)
def free_body_leaves(walk: WalkTrees, art: int) -> wp.spatial_matrix:
    """The leave of the free body ``art`` (a one-body tree, :data:`.factor.walk.FREE_BODY_WALK`) of each unit walk
    coordinate ``m``: row ``m`` its six joint velocities, column ``m`` of ``P^T L^-T``. The walk's own steps, the
    columns :data:`LEAVE_GROUP` a pass over the body's records (:func:`.factor.walk.leave_columns`)."""
    ...


@wp.kernel(enable_backward=False, module="unique")
def free_body_basis(
    free_art: wp.array[int],
    walk: WalkTrees,
    motion: wp.array[wp.spatial_vector],
    dof_start: wp.array[int],
    v_hat: wp.array[float],
    body_basis: wp.array2d[wp.spatial_vector],
    body_inertia: wp.array2d[wp.mat33],
    body_twist: wp.array[wp.spatial_vector],
):
    """Each free body's basis: the twist about its origin (linear part first) a unit of each of its six walk
    coordinates gives, ``T = S P^T L^-T`` (its motion columns ``S`` at the step's poses, the held factor's leave),
    stored by twist component (``body_basis[f, j] . u`` is component ``j``); its inverse inertia about its origin
    ``T T^T`` as three blocks (``vv``, ``vw``, ``ww``); and its predicted twist ``S v_hat``.

    A wrench about the body's origin enters the walk's coordinates through the same basis (``u = T^T wrench``), which
    is the whitened row ``L^-1 P J^T`` of that wrench: a region's rows need no walk of their own."""
    f = wp.tid()
    art = free_art[f]
    first = dof_start[art]
    T = wp.spatial_matrix()
    predicted = wp.spatial_vector()
    lefts = free_body_leaves(walk, art)
    for m in range(6):
        left = lefts[m]
        column = wp.spatial_vector()
        for k in range(6):
            column += motion[first + k] * left[k]
        for j in range(6):
            T[j, m] = column[j]
        predicted += motion[first + m] * v_hat[first + m]
    for j in range(6):
        body_basis[f, j] = wp.spatial_vector(T[j, 0], T[j, 1], T[j, 2], T[j, 3], T[j, 4], T[j, 5])
    A = T * wp.transpose(T)
    body_inertia[f, 0] = wp.mat33(A[0, 0], A[0, 1], A[0, 2], A[1, 0], A[1, 1], A[1, 2], A[2, 0], A[2, 1], A[2, 2])
    body_inertia[f, 1] = wp.mat33(A[0, 3], A[0, 4], A[0, 5], A[1, 3], A[1, 4], A[1, 5], A[2, 3], A[2, 4], A[2, 5])
    body_inertia[f, 2] = wp.mat33(A[3, 3], A[3, 4], A[3, 5], A[4, 3], A[4, 4], A[4, 5], A[5, 3], A[5, 4], A[5, 5])
    body_twist[f] = predicted


# ---------------------------------------------------------------------------------------------------------------------
# The regions of a step: each world's rings listed as the sweeps read them
# ---------------------------------------------------------------------------------------------------------------------


@wp.func
def ring_head(parent: wp.array2d[int], line: int, row: int, limit: int) -> int:
    """The size of the ring of normal rows that ``row`` heads (it is the ring's lowest row), 0 where it is not the
    head."""
    size = int(1)
    j = parent[line, row]
    while j >= 0 and j != row and size < limit:
        if j < row:
            return 0
        size += 1
        j = parent[line, j]
    return size


@wp.kernel(enable_backward=False, module="unique")
def begin_listing(
    held: wp.array[int],
    relist: wp.array[int],
    body_seen: wp.array[wp.spatial_vector],
    body_version: wp.array[int],
    body_touch: wp.array[int],
):
    """Each free body at rest in the sweeps' coordinates (its version zero) and untouched, before a step's regions are
    listed; and whether the step lists them anew (``relist[0]``): where the patch builder made the contact frame's
    regions anew (``held``, the regions its build carried: zero) or the last listing did not fit (``relist[1]``).
    The checks (:func:`check_contacts`, :func:`check_bodies`) may still ask for a new listing."""
    f = wp.tid()
    if f == 0:
        relist[0] = int(held[0] == 0 or relist[1] == 0)
    if f < body_seen.shape[0]:
        body_seen[f] = wp.spatial_vector()
        body_version[f] = 0
        body_touch[f] = 0


@wp.kernel(enable_backward=False, module="unique")
def check_contacts(
    data: ContactInput,
    threads: int,
    art_free: wp.array[int],
    listed: wp.array[int],
    body_touch: wp.array[int],
    relist: wp.array[int],
):
    """Each contact against the listing it holds, ``threads`` lanes striding over them: a dense contact touches the
    free bodies it has (``body_touch``); a contact the free bodies' rows hold, its first side a free body, is a
    candidate of the frame's regions. A candidate the listing does not hold, or a listed one the step does not admit,
    asks for a new listing (``relist[0]``)."""
    for c in range(wp.tid(), data.count[0], threads):
        candidate = int(0)
        slot = data.slot[c]
        if slot >= 0:
            if data.path[c] == 0:
                for side in range(2):
                    art = data.art0[c]
                    if side == 1:
                        art = data.art1[c]
                    if art >= 0:
                        f = art_free[art]
                        if f >= 0:
                            body_touch[f] = 1
            elif data.path[c] == 1:
                if row_sides(data.art0[c], data.art1[c], data.response_dofs)[0] >= 0:
                    candidate = 1
        if candidate != listed[c]:
            relist[0] = 1


@wp.kernel(enable_backward=False, module="unique")
def check_bodies(
    body_pair: wp.array[int],
    body_open: wp.array[int],
    body_touch: wp.array[int],
    relist: wp.array[int],
):
    """Each free body's marks: a dense row touches it (``body_touch``, :func:`check_contacts`); with a region between
    two movable bodies on it (``body_pair``, the listing's) it is open. A body whose mark is not the listing's asks for
    a new listing (``relist[0]``)."""
    f = wp.tid()
    if int(body_touch[f] != 0 or body_pair[f] != 0) != body_open[f]:
        relist[0] = 1


@wp.kernel(enable_backward=False, module="unique")
def clear_layout(
    relist: wp.array[int],
    cursor: wp.array[int],
    blk_words: wp.array[int],
    body_count: wp.array2d[int],
    body_regions: wp.array[wp.vec2i],
    body_pair: wp.array[int],
):
    """Where the step lists its regions anew: the stream empty and each free body without a region."""
    if relist[0] == 0:
        return
    f = wp.tid()
    if f < 5:
        cursor[f] = 0
    if f == 0:
        blk_words[0] = 0
    if f < body_pair.shape[0]:
        for k in range(3):
            body_count[f, k] = 0
        body_regions[f] = wp.vec2i(0, 0)
        body_pair[f] = 0


@wp.kernel(enable_backward=False, module="unique")
def mark_regions(
    relist: wp.array[int],
    data: ContactInput,
    rows: DenseRows,
    mf_max: int,
    threads: int,
    art_free: wp.array[int],
    head_size: wp.array[int],
    listed: wp.array[int],
    body_pair: wp.array[int],
    body_count: wp.array2d[int],
):
    """Where the step lists its regions anew, each contact with free rows, ``threads`` lanes striding over them: a
    contact between two movable bodies marks both (``body_pair``); a contact whose normal row heads its ring (the
    ring's lowest row, :func:`ring_head`) is a region's head: it takes the ring's size (``head_size``, 0 on every
    other contact) and counts a region and its candidates on its first body (``body_count``). No contact is listed
    yet (``listed``: :func:`order_regions` lists the candidates)."""
    if relist[0] == 0:
        return
    for c in range(wp.tid(), data.count[0], threads):
        head_size[c] = 0
        listed[c] = 0
        slot = data.slot[c]
        if slot < 0 or data.path[c] != 1:
            continue
        sides = row_sides(data.art0[c], data.art1[c], data.response_dofs)
        if sides[0] < 0:
            continue
        f = art_free[sides[0]]
        if sides[1] >= 0:
            body_pair[f] = 1
            body_pair[art_free[sides[1]]] = 1
        size = ring_head(rows.row_parent, rows.first[data.world[c]], slot, mf_max)
        if size > 0:
            head_size[c] = size
            wp.atomic_add(body_count, f, 0, 1)
            wp.atomic_add(body_count, f, 1, size)


@wp.kernel(enable_backward=False, module="unique")
def place_bodies(
    relist: wp.array[int],
    world_free_start: wp.array[int],
    world_free: wp.array[int],
    body_touch: wp.array[int],
    body_pair: wp.array[int],
    capacity: wp.array[int],
    body_count: wp.array2d[int],
    group: int,
    cursor: wp.array[int],
    body_open: wp.array[int],
    body_regions: wp.array[wp.vec2i],
    body_cand: wp.array[int],
    lanes: wp.array[int],
    world_regions: wp.array[wp.vec2i],
):
    """Where the step lists its regions anew, a world's bodies placed in the regions' stream, a group of ``group`` lanes
    a world (:attr:`Regions.place_lanes`; one thread on the CPU) striding over its free bodies (it reads their counts
    only), each body's places the group's scans over the bodies before it.

    A free body is *open* when a dense row (``body_touch``, :func:`check_bodies`) or a region between
    two movable bodies (``body_pair``, :func:`mark_regions`) touches it, else *closed*. The stream holds the world's
    closed bodies' regions body by body, each such body a place of ``lanes`` (from the list's start, counted in
    ``cursor[2]``; one whose regions outnumber a warp's lanes, :data:`CLOSED_WARP`, from its end, in ``cursor[4]``), then
    its open
    bodies' (``world_regions``): each body takes its regions' places (``body_regions``) and its candidates' first
    (``body_cand``). The places are taken from ``cursor`` as worlds arrive, and the ``lanes`` as bodies arrive: they
    decide no result. A world whose regions do not fit the stream (``capacity``: the contact pool's ready rows) sets
    ``cursor[3]``, and the step then lists no region in any world (:func:`publish_listing`)."""
    if relist[0] == 0:
        return
    stride = lane_stride(group)
    lane = lane_index(group)
    world = wp.tid() // stride
    if lane == 0:
        world_regions[world] = wp.vec2i(0, 0)
    f_begin = world_free_start[world]
    f_end = world_free_start[world + 1]
    regions = int(0)
    candidates = int(0)
    for base in range(f_begin, f_end, stride):
        k = base + lane
        count = int(0)
        held = int(0)
        if k < f_end:
            f = world_free[k]
            body_open[f] = int(body_touch[f] != 0 or body_pair[f] != 0)
            count = body_count[f, 0]
            held = body_count[f, 1]
        regions += lane_sum(count, group)
        candidates += lane_sum(held, group)
    if regions == 0:
        return
    region_at = int(0)
    candidate_at = int(0)
    fits = int(1)
    if lane == 0:
        region_at = wp.atomic_add(cursor, 0, regions)
        candidate_at = wp.atomic_add(cursor, 1, candidates)
        if region_at + regions > capacity[0] or candidate_at + candidates > capacity[0]:
            cursor[3] = 1
            fits = 0
    region_at = lane_read(region_at, 0, group)
    candidate_at = lane_read(candidate_at, 0, group)
    if lane_read(fits, 0, group) == 0:
        return
    # The closed bodies' regions, then the open bodies': each lane's body reads the open word its own lane wrote.
    first = region_at
    for side in range(2):
        if side == 1:
            first = region_at
        for base in range(f_begin, f_end, stride):
            k = base + lane
            f = int(-1)
            count = int(0)
            held = int(0)
            if k < f_end:
                f = world_free[k]
                if body_open[f] == side and body_count[f, 0] > 0:
                    count = body_count[f, 0]
                    held = body_count[f, 1]
            at = region_at + lane_scan(count, group)
            held_at = candidate_at + lane_scan(held, group)
            if count > 0:
                body_regions[f] = wp.vec2i(at, at + count)
                body_cand[f] = held_at
                if side == 0:
                    if count > CLOSED_WARP:
                        lanes[lanes.shape[0] - 1 - wp.atomic_add(cursor, 4, 1)] = f
                    else:
                        lanes[wp.atomic_add(cursor, 2, 1)] = f
            region_at += lane_sum(count, group)
            candidate_at += lane_sum(held, group)
    if lane == 0:
        world_regions[world] = wp.vec2i(first, region_at)


@wp.kernel(enable_backward=False, module="unique")
def place_regions(
    relist: wp.array[int],
    data: ContactInput,
    rows: DenseRows,
    pitch: int,
    threads: int,
    art_free: wp.array[int],
    head_size: wp.array[int],
    body_regions: wp.array[wp.vec2i],
    body_count: wp.array2d[int],
    reg_place: wp.array[wp.vec4i],
):
    """Each region's head into a place of its body's (:func:`place_bodies`), in the order its thread arrives
    (:func:`order_regions` orders them): its row in the store, its size, its body and its contact (``reg_place``),
    where the step lists its regions anew."""
    if relist[0] == 0:
        return
    for c in range(wp.tid(), data.count[0], threads):
        size = head_size[c]
        if size == 0:
            continue
        f = art_free[row_sides(data.art0[c], data.art1[c], data.response_dofs)[0]]
        span = body_regions[f]
        if span[1] == span[0]:
            continue
        g = span[0] + wp.atomic_add(body_count, f, 2, 1)
        reg_place[g] = wp.vec4i(rows.first[data.world[c]] * pitch + data.slot[c], size, f, c)


@wp.kernel(enable_backward=False, module="unique")
def order_regions(
    relist: wp.array[int],
    cursor: wp.array[int],
    threads: int,
    data: ContactInput,
    law: PatchRowLaw,
    body_world: wp.array[int],
    body_regions: wp.array[wp.vec2i],
    body_cand: wp.array[int],
    reg_place: wp.array[wp.vec4i],
    reg_head: wp.array[wp.vec2i],
    reg_cand: wp.array[wp.vec2i],
    reg_kind: wp.array[int],
    cand_contact: wp.array[int],
    listed: wp.array[int],
):
    """Where the step lists its regions anew, a body's regions in their order (the placed regions, ``threads`` lanes
    striding over them): a region's place is its body's first plus the count of its body's regions whose heads' rows
    come before its own (the order of the world's rows), and its candidates' places follow those regions'
    candidates. It takes its world (``reg_head``), its candidates' places (``reg_cand``), no kind yet, and its
    candidates: the members of its patch the step admits on the free bodies' rows, in the patch's order from its
    head (the ring the patch link made of their rows), each ``listed`` (``cand_contact``, which the frame's later
    steps keep: :func:`fill_regions` finds their rows)."""
    if relist[0] == 0 or cursor[3] != 0:
        return
    for g in range(wp.tid(), cursor[0], threads):
        own = reg_place[g]
        f = own[2]
        span = body_regions[f]
        rank = int(0)
        at = body_cand[f]
        for h in range(span[0], span[1]):
            other = reg_place[h]
            if other[0] < own[0]:
                rank += 1
                at += other[1]
        place = span[0] + rank
        reg_head[place] = wp.vec2i(own[0], body_world[f])
        reg_cand[place] = wp.vec2i(at, at + own[1])
        reg_kind[place] = 0
        head = own[3]
        c = head
        for k in range(own[1]):
            cand_contact[at + k] = c
            listed[c] = 1
            # The patch's next member on the head's rows (the link's rule, :func:`.friction_patches._link_contact`).
            c = law.patches.next_contact[c]
            while c >= 0 and c != head:
                if data.slot[c] >= 0 and data.path[c] == data.path[head] and data.world[c] == data.world[head]:
                    break
                c = law.patches.next_contact[c]


@wp.func
def region_terms(
    body_inertia: wp.array2d[wp.mat33],
    f0: int,
    f1: int,
    arm: wp.vec3,
    arm_b: wp.vec3,
    n: wp.vec3,
    t0: wp.vec3,
    t1: wp.vec3,
    mu: float,
    mu_t: float,
    friction: int,
    cfm: float,
):
    """A region's terms that stand for the step, as its bodies' bases do, formed once a step for every visit of both
    sweeps: the pair's response in the region's coordinates (:func:`.region_laws.frame_response`, summed over the
    bodies that move), for a unit with a spin row the cone law's metric of its regularized friction block
    (:func:`.projection_laws.friction_ball_metric`), and the stick terms (:func:`.region_laws.stick_terms`: the
    block's inverse, the stick metric and the two metrics' factors). ``(Wnn, C, G, values, vectors, Ginv, K, Lk,
    Lw)``; each is the arithmetic a visit made of the same inputs, so the visits' results keep their bits."""
    Wnn, C, G = frame_response(body_inertia[f0, 0], body_inertia[f0, 1], body_inertia[f0, 2], arm, n, t0, t1)
    if f1 >= 0:
        Wnn_b, C_b, G_b = frame_response(
            body_inertia[f1, 0], body_inertia[f1, 1], body_inertia[f1, 2], arm_b, n, t0, t1
        )
        Wnn = Wnn + Wnn_b
        C = C + C_b
        G = G + G_b
    values = wp.vec3(0.0, 0.0, 0.0)
    vectors = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    if mu_t > 0.0:
        values, vectors = friction_ball_metric(G + wp.mat33(cfm, 0.0, 0.0, 0.0, cfm, 0.0, 0.0, 0.0, cfm), mu, mu_t)
    Ginv, K, Lk, Lw = stick_terms(Wnn, C, G, friction)
    return Wnn, C, G, values, vectors, Ginv, K, Lk, Lw


@wp.func
def member_laws(rows: DenseRows, bias: RowBias, data: ContactInput, law: PatchRowLaw, frame: ContactFrame, c: int):
    """A region member's rows, contact ``c`` at its front end ``frame``, as the free bodies' rows hold them: each row's
    kind (its normal row's parent is the patch link's ring), its records by the contact law
    (:func:`.row_build.contact_row_writer`), its friction and spin rows' rhs by the row law
    (:func:`.row_kernels.row_bias_words`, no incident velocity: the region's own slips enter where the fill reads
    them). A row stores what a later kernel reads: its kind, parent, coefficient, compliance, rhs and weight; the law
    words only its rhs reads go from the writer to the rhs in place, and its normal row's, ``(phi, beta, target,
    restitution)``, are returned for its rhs at the region's incident velocity (:func:`fill_region_member`)."""
    slot = data.slot[c]
    line = rows.first[data.world[c]]
    count = int(1)
    if data.slots_needed[c] >= 3:
        count = data.slots_needed[c]
    # A step that holds its collision pass's rows and regions holds their kinds (.placement.CONTACT_PASS).
    if data.writes[0, data.world[c]] == 0:
        rows.row_type[line, slot] = ROW_CONTACT
    phi, beta, target, restitution = member_row_law(data, law, frame, c, 0)
    for row in range(1, count):
        row_phi, row_beta, row_target, row_restitution = member_contact_row(data, law, frame, c, row)
        row_bias_words(rows, bias, line, slot + row, 0.0, row_phi, row_beta, row_target, row_restitution)
    return phi, beta, target, restitution


@wp.func
def fill_region_head(
    g: int,
    rows: DenseRows,
    bias: RowBias,
    data: ContactInput,
    law: PatchRowLaw,
    mf_constraint_count: wp.array[int],
    mf_contact_rows_end: wp.array[int],
    base: wp.array[int],
    mf_max: int,
    pitch: int,
    cand_contact: wp.array[int],
    art_free: wp.array[int],
    body_twist: wp.array[wp.spatial_vector],
    body_inertia: wp.array2d[wp.mat33],
    cfm: float,
    reg_head: wp.array[wp.vec2i],
    reg_cand: wp.array[wp.vec2i],
    reg_frame: wp.array[wp.mat33],
    reg_arm: wp.array[wp.vec3],
    reg_arm_b: wp.array[wp.vec3],
    reg_body: wp.array[wp.vec2i],
    reg_law: wp.array[wp.vec2],
    reg_bf: wp.array[wp.vec3],
    reg_kind: wp.array[int],
    reg_row: wp.array[int],
    reg_wnn: wp.array[wp.mat33],
    reg_wnf: wp.array[wp.mat33],
    reg_wff: wp.array[wp.mat33],
    reg_ball_values: wp.array[wp.vec3],
    reg_ball_vectors: wp.array[wp.mat33],
    reg_ginv: wp.array[wp.mat33],
    reg_k: wp.array[wp.mat33],
    reg_lk: wp.array[wp.mat33],
    reg_lw: wp.array[wp.mat33],
    reg_wrench: wp.array[wp.vec3],
    reg_phi: wp.array[wp.vec3],
    reg_set: wp.array[wp.vec3i],
    reg_spring: wp.array[wp.vec3],
    reg_state: wp.array[int],
):
    """Region ``g`` formed from its world, its candidates' contacts and their places, all but its candidates
    (:func:`fill_region_member`) and its kind, which it returns with what its candidates read: ``(kind, c0, size, line,
    source, c, sn, point, words, rounding)``, the first candidate, the candidates, the world's row line, the slot that
    holds its frame's rows, the contact its frame is, the predictor's normal and friction slips at its friction
    location, its frame's point, its frame's normal row's law words (:func:`member_laws`) and its gap's rounding."""
    world = reg_head[g][1]
    line = rows.first[world]
    span = reg_cand[g]
    c0 = span[0]
    size = span[1] - span[0]
    # The free rows' end in the line: its free rows run from its body base.
    end = base[line] + wp.min(mf_contact_rows_end[world], wp.min(mf_constraint_count[world], mf_max))
    head = cand_contact[c0]
    r = data.slot[head]
    sides = row_sides(data.art0[head], data.art1[head], data.response_dofs)
    f0 = art_free[sides[0]]
    f1 = int(-1)
    if sides[1] >= 0:
        f1 = art_free[sides[1]]
    # The ring's carrier: the last member the allocation gave friction rows, at the rows the step gave the members.
    carrier = int(-1)
    c = head
    at = c0
    for k in range(size):
        cj = cand_contact[c0 + k]
        j = data.slot[cj]
        if j + 1 < end and data.slots_needed[cj] >= 3:
            carrier = j
            c = cj
            at = c0 + k
    source = r
    if carrier >= 0:
        source = carrier
    frame = contact_frame(data, law, c)
    word_phi, word_beta, word_target, word_restitution = member_laws(rows, bias, data, law, frame, c)
    words = wp.vec4(word_phi, word_beta, word_target, word_restitution)
    n = frame.normal
    t0 = frame.tangent0
    t1 = frame.tangent1
    arm = frame.friction_point - data.origin[sides[0]]
    arm_b = wp.vec3(0.0, 0.0, 0.0)
    # The pair's first body (the rows' positive side) is the region's first side, or its second.
    sign = float(1.0)
    if data.art0[c] != sides[0]:
        sign = -1.0
    twist = body_twist[f0]
    sn, sf = frame_twist(wp.spatial_top(twist), wp.spatial_bottom(twist), arm, n, t0, t1)
    sn = sn * sign
    sf = sf * sign
    if f1 >= 0:
        arm_b = frame.friction_point - data.origin[sides[1]]
        twist_b = body_twist[f1]
        sn_b, sf_b = frame_twist(wp.spatial_top(twist_b), wp.spatial_bottom(twist_b), arm_b, n, t0, t1)
        sn = sn - sn_b * sign
        sf = sf - sf_b * sign
    kind = int(0)
    mu = float(0.0)
    mu_t = float(0.0)
    bf = wp.vec3(0.0, 0.0, 0.0)
    friction_row = int(-1)
    if carrier >= 0:
        mu = rows.row_mu[line, carrier + 1]
        bf = wp.vec3(rows.rhs[line, carrier + 1] + sf[0], rows.rhs[line, carrier + 2] + sf[1], 0.0)
        unit_rows = int(2)
        if carrier + 3 < end:
            if rows.row_type[line, carrier + 3] == ROW_TORSION and rows.row_parent[line, carrier + 3] == carrier:
                unit_rows = 3
                mu_t = rows.row_mu[line, carrier + 3]
                bf = wp.vec3(bf[0], bf[1], rows.rhs[line, carrier + 3] + sf[2])
        if mu > 0.0:
            kind = unit_rows
            friction_row = line * pitch + carrier + 1
    if sign < 0.0:
        kind = kind | KIND_SECOND
    # A block's marks are the frame's (:func:`form_blocks`).
    kind = kind | (reg_kind[g] & ~(FRICTION_ROWS | KIND_SPRINGS | KIND_SECOND))
    Wnn, C, G, values, vectors, Ginv, K, Lk, Lw = region_terms(
        body_inertia, f0, f1, arm, arm_b, n, t0, t1, mu, mu_t, kind & FRICTION_ROWS, cfm
    )
    reg_frame[g] = wp.matrix_from_rows(n, t0, t1)
    reg_arm[g] = arm
    reg_arm_b[g] = arm_b
    reg_body[g] = wp.vec2i(f0, f1)
    reg_law[g] = wp.vec2(mu, mu_t)
    reg_bf[g] = bf
    reg_row[g] = friction_row
    reg_ginv[g] = Ginv
    reg_k[g] = K
    reg_lk[g] = Lk
    reg_lw[g] = Lw
    reg_wnn[g] = Wnn
    reg_wnf[g] = C
    reg_wff[g] = G
    reg_ball_values[g] = values
    reg_ball_vectors[g] = vectors
    reg_wrench[g] = wp.vec3(0.0, 0.0, 0.0)
    reg_phi[g] = wp.vec3(0.0, 0.0, 0.0)
    reg_set[g] = wp.vec3i(-1, -1, -1)
    reg_spring[g] = wp.vec3(0.0, 0.0, 0.0)
    reg_state[g] = REGION_IDLE
    return kind, c0, size, line, source, c, sn, frame.point, words, frame.rounding


@wp.func
def fill_region_member(
    g: int,
    k: int,
    c0: int,
    line: int,
    source: int,
    c: int,
    sn: wp.vec3,
    point: wp.vec3,
    words: wp.vec4,
    rounding: float,
    rows: DenseRows,
    bias: RowBias,
    data: ContactInput,
    law: PatchRowLaw,
    pitch: int,
    cand_contact: wp.array[int],
    reg_frame: wp.array[wp.mat33],
    reg_wnn: wp.array[wp.mat33],
    cand: wp.array[wp.vec4],
    cand_floor: wp.array[float],
    cand_row: wp.array[int],
) -> bool:
    """Candidate ``k`` of region ``g`` (:func:`fill_region_head`'s returns): a point on the region's frame (its normal
    and tangents ``reg_frame[g]``, its friction location contact ``c``'s), its rows' laws where its front end is formed
    unless its rows are the frame's own (``source``, whose normal row's law ``words`` and gap rounding ``rounding`` the
    head formed), its rhs at the predictor with that rhs's rounding ``cand_floor`` (the gap's rounding,
    :func:`.contact_laws.gap_rounding`, times the rate its law turns gap into speed, :func:`.row_build.contact_gap_rate`), and its compliance [1/kg], the row's (a
    material's) or its relative one's share of the candidate's own response a . Wnn a (``reg_wnn[g]``). Returns
    whether it is compliant."""
    basis = reg_frame[g]
    n = wp.vec3(basis[0, 0], basis[0, 1], basis[0, 2])
    t0 = wp.vec3(basis[1, 0], basis[1, 1], basis[1, 2])
    t1 = wp.vec3(basis[2, 0], basis[2, 1], basis[2, 2])
    friction_point = patch_friction_location(law.patches, c)
    cj = cand_contact[c0 + k]
    j = data.slot[cj]
    member_point = point
    member_words = wp.vec4(words)
    member_rounding = rounding
    if j != source:
        member = contact_frame(data, law, cj)
        word_phi, word_beta, word_target, word_restitution = member_laws(rows, bias, data, law, member, cj)
        member_words = wp.vec4(word_phi, word_beta, word_target, word_restitution)
        member_point = member.point
        member_rounding = member.rounding
    lever = wp.cross(member_point - friction_point, n)
    a1 = wp.dot(lever, t0)
    a2 = wp.dot(lever, t1)
    incident = sn[0] + a1 * sn[1] + a2 * sn[2]
    row_bias_words(rows, bias, line, j, incident, member_words[0], member_words[1], member_words[2], member_words[3])
    eps = float(0.0)
    if bias.material != 0:
        eps = rows.row_eps[line, j]
    if eps == 0.0 and rhs_soft(rows.rhs[line, j]):
        # A soft candidate (its rhs word's verdict, :func:`.row_metadata.rhs_soft`) takes the relative compliance g
        # of its class, the free bodies' (.row_laws.contact_omega_dt).
        eps = -data.free_spring[1]
    if eps < 0.0:
        row = wp.vec3(1.0, a1, a2)
        eps = -eps * wp.dot(row, reg_wnn[g] * row)
    cand[c0 + k] = wp.vec4(a1, a2, rows.rhs[line, j] + incident, eps)
    # The rhs's rounding: its law's rate at the bias row_bias_words formed it with (scale 1), zero where restitution's
    # rebound replaced the bias.
    rebounds = False
    if member_words[3] > 0.0:
        rebounds, _bounce = contact_restitution_rhs(
            member_words[0],
            incident - member_words[2],
            member_words[2],
            member_words[3],
            bias.dt,
            bias.restitution_threshold,
        )
    rate = contact_gap_rate(data, cj, member_words[0], member_words[1], 1.0, rebounds)
    cand_floor[c0 + k] = rate * member_rounding
    cand_row[c0 + k] = line * pitch + j
    return eps != 0.0


@wp.kernel(enable_backward=False, module="unique")
def publish_listing(lanes: int, cursor: wp.array[int], fill_extent: wp.array[int], world_regions: wp.array[wp.vec2i]):
    """The listing's extent, a thread a world: the fill's work (:func:`fill_regions`) in lane groups, the step's regions
    over whole groups of ``lanes``. The fill's lanes deal their regions' candidates across their group, so a replay runs
    whole groups: a group cut short by the live count reads lanes that do not run.

    A listing that did not fit the stream (``cursor[3]``, :func:`place_bodies`) lists no region: the worlds that took
    their places before it ran out hold an older listing's regions there (another world's, where the places fell
    otherwise), so every world's span is emptied, no closed body is listed and the fill has no work."""
    world = wp.tid()
    if world == 0:
        groups = (cursor[0] + lanes - 1) // lanes
        if cursor[3] != 0:
            groups = 0
            cursor[2] = 0
            cursor[4] = 0
        fill_extent[0] = groups
    if cursor[3] != 0:
        world_regions[world] = wp.vec2i(0, 0)


@wp.kernel(enable_backward=False, launch_bounds=_FILL_SHAPE.bounds, module="unique")
def fill_regions(
    rows: DenseRows,
    bias: RowBias,
    data: ContactInput,
    law: PatchRowLaw,
    mf_constraint_count: wp.array[int],
    mf_contact_rows_end: wp.array[int],
    base: wp.array[int],
    mf_max: int,
    pitch: int,
    cand_contact: wp.array[int],
    art_free: wp.array[int],
    body_twist: wp.array[wp.spatial_vector],
    body_inertia: wp.array2d[wp.mat33],
    cfm: float,
    cursor: wp.array[int],
    threads: int,
    reg_head: wp.array[wp.vec2i],
    reg_cand: wp.array[wp.vec2i],
    leave_out: int,
    anchored: wp.array[int],
    anchor_source: wp.array[int],
    reg_frame: wp.array[wp.mat33],
    reg_arm: wp.array[wp.vec3],
    reg_arm_b: wp.array[wp.vec3],
    reg_body: wp.array[wp.vec2i],
    reg_law: wp.array[wp.vec2],
    reg_bf: wp.array[wp.vec3],
    reg_kind: wp.array[int],
    reg_row: wp.array[int],
    reg_wnn: wp.array[wp.mat33],
    reg_wnf: wp.array[wp.mat33],
    reg_wff: wp.array[wp.mat33],
    reg_ball_values: wp.array[wp.vec3],
    reg_ball_vectors: wp.array[wp.mat33],
    reg_ginv: wp.array[wp.mat33],
    reg_k: wp.array[wp.mat33],
    reg_lk: wp.array[wp.mat33],
    reg_lw: wp.array[wp.mat33],
    cand: wp.array[wp.vec4],
    cand_floor: wp.array[float],
    cand_row: wp.array[int],
    reg_wrench: wp.array[wp.vec3],
    reg_phi: wp.array[wp.vec3],
    reg_set: wp.array[wp.vec3i],
    reg_spring: wp.array[wp.vec3],
    reg_state: wp.array[int],
    reg_bound: wp.array[wp.vec2],
):
    """The placed regions formed (:func:`order_regions`; the first ``cursor[0]`` of the stream), ``threads`` lanes
    striding over them.

    A region's frame is its carrier's (its head's without one): the contact's normal, the tangent pair every
    friction row uses for it, at the region's friction location. Its candidates are the ring's contacts, each a
    point on that frame with the row law's right-hand side at the predictor (:func:`.row_kernels.row_bias_words`, the
    incident velocity the frame's); its friction rows' right-hand sides are the row law's with the predictor's
    slips and spin. Each member's rows take their laws where its front end is formed (:func:`member_laws`), the
    carrier's first, so the region reads them: the free bodies' writer leaves the regions' rows their kinds alone. It
    starts holding nothing, with its candidates' closing bound (:func:`.region_laws.idle_bound`), formed once they are,
    and left out of the sweeps until their end where
    it cannot act (:func:`region_left`, under ``leave_out``: ``anchored`` and ``anchor_source`` the patch frame's).

    A region's candidates are the work a region has, 1 to tens of them, and a warp's 32 regions would hold its lanes
    to its largest: each lane forms its region's frame, terms and records (:func:`fill_region_head`), then the warp
    deals its regions' candidates over its lanes in order, a candidate a lane (:func:`fill_region_member`), each with
    its region's values from the region's lane, and the region's lane takes back whether one is compliant."""
    if cursor[3] != 0:
        return
    count = cursor[0]
    lane = lane_index(_FILL_LANES)
    stride = lane_stride(_FILL_LANES)
    g = wp.tid()
    while lane_any(g < count, _FILL_LANES):
        holds = g < count
        kind = int(0)
        c0 = int(0)
        size = int(0)
        line = int(0)
        source = int(0)
        c = int(0)
        sn = wp.vec3(0.0)
        point = wp.vec3(0.0)
        words = wp.vec4(0.0)
        rounding = float(0.0)
        if holds:
            kind, c0, size, line, source, c, sn, point, words, rounding = fill_region_head(
                g, rows, bias, data, law, mf_constraint_count, mf_contact_rows_end, base, mf_max, pitch,
                cand_contact, art_free, body_twist, body_inertia, cfm, reg_head, reg_cand, reg_frame, reg_arm,
                reg_arm_b,
                reg_body, reg_law, reg_bf, reg_kind, reg_row, reg_wnn, reg_wnf, reg_wff, reg_ball_values,
                reg_ball_vectors, reg_ginv, reg_k, reg_lk, reg_lw, reg_wrench, reg_phi, reg_set, reg_spring, reg_state,
            )  # fmt: skip
        # The candidates of the warp's regions dealt over its lanes in order, a candidate a lane: a warp runs as many
        # rounds as its regions hold candidates over its lanes, where a region's lane alone ran its largest region's.
        first = lane_scan(size, _FILL_LANES)
        total = lane_sum(size, _FILL_LANES)
        lane_sync(_FILL_LANES)
        for dealt in range(0, total, stride):
            q = dealt + lane
            # The lane whose region holds candidate q: the last whose first candidate is at most q.
            owner = int(0)
            span = stride // 2
            while span > 0:
                if lane_read(first, owner + span, _FILL_LANES) <= q:
                    owner = owner + span
                span = span // 2
            owner_g = lane_read(g, owner, _FILL_LANES)
            owner_first = lane_read(first, owner, _FILL_LANES)
            owner_c0 = lane_read(c0, owner, _FILL_LANES)
            owner_line = lane_read(line, owner, _FILL_LANES)
            owner_source = lane_read(source, owner, _FILL_LANES)
            owner_c = lane_read(c, owner, _FILL_LANES)
            owner_sn = wp.vec3(
                lane_read(sn[0], owner, _FILL_LANES),
                lane_read(sn[1], owner, _FILL_LANES),
                lane_read(sn[2], owner, _FILL_LANES),
            )
            owner_point = wp.vec3(
                lane_read(point[0], owner, _FILL_LANES),
                lane_read(point[1], owner, _FILL_LANES),
                lane_read(point[2], owner, _FILL_LANES),
            )
            owner_words = wp.vec4(
                lane_read(words[0], owner, _FILL_LANES),
                lane_read(words[1], owner, _FILL_LANES),
                lane_read(words[2], owner, _FILL_LANES),
                lane_read(words[3], owner, _FILL_LANES),
            )
            owner_rounding = lane_read(rounding, owner, _FILL_LANES)
            springs = False
            if q < total:
                springs = fill_region_member(
                    owner_g, q - owner_first, owner_c0, owner_line, owner_source, owner_c, owner_sn, owner_point,
                    owner_words, owner_rounding, rows, bias, data, law, pitch, cand_contact, reg_frame, reg_wnn, cand,
                    cand_floor, cand_row,
                )  # fmt: skip
            spring_bits = wp.uint64(lane_ballot(springs, _FILL_LANES))
            # This lane's region's candidates in this round are lanes [lo, hi).
            lo = wp.max(first - dealt, 0)
            hi = wp.min(first + size - dealt, stride)
            if lo < hi:
                mine = (wp.uint64(1) << wp.uint64(hi)) - (wp.uint64(1) << wp.uint64(lo))
                if (spring_bits & mine) != wp.uint64(0):
                    kind = kind | KIND_SPRINGS
        lane_sync(_FILL_LANES)
        if holds:
            reg_kind[g] = kind
            reg_bound[g] = idle_bound(cand, c0, c0 + size)
            if leave_out != 0 and region_left(
                kind, c0, c0 + size, cand, cand_floor, cand_contact, anchored, anchor_source
            ):
                reg_state[g] = REGION_LEFT
        g += threads


@wp.func
def _pair_cell(reg_body: wp.array[wp.vec2i], body_level: wp.array[int], g: int, side: int) -> int:
    """Region ``g``'s cell in its world's pair table: its bodies' places (``body_level`` holds them), least first."""
    sides = reg_body[g]
    la = body_level[sides[0]]
    lb = la
    if sides[1] >= 0:
        lb = body_level[sides[1]]
    return wp.min(la, lb) * side + wp.max(la, lb)


@wp.func
def _cell_words(
    reg_body: wp.array[wp.vec2i],
    body_level: wp.array[int],
    reg_cand: wp.array[wp.vec2i],
    s: int,
    e: int,
    side: int,
    cell: int,
    lane: int,
    lanes: int,
) -> int:
    """The arena words of the block of pair cell ``cell`` of a world's regions ``[s, e)``: its members' records and
    its candidates' (:func:`stage_blocks`), summed over the world's lanes."""
    regions = int(0)
    candidates = int(0)
    for g in range(s + lane, e, lanes):
        if _pair_cell(reg_body, body_level, g, side) == cell:
            span_c = reg_cand[g]
            regions += 1
            candidates += span_c[1] - span_c[0]
    return STAGE_UNIT * lane_sum(regions, _WORLD_LANES) + STAGE_CAND * lane_sum(candidates, _WORLD_LANES)


@wp.kernel(enable_backward=False, module="unique")
def form_blocks(
    relist: wp.array[int],
    world_regions: wp.array[wp.vec2i],
    world_free_start: wp.array[int],
    world_free: wp.array[int],
    reg_body: wp.array[wp.vec2i],
    least: int,
    reg_cand: wp.array[wp.vec2i],
    cand: wp.array[wp.vec4],
    reg_kind: wp.array[int],
    cand_floor: wp.array[float],
    tile_threads: int,
    tiles: int,
    site: wp.array[wp.uint64],
    body_level: wp.array[int],
    blk_count: wp.array2d[int],
    blk_words: wp.array[int],
    blk_place: wp.array[wp.vec4i],
    record: wp.array[int],
):
    """A world's groups (a pair of movable bodies, or a body against immovable partners) with more than ``least``
    regions closing at the predictor (a candidate's gap term below minus its rounding, ``cand_floor``; ``least`` the
    group's six relative coordinates: its rows then over-determine them), every candidate compliant, as blocks (the
    largest first, :data:`PAIR_BLOCKS` at most), a world a lane group (:data:`_WORLD_LANES`), and the arena words of
    their staged records (:func:`stage_blocks`), placed in the worlds' order. The blocks are the contact frame's: they
    are formed where the step lists its regions anew, at that step's predictor. ``blk_count`` counts a world's pairs by
    its bodies' places (``body_level`` holds them here), a side of the world's free bodies; a world of more than 16 free
    bodies lists no block.

    The lanes take the world's regions a stride at a time: their counts add up in any order (integers), and the largest
    count is the lanes' greatest (its first cell on a tie, as a scan in cell order finds it). A world's words take
    their place by an ordered reservation over the launch's tiles of ``tile_threads`` threads (``site``;
    :mod:`~newton._src.core.ordered_reserve`), whatever order the worlds run in: ``blk_place`` holds the world's
    blocks' pair cells (-1: none), its first word and its words, and ``blk_words[0]`` the listing's words, whose
    high-water mark ``record[0]`` keeps (in pinned memory: the arena's service grows from it,
    :meth:`Regions.serve_arena`). :func:`list_blocks` lists the blocks' regions."""
    if relist[0] == 0:
        return
    lanes = lane_stride(_WORLD_LANES)
    lane = lane_index(_WORLD_LANES)
    world = wp.tid() // lanes
    claim = ordered_tile(site, wp.tid() // tile_threads, tiles, blk_words)
    cells = wp.vec2i(-1, -1)
    held = int(0)
    if world < world_regions.shape[0]:
        span = world_regions[world]
        s = span[0]
        e = span[1]
        f0 = world_free_start[world]
        # The table's side is the world's free bodies (at most 16, the table's row of 256 cells): its cells in order
        # are the pairs of places in order, whatever the side.
        side = world_free_start[world + 1] - f0
        if e - s > least and side <= PAIR_SIDE:
            for i in range(f0 + lane, world_free_start[world + 1], lanes):
                body_level[world_free[i]] = i - f0
            for c in range(lane, side * side, lanes):
                blk_count[world, c] = 0
            lane_sync(_WORLD_LANES)
            rigid = int(1 << 20)
            for g in range(s + lane, e, lanes):
                # A region counts where a candidate of it closes at the predictor (its gap term).
                add = int(0)
                span_c = reg_cand[g]
                for i in range(span_c[0], span_c[1]):
                    if cand[i][2] < -cand_floor[i]:
                        add = 1
                if (reg_kind[g] & KIND_SPRINGS) == 0:
                    add = rigid
                wp.atomic_add(blk_count, world, _pair_cell(reg_body, body_level, g, side), add)
            lane_sync(_WORLD_LANES)
            for k in range(PAIR_BLOCKS):
                best = int(least)
                best_cell = int(-1)
                for c in range(lane, side * side, lanes):
                    count = blk_count[world, c]
                    if count < rigid and count > best:
                        best = count
                        best_cell = c
                for step in range(5):
                    other = lane_read(best, lane ^ (1 << step), _WORLD_LANES)
                    other_cell = lane_read(best_cell, lane ^ (1 << step), _WORLD_LANES)
                    if other_cell >= 0 and (
                        best_cell < 0 or other > best or (other == best and other_cell < best_cell)
                    ):
                        best = other
                        best_cell = other_cell
                if best_cell < 0:
                    break
                lane_sync(_WORLD_LANES)
                if lane == 0:
                    blk_count[world, best_cell] = 0
                cells[k] = best_cell
                held += _cell_words(reg_body, body_level, reg_cand, s, e, side, best_cell, lane, lanes)
    # The worlds' words in their order: every thread of the tile scans, a world's lane 0 holding its words.
    last = int(0)
    if wp.tid() // tile_threads == tiles - 1:
        last = 1
    words = held
    if lane != 0:
        words = 0
    first = ordered_scan(site, claim, words, last, blk_words)
    if last != 0 and wp.tid() % tile_threads == tile_threads - 1:
        # The launch's last thread ends the listing's words: the record's one writer.
        record[0] = wp.max(record[0], first + words)
    if lane == 0 and world < world_regions.shape[0]:
        blk_place[world] = wp.vec4i(cells[0], cells[1], first, held)


@wp.kernel(enable_backward=False, module="unique")
def list_blocks(
    relist: wp.array[int],
    world_regions: wp.array[wp.vec2i],
    world_free_start: wp.array[int],
    reg_body: wp.array[wp.vec2i],
    reg_cand: wp.array[wp.vec2i],
    body_level: wp.array[int],
    blk_place: wp.array[wp.vec4i],
    blk_words: wp.array[int],
    arena: wp.array[int],
    record: wp.array[int],
    blk_blob: wp.array[wp.vec4i],
    blk_head: wp.array[int],
    reg_stage: wp.array[wp.vec3i],
    reg_kind: wp.array[int],
    blk_pair: wp.array[wp.vec2i],
    reg_state: wp.array[int],
):
    """The blocks :func:`form_blocks` formed, where the arena's mapped words (``arena[0]``) hold their world's words,
    a world a lane group: the pair's first region in the stream stands for the block (:data:`KIND_BLOCK`), the others
    are its members (:data:`KIND_MEMBER`), its pair ``(a, b)`` (:func:`factor_blocks` forms its response each step);
    each region's record takes its words in the stream's order (the lanes' votes rank them), from the world's place.

    A listing whose words pass the arena's (the service grows it between replays from their high-water mark; a step
    outside capture grows it before this, :meth:`Regions.list`) leaves its last worlds without their blocks, and
    ``record[1]`` counts it."""
    if relist[0] == 0:
        return
    lanes = lane_stride(_WORLD_LANES)
    lane = lane_index(_WORLD_LANES)
    world = wp.tid() // lanes
    if world >= world_regions.shape[0]:
        return
    if world == 0 and lane == 0 and blk_words[0] > arena[0]:
        record[1] = record[1] + 1
    for k in range(lane, PAIR_BLOCKS, lanes):
        blk_pair[world * PAIR_BLOCKS + k] = wp.vec2i(-1, -1)
    place = blk_place[world]
    at = place[2]
    if place[3] == 0 or at + place[3] > arena[0]:
        return
    span = world_regions[world]
    s = span[0]
    e = span[1]
    side = world_free_start[world + 1] - world_free_start[world]
    for k in range(PAIR_BLOCKS):
        best_cell = place[k]
        if best_cell < 0:
            break
        best_g = int(-1)
        members = int(0)
        first_cand = int(0)
        for base in range(s, e, lanes):
            g = base + lane
            mine = bool(False)
            size = int(0)
            if g < e:
                if _pair_cell(reg_body, body_level, g, side) == best_cell:
                    mine = True
                    span_m = reg_cand[g]
                    size = span_m[1] - span_m[0]
            votes = lane_ballot(mine, _WORLD_LANES)
            before = lane_scan(size, _WORLD_LANES)
            if mine:
                reg_stage[g] = wp.vec3i(
                    at + STAGE_UNIT * (members + lane_below(votes, _WORLD_LANES)),
                    world * PAIR_BLOCKS + k,
                    first_cand + before,
                )
                if best_g < 0 and lane == lane_first(votes, _WORLD_LANES):
                    reg_kind[g] = reg_kind[g] | KIND_BLOCK | (k << BLOCK_SHIFT)
                else:
                    reg_kind[g] = reg_kind[g] | KIND_MEMBER | (k << BLOCK_SHIFT)
                # The fill read the marks of the frame's last listing: a block's region is never left out.
                reg_state[g] = REGION_IDLE
            if best_g < 0 and votes != wp.uint32(0):
                best_g = base + lane_first(votes, _WORLD_LANES)
            members += lane_count(votes, _WORLD_LANES)
            first_cand += lane_sum(size, _WORLD_LANES)
        if lane == 0:
            blk_blob[world * PAIR_BLOCKS + k] = wp.vec4i(at, members, at + STAGE_UNIT * members, first_cand)
            blk_head[world * PAIR_BLOCKS + k] = best_g
            sides = reg_body[best_g]
            # A body against immovable partners is the pair (a, -1).
            a = sides[0]
            b = sides[1]
            if b >= 0:
                a = wp.min(sides[0], sides[1])
                b = wp.max(sides[0], sides[1])
            blk_pair[world * PAIR_BLOCKS + k] = wp.vec2i(a, b)
        at += STAGE_UNIT * members + STAGE_CAND * first_cand
        lane_sync(_WORLD_LANES)


@wp.kernel(enable_backward=False, module="unique")
def factor_blocks(
    blk_pair: wp.array[wp.vec2i],
    blk_head: wp.array[int],
    reg_body: wp.array[wp.vec2i],
    reg_arm: wp.array[wp.vec3],
    reg_arm_b: wp.array[wp.vec3],
    body_inertia: wp.array2d[wp.mat33],
    blk_L: wp.array[wp.spatial_matrix],
    blk_d: wp.array[wp.vec3],
    blk_wrench: wp.array[wp.spatial_vector],
):
    """Each block's response at the step's poses, a thread a block's slot (:func:`form_blocks`): the bodies' origins'
    offset ``d = o_a - o_b``, the factor ``L`` of the pair's relative response ``W = A_a + P A_b P^T`` (``P`` moves
    b's twist to a's origin; ``W = A_a`` against immovable partners; ``W = L L^T``, lower), and its held wrenches
    (normal, friction) at zero."""
    bid = wp.tid()
    blk_wrench[2 * bid] = wp.spatial_vector()
    blk_wrench[2 * bid + 1] = wp.spatial_vector()
    pair = blk_pair[bid]
    a = pair[0]
    b = pair[1]
    if a < 0:
        return
    best_g = blk_head[bid]
    sides = reg_body[best_g]
    d = wp.vec3(0.0, 0.0, 0.0)
    Wvv = body_inertia[a, 0]
    Wvw = body_inertia[a, 1]
    Www = body_inertia[a, 2]
    if b >= 0:
        d = reg_arm_b[best_g] - reg_arm[best_g]
        if sides[0] != a:
            d = -d
        # W = A_a + P A_b P^T, P = [[I, -[d]x], [0, I]].
        X = wp.skew(d)
        Bvv = body_inertia[b, 0]
        Bvw = body_inertia[b, 1]
        Bww = body_inertia[b, 2]
        Pvv = Bvv - X * wp.transpose(Bvw) - Bvw * wp.transpose(X) + X * Bww * wp.transpose(X)
        Pvw = Bvw - X * Bww
        Wvv = Wvv + Pvv
        Wvw = Wvw + Pvw
        Www = Www + Bww
    Wm = wp.spatial_matrix()
    for i in range(3):
        for j in range(3):
            Wm[i, j] = Wvv[i, j]
            Wm[i, j + 3] = Wvw[i, j]
            Wm[i + 3, j] = Wvw[j, i]
            Wm[i + 3, j + 3] = Www[i, j]
    Lm = wp.spatial_matrix()
    for j in range(6):
        t = Wm[j, j]
        for k2 in range(j):
            t -= Lm[j, k2] * Lm[j, k2]
        ljj = wp.sqrt(wp.max(t, 1.0e-30))
        Lm[j, j] = ljj
        for i in range(j + 1, 6):
            t2 = Wm[i, j]
            for k2 in range(j):
                t2 -= Lm[i, k2] * Lm[j, k2]
            Lm[i, j] = t2 / ljj
    blk_L[bid] = Lm
    blk_d[bid] = d


@wp.kernel(enable_backward=False, module="unique")
def stage_blocks(
    cursor: wp.array[int],
    threads: int,
    reg_stage: wp.array[wp.vec3i],
    blk_blob: wp.array[wp.vec4i],
    blk_pair: wp.array[wp.vec2i],
    blk_L: wp.array[wp.spatial_matrix],
    reg_body: wp.array[wp.vec2i],
    reg_kind: wp.array[int],
    reg_frame: wp.array[wp.mat33],
    reg_arm: wp.array[wp.vec3],
    reg_arm_b: wp.array[wp.vec3],
    reg_cand: wp.array[wp.vec2i],
    reg_law: wp.array[wp.vec2],
    reg_bf: wp.array[wp.vec3],
    reg_row: wp.array[int],
    reg_wff: wp.array[wp.mat33],
    reg_ball_values: wp.array[wp.vec3],
    reg_ball_vectors: wp.array[wp.mat33],
    cand: wp.array[wp.vec4],
    cand_row: wp.array[int],
    cfm: float,
    blk_stage: wp.array[float],
    blk_istage: wp.array[int],
):
    """Each block member staged at its place in its block's arena words (``reg_stage``: the place and the block,
    :func:`form_blocks`), ``threads`` lanes striding over the stream's listed regions (``cursor[0]``): the member's record
    (:data:`STAGE_UNIT`: its unit's rows whitened by the pair's factor, ``L^T f`` for ``f = sigma [(t0, r x t0),
    (t1, r x t1), (0, n)]`` about a's origin, their right-hand sides, the cone law's block (``G`` plus ``cfm``) or
    metric, no friction), then its candidates' (:data:`STAGE_CAND`: ``L^T j`` for
    ``j = sigma (n, r x n + a1 t0 + a2 t1)``, the right-hand side, the compliance); their impulse rows
    at the same words of ``blk_istage``."""
    if cursor[3] != 0:
        return
    for g in range(wp.tid(), cursor[0], threads):
        kind = reg_kind[g]
        if (kind & (KIND_BLOCK | KIND_MEMBER)) == 0:
            continue
        where = reg_stage[g]
        off = where[0]
        pair = blk_pair[where[1]]
        Lt = wp.transpose(blk_L[where[1]])
        frame = reg_frame[g]
        n = frame[0]
        t0 = frame[1]
        t1 = frame[2]
        sg = float(1.0)
        if (kind & KIND_SECOND) != 0:
            sg = -1.0
        r = reg_arm[g]
        if reg_body[g][0] != pair[0]:
            r = reg_arm_b[g]
            sg = -sg
        c0 = wp.cross(r, t0)
        c1 = wp.cross(r, t1)
        h0 = Lt * wp.spatial_vector(sg * t0[0], sg * t0[1], sg * t0[2], sg * c0[0], sg * c0[1], sg * c0[2])
        h1 = Lt * wp.spatial_vector(sg * t1[0], sg * t1[1], sg * t1[2], sg * c1[0], sg * c1[1], sg * c1[2])
        h2 = Lt * wp.spatial_vector(0.0, 0.0, 0.0, sg * n[0], sg * n[1], sg * n[2])
        for k in range(6):
            blk_stage[off + k] = h0[k]
            blk_stage[off + 6 + k] = h1[k]
            blk_stage[off + 12 + k] = h2[k]
        friction = kind & FRICTION_ROWS
        bf = reg_bf[g]
        law = reg_law[g]
        blk_stage[off + 18] = bf[0]
        blk_stage[off + 19] = bf[1]
        blk_stage[off + 20] = bf[2]
        blk_stage[off + 21] = law[0]
        blk_stage[off + 22] = law[1]
        blk_stage[off + 23] = float(friction)
        M = reg_ball_vectors[g]
        values = reg_ball_values[g]
        if law[1] <= 0.0:
            G = reg_wff[g]
            M = G
            if friction < 3:
                M = wp.mat33(G[0, 0], G[0, 1], 0.0, G[1, 0], G[1, 1], 0.0, 0.0, 0.0, 1.0)
            M = M + wp.mat33(cfm, 0.0, 0.0, 0.0, cfm, 0.0, 0.0, 0.0, cfm)
            values = wp.vec3(0.0, 0.0, 0.0)
        for i in range(3):
            for j in range(3):
                blk_stage[off + 25 + 3 * i + j] = M[i, j]
            blk_stage[off + 34 + i] = values[i]
        span_c = reg_cand[g]
        blk_stage[off + 37] = float(span_c[1] - span_c[0])
        blk_stage[off + 39] = 0.0
        blk_stage[off + 40] = 0.0
        blk_stage[off + 41] = 0.0
        blk_stage[off + 42] = float(where[2])
        blk_istage[off] = reg_row[g]
        rn = wp.cross(r, n)
        at = blk_blob[where[1]][2] + STAGE_CAND * where[2]
        for i in range(span_c[0], span_c[1]):
            rec = cand[i]
            ang = rn + t0 * rec[0] + t1 * rec[1]
            z = Lt * wp.spatial_vector(sg * n[0], sg * n[1], sg * n[2], sg * ang[0], sg * ang[1], sg * ang[2])
            for k in range(6):
                blk_stage[at + k] = z[k]
            blk_stage[at + 6] = rec[2]
            blk_stage[at + 7] = rec[3]
            blk_stage[at + 8] = 0.0
            blk_istage[at] = cand_row[i]
            at += STAGE_CAND


@wp.func
def _level_starts(level_end: wp.array[int], s: int, count: int, lane: int, lanes: int):
    """Turn the counts ``level_end[s : s + count]`` into their starts from ``s``, a lane group's prefix."""
    at = s
    for base in range(0, count, lanes):
        k = base + lane
        n = int(0)
        if k < count:
            n = level_end[s + k]
        start = at + lane_scan(n, _WORLD_LANES)
        if k < count:
            level_end[s + k] = start
        at += lane_sum(n, _WORLD_LANES)
    lane_sync(_WORLD_LANES)


@wp.func
def _place_by_key(level_end: wp.array[int], s: int, key: int, item: int, places: wp.array[int], lane: int):
    """A lane group's chunk of items in order, each with its ``key`` (-1: none), placed at its key's next places in
    lane order (``level_end[s + key]`` advances): a stable counting sort's chunk."""
    pending = lane_ballot(key >= 0, _WORLD_LANES)
    while pending != wp.uint32(0):
        leader = lane_read(key, lane_first(pending, _WORLD_LANES), _WORLD_LANES)
        peers = lane_ballot(key == leader, _WORLD_LANES)
        first = level_end[s + leader]
        if key == leader:
            places[first + lane_below(peers, _WORLD_LANES)] = item
        lane_sync(_WORLD_LANES)
        if lane == lane_first(peers, _WORLD_LANES):
            level_end[s + leader] = first + lane_count(peers, _WORLD_LANES)
        lane_sync(_WORLD_LANES)
        pending = pending & ~peers


_WIDE_DEPTHS = """    for (int k = 0; k < GROUPS; ++k) {
        int ws, we, wf0, wf1;
        span(world - SUB + k, ws, we, wf0, wf1);
        if (!wide(we - ws)) continue;
        __syncthreads();
        depths(ws, we, wf0, wf1, (int)threadIdx.x, (int)blockDim.x, []() { __syncthreads(); },
               [](bool p) { return __syncthreads_or(p) != 0; });
    }
"""
"""The block's wide worlds' depths (:data:`_DEPTHS`), each by every thread of the block, in turn."""

_FAR = wp.constant(1 << 29)
"""A body's depth where the contact graph does not reach it from an immovable partner (:func:`level_depths`)."""

_DEPTHS = f"""    const int lane = LANE, world = tid / LANES, worlds = world_regions.shape[0];
    // A world's open regions [s, e) and free bodies [f0, f1) (none past the worlds).
    const auto span = [&](int w, int& s, int& e, int& f0, int& f1) {{
        s = e = f0 = f1 = 0;
        if (w < worlds) {{
            const wp::vec2i r = world_regions.data[w];
            s = r[0];
            e = r[1];
            f0 = world_free_start.data[w];
            f1 = world_free_start.data[w + 1];
        }}
    }};
    // The depths: each free body's distance on the contact graph from the immovable partners (one for a body with a
    // region against one, one more for each region between two movable bodies on the way), relaxed over the regions
    // until none lowers; the fixpoint whatever order relaxes it. A pair block's members take no part (form_blocks).
    // ``me`` of ``stride`` threads; ``sync`` and ``any`` the group's barrier and vote.
    const auto depths = [&](int s, int e, int f0, int f1, int me, int stride, auto sync, auto any) {{
        for (int i = f0 + me; i < f1; i += stride) body_level.data[world_free.data[i]] = {int(_FAR)};
        sync();
        for (int g = s + me; g < e; g += stride) {{
            const wp::vec2i sides = reg_body.data[g];
            if (sides[1] < 0 && (reg_kind.data[g] & {int(KIND_MEMBER)}) == 0) body_level.data[sides[0]] = 1;
        }}
        sync();
        for (bool changed = true; changed;) {{
            bool lowered = false;
            for (int g = s + me; g < e; g += stride) {{
                const wp::vec2i sides = reg_body.data[g];
                if (sides[1] < 0 || (reg_kind.data[g] & {int(KIND_MEMBER)}) != 0) continue;
                // The depths as they stand (another thread's lowering is read where it has landed).
                volatile const int* const depth = body_level.data;
                const int a = depth[sides[0]], b = depth[sides[1]];
                if (b < {int(_FAR)} && b + 1 < a && atomicMin(&body_level.data[sides[0]], b + 1) > b + 1) lowered = true;
                if (a < {int(_FAR)} && a + 1 < b && atomicMin(&body_level.data[sides[1]], a + 1) > a + 1) lowered = true;
            }}
            changed = any(lowered);
        }}
    }};
    // A world wider than a turn of its block's lanes is relaxed by every thread of the block, the block's wide worlds
    // in turn (GROUPS: the block's warps, SUB: this warp's; one on the CPU, whose one thread relaxes a world).
    const auto wide = [&](int n) {{ return GROUPS > 1 && n > STRIDE * GROUPS; }};
    int s, e, f0, f1;
    span(world, s, e, f0, f1);
    if (e > s && !wide(e - s)) depths(s, e, f0, f1, lane, STRIDE, [&]() {{ SYNC(); }}, [&](bool p) {{ return ANY(p); }});
{indent(device_branches(_WIDE_DEPTHS, "    // The CPU's one thread relaxes no world wide (GROUPS is one).\n"), "")}"""
"""A world's depths (:func:`level_depths`), a world a warp of a block of :data:`_ACTING_BLOCK`, a wide world the block."""


@wp.func_native(
    dual_native(
        _DEPTHS,
        preludes=(lane_group(int(_WORLD_LANES)), LANE_WORDS, CPU_MATH, CPU_WORDS),
    )
)
def _level_depths(
    tid: int,
    world_regions: wp.array[wp.vec2i],
    world_free_start: wp.array[int],
    world_free: wp.array[int],
    reg_body: wp.array[wp.vec2i],
    reg_kind: wp.array[int],
    body_level: wp.array[int],
): ...


@wp.kernel(enable_backward=False, module="unique")
def level_depths(
    relist: wp.array[int],
    world_regions: wp.array[wp.vec2i],
    world_free_start: wp.array[int],
    world_free: wp.array[int],
    reg_body: wp.array[wp.vec2i],
    reg_kind: wp.array[int],
    body_level: wp.array[int],
):
    """Where the step lists its regions anew, each world's depths for its order (:func:`level_regions`): a free body's
    distance on the contact graph from the immovable partners, relaxed over the world's regions until none lowers,
    a world a warp of a block of :data:`_ACTING_BLOCK` threads, a world wider than a turn of the block's lanes by every
    thread of the block (one thread a world on the CPU). The depths are the relaxation's fixpoint, whatever order or
    lanes relax it."""
    if relist[0] == 0:
        return
    _level_depths(wp.tid(), world_regions, world_free_start, world_free, reg_body, reg_kind, body_level)


@wp.kernel(enable_backward=False, module="unique")
def level_regions(
    relist: wp.array[int],
    cursor: wp.array[int],
    world_regions: wp.array[wp.vec2i],
    reg_body: wp.array[wp.vec2i],
    reg_kind: wp.array[int],
    body_level: wp.array[int],
    reg_level: wp.array[int],
    reg_order: wp.array[int],
    level_end: wp.array[int],
    world_order_end: wp.array[int],
    blk_members: wp.array[wp.vec2i],
):
    """A world's open regions in their order up from the supports (the contact graph's), a world a lane group
    (:data:`_WORLD_LANES`); each step takes the exact levels of that order over the regions that can act
    (:func:`level_acting`).

    The order: a body's depth is its distance on the contact graph from the immovable partners (one for a body
    with a region against one, one more for each region between two movable bodies on the way), a region's the
    larger of its bodies', and the regions are taken by increasing depth (a part the graph does not reach comes
    last), in their stream order within a depth: each region's visit reads supports that answered the sweep already.

    The order is the contact frame's (``reg_order``, the world's span ``[s, world_order_end)``, the pair blocks'
    members after it): it is made where the step lists its regions anew, whose listing then stands for the frame's
    later steps if it fit (``relist[1]``).

    The depths are :func:`level_depths`' (``body_level``); the lanes take the world's regions a stride at a time and
    the counting sort keeps the stream's order (a chunk's lanes of one key take their places in lane order;
    ``level_end`` holds the depths' counts).
    """
    if relist[0] == 0:
        return
    lanes = lane_stride(_WORLD_LANES)
    lane = lane_index(_WORLD_LANES)
    world = wp.tid() // lanes
    if world >= world_regions.shape[0]:
        return
    if world == 0 and lane == 0:
        relist[1] = int(cursor[3] == 0)
    span = world_regions[world]
    s = span[0]
    e = span[1]
    for k in range(lane, PAIR_BLOCKS, lanes):
        blk_members[world * PAIR_BLOCKS + k] = wp.vec2i(0, 0)
    if e <= s:
        if lane == 0:
            world_order_end[world] = s
        return
    far = int(_FAR)
    # A block's members (form_blocks) leave the order: the region that stands for the block takes their place. The
    # depths are level_depths'.
    deepest = int(0)
    unreached = int(0)
    kept = int(0)
    for g in range(s + lane, e, lanes):
        if (reg_kind[g] & KIND_MEMBER) == 0:
            sides = reg_body[g]
            depth = body_level[sides[0]]
            if sides[1] >= 0:
                depth = wp.max(depth, body_level[sides[1]])
            reg_level[g] = depth
            kept += 1
            if depth < far:
                deepest = wp.max(deepest, depth)
            else:
                unreached = 1
    for step in range(5):
        deepest = wp.max(deepest, lane_read(deepest, lane ^ (1 << step), _WORLD_LANES))
        unreached = wp.max(unreached, lane_read(unreached, lane ^ (1 << step), _WORLD_LANES))
    kept = lane_sum(kept, _WORLD_LANES)
    # By increasing depth (unreached last), stable: a counting sort on the span's slots. A body at depth d has d
    # regions on its way down, so the keys (the depths, and the unreached where some are) are at most e - s.
    top = deepest + unreached
    for k in range(lane, top, lanes):
        level_end[s + k] = 0
    lane_sync(_WORLD_LANES)
    for g in range(s + lane, e, lanes):
        if (reg_kind[g] & KIND_MEMBER) == 0:
            key = wp.min(reg_level[g], deepest + 1) - 1
            reg_level[g] = key
            wp.atomic_add(level_end, s + key, 1)
    lane_sync(_WORLD_LANES)
    _level_starts(level_end, s, top, lane, lanes)
    for base in range(s, e, lanes):
        g = base + lane
        key = int(-1)
        if g < e and (reg_kind[g] & KIND_MEMBER) == 0:
            key = reg_level[g]
        _place_by_key(level_end, s, key, g, reg_order, lane)
    # The members after the order, block by block, in the stream's order.
    at = s + kept
    for k in range(PAIR_BLOCKS):
        m0 = at
        for base in range(s, e, lanes):
            g = base + lane
            mine = bool(False)
            if g < e:
                kind = reg_kind[g]
                mine = (kind & KIND_MEMBER) != 0 and (kind >> BLOCK_SHIFT) == k
            votes = lane_ballot(mine, _WORLD_LANES)
            if mine:
                reg_order[at + lane_below(votes, _WORLD_LANES)] = g
            at += lane_count(votes, _WORLD_LANES)
        if lane == 0:
            blk_members[world * PAIR_BLOCKS + k] = wp.vec2i(m0, at)
    lane_sync(_WORLD_LANES)
    if lane == 0:
        world_order_end[world] = s + kept


WALK_RESOURCES = """            const int region = ahead_region;
            const wp::vec2i sides = ahead_sides;
            const int node_a = sides[0];
            const int node_b = sides[1];"""
"""A walk's region's resources in its levels (:func:`walk_levels`): its bodies, loaded a batch ahead
(:data:`WALK_AHEAD`, :data:`WALK_NEXT`)."""

WALK_NEXT = """            ahead_region = unit + {step} < acting ? reg_walk.data[s0 + unit + {step}] : -1;
"""
"""The lane's next batch's region, ``{step}`` units on: with a batch's resources, or after a turn's release."""

WALK_AHEAD = (
    """        int ahead_region = {unit} < acting ? reg_walk.data[s0 + {unit}] : -1;
        wp::vec2i ahead_sides = ahead_region >= 0 ? reg_body.data[ahead_region] : wp::vec2i(-1, -1);
""",
    """            ahead_sides = ahead_region >= 0 ? reg_body.data[ahead_region] : wp::vec2i(-1, -1);
""",
)
"""The walk's resources a batch ahead (:func:`.sweep_levels.level_pass`'s ``ahead``): the next batch's regions load as a
batch begins, their bodies once the batch's held levels are read; the lane's first unit ``{unit}``."""


def walk_levels(pad: str = "        ", *, turns: str = "") -> str:
    """Return the CUDA statements that level a world's walk (:func:`level_acting`): its ``acting`` regions from
    ``reg_walk[s0]``, whose bodies' ``body_level`` is -1, by the lane group's batches.

    The levels are the level builder's pass (:func:`.sweep_levels.level_pass`, a body a resource): each region's level
    is one past the last level of a region before it on either of its bodies, with its rank among its level's regions
    in the walk's order, as one lane's pass in that order gives. Each level's first place is a scan of the levels'
    counts and each region sits at its level's first plus its rank (``level_region``); then ``level_end[s0 + L]`` holds
    level ``L``'s end and ``world_levels[world]`` the count. The statements run on every lane of the group (``lane``,
    ``STRIDE``, ``SYNC``, the lane group's words); the step's walk (:func:`level_acting`) and the sweeps' end remake
    (:func:`.sweep_routes.region_verify`) take them.

    With ``turns`` (a block's shared word; the lane group a warp) the statements run on every thread of the block:
    its warps take the batches in turn (the pass's ``turns``), and the places and the levels' ends take every thread;
    the first warp scans the counts. The levels, places and ends are the lane group's."""
    me, stride, sync = (
        ("(int)threadIdx.x", "(int)blockDim.x", "__syncthreads()") if turns else ("lane", "STRIDE", "SYNC()")
    )
    # A warp's next batch's region loads with its resources; a turn's after its hand-off (the pass's ``ahead``).
    after = WALK_NEXT.format(step=stride)
    resources, during = (
        (WALK_RESOURCES, after + WALK_AHEAD[1]) if turns else (WALK_RESOURCES + "\n" + after.rstrip(), WALK_AHEAD[1])
    )
    levels = level_pass(
        units="acting",
        resources=resources,
        ahead=(WALK_AHEAD[0].format(unit=me), during),
        counts="level_end.data[s0 + {}]",
        store=(
            "reg_level.data[region] = level;\n                reg_rank.data[region] = rank;"
            "\n                reg_after.data[region] = wp::vec2i(after_a, after_b);"
        ),
        lanes=32 if turns else "STRIDE",
        after=True,
        turns=turns,
    )
    # The pass's own barrier (with turns) follows the counts' clearing.
    clear = "" if turns else "\nSYNC();"
    scan = """int carry = s0;
for (int base = 0; base < levels; base += STRIDE) {
    const int k = base + lane;
    const int n = k < levels ? level_end.data[s0 + k] : 0;
    const int below = SCAN(n);
    if (k < levels) level_end.data[s0 + k] = carry + below;
    carry += READ(below + n, STRIDE - 1);
}"""
    if turns:
        scan = f"if (threadIdx.x < 32) {{\n{indent(scan, '    ')}\n}}"
    text = f"""for (int k = {me}; k < acting; k += {stride}) level_end.data[s0 + k] = 0;{clear}
// The walk's levels by the lane group's batches (sweep_levels.level_pass, a body a resource): each region's
// level and its rank among its level's regions in the walk's order, as one lane's pass in that order gives.
int* const node_level = body_level.data;
{dedent(levels)}
// Each level's first place from the world's first (an exclusive scan of the counts), each region at its
// level's first plus its rank (a few turns' loads in flight, _WALK_TURNS), then each level's end (the next level's
// first; the last's, the walk's acting end).
{scan}
{sync};
for (int base = s0; base < s0 + acting; base += {_WALK_TURNS} * {stride}) {{
    int g[{_WALK_TURNS}], level[{_WALK_TURNS}], rank[{_WALK_TURNS}];
    for (int u = 0; u < {_WALK_TURNS}; ++u) {{
        const int p = base + u * {stride} + {me};
        g[u] = p < s0 + acting ? reg_walk.data[p] : -1;
    }}
    for (int u = 0; u < {_WALK_TURNS}; ++u) {{
        level[u] = g[u] >= 0 ? reg_level.data[g[u]] : 0;
        rank[u] = g[u] >= 0 ? reg_rank.data[g[u]] : 0;
    }}
    for (int u = 0; u < {_WALK_TURNS}; ++u) level[u] = g[u] >= 0 ? level_end.data[s0 + level[u]] : 0;
    for (int u = 0; u < {_WALK_TURNS}; ++u) if (g[u] >= 0) level_region.data[level[u] + rank[u]] = g[u];
}}
{sync};
for (int base = 0; base < levels; base += {stride}) {{
    const int k = base + {me};
    const int next = k + 1 < levels ? level_end.data[s0 + k + 1] : s0 + acting;
    {sync};
    if (k < levels) level_end.data[s0 + k] = next;
    {sync};
}}
if ({me} == 0) world_levels.data[world] = levels;"""
    return indent(text, pad)


_ACTING_BLOCK = 256
"""The walk's block (:func:`level_acting`): eight worlds' warps, and a world wider than a turn of its lanes takes them
all for its walk."""

_WALK_TURNS = 8
"""The turns of its lanes a warp of the walk loads at once (:func:`level_acting`): their regions' states in
flight together, not a turn's latency each. A hardware choice that changes no result: a turn is two dependent loads
(the order's region, then its state) and a ballot, ~70-80 cycles of issue, against an L2 round trip of ~430-650 cycles
(measured on the region visit's hops); at the walk's occupancy (a warp a world, a few warps a multiprocessor) eight
turns in flight cover one round trip."""

WALK_PARTS = f"""    // The acting regions of the order's places [a, b).
    const auto count_part = [&](int a, int b) {{
        int count = 0;
        for (int base = a; base < b; base += {_WALK_TURNS} * STRIDE) {{
            int g[{_WALK_TURNS}];
            bool act[{_WALK_TURNS}];
            for (int u = 0; u < {_WALK_TURNS}; ++u) {{
                const int p = base + u * STRIDE + lane;
                g[u] = p < b ? reg_order.data[p] : -1;
            }}
            for (int u = 0; u < {_WALK_TURNS}; ++u) act[u] = g[u] >= 0 && reg_state.data[g[u]] != {int(REGION_LEFT)};
            for (int u = 0; u < {_WALK_TURNS}; ++u) count += COUNT(BALLOT(act[u]));
        }}
        return count;
    }};
    // The places [a, b) into the walk: an acting region at the acting ones' ``in`` (its acting predecessors in the
    // order), a left-out one after every acting one at ``out``; an acting region's bodies unleveled (body_level -1).
    const auto place_part = [&](int s, int a, int b, int in, int acting) {{
        int out = acting + (a - s) - in;
        for (int base = a; base < b; base += {_WALK_TURNS} * STRIDE) {{
            int g[{_WALK_TURNS}];
            bool act[{_WALK_TURNS}];
            wp::vec2i sides[{_WALK_TURNS}];
            for (int u = 0; u < {_WALK_TURNS}; ++u) {{
                const int p = base + u * STRIDE + lane;
                g[u] = p < b ? reg_order.data[p] : -1;
            }}
            for (int u = 0; u < {_WALK_TURNS}; ++u) act[u] = g[u] >= 0 && reg_state.data[g[u]] != {int(REGION_LEFT)};
            for (int u = 0; u < {_WALK_TURNS}; ++u) sides[u] = act[u] ? reg_body.data[g[u]] : wp::vec2i(-1, -1);
            for (int u = 0; u < {_WALK_TURNS}; ++u) {{
                const unsigned votes = BALLOT(act[u]), outs = BALLOT(g[u] >= 0 && !act[u]);
                if (act[u]) {{
                    reg_walk.data[s + in + BELOW(votes)] = g[u];
                    body_level.data[sides[u][0]] = -1;
                    if (sides[u][1] >= 0) body_level.data[sides[u][1]] = -1;
                }} else if (g[u] >= 0) {{
                    reg_walk.data[s + out + BELOW(outs)] = g[u];
                }}
                in += COUNT(votes);
                out += COUNT(outs);
            }}
        }}
    }};
    // A world's walk of its order's places [s, e) by ``parts`` warps of a block, warp ``part`` a part: the parts'
    // counts (level_end[s + part] as scratch, a wide world's), then each part's places from the counts of the parts
    // before; returns the world's acting regions on every warp.
    const auto walk_wide = [&](int s, int e, int parts, int part) {{
        const int size = ((e - s + parts - 1) / parts + STRIDE - 1) / STRIDE * STRIDE;
        const int a = wp::min(s + part * size, e), b = wp::min(a + size, e);
        const int count = count_part(a, b);
        if (lane == 0) level_end.data[s + part] = count;
        BLOCK_SYNC();
        int in = 0, total = 0;
        for (int q = 0; q < parts; ++q) {{
            const int c = level_end.data[s + q];
            in += q < part ? c : 0;
            total += c;
        }}
        place_part(s, a, b, in, total);
        BLOCK_SYNC();
        return total;
    }};"""
"""A world's walk (:func:`level_acting`, :func:`.sweep_routes.region_verify`): ``count_part`` and ``place_part``, a
lane group's count and places of the acting and left-out regions of a part of its order (each lane a few turns'
loads in flight, :data:`_WALK_TURNS`), and ``walk_wide``, the walk of a world over a block's warps (``BLOCK_SYNC``),
a part each."""

_WIDE_LEVELS = f"""        {{
            __shared__ int s_wide_turn[1];
            const int world_k = world - SUB + k;
            {{
                const int world = world_k, s0 = s, acting = total;
                __syncthreads();
{walk_levels("                ", turns="s_wide_turn[0]")}
                __syncthreads();
            }}
        }}
"""
"""A wide world's levels in the step's walk (:func:`level_acting`): every warp of the block takes the level builder's
batches in turn (:func:`walk_levels`' turns), world ``world - SUB + k`` of the block, its walk's ``total`` acting
regions from ``s``."""

_ACTING = f"""    const int lane = LANE, world = tid / LANES, worlds = world_regions.shape[0];
    // A world's listed regions in its order, [s, end) (none past the worlds).
    const auto span = [&](int w, int& s, int& end) {{
        s = 0;
        end = 0;
        if (w < worlds) {{
            s = world_regions.data[w][0];
            end = world_order_end.data[w];
        }}
    }};
    // A world wider than a turn of its block's lanes is walked by every warp of the block, a part each (GROUPS: the
    // block's warps, SUB: this warp's; one on the CPU, whose one thread walks a world).
    const auto wide = [&](int n) {{ return GROUPS > 1 && n > STRIDE * GROUPS; }};
{WALK_PARTS}
    int s0, end;
    span(world, s0, end);
    int acting = 0;
    if (end > s0 && !wide(end - s0)) {{
        acting = count_part(s0, end);
        place_part(s0, s0, end, 0, acting);
    }}
    // The block's wide worlds in turn, a part a warp, each then levelled by the block's warps in turn (the level
    // builder's turns: the same levels and ranks as one warp's pass).
    for (int k = 0; k < GROUPS; ++k) {{
        int s, e;
        span(world - SUB + k, s, e);
        if (!wide(e - s)) continue;
        const int total = walk_wide(s, e, GROUPS, SUB);
        if (k == SUB) acting = total;
{indent(device_branches(_WIDE_LEVELS, "        // The CPU's one thread walks no world wide (GROUPS is one).\n"), "    ")}    }}
    if (end <= s0) {{
        if (world < worlds && lane == 0) world_levels.data[world] = 0;
        return;
    }}
    // A narrow world's levels by its warp.
    if (wide(end - s0)) return;
    SYNC();
{walk_levels("    ")}
"""
"""The step's walk and its levels (:func:`level_acting`), a world a warp of a block of :data:`_ACTING_BLOCK`."""


@wp.func_native(
    dual_native(
        device_branches(
            "    const auto BLOCK_SYNC = []() { __syncthreads(); };\n", "    const auto BLOCK_SYNC = []() {};\n"
        )
        + _ACTING,
        preludes=(lane_group(int(_WORLD_LANES)), LANE_WORDS, CPU_MATH, CPU_WORDS),
    )
)
def _walk_acting(
    tid: int,
    world_regions: wp.array[wp.vec2i],
    world_order_end: wp.array[int],
    reg_body: wp.array[wp.vec2i],
    reg_state: wp.array[int],
    reg_order: wp.array[int],
    body_level: wp.array[int],
    reg_level: wp.array[int],
    reg_rank: wp.array[int],
    reg_after: wp.array[wp.vec2i],
    reg_walk: wp.array[int],
    level_end: wp.array[int],
    level_region: wp.array[int],
    world_levels: wp.array[int],
): ...


@wp.kernel(enable_backward=False, module="unique")
def level_acting(
    world_regions: wp.array[wp.vec2i],
    world_order_end: wp.array[int],
    reg_body: wp.array[wp.vec2i],
    reg_state: wp.array[int],
    reg_order: wp.array[int],
    body_level: wp.array[int],
    reg_level: wp.array[int],
    reg_rank: wp.array[int],
    reg_after: wp.array[wp.vec2i],
    reg_walk: wp.array[int],
    level_end: wp.array[int],
    level_region: wp.array[int],
    world_levels: wp.array[int],
):
    """Each step, a world's walk of its regions' order (:func:`level_regions`) at the step's fill: the regions that
    can act by the exact levels of the order, the left-out ones (:data:`REGION_LEFT`) after them, a world a warp of a
    block of :data:`_ACTING_BLOCK` threads (one thread on the CPU).

    A sweep passes a left-out region (its turn writes nothing) and its end tests it (:func:`.sweep_routes
    .region_verify`), so a level of theirs would cost every sweep a level's turn and barrier for nothing; in a pile
    they are most of the regions (speculative pairs none of whose contacts can close) and most of the order's levels.
    The walk (``reg_walk``, the world's span ``[s, world_order_end)``) holds the acting regions first and the left-out
    ones after them, each in the order's sequence; the acting ones' levels are the order's own on them, so the sweeps
    take the order exactly on the regions that act. Where the verify opens a left-out region it makes the walk and its
    levels anew (:func:`.sweep_routes.region_verify`), so the opened region takes its place.

    The walk: a world's warp counts the acting regions of its order, then places each region by its lane ballots; a
    world wider than a turn of the block's lanes takes every warp of the block, a part of its order each, the parts'
    counts giving each part's first places, so a big world's walk is spread over the block. The levels: a region's
    level is one past the last level of a region before it on either of its bodies, so a level's regions share no body
    and a sweep that takes the levels in turn, a level's regions at once, is the sequential sweep of the order itself;
    the world's warp takes them by its batches (:func:`walk_levels`). The span ``[s, t)`` holds the acting regions by
    level (``level_region``) and, at ``s + L``, the end of level ``L`` (``level_end``); ``world_levels`` the count.
    """
    _walk_acting(
        wp.tid(),
        world_regions,
        world_order_end,
        reg_body,
        reg_state,
        reg_order,
        body_level,
        reg_level,
        reg_rank,
        reg_after,
        reg_walk,
        level_end,
        level_region,
        world_levels,
    )


# ---------------------------------------------------------------------------------------------------------------------
# The step's regions: their storage and launches
# ---------------------------------------------------------------------------------------------------------------------

_REGION_FIELDS = (
    ("head_size", wp.int32, 1),
    ("listed", wp.int32, 1),
    ("reg_place", wp.vec4i, 1),
    ("reg_head", wp.vec2i, 1),
    ("reg_frame", wp.mat33, 1),
    ("reg_arm", wp.vec3, 1),
    ("reg_arm_b", wp.vec3, 1),
    ("reg_body", wp.vec2i, 1),
    ("reg_cand", wp.vec2i, 1),
    ("reg_law", wp.vec2, 1),
    ("reg_bf", wp.vec3, 1),
    ("reg_kind", wp.int32, 1),
    ("reg_row", wp.int32, 1),
    ("reg_wnn", wp.mat33, 1),
    ("reg_wnf", wp.mat33, 1),
    ("reg_wff", wp.mat33, 1),
    ("reg_ball_values", wp.vec3, 1),
    ("reg_ball_vectors", wp.mat33, 1),
    ("reg_ginv", wp.mat33, 1),
    ("reg_k", wp.mat33, 1),
    ("reg_lk", wp.mat33, 1),
    ("reg_lw", wp.mat33, 1),
    ("cand", wp.vec4, 1),
    ("cand_floor", wp.float32, 1),
    ("cand_row", wp.int32, 1),
    ("cand_contact", wp.int32, 1),
    ("reg_wrench", wp.vec3, 1),
    ("reg_phi", wp.vec3, 1),
    ("reg_set", wp.vec3i, 1),
    ("reg_spring", wp.vec3, 1),
    ("reg_state", wp.int32, 1),
    ("reg_stamp", wp.int32, 1),
    ("reg_bound", wp.vec2, 1),
    ("reg_level", wp.int32, 1),
    ("reg_rank", wp.int32, 1),
    ("reg_after", wp.vec2i, 1),
    ("reg_order", wp.int32, 1),
    ("reg_walk", wp.int32, 1),
    ("level_region", wp.int32, 1),
    ("level_end", wp.int32, 1),
    ("reg_stage", wp.vec3i, 1),
)
"""The regions' stream, by contact row of the pool: a region's record and state at its place, a candidate's at its
own (no step holds more regions or candidates than contacts)."""


class Regions:
    """The free bodies' regions of a step (the module's statement): the free bodies' tables and bases, the regions'
    stream, and the launches that fill and sweep them.

    Args:
        model: The solver's model.
        forest: The forest plan.
        placement: The placement, whose contact pool sizes the stream and whose row store holds the candidates'
            impulses.
        factor: The tree factor (the walk the bases are read from).
        options: The checked options.
    """

    def __init__(self, model, forest, placement, factor, options, *, leave_out: bool = True):
        self.model, self.forest, self.placement, self.factor, self.options = model, forest, placement, factor, options
        # Whether a region that cannot act waits for the sweeps' end (fill_regions; a test pin turns it off).
        self.leave_out = leave_out
        device = model.device
        # The free bodies are the forest's: those that respond, in its order. A prescribed free body is no row's side and
        # holds no region.
        free_art = np.zeros(0, dtype=np.int32)
        if forest.free_rigid_body_count:
            bodies = forest.free_rigid_body_indices.numpy()
            free_art = forest.body_to_articulation.numpy()[bodies].astype(np.int32)
        count = int(free_art.size)
        self.count = count
        art_free = np.full(max(int(forest.is_free_rigid_host.size), 1), -1, dtype=np.int32)
        art_free[free_art] = np.arange(count, dtype=np.int32)
        worlds = max(int(forest.world_count), 1)
        world = np.asarray(forest.articulation_world)[free_art]
        order = np.argsort(world, kind="stable").astype(np.int32)
        start = np.searchsorted(world[order], np.arange(worlds + 1)).astype(np.int32)
        offsets = forest.articulation_world_dof_offset.numpy()
        self.free_art = wp.array(free_art, dtype=wp.int32, device=device)
        self.art_free = wp.array(art_free, dtype=wp.int32, device=device)
        self.world_free = wp.array(order if count else np.zeros(1, dtype=np.int32), dtype=wp.int32, device=device)
        self.world_free_start = wp.array(start, dtype=wp.int32, device=device)
        # The listing's lane group a world (place_bodies): a lane a free body, at most a warp; one thread on the CPU.
        most = max(int(np.diff(start).max()) if count else 1, 1)
        self.place_lanes = min(1 << (most - 1).bit_length(), 32) if device.is_cuda else 1
        self.body_world = wp.array(world if count else np.zeros(0, dtype=np.int32), dtype=wp.int32, device=device)
        self.body_first = wp.array(offsets[free_art], dtype=wp.int32, device=device)
        self.body_dof = wp.array(
            np.asarray(forest.articulation_dof_start_host)[free_art], dtype=wp.int32, device=device
        )
        self.body_basis = wp.zeros((count, 6), dtype=wp.spatial_vector, device=device)
        self.body_inertia = wp.zeros((count, 3), dtype=wp.mat33, device=device)
        self.body_twist = wp.zeros(count, dtype=wp.spatial_vector, device=device)
        # Each free body's twist at a sweep's end, formed once a body for the sweeps' end test of the left-out regions.
        self.body_end_twist = wp.zeros(count, dtype=wp.spatial_vector, device=device)
        # A body no world lists (it has no world) is open: only a world's sweep may visit its regions.
        self.body_open = wp.ones(count, dtype=wp.int32, device=device)
        self.body_count = wp.zeros((count, 3), dtype=wp.int32, device=device)
        self.body_cand = wp.zeros(count, dtype=wp.int32, device=device)
        self.body_seen = wp.zeros(count, dtype=wp.spatial_vector, device=device)
        self.body_version = wp.zeros(count, dtype=wp.int32, device=device)
        self.body_regions = wp.zeros(count, dtype=wp.vec2i, device=device)
        self.body_touch = wp.zeros(max(count, 1), dtype=wp.int32, device=device)
        self.body_pair = wp.zeros(count, dtype=wp.int32, device=device)
        self.lanes = wp.zeros(count, dtype=wp.int32, device=device)
        self.lane_change = wp.zeros(count, dtype=wp.spatial_vector, device=device)
        self.cursor = wp.zeros(5, dtype=wp.int32, device=device)
        self.fill_extent = wp.zeros(1, dtype=wp.int32, device=device)
        # Whether a step lists its regions anew ([0]) and whether the last listing fit the stream ([1]: none yet).
        self.relist = wp.array([1, 0], dtype=wp.int32, device=device)
        self.no_hold = wp.zeros(1, dtype=wp.int32, device=device)
        self.world_regions = wp.zeros(worlds, dtype=wp.vec2i, device=device)
        self.world_levels = wp.zeros(worlds, dtype=wp.int32, device=device)
        # Each world's end of its regions' order (level_regions), which each step's walk takes (level_acting).
        self.world_order_end = wp.zeros(worlds, dtype=wp.int32, device=device)
        self.body_level = wp.zeros(max(count, 1), dtype=wp.int32, device=device)
        # A body's claim in the sweeps' end remake of the levels (sweep_levels.level_pass's owner word): no lane.
        blocks = worlds * int(PAIR_BLOCKS)
        self.blk_pair = wp.full(blocks, wp.vec2i(-1, -1), dtype=wp.vec2i, device=device)
        self.blk_members = wp.zeros(blocks, dtype=wp.vec2i, device=device)
        self.blk_L = wp.zeros(blocks, dtype=wp.spatial_matrix, device=device)
        self.blk_d = wp.zeros(blocks, dtype=wp.vec3, device=device)
        self.blk_wrench = wp.zeros(2 * blocks, dtype=wp.spatial_vector, device=device)
        # Blocks are the law of compliant candidates only: a model whose shapes author no material lists none.
        flags = model.shape_flags.numpy() if model.shape_count else np.zeros(0, dtype=np.int32)
        self.blocks = bool((flags & int(ShapeFlags.CONTACT_MATERIAL)).any())
        self.blk_count = wp.zeros((worlds if self.blocks else 1, 256), dtype=wp.int32, device=device)
        self.blk_blob = wp.zeros(blocks, dtype=wp.vec4i, device=device)
        self.blk_head = wp.zeros(blocks, dtype=wp.int32, device=device)
        # The world kernels' lanes (a world a lane group: a warp on the GPU, one thread on the CPU), and form_blocks'
        # tiles: a block of its launch on the GPU, a world on the CPU (whose blocks run in order, a thread each).
        self.world_threads = worlds * (int(_WORLD_LANES) if device.is_cuda else 1)
        self.tile_threads = _WORLD_BLOCK if device.is_cuda else 1
        self.tiles = -(-self.world_threads // self.tile_threads)
        # The walk's whole blocks (level_acting: a block's warps meet where a world is wider than a turn of them).
        self.acting_threads = -(-self.world_threads // _ACTING_BLOCK) * _ACTING_BLOCK if device.is_cuda else worlds
        # The blocks' staged records (stage_blocks) in an arena that follows the listings' demand (serve_arena): the
        # listing's words (blk_words), the words mapped (arena_words, on the device) and the record form_blocks keeps
        # (the demand's high-water mark and the listings the arena was short of), in pinned memory the device writes
        # (one thread a listing) and the host reads without synchronizing.
        self.blk_words = wp.zeros(1, dtype=wp.int32, device=device)
        self.blk_place = wp.zeros(worlds, dtype=wp.vec4i, device=device)
        self.arena_words = wp.zeros(1, dtype=wp.int32, device=device)
        self.blk_site = OrderedTiles(self.tiles, device).site
        self._record_host = wp.zeros(2, dtype=wp.int32, device="cpu", pinned=device.is_cuda)
        self.arena_record = self._record_host
        if device.is_cuda:
            self.arena_record = wp.array(ptr=self._record_host.ptr, dtype=wp.int32, shape=(2,), device=device)
        self._short_seen = 0
        # Whether the arena's words were reallocated outside the service (_fit_arena): graphs that captured them are
        # stale.
        self._arena_stale = False
        self.arena = None
        if self.blocks:
            fields = (ContactField("blk_stage", wp.float32), ContactField("blk_istage", wp.int32))
            self.arena = ContactRows(
                fields,
                rows=ROW_QUANTUM,
                reserve=min(
                    device_row_limit(device, sum(f.row_bytes for f in fields)), *(f.row_limit() for f in fields)
                ),
                device=device,
                on_rows=self._on_arena,
                virtual=placement.contact_pool.growable,
            )
            # Virtual words hold every word their pages cover.
            self._grow_arena(ROW_QUANTUM)
            placement.contact_pool.serve(self.serve_arena)
        else:
            self.blk_stage = wp.zeros(1, dtype=wp.float32, device=device)
            self.blk_istage = wp.zeros(1, dtype=wp.int32, device=device)
        self.capacity = 0
        # The stream's capacity on the device: the pool's ready rows, which follow its growth between captures.
        self.ready = placement.contact_pool.ready_rows
        if self.ready is None:
            self.ready = wp.zeros(1, dtype=wp.int32, device=device)
        self.rows = placement.contact_pool.rows(
            [ContactField(name, dtype, per_contact=per) for name, dtype, per in _REGION_FIELDS], on_rows=self._on_rows
        )

    def _on_rows(self, rows) -> None:
        """Take the stream's arrays at the contact pool's ready rows, on creation and after each growth: the next step
        lists its regions anew."""
        rows.publish(self)
        self.relist.zero_()
        self.capacity = int(rows.rows)
        if self.placement.contact_pool.ready_rows is None:
            self.ready.fill_(self.capacity)

    def _on_arena(self, arena) -> None:
        """Take the arena's whole reservation, which the kernels bound by the words mapped (``arena_words``)."""
        self.blk_stage = arena.reserved["blk_stage"]
        self.blk_istage = arena.reserved["blk_istage"]

    def serve_arena(self) -> bool:
        """Grow the blocks' arena to the listings' demand, outside capture (:meth:`.ContactPool.serve`): past
        :data:`~newton._src.core.contact_pool.GROW_THRESHOLD` of its words, to
        :data:`~newton._src.core.contact_pool.HEADROOM` words a word of the demand's high-water mark, which
        :func:`form_blocks` records in pinned memory (read without synchronizing: it lags the replays in flight). The
        words reach the device in stream order, after their pages are mapped. Warns of listings the arena was short
        of (their last worlds formed no block). Returns whether graphs that captured the arena must be recaptured
        (words that growth reallocates)."""
        record = self._record_host.numpy()
        demand, short = int(record[0]), int(record[1])
        if short > self._short_seen:
            warnings.warn(
                f"The blocks' arena ({self.arena.rows} words) was short of {short - self._short_seen} listing(s), up to "
                f"{demand} words: their last worlds formed no block; it grows for the next",
                NewtonWarning,
                stacklevel=2,
            )
            self._short_seen = short
        stale, self._arena_stale = self._arena_stale, False
        target = grown_rows(demand, self.arena.rows, self.arena.reserve)
        if target <= self.arena.rows:
            return stale
        self._grow_arena(target)
        return stale or not self.arena.virtual

    def _fit_arena(self) -> None:
        """Outside capture, grow the arena to the listing :func:`form_blocks` just placed before its blocks are listed
        (synchronizes): to :data:`~newton._src.core.contact_pool.HEADROOM` words a word of it, as a measured demand
        sizes the contact pool. Words that growth reallocates make captured graphs stale (:meth:`serve_arena`)."""
        demand = int(self.blk_words.numpy()[0])
        if demand > self.arena.rows:
            self._grow_arena(sized_rows(demand, self.arena.rows, self.arena.reserve))
            self._arena_stale = self._arena_stale or not self.arena.virtual

    def _grow_arena(self, words: int) -> None:
        """Map (or allocate) ``words`` words of the arena and publish them to the device in stream order."""
        self.arena_words.fill_(_grow_rows([self.arena], words))

    def arena_status(self) -> dict[str, int]:
        """The blocks' arena: its words, the demand's high-water mark and the listings it was short of. Synchronizes."""
        wp.synchronize_device(self.model.device)
        record = self._record_host.numpy()
        words = 0 if self.arena is None else self.arena.rows
        return {"words": words, "demand": int(record[0]), "short_listings": int(record[1])}

    def bases(self, v_hat: wp.array, contacts) -> None:
        """Each free body's basis (:func:`free_body_basis`), on a step with contacts: it reads the factor's walk and the
        predictor's ``v_hat`` only, so it runs from the predictor on, before the regions are listed (:meth:`list`)."""
        if contacts is None or contacts.rigid_contact_count is None or contacts._rigid_contact_rows <= 0:
            return
        wp.launch(
            free_body_basis,
            dim=self.count,
            inputs=[
                self.free_art,
                self.factor.walk_view(),
                self.factor.joint_S_s,
                self.forest.articulation_dof_start,
                v_hat,
            ],
            outputs=[self.body_basis, self.body_inertia, self.body_twist],
            device=self.model.device,
        )

    def list(self, solver, state_in, contacts, dt: float) -> None:
        """The step's regions, once the rows' kinds are written and the patch link made their rings, and each free
        body's basis (:meth:`bases`).

        Every step: the checks of the listing it holds
        (:func:`begin_listing`, :func:`check_contacts`, :func:`check_bodies`). Where the patch builder made the contact
        frame's regions anew, or a check failed, the step lists them anew: the regions marked and counted a contact
        (:func:`mark_regions`), each world's bodies placed in the stream (:func:`place_bodies`), the regions placed
        and ordered a body with their candidates' contacts (:func:`place_regions`, :func:`order_regions`), then,
        after the fill, the frame's blocks, depths and order (:func:`form_blocks`, :func:`level_depths`,
        :func:`level_regions`). Every step forms
        each region at the step's rows and poses (:func:`fill_regions`) and its blocks' responses and records
        (:func:`factor_blocks`, :func:`stage_blocks`)."""
        from .contact_input import bind as bind_contact_input  # noqa: PLC0415
        from .friction_patches import patch_row_law  # noqa: PLC0415
        from .row_records import bind as bind_dense_rows  # noqa: PLC0415

        placement, forest, device = self.placement, self.forest, self.model.device
        pool = placement.contact_pool
        if contacts is None or contacts.rigid_contact_count is None or contacts._rigid_contact_rows <= 0:
            # No region: the stream empty, and the next step with contacts lists anew.
            for array in (
                self.cursor,
                self.body_regions,
                self.world_regions,
                self.world_levels,
                self.world_order_end,
            ):
                array.zero_()
            wp.launch(
                begin_listing,
                dim=max(self.count, 1),
                inputs=[self.no_hold],
                outputs=[self.relist, self.body_seen, self.body_version, self.body_touch],
                device=device,
            )
            self.relist.zero_()
            return
        wp.launch(
            begin_listing,
            dim=max(self.count, 1),
            inputs=[solver.laws.friction_patches.held_regions()],
            outputs=[self.relist, self.body_seen, self.body_version, self.body_touch],
            device=device,
        )
        rows, bias = bind_dense_rows(placement), solver.laws.bias(self.options, dt)
        data = bind_contact_input(solver, state_in, self.factor, contacts, dt)
        mf_max, pitch = int(placement.mf_max_constraints), int(placement.line_rows)
        # Sized for the pool's launch rows: a capture's replays run them at the live count (ContactPool.launch).
        threads = min(pool.launch_rows(), _THREAD_CAP)
        live = {"extent": contacts.rigid_contact_count, "clamp": True}
        pool.launch(
            check_contacts,
            threads,
            inputs=[data, threads, self.art_free, self.listed],
            outputs=[self.body_touch, self.relist],
            **live,
        )
        wp.launch(
            check_bodies,
            dim=self.count,
            inputs=[self.body_pair],
            outputs=[self.body_open, self.body_touch, self.relist],
            device=device,
        )
        wp.launch(
            clear_layout,
            dim=max(self.count, 5),
            inputs=[self.relist],
            outputs=[self.cursor, self.blk_words, self.body_count, self.body_regions, self.body_pair],
            device=device,
        )
        pool.launch(
            mark_regions,
            threads,
            inputs=[self.relist, data, rows, mf_max, threads, self.art_free],
            outputs=[self.head_size, self.listed, self.body_pair, self.body_count],
            **live,
        )
        wp.launch(
            place_bodies,
            dim=forest.world_count * self.place_lanes,
            inputs=[
                self.relist,
                self.world_free_start,
                self.world_free,
                self.body_touch,
                self.body_pair,
                self.ready,
                self.body_count,
                self.place_lanes,
            ],
            outputs=[self.cursor, self.body_open, self.body_regions, self.body_cand, self.lanes, self.world_regions],
            device=device,
        )
        pool.launch(
            place_regions,
            threads,
            inputs=[self.relist, data, rows, pitch, threads, self.art_free, self.head_size, self.body_regions],
            outputs=[self.body_count, self.reg_place],
            **live,
        )
        pool.launch(
            order_regions,
            threads,
            inputs=[
                self.relist,
                self.cursor,
                threads,
                data,
                patch_row_law(solver),
                self.body_world,
                self.body_regions,
                self.body_cand,
                self.reg_place,
            ],
            outputs=[self.reg_head, self.reg_cand, self.reg_kind, self.cand_contact, self.listed],
            **live,
        )
        # The fill runs whole lane groups over the step's regions (publish_listing), published after the listing
        # placed them: a replay follows them through a new updater.
        lanes = int(_FILL_LANES) if device.is_cuda else 1
        fill_threads = -(-threads // lanes) * lanes
        wp.launch(
            publish_listing,
            dim=self.world_regions.shape[0],
            inputs=[lanes],
            outputs=[self.cursor, self.fill_extent, self.world_regions],
            device=device,
        )
        pool.begin_updates()
        pool.launch(
            fill_regions,
            fill_threads,
            inputs=[
                rows,
                bias,
                data,
                patch_row_law(solver),
                placement.mf_constraint_count,
                placement.mf_contact_rows_end,
                placement.body_base,
                mf_max,
                pitch,
                self.cand_contact,
                self.art_free,
                self.body_twist,
                self.body_inertia,
                float(self.options.pgs_cfm),
                self.cursor,
                fill_threads,
                self.reg_head,
                self.reg_cand,
                int(self.leave_out),
                solver.laws.friction_patches.current.valid,
                solver.laws.friction_patches.current.source,
            ],
            outputs=[
                self.reg_frame,
                self.reg_arm,
                self.reg_arm_b,
                self.reg_body,
                self.reg_law,
                self.reg_bf,
                self.reg_kind,
                self.reg_row,
                self.reg_wnn,
                self.reg_wnf,
                self.reg_wff,
                self.reg_ball_values,
                self.reg_ball_vectors,
                self.reg_ginv,
                self.reg_k,
                self.reg_lk,
                self.reg_lw,
                self.cand,
                self.cand_floor,
                self.cand_row,
                self.reg_wrench,
                self.reg_phi,
                self.reg_set,
                self.reg_spring,
                self.reg_state,
                self.reg_bound,
            ],
            block_dim=_FILL_SHAPE.block,
            extent=self.fill_extent,
            scale=lanes,
            clamp=True,
        )
        world_threads = self.world_threads
        if self.blocks:
            wp.launch(
                form_blocks,
                # Whole tiles: every thread of a tile takes part in its scan.
                dim=self.tiles * self.tile_threads,
                inputs=[
                    self.relist,
                    self.world_regions,
                    self.world_free_start,
                    self.world_free,
                    self.reg_body,
                    BLOCK_CLOSING,
                    self.reg_cand,
                    self.cand,
                    self.reg_kind,
                    self.cand_floor,
                    self.tile_threads,
                    self.tiles,
                    self.blk_site,
                ],
                outputs=[self.body_level, self.blk_count, self.blk_words, self.blk_place, self.arena_record],
                device=device,
                block_dim=_WORLD_BLOCK,
            )
            if not capturing(device):
                # Outside capture the arena holds the listing before its blocks are listed: none is left out.
                self._fit_arena()
            wp.launch(
                list_blocks,
                dim=world_threads,
                inputs=[
                    self.relist,
                    self.world_regions,
                    self.world_free_start,
                    self.reg_body,
                    self.reg_cand,
                    self.body_level,
                    self.blk_place,
                    self.blk_words,
                    self.arena_words,
                ],
                outputs=[
                    self.arena_record,
                    self.blk_blob,
                    self.blk_head,
                    self.reg_stage,
                    self.reg_kind,
                    self.blk_pair,
                    self.reg_state,
                ],
                device=device,
                block_dim=_WORLD_BLOCK,
            )
            wp.launch(
                factor_blocks,
                dim=self.blk_pair.shape[0],
                inputs=[self.blk_pair, self.blk_head, self.reg_body, self.reg_arm, self.reg_arm_b, self.body_inertia],
                outputs=[self.blk_L, self.blk_d, self.blk_wrench],
                device=device,
            )
        wp.launch(
            level_depths,
            dim=self.acting_threads,
            inputs=[
                self.relist,
                self.world_regions,
                self.world_free_start,
                self.world_free,
                self.reg_body,
                self.reg_kind,
            ],
            outputs=[self.body_level],
            device=device,
            block_dim=_ACTING_BLOCK,
        )
        wp.launch(
            level_regions,
            dim=world_threads,
            inputs=[
                self.relist,
                self.cursor,
                self.world_regions,
                self.reg_body,
                self.reg_kind,
            ],
            outputs=[
                self.body_level,
                self.reg_level,
                self.reg_order,
                self.level_end,
                self.world_order_end,
                self.blk_members,
            ],
            device=device,
            block_dim=_WORLD_BLOCK,
        )
        # Every step: the walk of the order at the step's fill, the acting regions by their levels.
        wp.launch(
            level_acting,
            dim=self.acting_threads,
            inputs=[self.world_regions, self.world_order_end, self.reg_body, self.reg_state, self.reg_order],
            outputs=[
                self.body_level,
                self.reg_level,
                self.reg_rank,
                self.reg_after,
                self.reg_walk,
                self.level_end,
                self.level_region,
                self.world_levels,
            ],
            device=device,
            block_dim=_ACTING_BLOCK,
        )
        if self.blocks:
            pool.launch(
                stage_blocks,
                threads,
                inputs=[
                    self.cursor,
                    threads,
                    self.reg_stage,
                    self.blk_blob,
                    self.blk_pair,
                    self.blk_L,
                    self.reg_body,
                    self.reg_kind,
                    self.reg_frame,
                    self.reg_arm,
                    self.reg_arm_b,
                    self.reg_cand,
                    self.reg_law,
                    self.reg_bf,
                    self.reg_row,
                    self.reg_wff,
                    self.reg_ball_values,
                    self.reg_ball_vectors,
                    self.cand,
                    self.cand_row,
                    float(self.options.pgs_cfm),
                ],
                outputs=[self.blk_stage, self.blk_istage],
                **live,
            )

    def sweep_closed(self) -> None:
        """The closed bodies' sweeps (:func:`sweep_closed_bodies`), a lane a free body: each stores its body's change
        (:meth:`add_closed`). They touch nothing another sweep touches, so they may run beside them."""
        if self.count == 0:
            return
        impulses = self.placement.impulses
        device = self.model.device
        # A grid over the list (a warp a body at most), at most the warps the multiprocessors keep at the line.
        closed = shape(
            dataclasses.replace(_CLOSED_SHAPE_WORK, items=self.count * int(CLOSED_WARP)), memory.device(device)
        )
        threads = closed.grid * closed.block
        wp.launch(
            sweep_closed_bodies,
            dim=threads,
            inputs=[
                threads,
                self.cursor,
                self.lanes,
                self.body_regions,
                self.body_inertia,
                self.body_basis,
                self.reg_frame,
                self.reg_arm,
                self.reg_cand,
                self.reg_law,
                self.reg_bf,
                self.reg_kind,
                self.reg_row,
                self.reg_wnn,
                self.reg_wnf,
                self.reg_wff,
                self.reg_ball_values,
                self.reg_ball_vectors,
                self.reg_ginv,
                self.reg_k,
                self.reg_lk,
                self.reg_lw,
                self.cand,
                self.cand_floor,
                self.cand_row,
                int(self.options.pgs_iterations),
                float(self.options.pgs_cfm),
            ],
            outputs=[
                self.reg_wrench,
                self.reg_phi,
                self.reg_set,
                self.reg_spring,
                self.reg_state,
                self.reg_bound,
                SolverArrays.line_flat(impulses),
                self.lane_change,
            ],
            device=device,
            block_dim=closed.block,
        )

    def add_closed(self, du: wp.array) -> None:
        """The closed bodies' changes into the walk's ``du`` (:func:`add_closed_changes`), after every sweep."""
        if self.count == 0:
            return
        wp.launch(
            add_closed_changes,
            dim=self.count,
            inputs=[self.cursor, self.lanes, self.body_dof, self.lane_change],
            outputs=[du],
            device=self.model.device,
        )

    def audit(self, coordinates: wp.array, velocity: wp.array) -> None:
        """The regions' rows' velocity terms at the published velocity (its walk coordinates ``coordinates``) into the
        audit's free rows' terms ``velocity`` (:func:`audit_regions`), with the candidates' diagonals."""
        placement = self.placement
        wp.launch(
            audit_regions,
            dim=self.count + int(self.forest.world_count),
            inputs=[
                self.count,
                self.body_world,
                self.body_open,
                self.body_regions,
                self.world_regions,
                int(placement.line_rows),
                placement.dense_first,
                placement.body_base,
                coordinates,
                self.body_first,
                self.body_basis,
                self.body_inertia,
                self.reg_frame,
                self.reg_arm,
                self.reg_arm_b,
                self.reg_body,
                self.reg_cand,
                self.reg_kind,
                self.reg_row,
                self.cand,
                self.cand_row,
            ],
            outputs=[placement.diag, velocity],
            device=self.model.device,
        )

    def operands(self) -> dict:
        """The stream as the general sweep's region phase takes it (:data:`.sweep_routes.REGION_OPERANDS`)."""
        names = "world_regions world_levels world_order_end level_end level_region reg_order reg_walk reg_level"
        names += " reg_rank reg_after body_level body_first body_basis"
        names += " reg_frame reg_arm reg_arm_b reg_body reg_cand reg_law reg_wnn reg_wnf reg_wff reg_ball_values"
        names += " reg_ball_vectors reg_ginv reg_k reg_lk reg_lw"
        names += " reg_bf reg_kind reg_row cand cand_floor cand_row reg_wrench reg_phi reg_set reg_spring reg_state reg_stamp"
        names += " reg_bound body_seen body_version world_free_start world_free body_end_twist"
        names += " blk_pair blk_blob blk_L blk_d blk_wrench blk_stage blk_istage"
        return {**{name: getattr(self, name) for name in names.split()}, "region_cfm": float(self.options.pgs_cfm)}


@wp.func
def audit_region(
    g: int,
    world: int,
    pitch: int,
    world_line: wp.array[int],
    base: wp.array[int],
    coordinates: wp.array2d[float],
    body_first: wp.array[int],
    body_basis: wp.array2d[wp.spatial_vector],
    body_inertia: wp.array2d[wp.mat33],
    reg_frame: wp.array[wp.mat33],
    reg_arm: wp.array[wp.vec3],
    reg_arm_b: wp.array[wp.vec3],
    reg_body: wp.array[wp.vec2i],
    reg_cand: wp.array[wp.vec2i],
    reg_kind: wp.array[int],
    reg_row: wp.array[int],
    cand: wp.array[wp.vec4],
    cand_row: wp.array[int],
    diag: wp.array2d[float],
    velocity: wp.array2d[float],
):
    """Region ``g``'s rows' velocity terms at the published velocity (its walk coordinates, ``coordinates``), into
    the audit's free rows' terms: each candidate's ``a . N`` and the friction rows' ``F``, with each candidate's own
    response as its row's diagonal."""
    frame = reg_frame[g]
    n = frame[0]
    t0 = frame[1]
    t1 = frame[2]
    sides = reg_body[g]
    kind = reg_kind[g]
    sign = float(1.0)
    if (kind & KIND_SECOND) != 0:
        sign = -1.0
    sn = wp.vec3(0.0, 0.0, 0.0)
    sf = wp.vec3(0.0, 0.0, 0.0)
    Wnn = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for side in range(2):
        f = sides[side]
        if f < 0:
            continue
        first = body_first[f]
        u = wp.spatial_vector()
        for k in range(6):
            u[k] = coordinates[world, first + k]
        v = wp.vec3(wp.dot(body_basis[f, 0], u), wp.dot(body_basis[f, 1], u), wp.dot(body_basis[f, 2], u))
        w = wp.vec3(wp.dot(body_basis[f, 3], u), wp.dot(body_basis[f, 4], u), wp.dot(body_basis[f, 5], u))
        arm = reg_arm[g]
        if side == 1:
            arm = reg_arm_b[g]
        tn, tf = frame_twist(v, w, arm, n, t0, t1)
        response, _c, _g = frame_response(body_inertia[f, 0], body_inertia[f, 1], body_inertia[f, 2], arm, n, t0, t1)
        Wnn += response
        sn += tn * sign
        sf += tf * sign
        sign = -sign
    # A row's place is absolute in the store; the world's rows run from its line (its run of the arena's lines).
    line = world_line[world]
    first = line * pitch
    span = reg_cand[g]
    for i in range(span[0], span[1]):
        record = cand[i]
        a = candidate_row(record)
        row = cand_row[i] - first
        velocity[world, row - base[line]] = wp.dot(a, sn)
        diag[line, row] = wp.dot(a, Wnn * a)
    friction = reg_row[g]
    if friction >= 0:
        row = friction - first - base[line]
        velocity[world, row] = sf[0]
        velocity[world, row + 1] = sf[1]
        if (kind & FRICTION_ROWS) == 3:
            velocity[world, row + 2] = sf[2]


@wp.kernel(enable_backward=False, module="unique")
def audit_regions(
    bodies: int,
    body_world: wp.array[int],
    body_open: wp.array[int],
    body_regions: wp.array[wp.vec2i],
    world_regions: wp.array[wp.vec2i],
    pitch: int,
    world_line: wp.array[int],
    base: wp.array[int],
    coordinates: wp.array2d[float],
    body_first: wp.array[int],
    body_basis: wp.array2d[wp.spatial_vector],
    body_inertia: wp.array2d[wp.mat33],
    reg_frame: wp.array[wp.mat33],
    reg_arm: wp.array[wp.vec3],
    reg_arm_b: wp.array[wp.vec3],
    reg_body: wp.array[wp.vec2i],
    reg_cand: wp.array[wp.vec2i],
    reg_kind: wp.array[int],
    reg_row: wp.array[int],
    cand: wp.array[wp.vec4],
    cand_row: wp.array[int],
    diag: wp.array2d[float],
    velocity: wp.array2d[float],
):
    """The audit's reader of the regions (:func:`audit_region`): a thread a free body for a closed body's regions,
    then a thread a world for its open ones."""
    tid = wp.tid()
    span = wp.vec2i(0, 0)
    world = int(-1)
    if tid < bodies:
        if body_open[tid] == 0:
            span = body_regions[tid]
            world = body_world[tid]
    else:
        world = tid - bodies
        span = world_regions[world]
    if world < 0:
        return
    for g in range(span[0], span[1]):
        audit_region(
            g, world, pitch, world_line, base, coordinates, body_first, body_basis, body_inertia, reg_frame, reg_arm, reg_arm_b,
            reg_body, reg_cand, reg_kind, reg_row, cand, cand_row, diag, velocity,
        )  # fmt: skip
