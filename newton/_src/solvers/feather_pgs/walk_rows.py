# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The one writer of the rows: every row a seed and a law, whitened by the walk, its placement a sink.

One unit walker writes every placement's rows (:data:`_SUPPORT`, the support writer's text). A unit is a contact's
rows walked together from its first (1, 3, or 4 under contact torsion), or a joint or link row alone
(:func:`unit_reader`); its seeds, a wrench at a body's frame or a covector at a coordinate (``WALK_WRENCH``,
:func:`joint_seeds`), walk up their root paths (``WALK_ROW``) into the placement's sink:

- **the support placement** (case K1, FL3.4): each side's entries in the packed rows by its support class, each
  footprint at its rank in the class's mask; the walkers stride over the step's unit list
  (:func:`support_units_kernel`, :func:`support_rows_kernel`);
- **the general placement** (case K6, FL3.3): each side's entries in the packed rows, at its coordinates or its
  support class's (:func:`packed_walker`), world-major with the bilateral blocks' closure (:func:`walked_rows_kernel`);
- **the sparse diagonal** (case K2, FL3.5): the arm's side into the row's dense part, a key of the star one step to
  the row's slot (:func:`slot_rows_kernel`, :func:`slot_header`);
- **the free bodies' rows** (the packed rows of the line from ``body_base``, six entries a side): their contact rows
  (:func:`write_free_body_rows`).

Each row's header is its diagonal ``|z|^2 + cfm`` (re-read where two seeds share a side or a side slips), its incident
velocity ``J v_hat`` and its rhs by the row law (:func:`.row_kernels.row_bias`). A wrench enters as the step's ``J``
(:attr:`.factor.walk.WalkTrees.now`, at the walk's frames). A slipping drive's ``K`` leaves the rows by its release
along its path (``R``, :func:`.tree_kinetic_state.border_solve`), which keeps every row inside its support.

No ``J`` is formed. The rows and the sweeps' leave share the walk's one frame (FL3_design §1.2); the sweeps' change
goes to the step's one leave (:func:`.factor.walk.walk_leave_kernel`).
"""

from __future__ import annotations

from functools import cache
from types import MappingProxyType
from typing import NamedTuple

import warp as wp

from ...core.execution import Buckets, Queue, Work, append, bucket_item, fill_lanes, shape
from ...core.memory import (
    CPU_STAGING_BYTES,
    HIDING_WARPS,
    STATIC_SHARED_BYTES,
    Buffer,
    Operand,
    Place,
    Staging,
    built_for,
    stage,
)
from . import field_group
from .contact_input import ContactFrame, ContactInput, contact_frame
from .contact_laws import CONTACT_SPIN_ROW, contact_row_entry, contact_row_frame, contact_seed, spin_seed
from .device_preludes import dual_native, lane_group, memory_words, substitute
from .factor.closure import CLOSURE_ROWS, close_world, closure_lanes, closure_staging
from .factor.fields import Preelim
from .factor.walk import (
    WALK_COORDINATE,
    WALK_FRAME,
    WALK_LINK,
    WalkRelease,
    WalkTrees,
    walk_prelude,
    walk_row_prelude,
    walk_tables,
)
from .field_group import Field
from .free_laws import FREE_LAW, free_row
from .friction_patches import PatchRowLaw
from .kernel_template import python_kernel
from .packed_rows import RowClasses, class_rank
from .projection_laws import friction_record
from .response_builds_rows import RowRecords, record_writers
from .row_build import (
    body_twist,
    contact_row_kind,
    contact_row_law,
    member_row_law,
    twist_incident,
    write_contact_row,
)
from .row_kernels import RowBias, row_bias, row_bias_words
from .row_laws import LINK_ROWS
from .row_records import (
    UNIT_CONTACT,
    UNIT_LIMIT,
    UNIT_LINK,
    UNIT_MIMIC,
    UNIT_SHIFT,
    DenseRows,
    RowSupport,
)
from .sweep_levels import tier_world
from .tree_scan import WALK_BOTH, held_fits, record_half

__all__ = [
    "SUPPORT_UNIT_LANES",
    "WRITE_REST",
    "WRITE_ROWS",
    "WRITE_TOPOLOGY",
    "JointSeeds",
    "RowSeeds",
    "RowSink",
    "RowUnit",
    "SlotRows",
    "UnitList",
    "UnitQueues",
    "bind_slot_rows",
    "free_body_sink",
    "packed_sink",
    "packed_walker",
    "row_seeds",
    "row_sink",
    "slot_rows_kernel",
    "slot_writer",
    "support_lanes",
    "support_rows_kernel",
    "support_threads",
    "support_units_kernel",
    "unit_list",
    "unit_reader",
    "walked_rows_kernel",
    "write_free_body_rows",
    "writer_kernel",
    "writer_lanes",
]


@wp.func
def body_wrench(walk: WalkTrees, body: int, direction: wp.vec3, point: wp.vec3, torque: bool) -> wp.spatial_vector:
    """The seed of a row acting on ``body`` along ``direction`` at ``point`` (a pure ``torque`` about it), by the
    contact law (:func:`.contact_laws.contact_seed`, :func:`.contact_laws.spin_seed`): a wrench at the body's frame, the
    factor's (:attr:`.tree_factor.WalkTrees.link`), where the walk shifts the step's columns the finish published to
    take the step's ``J``. The lever arm is the world point less the frame point, which is the articulation's (relative to
    its origin, :attr:`.tree_factor.WalkTrees.origin`); the law takes it from wherever it is formed."""
    if torque:
        return spin_seed(direction)
    j = walk.body_joint[body]
    frame = wp.vec3(walk.link[j, WALK_FRAME], walk.link[j, WALK_FRAME + 1], walk.link[j, WALK_FRAME + 2])
    return contact_seed(direction, (point - walk.origin[walk.joint_art[j]]) - frame)


@wp.struct
class JointSeeds:
    """What the rows' seeds read besides the contact input (:func:`joint_seeds`, a link row's wrenches): each body's
    articulation, each mimic's two coordinates and the second's coefficient, each link's primary and shadow bodies and
    the bodies' poses and centres of mass, a link row's points. A placement without links or mimics binds it empty."""

    body_to_articulation: wp.array[int]
    mimic_dof0: wp.array[int]
    mimic_dof1: wp.array[int]
    mimic_coef1: wp.array[float]
    link_primary: wp.array[int]
    link_shadow: wp.array[int]
    body_q: wp.array[wp.transform]
    body_com: wp.array[wp.vec3]


@wp.func
def joint_seeds(seeds: JointSeeds, kind: int, index: int):
    """A joint row's covector seeds by its law, from its unit source (``kind``, ``index``): a limit's ``+-e_dof`` at
    ``dof0`` (side 0 the lower, ``+``; side 1 the upper, ``-``), a mimic's ``e_f - c e_l`` with
    its second covector at ``dof1`` (-1 for none). Every writer's dispatch of a joint row."""
    dof0 = index // 2
    value0 = 1.0 - 2.0 * float(index - 2 * dof0)
    dof1 = int(-1)
    value1 = float(0.0)
    if kind == UNIT_MIMIC:
        dof0 = seeds.mimic_dof0[index]
        value0 = 1.0
        dof1 = seeds.mimic_dof1[index]
        value1 = -seeds.mimic_coef1[index]
    return dof0, value0, dof1, value1


@wp.struct
class RowSeeds:
    """The one writer's EMIT sink: a world whose Jacobi tier walks its rows in its prologue (bit ``t`` of ``tiers``: the
    tier of ``(width t, width (t + 1)]`` rows, :func:`.sweep_levels.tier_world` within ``bound``) runs there the law of
    its rows past its few topology rows (``topology``; :func:`emit_rows`, on the rows' unit sources, counts, records and
    the law's inputs) and keeps each row's seed, world-major a lane a row: its articulations and bodies (``ids``; a
    covector's ``(art, -2, dof0, dof1)``), its direction and torque flag (a covector's two values) and its point. The
    tier's walk adds a contact's bounce from its records and the step's ``dt`` and ``threshold``."""

    tiers: int
    bound: int
    width: int
    free_body_rows: wp.array[int]
    ids: wp.array2d[wp.vec4i]
    direction: wp.array2d[wp.vec4]
    point: wp.array2d[wp.vec4]
    dt: float
    threshold: float
    rows: DenseRows
    units: wp.array2d[int]
    counts: wp.array[int]
    data: ContactInput
    law: PatchRowLaw
    joint: JointSeeds
    bias: RowBias
    topology: wp.array[int]


@wp.func
def emits(seeds: RowSeeds, world: int, rows: int) -> bool:
    """Whether the world of ``rows`` rows takes the EMIT sink: its tier's reader walks them (:class:`RowSeeds`)."""
    if seeds.tiers == 0 or rows <= 0:
        return False
    if not tier_world(rows, seeds.free_body_rows[world], seeds.bound):
        return False
    return ((seeds.tiers >> ((rows - 1) // seeds.width)) & 1) != 0


@wp.func_native(dual_native("    SYNC();\n", preludes=(lane_group("lanes"),)))
def world_sync(lanes: int):
    """Synchronize this thread's world group of ``lanes`` lanes (a power of two up to 32, within a warp; nothing on the
    CPU, where one thread runs the world)."""


@wp.func_native(dual_native("    return ANY(flag);\n", preludes=(lane_group("lanes"),)))
def group_any(flag: bool, lanes: int) -> bool:
    """Whether any lane of this thread's world group of ``lanes`` lanes has ``flag`` (:func:`world_sync`'s group;
    ``flag`` itself on the CPU, where one thread runs the world)."""


def writer_lanes(rows: int, capacity: int, device, worlds: int = 0, entries: int = 0) -> int:
    """A world's lane group in the one writer: the smallest power of two at or above the rows its topology fixes
    (``rows``: links, mimics and limits; contacts stride over it), at most the row capacity and a warp, so a world's
    lanes synchronize within their warp (:func:`world_sync`); one thread on the CPU.

    ``entries``: where a closure follows the world's rows, the widest block's span, which its lanes hold a block's rows
    over (:func:`.factor.closure.closure_lanes`): the group takes at least those lanes.

    ``worlds``: where a world's lanes never meet (no closure follows its rows), the worlds the launch holds. Each row
    is then its lane's alone, and a few worlds of many rows spread them over the GPU (:func:`.core.execution.fill_lanes`,
    up to the row capacity) instead of a warp each: one world of 64 figures, whose topology fixes no row, had one
    thread write its every row. Many worlds keep the topology's lanes.

    A world's release runs serially on one of its lanes, so lanes beyond its rows idle there."""
    if not wp.get_device(device).is_cuda:
        return 1
    lanes = max(min(int(rows), int(capacity), 32), 1)
    lanes = max(1 << (lanes - 1).bit_length(), closure_lanes(entries) if entries else 1)
    if worlds > 0:
        lanes = fill_lanes(worlds, device, least=lanes, most=1 << (max(int(capacity), 1) - 1).bit_length())
    return lanes


WRITE_ROWS, WRITE_TOPOLOGY, WRITE_REST = wp.constant(0), wp.constant(1), wp.constant(2)
"""The one writer's parts (:func:`walked_rows_kernel`'s ``part``): every row, the rows a world's topology fixes, and the
rest with the closure."""

WRITER_BLOCK_ROWS = 1
"""The rows a lane of the topology part walks as one block (:func:`block_walker`): one, its seeds in one sweep."""

# Where a tier walks a world's rows (EMIT), the topology part stores its topology rows beside the contact pass only
# where they are few: a quarter of a warp's rows. The part's cost grows with the rows, while the tier's saving does not
# (one warp's covector branch), so a world with more leaves them to its tier's prologue walk, as its contacts.
TOPOLOGY_BESIDE = wp.constant(8)

WALKER_LINE = 80
"""The one walker's register line: a world-lane writer of the packed rows or the star's slots holds its walk at 80
registers, 24 warps a multiprocessor, for a latency-bound walk whose speed follows its resident warps."""


class WriterShape(NamedTuple):
    """One writer's iteration shape (a row of :data:`WRITERS`): its block and the register line its walk holds. Its
    launch bound on an architecture is the block at the line, the blocks a multiprocessor keeps there, and its register
    budget a lane the line the bound leaves (:class:`.core.execution.Work`)."""

    block: int
    line: int

    def _shape(self, device_arch):
        return shape(Work(0, block=self.block, registers=self.line), built_for(device_arch))

    def bounds(self, device_arch) -> tuple[int, int]:
        """The launch bound ``(block, blocks a multiprocessor)`` of a build for the architecture ``device_arch``."""
        return self._shape(device_arch).bounds

    def registers(self, device_arch) -> int:
        """The register budget a lane the bound leaves there."""
        return self._shape(device_arch).registers

    def stage(self, staging: Staging, device_arch) -> Staging:
        """``staging`` as the writer's block stages it (:func:`.core.memory.stage`): within the static shared memory a
        Python kernel declares (the CPU's stack budget there), at no resident warp its walk needs, each buffer it
        declines at its alternative place."""
        device = built_for(device_arch)
        budget = STATIC_SHARED_BYTES if device.cuda else CPU_STAGING_BYTES

        def warps(size: int) -> int:
            found = shape(Work(0, block=self.block, registers=self.line, shared=size), device)
            return found.blocks_per_sm * (found.block // 32)

        return stage(staging, warps, budget, HIDING_WARPS, lambda size: True, budget)


WRITERS = MappingProxyType(
    {
        "packed": WriterShape(128, WALKER_LINE),
        "packed_blocks": WriterShape(128, 96),
        "slots": WriterShape(256, WALKER_LINE),
        "support_units": WriterShape(256, 64),
        "support": WriterShape(128, 168),
        "free_body": WriterShape(256, 128),
    }
)
"""Every writer's iteration shape, by sink: what its lanes take, its block and its register line. Each writer's factory
takes the architecture its build is for (``device_arch``), its launch bound the line's there.

- **World lanes**, a world's lane group striding over its rows, a row a lane: the general writer's packed rows
  (:func:`walked_rows_kernel`; a group of :func:`writer_lanes`, whole groups a block of 128) at the walker's line; with
  bilateral blocks (``packed_blocks``) at 96, since its link rows hold a second point across the walk and its closure
  follows it (its stage as the block holds it, :func:`closure_place`); the star's slots
  (:func:`slot_rows_kernel`, a block a world) at the walker's line; the support
  placement's unit lister (:func:`support_units_kernel`) at 64.
- **The step's unit list**, two waves of the line over the GPU (:func:`support_threads`): the support writer
  (:func:`support_rows_kernel`) at 168, where its four-row walker and the friction triple's metric hold without
  spilling.
- **The free bodies' units**, their contacts, a unit a thread (its rows on up to four lanes where the contacts leave
  the threads idle), two waves of the line: the free-body writer (:func:`write_free_body_rows`) at 128.
"""


def closure_place(capacity: int, entries: int, device_arch) -> Place:
    """Where the one writer's closure keeps a block's staged rows (:func:`.factor.closure.closure_staging`, at most
    ``capacity`` rows over ``entries`` coordinates): the writer's block stage where it holds them
    (:meth:`WriterShape.stage`), else a line of global memory a world, with the same values."""
    writer = WRITERS["packed_blocks"]
    return writer.stage(closure_staging(capacity, entries, writer.block), device_arch).place(CLOSURE_ROWS)


def row_stage_place(entries: int, device_arch) -> Place:
    """Where the one writer's rows of ``entries`` entries are stored from (:data:`_STAGED`): the writer's block stage
    (:meth:`WriterShape.stage`), a row a thread, where it holds them at no resident warp its walk needs; else in place,
    each entry where the walk forms it."""
    writer = WRITERS["packed"]
    buffer = Buffer(ROW_STAGE, "float", writer.block * max(int(entries), 1), alternative=Place.GLOBAL)
    return writer.stage(Staging((buffer,)), device_arch).place(ROW_STAGE)


@cache
def unit_reader(links: bool, unit_rows: int = 1, contacts: bool = True, kinds: bool = True) -> wp.Function:
    """Every placement's unit reader (:func:`row_unit`). A contact's unit is its rows from its first, at most
    ``unit_rows``, from the contact's frame: the support placement's, whose unit list holds a contact's rows as one unit
    and whose first launch wrote their records (:func:`support_units_kernel`). With ``unit_rows`` 1 it is the row
    alone, its records written here by the contact law: the world-major writers', a lane a row. ``links``: with the link
    rows' seeds, where the writer closes bilateral blocks (the general placement's block variants); ``contacts``: with
    the contact rows' (not the topology part's, :data:`WRITE_TOPOLOGY`); ``kinds``: a contact row writes its kind too
    (not in a tier's prologue, :func:`emit_rows`, whose writer wrote it)."""
    read_contact = contact_unit(kinds)

    def row_unit(
        rows: DenseRows, data: ContactInput, law: PatchRowLaw, seeds: JointSeeds, line: int, slot: int, source: int
    ):
        """The unit at row ``slot`` by its law (its unit source ``source``): a contact's rows, its bodies, frame rows
        and points (:func:`.contact_input.contact_frame`; a row alone, its direction and point,
        :func:`.row_build.write_contact_row`; the spin row a torque about the normal); a link's row, the unit wrench at
        its two pieces' centres of mass (the shadow's negated; a pure torque for an angular row); a joint limit's or a
        mimic's covectors (:func:`joint_seeds`)."""
        kind = source >> UNIT_SHIFT
        index = source & ((1 << UNIT_SHIFT) - 1)
        unit = RowUnit()
        unit.line = line
        unit.slot = slot
        unit.rows = 1
        unit.art_b = -1
        unit.body_a = -1
        unit.body_b = -1
        unit.dof0 = -1
        unit.dof1 = -1
        if wp.static(contacts) and kind == UNIT_CONTACT:
            c = index // 4
            frame = contact_frame(data, law, c)
            if wp.static(unit_rows > 1):
                unit.row = index - 4 * c
                unit.rows = wp.min(data.slots_needed[c], wp.static(unit_rows))
                unit.frame = wp.matrix_from_rows(frame.normal, frame.tangent0, frame.tangent1)
                unit.friction_point = frame.friction_point
                unit.art_a = data.art0[c]
                unit.body_a = frame.body_a
                unit.art_b = data.art1[c]
                unit.body_b = frame.body_b
                unit.point = frame.point
                unit.point_b = frame.point
                if unit.row == CONTACT_SPIN_ROW:
                    unit.torque = 1
            else:
                unit = read_contact(data, law, frame, c, index - 4 * c, line, slot)
        elif wp.static(links) and kind == UNIT_LINK:
            k = index // LINK_ROWS
            row = index - LINK_ROWS * k
            # The row's axis by selects: written through a runtime index it would sit in local memory.
            axis = row % 3
            direction = wp.vec3(
                wp.where(axis == 0, 1.0, 0.0), wp.where(axis == 1, 1.0, 0.0), wp.where(axis == 2, 1.0, 0.0)
            )
            primary = seeds.link_primary[k]
            shadow = seeds.link_shadow[k]
            unit.art_a = seeds.body_to_articulation[primary]
            unit.body_a = primary
            unit.art_b = seeds.body_to_articulation[shadow]
            unit.body_b = shadow
            unit.frame = wp.matrix_from_rows(direction, direction, direction)
            unit.point = wp.transform_point(seeds.body_q[primary], seeds.body_com[primary])
            unit.point_b = wp.transform_point(seeds.body_q[shadow], seeds.body_com[shadow])
            unit.friction_point = unit.point
            if row >= 3:
                unit.torque = 1
        else:
            unit.art_a = rows.sides[line, slot][0]
            dof0, value0, dof1, value1 = joint_seeds(seeds, kind, index)
            unit.dof0 = dof0
            unit.value0 = value0
            unit.dof1 = dof1
            unit.value1 = value1
        return unit

    name = "row_unit" + ("_links" if links else "") + (f"_{unit_rows}" if unit_rows > 1 else "")
    name += ("" if contacts else "_topology") + ("" if kinds else "_law")
    row_unit.__name__ = row_unit.__qualname__ = name
    return wp.func(row_unit)


@cache
def held_row_writer(split: bool = False) -> wp.Function:
    """The one writer's held row (:func:`.step_plan.row_life`) for a line whose records are packed or ``split``
    (:func:`.response_builds_rows.record_writers`): ``held_row``."""
    _, _, write_held_record = record_writers(split)

    def held_row(
        rows: DenseRows,
        data: ContactInput,
        bias: RowBias,
        sink: RowSink,
        records: RowRecords,
        unit: RowUnit,
        line: int,
        slot: int,
        hold: int,
        row_turn: float,
    ):
        """Whether row ``slot`` (``unit``) holds on a substep ``hold`` substeps into its hold (the substeps since its
        pass formed it, through this one, :func:`.step_plan.row_life`): a contact row whose bodies' predicted spin
        (:func:`.row_build.body_twist`) turns them at most ``row_turn`` over them. A row the writer formed is exact only
        at the configuration that formed it (its whole walked response, the tree's coordinates), so a turned one is
        formed again. The turn is counted from the pass's first substep, a row formed again since alike, so a body past
        the bound forms its rows again on every later substep of its pass while its spin holds. A row that holds keeps
        its entries, diagonal and friction record and re-forms its rhs alone: its law's words at the current poses (the
        unit reader's), its incident velocity at its point from its bodies' twists (:func:`.row_build.twist_incident`)
        and its record's moving words (:func:`.response_builds_rows.record_writers`' ``write_held_record``)."""
        if unit.dof0 >= 0:
            return False
        twist_a = body_twist(data, unit.body_a, unit.art_a)
        twist_b = body_twist(data, unit.body_b, unit.art_b)
        spin = wp.max(wp.length(wp.spatial_bottom(twist_a)), wp.length(wp.spatial_bottom(twist_b)))
        if spin <= row_turn / (float(hold) * bias.dt):
            incident = twist_incident(
                data, twist_a, unit.art_a, twist_b, unit.art_b, unit.row, unit.point, unit.frame[0]
            )
            sink.row_incident[line, slot] = incident
            row_bias(rows, bias, line, slot, incident)
            write_held_record(records, rows, incident, line, slot)
            return True
        return False

    held_row.__name__ = held_row.__qualname__ = "held_row" + ("_split" if split else "")
    return wp.func(held_row)


@cache
def walked_rows_kernel(
    blocks: int,
    mimic_blocks: bool,
    side: bool,
    tables: tuple,
    block: int = 0,
    classes: bool = False,
    emit: bool = False,
    split: bool = False,
    *,
    entries: int = 0,
    closure: Place = Place.SHARED,
    refreshed: bool = False,
    stage: int = 0,
    device_arch,
) -> wp.Kernel:
    """The one writer of the general placement, world-major: a world's group of ``lanes`` lanes (:func:`writer_lanes`)
    writes its rows in the block primitive's phases (FL3_design §1.4, W9), the group synchronized between them:

    1. *rows*: a lane a row, every row of the world: a contact row's records by the contact law, then the row as its own unit
       (:func:`unit_reader`), walked by the one unit walker with the packed rows as its sink
       (:func:`packed_walker`; the spin row a torque), each side's slips released by the
       predictor's border's ``R`` (:func:`.tree_kinetic_state.border_solve`), then its rhs by the row law
       (:func:`.row_kernels.row_bias`). A row a lane, not a contact a lane: the world's lanes stay busy (the support
       placement's unit list spreads a contact's unit over the GPU instead, :func:`support_rows_kernel`);
    2. *closure* (``blocks``, the largest bilateral block's rows; 0 for none): the lanes close the world's blocks in
       turn (:func:`.factor.closure.close_world`; its rows are the links', and the mimics' with ``mimic_blocks``),
       each staged once over the lanes, closed there and written back, then correct every other row on each block its
       sides touch, a lane a row;
    3. *records*: each streamed row's record (:func:`.response_builds_rows.write_row_record`) where the row is final,
       each normal's ring parent included (formed with its kind): by its lane after its rhs, or, where the closure
       follows, by the world's lanes after it (:func:`.response_builds_rows.write_world_records`).

    The closure's seed stays a launch after the warm start's gather (:meth:`.tree_factor.TreeFactor.seed_blocks`). The
    closure runs in the launch that writes the world's last rows.

    ``part`` (:data:`WRITE_ROWS`, :data:`WRITE_TOPOLOGY`, :data:`WRITE_REST`): the rows a world's topology fixes (its
    links, mimics and limits, the slots below its topology bound ``topology[world]``,
    :meth:`.rows.RowLaws.bound_topology`) are known before the contacts, so a launch writes them alone, beside the
    contact pass, a second the rest and the closure (``emit``: only a few, :data:`TOPOLOGY_BESIDE`; its tier the rest).

    ``hold``: on a substep that holds its rows (:func:`.step_plan.row_life`), the substeps since the pass formed
    them, through this one (0 on a substep that forms them). Where its world keeps its contacts' slots
    (``world_held``, :data:`.placement.CONTACT_PASS`) and has no closure, the rest part holds each contact row whose
    bodies' predicted turn over the hold is within ``row_turn`` (``contact_row_turn``, :func:`held_row`): it keeps its
    entries, diagonal and friction record and re-forms its rhs alone, as the free bodies' writer does
    (:func:`free_body_contact_rows`); every other row walks as on a substep that forms them. A warp of the lane group
    none of whose rows walks skips the walk (:func:`group_any` over the warp): the walk's store, record and Gram are a
    warp's (:data:`_STAGED`), so no warp waits for another's walk.

    ``side``: whether the model's records can have a side (:attr:`.tree_factor.TreeFactor.walk_side`); ``tables``: the
    walking classes' path tables (:func:`.factor.walk.walk_prelude`), each tree's path read from constant memory by its
    class.

    ``block`` (the topology part's kernel, :data:`WRITE_TOPOLOGY`; 0 for the others): a lane takes ``block``
    consecutive rows and walks its covector rows (limits, mimics) as one block, each tree's in one
    sweep (:func:`block_walker`), a link row by the unit walker.

    ``classes``: each row stored by its support class (:func:`.packed_rows.row_classes`, :func:`packed_walker`), its
    classes' word beside it (which its record takes, :func:`.response_builds_rows.write_row_record`).

    ``emit``: a tier of the class takes the EMIT sink (:class:`RowSeeds`): a world's rows are walked here (STORE), or
    its Jacobi tier runs their law and walks them in its prologue (:func:`emits`, the claims' predicate).

    ``split``: the line's records are split (:func:`.row_metadata.split_records`; their writers,
    :func:`.response_builds_rows.record_writers`).

    ``entries``: with blocks, the widest block's span (:attr:`.tree_factor.TreeFactor.block_entries`), which the
    closure stages; ``closure``: where its staged rows live (:func:`closure_place`; at :data:`.core.memory.Place.GLOBAL`,
    the world's line of ``closure_lines``).

    ``refreshed``: every walked tree's factor took the step's geometry before the writer (the factor refreshes at every
    step, :attr:`.tree_factor.TreeFactor.refreshes_every_step`), so the rows' walk reads only the factor
    (:func:`.factor.walk.walk_prelude`).

    ``stage``: the packed rows' entries where the writer stages each row in its block's shared memory and each lane
    group stores its consecutive rows as one block (:func:`row_stage_place`): the group's lanes then take the world's
    rows in turns, every lane at every turn (0: each lane its rows, each entry stored in place)."""
    write_row_record, write_world_records, _ = record_writers(split)
    held_row = held_row_writer(split)
    has_blocks = blocks > 0
    if has_blocks:
        close = close_world(blocks, entries, mimic_blocks, WRITERS["packed_blocks"].block, closure)
    # A link row is a block row (links plan blocks, TreeFactor.plan_blocks; the closure): the writer reads link rows
    # where it closes blocks. Elsewhere their seeds would hold a second point across every walk.
    read_unit = unit_reader(has_blocks, contacts=not block)
    walk = packed_walker(1, False, side, tables, classes=classes, refreshed=refreshed, stage=stage)
    if block:
        walk_block = block_walker(block, side, tables, classes)
        ints, floats = wp.types.vector(block, int), wp.types.vector(block, float)

    def kernel(
        rows: DenseRows,
        support: RowSupport,
        counts: wp.array[int],
        lanes: int,
        data: ContactInput,
        law: PatchRowLaw,
        sink: RowSink,
        preelim: Preelim,
        closure_lines: wp.array2d[float],
        mimic_slot: wp.array[int],
        link_slot: wp.array[int],
        seeds: JointSeeds,
        bias: RowBias,
        topology: wp.array[int],
        part: int,
        hold: int,
        row_turn: float,
        world_held: wp.array[int],
        sink_seeds: RowSeeds,
        acts: wp.array[int],
        records: RowRecords,
        metric: wp.array3d[float],
        arrivals: wp.array2d[int],
    ):
        world, lane = wp.tid()
        # A world none of whose rows can act keeps them at zero impulse, unwritten (.placement.WORLD_ACTS); the topology
        # part runs beside the contact pass, before the word is final.
        if part != WRITE_TOPOLOGY and acts.shape[0] > 0 and acts[world] == 0:
            return
        # The writer's rows are the line's dense rows: the packed rows past them are the free bodies'.
        dense_rows = support.units.shape[1]
        count = wp.min(counts[world], dense_rows)
        # The topology part runs beside the contact pass, whose claims take a world to its run: it writes at the home
        # line, from which the topology rows move to the run before the rest (.placement.Placement.move_topology).
        line = rows.first[world]
        if part == WRITE_TOPOLOGY:
            line = rows.home[world]
        # The part's rows: the topology's below the family bound (the count is not final before the contact pass),
        # the rest above it.
        first = int(0)
        end = count
        if part == WRITE_TOPOLOGY:
            end = wp.min(topology[world], dense_rows)
        elif part == WRITE_REST:
            first = wp.min(topology[world], count)
        if wp.static(emit):
            # A world of many topology rows leaves them to the rest (TOPOLOGY_BESIDE).
            if topology[world] > TOPOLOGY_BESIDE:
                if part == WRITE_TOPOLOGY:
                    end = 0
                else:
                    first = 0
        if wp.static(block > 0):
            for start in range(first + lane * wp.static(block), end, lanes * wp.static(block)):
                arts, dof0, dof1 = ints(), ints(), ints()
                value0, value1 = floats(), floats()
                for r in range(wp.static(block)):
                    dof0[r] = -1
                    if start + r < end:
                        unit = read_unit(rows, data, law, seeds, line, start + r, support.units[line, start + r])
                        if unit.dof0 >= 0:
                            arts[r] = unit.art_a
                            dof0[r] = unit.dof0
                            value0[r] = unit.value0
                            dof1[r] = unit.dof1
                            value1[r] = unit.value1
                        elif wp.static(has_blocks):
                            walk(sink, unit)
                rows_here = wp.min(end - start, wp.static(block))
                walk_block(sink, line, start, rows_here, arts, dof0, value0, dof1, value1)
                for slot in range(start, start + rows_here):
                    incident = sink.row_incident[line, slot]
                    row_bias(rows, bias, line, slot, incident)
                    if wp.static(not has_blocks):
                        write_row_record(records, rows, incident, line, slot, False)
            return
        # The sink, by the reading tier (emits): STORE walks the row here; EMIT leaves its law to the tier's prologue
        # (emit_rows), and writes here a contact row's kind, which the patch link and the warm start read before it.
        if wp.static(emit):
            if part != WRITE_TOPOLOGY and emits(sink_seeds, world, count):
                for slot in range(first + lane, end, lanes):
                    source = support.units[line, slot]
                    if source >> UNIT_SHIFT == UNIT_CONTACT:
                        index = source & ((1 << UNIT_SHIFT) - 1)
                        contact_row_kind(data, law, ContactFrame(), index // 4, index - 4 * (index // 4))
                return
        # This step writes the world's rows (.placement.CONTACT_PASS): the pass's later steps that hold them keep the
        # words the pass fixed, the rows' (.row_build.contact_row_writer) and their records' (write_row_record).
        if part != WRITE_TOPOLOGY and lane == 0:
            records.writes[1, world] = 1
        held = records.writes[0, world] != 0 and part != WRITE_TOPOLOGY
        # A substep that holds the rows of a world that keeps its contacts' slots and has no closure: each contact row
        # whose bodies turn within ``row_turn`` over the hold holds (held_row), every other row walks.
        holding = False
        if wp.static(not has_blocks):
            holding = hold != 0 and world_held[world] != 0 and part != WRITE_TOPOLOGY
        if wp.static(stage > 0):
            forms = metric.shape[2] > 1
            base = records.base[line]
            # The world's rows in turns of its lanes, every lane at every turn (each warp stores its rows of the turn
            # together); a lane past the rows reads the last one and walks none. A row that holds does its work
            # before the turn's walk, which a warp none of whose rows walks skips.
            for turn in range(first, end, lanes):
                slot = turn + lane
                source = support.units[line, wp.min(slot, end - 1)]
                unit = read_unit(rows, data, law, seeds, line, wp.min(slot, end - 1), source)
                active = slot < end and unit.rows > 0
                if holding and active:
                    if held_row(rows, data, bias, sink, records, unit, line, slot, hold, row_turn):
                        active = False
                # Each friction contact's record where its rows are written (where the sweep reads them by row: a dense
                # contact's, below the line's body base, past which the colored units keep the free bodies' by place):
                # the walk gives the lane that forms it the contact's Gram, its rows' count in place of the flag.
                row = -1
                if active and source >> UNIT_SHIFT == UNIT_CONTACT and forms:
                    row = source & ((1 << UNIT_SHIFT) - 1)
                    if slot - (row & 3) >= base:
                        row = -1
                if not holding or group_any(active, wp.min(lanes, 32)):
                    gram = walk(sink, unit, active, lanes, line, slot, row, data.slots_needed, arrivals)
                    if gram[1, 2] != 0.0:
                        store_contact_record(rows, metric, line, slot - (row & 3), int(gram[1, 2]), gram)
                if active:
                    incident = sink.row_incident[line, slot]
                    row_bias(rows, bias, line, slot, incident)
                    write_row_record(records, rows, incident, line, slot, held)
        else:
            for slot in range(first + lane, end, lanes):
                source = support.units[line, slot]
                unit = read_unit(rows, data, law, seeds, line, slot, source)
                if unit.rows > 0:
                    walks = True
                    if holding:
                        if held_row(rows, data, bias, sink, records, unit, line, slot, hold, row_turn):
                            walks = False
                    if walks:
                        walk(sink, unit)
                        incident = sink.row_incident[line, slot]
                        row_bias(rows, bias, line, slot, incident)
                        # A row no closure follows is final here: its lane stores its record.
                        if wp.static(not has_blocks):
                            write_row_record(records, rows, incident, line, slot, held)
        if wp.static(has_blocks):
            # The closure reads every row of the world: the launch that writes the last of them closes.
            if part != WRITE_TOPOLOGY:
                world_sync(lanes)
                close(
                    world, line, count, lanes, preelim, mimic_slot, link_slot, support.units, rows.sides, rows.cfm,
                    sink.entries, rows.rhs, sink.row_incident, rows.diag, closure_lines,
                )  # fmt: skip
                # The closure changes the rows its blocks touch: every row's record after it, from what the world's
                # lanes left, each normal's ring parent included.
                write_world_records(records, rows, sink.row_incident, line, lane, lanes, counts[world])

    name = "write_walked_rows" + (f"_blocks{blocks}_{entries}" if has_blocks else "")
    name += "_gclose" if has_blocks and closure is not Place.SHARED else ""
    name += "_mimics" if mimic_blocks else ""
    name += f"_topology{block}" if block else ""
    name += "_classes" if classes else ""
    name += "_emit" if emit else ""
    name += "_split" if split else ""
    name += "_refreshed" if refreshed else ""
    name += f"_staged{stage}" if stage else ""
    bounds = WRITERS["packed_blocks" if has_blocks else "packed"].bounds(device_arch)
    return python_kernel(kernel, name, launch_bounds=bounds)


def writer_stage(factor, placement, device_arch) -> int:
    """The packed rows' entries a row where the one writer stages its rows (:func:`row_stage_place`; 0: in place): a
    writer no closure follows, where the writer's block holds them. There it forms each friction contact's record
    (:func:`store_contact_record`), which the sweeps then read without forming it."""
    blocks = factor.block_capacity if factor.eliminates else 0
    stage = placement.packed_support if placement.packs_rows and not blocks else 0
    return stage if stage and row_stage_place(stage, device_arch) is Place.SHARED else 0


def writer_kernel(solver, part: int = WRITE_ROWS) -> wp.Kernel:
    """The one writer's variant for the solver's class (:func:`walked_rows_kernel`), from its topology: the block phase
    where bilateral blocks exist (mimics among them under ``enable_bilateral_preelimination``), the records' side
    where a walked joint can have two halves (:attr:`.tree_factor.TreeFactor.walk_side`), and the walking classes'
    paths (:attr:`.tree_factor.TreeFactor.walk_classes`); the topology ``part``'s, its rows walked in blocks of
    :data:`WRITER_BLOCK_ROWS`; each row by its support class where the placement stores them so
    (:attr:`.placement.Placement.classed`); with blocks, the widest block's span, which the closure stages, at the
    place the factor planned (:attr:`.tree_factor.TreeFactor.closure_place`); the factor's walk alone where it refreshes
    at every step (:attr:`.tree_factor.TreeFactor.refreshes_every_step`)."""
    factor = solver.factor
    blocks = factor.block_capacity if factor.eliminates else 0
    mimics = bool(blocks and solver.options.enable_bilateral_preelimination)
    block = WRITER_BLOCK_ROWS if part == WRITE_TOPOLOGY else 0
    tables = walk_tables(factor.walk_classes)
    placement, arch = solver.placement, solver.model.device.arch
    emit, classes, split = bool(placement.row_seeds.tiers), placement.classed, placement.split_records
    entries = factor.block_entries if blocks else 0
    stage = 0 if block else writer_stage(factor, placement, arch)
    return walked_rows_kernel(
        blocks,
        mimics,
        factor.walk_side,
        tables,
        block,
        classes,
        emit,
        split,
        entries=entries,
        closure=factor.closure_place,
        refreshed=factor.refreshes_every_step,
        stage=stage,
        device_arch=arch,
    )


# ---------------------------------------------------------------------------------------------------------------------
# The support placement (case K1, FL3.4): the packed rows by a lane a unit, each footprint by its support mask
# ---------------------------------------------------------------------------------------------------------------------


_SUPPORT = """    // One unit's rows into the packed rows (walk_rows.support_rows_kernel): its seeds walked through the class's
    // path table (WALK_ROW), each footprint stored at its rank in the side's support class (its mask's bits, the
    // tree's coordinates), the unit's Gram and incident from the same walk.
    const auto POPC = [](unsigned long long bits) -> int {
#if defined(__CUDA_ARCH__)
        return __popcll(bits);
#else
        return __builtin_popcountll(bits);
#endif
    };
    const auto LOW = [](unsigned long long bits) -> int {
#if defined(__CUDA_ARCH__)
        return __ffsll(bits) - 1;
#else
        return __builtin_ctzll(bits);
#endif
    };
    const auto& walk = sink.walk;
    const auto& release = sink.release;
    const int rows = unit.rows, art_a = unit.art_a, art_b = unit.art_b, body_a = unit.body_a, body_b = unit.body_b;
    const int dof0 = unit.dof0, dof1 = unit.dof1;
    const int S = sink.entries.shape[2];
    const int row0 = unit.line * (sink.diag.strides[0] / (int)sizeof(*sink.diag.data)) + unit.slot;
    // The row's records in the row store, whose line holds the free bodies' rows after the dense ones.
    const int rec0 = row0;
    float* const Z = $store;
    const bool covector = dof0 >= 0;
    float incident[$rows], norm[$rows];
    for (int r = 0; r < $rows; ++r) incident[r] = norm[r] = 0.0f;
    unsigned long long masks[2] = {0ull, 0ull};
    int bases[2] = {0, 0};
    int count = 0;
    bool reread = false;
$start    for (int side = 0; side < 2; ++side) {
        const int art = $art;
        if (art < 0 || (side == 1 && art == $first) || LOAD_inputs(sink.response_dofs.data + art) <= 0) continue;
        const int j0 = LOAD_inputs(walk.joint_start.data + art), d0 = LOAD_inputs(walk.dof_start.data + art);
        const bool free = walk.free >= 0 && LOAD_inputs(walk.cls.data + art) == walk.free;
        const float* const words = free ? reinterpret_cast<const float*>(walk.words.data + art) : nullptr;
$side
        const float* data = walk.data.data + (size_t)d0 * $coordinate;
        const float* link = walk.link.data + (size_t)j0 * $link;
        const float* now = reinterpret_cast<const float*>(walk.now.data + d0);
        const float* now_link = walk.now_link.data + (size_t)j0 * $link;
        const float* vh = sink.v_hat.data + d0;
        const auto rank = [&](int c) -> int { return $rank; };
        // A coordinate's footprints leave together after its last row (the walk gives each coordinate's rows in
        // turn): no store between a coordinate's rows, so the walk's loads of that coordinate serve all its rows.
        float footprint[$rows];
        const auto store = [&](int r, int c, float z, float) {
            if (r < rows) {
                footprint[r] = z;
                if (!add) norm[r] += z * z;
            }
            if (r != $last) return;
            float* entry = Z + rank(c);
            for (int k = 0; k < rows; ++k) {
                if (add)
                    STORE_rows(entry + k * S, LOAD_rows(entry + k * S) + footprint[k]);
                else
                    STORE_rows(entry + k * S, footprint[k]);
            }
        };
        if (covector) {
            for (int k = 0; k < seeds; ++k) {
                const int c = (k == 0 ? dof0 : dof1) - d0;
                float x[$rows];
                for (int r = 0; r < $rows; ++r) x[r] = 0.0f;
                x[0] = k == 0 ? unit.value0 : unit.value1;
                // A covector enters at its coordinate: its body's coordinates after it (the side's last bits) are the
                // row's zeros.
$below                WALK_ROW(data, link, nullptr, nullptr, nullptr, LOAD_inputs(walk.dof_body.data + d0 + c), c, x, store);
                incident[0] += x[0] * LOAD_inputs(vh + c);
            }
        } else {
            float seed[6 * $rows];
            for (int k = 0; k < 2; ++k) {
                const int body = k == 0 ? body_a : body_b;
                if (body < 0 || (k == 0 ? art_a : art_b) != art) continue;
                const float sign = k == 0 ? 1.0f : -1.0f;
                const int j = LOAD_inputs(walk.body_joint.data + body);
                const int local = j - j0;
                // The seeds' wrenches at the body's frame (the factor's), where the walk's shifted columns are J's: the
                // frame point is the articulation's, so the world point meets it through the articulation's origin.
                const float* o = walk.link.data + (size_t)j * $link + $frame;
                const float* origin = reinterpret_cast<const float*>(walk.origin.data + art);
                const float frame_o[3] = {LOAD_inputs(o), LOAD_inputs(o + 1), LOAD_inputs(o + 2)};
                const float origin_o[3] = {LOAD_inputs(origin), LOAD_inputs(origin + 1), LOAD_inputs(origin + 2)};
                for (int r = 0; r < $rows; ++r) {
                    float* q = seed + 6 * r;
                    if (r >= rows) {
                        for (int i = 0; i < 6; ++i) q[i] = 0.0f;
                        continue;
                    }
$wrench
                }
                // The step's J entry of each footprint against v_hat: the rows' incident velocity.
                const auto sink = [&](int r, int c, float z, float j) {
                    if (r < rows) incident[r] += j * LOAD_inputs(vh + c);
                    store(r, c, z, j);
                };
                // A free body walks by its words (free_words): its seed is about its centre of mass, its tree's origin.
                if (free) {
                    FREE_ROW(words, seed, sink);
                } else {
                    float shift[3];
                    WALK_SHIFT(walk, art, shift);
                    WALK_ROW(data, link, now, now_link, shift, local, -1, seed, sink);
                }
            }
        }
        // A slipping tree's release (the predictor's border), root-most slip first, on the side's entries along each
        // slip's path (WALK_RELEASE_ON): entries off the row's support stay zero, so the side keeps its support.
        if (LOAD_inputs(release.count.data + art) > 0) {
            reread = true;
$release
        }
    }
$close    if (reread) {
        for (int r = 0; r < $rows; ++r) norm[r] = 0.0f;
        for (int e = 0; e < $entries_end; ++e) {
            for (int r = 0; r < rows; ++r) {
                const float z = LOAD_rows(Z + r * S + e);
                norm[r] += z * z;
            }
        }
    }
    for (int r = 0; r < rows; ++r) {
        STORE_rows(sink.diag.data + rec0 + r, $diag);
        STORE_rows(sink.row_incident.data + rec0 + r, incident[r]);
    }
"""
"""The support writer's unit walker, ``$rows`` rows a lane (:func:`support_rows_kernel`)."""

# The writers' operands, placed by the memory toolkit's read rule: their inputs (the walk and the sink's tables, which no
# thread writes while a writer runs) and the rows they store, add into and read back (a row's sides among them: its
# records' writer, the unit reader, wrote them). The packed writers read their inputs coherently, a measured exception:
# the K2 writer's non-coherent path was 1.4% slower on sm_120 (ZR1 h11, write_slot_rows on franka-cabinet).
_INPUTS, _ROWS = Operand("inputs"), Operand("rows", writes=True)
_PACKED_INPUTS = Operand("inputs", measured=Place.GLOBAL)

_SUPPORT_CLOSE_CLASSES = """    // The pad past the row's entries, and its classes (packed_rows.row_classes), its first side's then its second's
    // (packed_rows.CLASS_SIDES): each side's seeds' endpoints and their union.
    int side_class[2] = {-1, -1};
    for (int side = 0; side < 2; ++side) {
        const int art = sides[side];
        if (art < 0 || (side == 1 && art == sides[0]) || LOAD_inputs(sink.response_dofs.data + art) <= 0) continue;
$endpoints
        if (seeds > 0) side_class[side] = CLASS_OF(sink.classes, e0, e1);
    }
    for (int r = 0; r < rows; ++r) {
        for (int e = count; e < S; ++e) STORE_rows(Z + r * S + e, 0.0f);
        STORE_rows(sink.classes.row_class.data + row0 + r, CLASS_WORD(sink.classes, side_class[0], side_class[1]));
    }
"""

_SUPPORT_CLOSE_SIDES = """    // By side the row's entries are its sides' coordinates: those off each side's support are zero, and so is every
    // entry no side holds (by side the rest of the row; dense the world's other trees' coordinates).
    int held = 0, spans[4] = {0, 0, 0, 0};
    for (int side = 0; side < 2; ++side) {
        const int art = sides[side];
        if (art < 0 || (side == 1 && art == sides[0])) continue;
        const int n = LOAD_inputs(sink.response_dofs.data + art);
        if (n <= 0) continue;
        const int base = $base;
        spans[2 * side] = base;
        spans[2 * side + 1] = base + n;
        held += n;
        for (unsigned long long bits = ~masks[side] & (n < 64 ? (1ull << n) - 1ull : ~0ull); bits != 0ull; bits &= bits - 1ull)
            for (int r = 0; r < rows; ++r) STORE_rows(Z + r * S + base + LOW(bits), 0.0f);
    }
    if (held < S)
        for (int e = 0; e < S; ++e)
            if ((e < spans[0] || e >= spans[1]) && (e < spans[2] || e >= spans[3]))
                for (int r = 0; r < rows; ++r) STORE_rows(Z + r * S + e, 0.0f);
"""


_RELEASE_HELD = """            // The side's entries held in the thread's own array while every slip's steps run over them: one load and
            // one store an entry, not a global read-modify-write a step.
            float held[$rows * $coordinates];
            const int span = count - base;
            for (int r = 0; r < rows; ++r)
                for (int e = 0; e < span; ++e) held[r * $coordinates + e] = LOAD_rows(Z + r * S + base + e);
            WALK_RELEASE_ON(release, art, held, rows, $coordinates, [&](const int c) -> int {
                return ((mask >> c) & 1ull) != 0ull ? rank(c) - base : -1;
            });
            for (int r = 0; r < rows; ++r)
                for (int e = 0; e < span; ++e) STORE_rows(Z + r * S + base + e, held[r * $coordinates + e]);"""
_RELEASE_IN_PLACE = """            WALK_RELEASE_ON(release, art, Z, rows, S, [&](const int c) -> int {
                return ((mask >> c) & 1ull) != 0ull ? rank(c) : -1;
            });"""


_HEADER_DIAG = "norm[r] + sink.cfm"

_SUPPORT_BELOW = """                if (!add)
                    for (unsigned long long bits = mask & (~0ull << (c + 1)); bits != 0ull; bits &= bits - 1ull)
                        STORE_rows(Z + rank(LOW(bits)), 0.0f);
"""

_SUPPORT_WRENCH = """                    const auto& at = r == 0 ? unit.point : unit.friction_point;
                    WALK_WRENCH(q, sign, unit.frame.data[r == 1 || r == 2 ? r : 0], at.c, origin_o, frame_o,
                                $spin && r == 3);"""


def _support_snippet(parent, first, rows: int, spin: bool, half: int, registers: int, layout: str) -> str:
    """The support writer's walker text (:data:`_SUPPORT`) into the packed rows in their ``layout``
    (:func:`support_rows_kernel`): ``"classes"``, each side's entries its support class's, a footprint at its mask rank;
    ``"dense"``, entry ``e`` at world coordinate ``e``; ``"sides"``, the first side's coordinates, then the second's."""
    # A unit's held side, its at most four rows over the class's coordinates, fits the writer's registers (_RELEASE_HELD).
    held = held_fits(4 * first[-1], registers)
    release = substitute(_RELEASE_HELD, rows=rows, coordinates=first[-1]) if held else _RELEASE_IN_PLACE
    classes = layout == "classes"
    if classes:
        base, advance, rank = "count", "count += POPC(mask)", "base + POPC(mask & ((1ull << c) - 1ull))"
        clear = """            for (int r = 0; r < rows; ++r)
                for (int e = base; e < count; ++e) STORE_rows(Z + r * S + e, 0.0f);"""
        close = substitute(_SUPPORT_CLOSE_CLASSES, endpoints=_CLASS_ENDPOINTS)
    else:
        offset = "LOAD_inputs(sink.layout.offset.data + art)"
        base = offset if layout == "dense" else "art == sides[0] ? 0 : LOAD_inputs(sink.layout.dofs.data + sides[0])"
        advance, rank = "count = base + LOAD_inputs(sink.response_dofs.data + art)", "base + c"
        clear = """            for (unsigned long long bits = mask; bits != 0ull; bits &= bits - 1ull)
                for (int r = 0; r < rows; ++r) STORE_rows(Z + r * S + base + LOW(bits), 0.0f);"""
        close = substitute(_SUPPORT_CLOSE_SIDES, base=base)
    body = substitute(
        _SUPPORT,
        rows=rows,
        release=release,
        last=rows - 1,
        coordinate=WALK_COORDINATE,
        link=WALK_LINK,
        frame=WALK_FRAME,
        start=_ROW_SIDES,
        art="sides[side]",
        first="sides[0]",
        side=substitute(_SUPPORT_SIDE, base=base, advance=advance, clear=clear),
        rank=rank,
        below=_SUPPORT_BELOW,
        wrench=substitute(_SUPPORT_WRENCH, spin=int(spin)),
        close=close,
        entries_end="count" if classes else "S",
        store=_IN_PLACE.format(row="row0"),
        diag=_HEADER_DIAG,
    )
    walk = walk_prelude(((parent, first),), rows, half)
    words = memory_words(_INPUTS, _ROWS)
    return dual_native(
        body, preludes=(FREE_LAW.prelude(), walk, walk_row_prelude(rows), *((class_rank(),) if classes else ()), words)
    )


@wp.struct
class RowSink:
    """What a placement's writer reads and writes besides a unit's seeds, every placement's (:data:`_SUPPORT`): the walk
    and its release, each articulation's response coordinates, the predictor ``v_hat``, and the rows' ``cfm``, entries,
    incident velocities and diagonals; the support placement's (case K1, :func:`support_rows_kernel`) support masks of
    each body and coordinate (its root path, a bit a tree coordinate); the packed rows' layout, where each side's entries
    sit in a packed row (:class:`.dense_rows.RowSupport`, :func:`packed_walker`), the star's coordinates (the sparse
    diagonal's), and the rows' support classes where the packed rows are stored by them (``classes``,
    :func:`.packed_rows.row_classes`). A placement binds what its writer reads."""

    walk: WalkTrees
    release: WalkRelease
    response_dofs: wp.array[int]
    v_hat: wp.array[float]
    cfm: float
    entries: wp.array3d[float]
    row_incident: wp.array2d[float]
    diag: wp.array2d[float]
    body_mask: wp.array[wp.uint64]
    dof_mask: wp.array[wp.uint64]
    layout: RowSupport
    star: int
    classes: RowClasses


@wp.struct
class RowUnit:
    """One unit's rows (``line``, ``slot``, ``rows``) and seeds, every placement's (:func:`unit_reader`): a contact's two
    bodies and their articulations with its frame's rows (the normal, then the tangents) at its ``point`` (body b's at
    ``point_b``: a link row's second piece) and ``friction_point``, a pure ``torque`` (a link's angular row), or a joint
    row's covectors ``value e_dof`` (``dof0 >= 0``; a mimic's second at ``dof1``) on articulation ``art_a``; its dense
    part's size group (``group``, the sparse diagonal's)."""

    line: int
    group: int
    slot: int
    rows: int
    row: int
    art_a: int
    body_a: int
    art_b: int
    body_b: int
    frame: wp.mat33
    point: wp.vec3
    point_b: wp.vec3
    friction_point: wp.vec3
    torque: int
    dof0: int
    value0: float
    dof1: int
    value1: float


@cache
def contact_unit(kinds: bool = True) -> wp.Function:
    """Contact ``c``'s row ``row`` as its own unit at row ``slot``, from the contact's front end ``frame``: its records
    by the contact law (:func:`.row_build.write_contact_row`; without ``kinds`` its law alone, whose kind the one writer
    wrote), its bodies, direction and point (the spin row a torque about the normal)."""
    write = write_contact_row if kinds else contact_row_law

    def contact_row_unit(
        data: ContactInput, law: PatchRowLaw, frame: ContactFrame, c: int, row: int, line: int, slot: int
    ) -> RowUnit:
        body_a, body_b, direction, point = write(data, law, frame, c, row)
        unit = RowUnit()
        unit.line = line
        unit.slot = slot
        unit.rows = 1
        unit.row = row
        unit.frame = wp.matrix_from_rows(direction, direction, direction)
        unit.art_a = data.art0[c]
        unit.body_a = body_a
        unit.art_b = data.art1[c]
        unit.body_b = body_b
        unit.point = point
        unit.point_b = point
        unit.friction_point = point
        unit.dof0 = -1
        unit.dof1 = -1
        if row == CONTACT_SPIN_ROW:
            unit.torque = 1
        return unit

    contact_row_unit.__name__ = contact_row_unit.__qualname__ = "contact_row_unit" if kinds else "contact_law_unit"
    return wp.func(contact_row_unit)


contact_row_unit = contact_unit(True)


@wp.func
def store_seed(seeds: RowSeeds, line: int, slot: int, unit: RowUnit):
    """A row's seed into the EMIT sink (:class:`RowSeeds`): a covector's coordinates and values, or a unit row's bodies,
    direction, torque flag and point."""
    if unit.dof0 >= 0:
        seeds.ids[line, slot] = wp.vec4i(unit.art_a, -2, unit.dof0, unit.dof1)
        seeds.direction[line, slot] = wp.vec4(unit.value0, unit.value1, 0.0, 0.0)
    else:
        seeds.ids[line, slot] = wp.vec4i(unit.art_a, unit.body_a, unit.art_b, unit.body_b)
        d = unit.frame[0]
        seeds.direction[line, slot] = wp.vec4(d[0], d[1], d[2], float(unit.torque))
        seeds.point[line, slot] = wp.vec4(unit.point[0], unit.point[1], unit.point[2], 0.0)


def unit_walker(name: str, snippet: str, staged: bool = False) -> wp.Function:
    """The one unit walker's native function of name ``name`` over a placement's sink and a unit (:class:`RowSink`,
    :class:`RowUnit`): ``snippet`` is :data:`_SUPPORT` with the placement's slots filled. ``staged``: the walker stages
    the row and its lane group stores the group's rows (:data:`_STAGED`), every lane of the group calling it with
    whether it walks (``active``), the group's ``lanes``, its row's ``line`` and ``slot``, and its row of its contact
    (``contact_row``: contact * 4 + rank, -1 where it forms no record) with every contact's rows (``contact_rows``); it
    returns the Gram of the friction contact the lane forms the record of (:func:`store_contact_record`), the contact's
    rows in place of its flag, whose slot of ``arrivals`` counts the rows that arrived."""
    if staged:

        @_Named(name).func_native(snippet)
        def staged_native(
            sink: RowSink,
            unit: RowUnit,
            active: bool,
            lanes: int,
            line: int,
            slot: int,
            contact_row: int,
            contact_rows: wp.array[int],
            arrivals: wp.array2d[int],
        ) -> wp.mat33: ...

        return staged_native

    def native(sink: RowSink, unit: RowUnit): ...

    native.__name__ = native.__qualname__ = name
    return wp.func_native(snippet)(native)


class _Named:
    """``wp.func_native`` under the name ``name``: Warp takes a native stub's return type only under a decorator named
    ``func_native``, and keys the function by its name before a caller could rename it."""

    def __init__(self, name: str):
        self.name = name

    def func_native(self, snippet: str):
        def named(stub):
            stub.__name__ = stub.__qualname__ = self.name
            return wp.func_native(snippet)(stub)

        return named


_IN_PLACE = "sink.entries.data + (size_t){row} * S"
"""A walker's row store in place: its row of the packed rows (``{row}``, its index over the store's rows)."""

ROW_STAGE = "ROW_STAGE"
"""The one writer's staged rows (:func:`row_stage_place`): a row of the packed rows' entries a thread."""

_STAGED = """    // The lane's row staged in the block's shared memory, a row of $entries entries a thread, then stored by its lane
    // group as one block of the group's consecutive rows: a row a lane stores each entry 4 S bytes from its neighbour's,
    // a sector a lane (STUDY41: seven times the row's bytes); the group's block stores whole sectors.
#if defined(__CUDA_ARCH__)
    __shared__ float ROW_STAGE[$block * $entries];
    float* const ROW_TILE = ROW_STAGE + threadIdx.x * $entries;
#else
    float ROW_TILE[$entries];
#endif
    if (active) {
        // The row's words without the global place (memory.Operand): its entries live in the stage.
        const auto LOAD_rows = [](const auto* p) { return *p; };
        const auto STORE_rows = [](auto* p, const auto v) { *p = v; };
$body
    }
    const int row = line * (sink.diag.strides[0] / (int)sizeof(*sink.diag.data)) + slot;
    // A friction contact's Gram (store_contact_record): its rows' couplings (W_nt1, W_nt2, W_t1t2), the spin row's
    // (W_t1s, W_t2s) and whether this lane forms the record, its tangents' and spin row's diagonals; summed over the
    // rows' entries in entry order, as the sweeps' record stage sums them (sweep.friction_record_stage).
    wp::mat33 gram(0.0f);
    const int rank = contact_row & 3;
    int size = 0;
    const auto GRAM = [&](const auto& entry, const auto& diag) {
        const int spin = size == 4 ? 3 : 1;
        float n1 = 0.0f, n2 = 0.0f, cross = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (int e = 0; e < $entries; ++e) {
            const float zn = entry(0, e), z1 = entry(1, e), z2 = entry(2, e), zs = size == 4 ? entry(3, e) : 0.0f;
            n1 += zn * z1;
            n2 += zn * z2;
            cross += z1 * z2;
            s1 += z1 * zs;
            s2 += z2 * zs;
        }
        gram = wp::mat33(n1, n2, cross, s1, s2, (float)size, diag(1), diag(2), diag(spin));
    };
    // A contact whose rows straddle lane groups: each group's piece of it arrives at its record's slot of arrivals
    // once the piece is stored, and the last to arrive forms it from memory and clears the slot for the next launch.
    // The arrival is a release: it orders the group's row stores before it (they reach the arriving lane through the
    // group's __syncwarp), and the last piece reads the others' rows from L2 (FROM_MEMORY's __ldcg) after the value it
    // returns, as a decoupled look-back does. A full fence would also empty the SM's L1 for every warp.
    const auto ARRIVE = [&](int piece) -> bool {
        const int normal = slot - rank;
        int* const arrived = reinterpret_cast<int*>(reinterpret_cast<char*>(arrivals.data)
            + (size_t)line * arrivals.strides[0] + (size_t)(normal / 3) * arrivals.strides[1]);
#if defined(__CUDA_ARCH__)
        int before;
        asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;" : "=r"(before) : "l"(arrived), "r"(piece) : "memory");
        if (before + piece != size) return false;
        *arrived = 0;
#else
        *arrived += piece;
        if (*arrived != size) return false;
        *arrived = 0;
#endif
        return true;
    };
    const auto FROM_MEMORY = [&]() {
        const size_t first = (size_t)(row - rank);
#if defined(__CUDA_ARCH__)
        GRAM([&](int k, int e) { return __ldcg(sink.entries.data + (first + k) * $entries + e); },
             [&](int k) { return __ldcg(sink.diag.data + first + k); });
#else
        GRAM([&](int k, int e) { return sink.entries.data[(first + k) * $entries + e]; },
             [&](int k) { return sink.diag.data[first + k]; });
#endif
    };
#if defined(__CUDA_ARCH__)
    // The group's lanes hold consecutive slots of one line (walk_rows.walked_rows_kernel): sub-lane k the k-th.
    const int width = lanes < 32 ? lanes : 32, sub = (int)threadIdx.x & (width - 1);
    const int shift = (int)threadIdx.x & (31 & ~(width - 1));
    const unsigned group = (0xffffffffu >> (32 - width)) << shift;
    const unsigned held = __ballot_sync(group, active) >> shift;
    __syncwarp(group);
    const float* const from = ROW_STAGE + ((int)threadIdx.x - sub) * $entries;
    float* const to = sink.entries.data + (size_t)(row - sub) * $entries;
    for (int k = sub; k < width * $entries; k += width)
        if (((held >> (k / $entries)) & 1u) != 0u) STORE_rows(to + k, from[k]);
    __syncwarp(group);
    // The contact's rows that follow in the group (its next lanes hold its next rows); where they reach the group's
    // end, its rows' count.
    int run = 1;
    for (int k = 1; k < 4; ++k) {
        const int next = __shfl_down_sync(group, contact_row, k, width);
        if (run == k && rank + k < 4 && sub + k < width && next == contact_row + k) run = k + 1;
    }
    // The lane of the contact's first row in the group: of its first row (rank 0), or the group's first lane.
    if (contact_row >= 0 && (rank == 0 || sub == 0)) {
        size = sub + run < width ? rank + run : min(contact_rows.data[contact_row >> 2], 4);
        if (size >= 3) {
            if (rank == 0 && sub + size <= width) {
                // Held by the group: its first row's lane forms it from the stage.
                GRAM([&](int k, int e) { return ROW_TILE[k * $entries + e]; },
                     [&](int k) { return sink.diag.data[row + k]; });
            } else if (ARRIVE(min(size - rank, width - sub))) {
                FROM_MEMORY();
            }
        }
    }
    __syncwarp(group);
#else
    if (active)
        for (int e = 0; e < $entries; ++e) STORE_rows(sink.entries.data + (size_t)row * $entries + e, ROW_TILE[e]);
    // A thread alone: each row arrives on its own.
    if (contact_row >= 0) {
        size = contact_rows.data[contact_row >> 2] < 4 ? contact_rows.data[contact_row >> 2] : 4;
        if (size >= 3 && ARRIVE(1)) FROM_MEMORY();
    }
#endif
    return gram;
"""


_PACKED_START = """    // The unit's packed rows cleared: each side's walk stores its path's entries, the rest of the row stays zero.
    for (int r = 0; r < rows; ++r)
        for (int e = 0; e < S; ++e) STORE_rows(Z + r * S + e, 0.0f);
    // The row's first side (its layout, dense_rows.row_sides), read after its records' writer wrote it.
    const int first = LOAD_rows(sink.layout.sides.data
        + (unit.line * (sink.layout.sides.strides[0] / sizeof(*sink.layout.sides.data)) + unit.slot)).c[0];
"""

_PACKED_SIDE = """$skip$tree
        int seeds = 0;
        if (covector) {
            seeds = dof1 >= 0 ? 2 : 1;
        } else {
            if (body_a >= 0 && art_a == art) ++seeds;
            if (body_b >= 0 && art_b == art) ++seeds;
        }
        if (seeds == 0) continue;
        // The side's first entry (row_records.RowSupport): in a packed row the articulation's first world coordinate
        // (dense) or after the row's first side; in a size group's dense part (the star's arm) entry 0.
        const int base = $base;
        // Two seeds on one tree add where their paths meet, then the rows are re-read for their norms.
        const bool add = seeds > 1;
        if (add) reread = true;"""

_PACKED_BASE = """sink.layout.dense != 0 ? LOAD_inputs(sink.layout.offset.data + art) : (art == first ? 0 : LOAD_inputs(sink.layout.dofs.data + first))"""

_STAR_SKIP = """        // A key of the star is one step to the world, into the row's slot (star_step): the writer's, not the walk's.
        if (LOAD_inputs(sink.response_dofs.data + art) == sink.star) continue;
"""

_PACKED_WRENCH = """                    const auto& at = r == 0 ? (k == 0 ? unit.point : unit.point_b) : unit.friction_point;
                    WALK_WRENCH(q, sign, unit.frame.data[r == 1 || r == 2 ? r : 0], at.c, origin_o, frame_o,
                                ($spin && r == 3) || (r == 0 && unit.torque != 0));"""

_PACKED_RELEASE = (
    """            WALK_RELEASE_ON(release, art, Z, rows, S, [&](const int c) -> int { return rank(c); });"""
)


_CLASS_TREE = """        // The tree's class: its path from the classes' tables in constant memory.
        WALK_TREE(LOAD_inputs(walk.cls.data + art));"""

_UNIT_ART = "side == 0 ? art_a : art_b"

_SIDES_LOAD = """    const wp::vec2i sides = LOAD_rows(sink.layout.sides.data
        + (unit.line * (sink.layout.sides.strides[0] / sizeof(*sink.layout.sides.data)) + unit.slot));
"""

_ROW_SIDES = (
    """    // The row's sides in their order (row_records.row_sides): the first side's entries, then the second's.
"""
    + _SIDES_LOAD
)

_CLASS_START = (
    """    // The unit's packed rows written once: each side's walk stores every entry of its class (a seed's walk passes
    // its whole root path), a side whose walk does not clears its class first, and the close zeroes the pad past the
    // classes' entries (the support writer's rule, _SUPPORT_SIDE).
    // The row's sides in their order (row_records.row_sides): the first side's class's entries, then the second's.
"""
    + _SIDES_LOAD
    + """    int side_class[2] = {-1, -1};
"""
)

_CLASS_ENDPOINTS = """        // The side's support class (packed_rows.row_classes): its seeds' endpoints (their root paths) and their union.
        int seeds = 0, e0 = -1, e1 = -1;
        if (covector) {
            e0 = e1 = LOAD_inputs(sink.classes.limit_class.data + dof0);
            seeds = 1;
            if (dof1 >= 0) {
                e1 = LOAD_inputs(sink.classes.limit_class.data + dof1);
                seeds = 2;
            }
        } else {
            if (body_a >= 0 && art_a == art) {
                e0 = e1 = LOAD_inputs(sink.classes.body_class.data + body_a);
                ++seeds;
            }
            if (body_b >= 0 && art_b == art) {
                e1 = LOAD_inputs(sink.classes.body_class.data + body_b);
                if (seeds++ == 0) e0 = e1;
            }
        }"""

_SUPPORT_SIDE = """        // The side's support: its seeds' root paths, a bit a tree coordinate.
        unsigned long long mask = 0ull;
        int seeds = 0;
        if (covector) {
            mask = LOAD_inputs(sink.dof_mask.data + (dof0 - d0));
            seeds = 1;
            if (dof1 >= 0) {
                mask |= LOAD_inputs(sink.dof_mask.data + (dof1 - d0));
                seeds = 2;
            }
        } else {
            if (body_a >= 0 && art_a == art) {
                mask |= LOAD_inputs(sink.body_mask.data + body_a);
                ++seeds;
            }
            if (body_b >= 0 && art_b == art) {
                mask |= LOAD_inputs(sink.body_mask.data + body_b);
                ++seeds;
            }
        }
        if (mask == 0ull) continue;
        const int base = $base;
        masks[side] = mask;
        bases[side] = base;
        $advance;
        // Two seeds on one tree add where their paths meet: their side is cleared, then re-read for the Gram.
        const bool add = seeds > 1;
        if (add) {
            reread = true;
$clear
        }"""

_CLASS_SIDE = (
    "$tree\n"
    + _CLASS_ENDPOINTS
    + """
        if (seeds == 0) continue;
        const int cls = CLASS_OF(sink.classes, e0, e1), base = count;
        count += LOAD_inputs(sink.classes.class_count.data + cls);
        side_class[side] = cls;
        // A body side of one seed has its body's root path as its class, which its walk descends a coordinate at a
        // time: each footprint takes the next entry down from the class's last. Other sides find theirs in the class.
        const bool path = seeds == 1 && !covector;
        int at = path ? count - base : -1;
        // Two seeds on one tree add where their paths meet, then the rows are re-read for their norms.
        const bool add = seeds > 1;
        if (add) reread = true;
        // A side whose walk leaves entries of its class unstored starts from zero: two seeds that add, or a covector,
        // which enters at its coordinate (its body's coordinates after it are the row's zeros).
        if (add || covector)
            for (int r = 0; r < rows; ++r)
                for (int e = base; e < count; ++e) STORE_rows(Z + r * S + e, 0.0f);"""
)

_CLASS_RELEASE = """            WALK_RELEASE_ON(release, art, Z, rows, S, [&](const int c) -> int {
                const int e = CLASS_RANK(sink.classes, cls, c);
                return e < 0 ? -1 : base + e;
            });"""

_CLASS_CLOSE = """    // The pad past the classes' entries, and the row's classes, its first side's then its second's
    // (packed_rows.CLASS_SIDES).
    for (int r = 0; r < rows; ++r) {
        for (int e = count; e < S; ++e) STORE_rows(Z + r * S + e, 0.0f);
        STORE_rows(sink.classes.row_class.data + row0 + r, CLASS_WORD(sink.classes, side_class[0], side_class[1]));
    }
"""


@cache
def packed_walker(
    rows: int,
    spin: bool,
    side: bool,
    tables: tuple,
    star: bool = False,
    classes: bool = False,
    refreshed: bool = False,
    stage: int = 0,
) -> wp.Function:
    """The general placement's unit walker (:data:`_SUPPORT`, the support writer's text with the packed rows as its
    sink): a unit's ``rows`` rows walked together through its tree's path, each footprint stored at its coordinate's entry
    in the side's packed row, its diagonal ``|z|^2 + cfm`` and incident ``J v_hat`` from the same walk; ``spin``: the
    unit's fourth row is its spin row; ``side``: whether records can have a side. With ``star``, the sparse diagonal's:
    the arm's side into the row's dense part (its size group's row, ``unit.group``), a key's side left to the writer
    (:func:`star_step`), and the diagonal stored without its slots' squares and ``cfm``, which the writer adds.
    ``tables``: the walking classes' path tables (:func:`.factor.walk.walk_prelude`),
    fixed at build, each tree's path read from constant memory by its class (one table: every tree's). With
    ``classes``, each side's entries are its support class's (:func:`.packed_rows.row_classes`), sides in row order,
    and the row's classes stored with it. ``refreshed``: the walk reads only the factor, which took the step's geometry
    (:func:`.factor.walk.walk_prelude`). ``stage``: the packed rows' entries a row where the one writer stages its rows
    (:func:`row_stage_place`; a row a lane, :data:`_STAGED`); 0: each entry stored in place."""
    tree = _CLASS_TREE if len(tables) > 1 else ""
    if classes:
        start, side_text = _CLASS_START, substitute(_CLASS_SIDE, tree=tree)
        rank = "base + (path ? --at : CLASS_NEXT(sink.classes, cls, at, c))"
        release, close = _CLASS_RELEASE, _CLASS_CLOSE
    else:
        start, rank, release, close = _PACKED_START, "base + c", _PACKED_RELEASE, ""
        side_text = substitute(
            _PACKED_SIDE, skip=_STAR_SKIP if star else "", tree=tree, base="0" if star else _PACKED_BASE
        )
    body = substitute(
        _SUPPORT,
        rows=rows,
        release=release,
        last=rows - 1,
        coordinate=WALK_COORDINATE,
        link=WALK_LINK,
        frame=WALK_FRAME,
        start=start,
        art="sides[side]" if classes else _UNIT_ART,
        first="sides[0]" if classes else "art_a",
        side=side_text,
        rank=rank,
        below="",
        wrench=substitute(_PACKED_WRENCH, spin=int(spin)),
        close=close,
        entries_end="S",
        store="ROW_TILE"
        if stage
        else _IN_PLACE.format(row="(unit.group * sink.entries.shape[1] + unit.slot)" if star else "row0"),
        diag="norm[r]" if star else _HEADER_DIAG,
    )
    half = record_half(side)
    walk = walk_prelude(tables, rows, half, refreshed)
    tag = ("_spin" if spin else "") + walk.name.removeprefix(f"walk_{rows}")
    tag += "_star" if star else ""
    tag += "_classes" if classes else ""
    if stage:
        body = substitute(_STAGED, body=body, block=WRITERS["packed"].block, entries=stage)
        tag += f"_staged{stage}"
    words = memory_words(_PACKED_INPUTS, _ROWS)
    snippet = dual_native(
        body, preludes=(FREE_LAW.prelude(), walk, walk_row_prelude(rows), *((class_rank(),) if classes else ()), words)
    )
    return unit_walker(f"packed_walk_{rows}{tag}", snippet, staged=bool(stage))


_BLOCK = """    // A block of up to $rows covector rows of the packed sink from row slot (walk_rows.block_walker): each row's entries
    // cleared, then each tree's rows walked together (WALK_SWEEP), a walk a seed (a mimic's second its own, adding
    // where the two meet), then each row's slips released, its diagonal |z|^2 + cfm and its incident J v_hat. A row's
    // arithmetic is the unit walker's (_SUPPORT) on the row alone.
    const auto& walk = sink.walk;
    const auto& release = sink.release;
    const int S = sink.entries.shape[2];
    float* const Z = sink.entries.data + (size_t)line * (sink.entries.strides[0] / (int)sizeof(*sink.entries.data))
        + (size_t)slot * S;
    const int rec0 = line * (sink.diag.strides[0] / (int)sizeof(*sink.diag.data)) + slot;
    float norm[$rows], incident[$rows];
    int pending = 0, reread = 0;$declare
WALK_UNROLLED
    for (int r = 0; r < $rows; ++r) {
        norm[r] = incident[r] = 0.0f;
        if (r >= count || dof0[r] < 0) continue;
        pending |= 1 << r;
        for (int e = 0; e < S; ++e) STORE_rows(Z + r * S + e, 0.0f);
    }
    // The block's trees in turn: the first row still pending names the next.
#pragma unroll 1
    while (pending != 0) {
        int art = -1, mine = 0;
WALK_UNROLLED
        for (int r = 0; r < $rows; ++r)
            if (art < 0 && ((pending >> r) & 1) != 0) art = arts[r];
WALK_UNROLLED
        for (int r = 0; r < $rows; ++r)
            if (((pending >> r) & 1) != 0 && arts[r] == art) mine |= 1 << r;
        pending &= ~mine;
        if (LOAD_inputs(sink.response_dofs.data + art) <= 0) continue;
        const int j0 = LOAD_inputs(walk.joint_start.data + art), d0 = LOAD_inputs(walk.dof_start.data + art);
$tree
        // A covector row's one side: its tree's first world coordinate (dense) or entry 0.
        const int base = sink.layout.dense != 0 ? LOAD_inputs(sink.layout.offset.data + art) : 0;$classes
        const float* data = walk.data.data + (size_t)d0 * $coordinate;
        const float* link = walk.link.data + (size_t)j0 * $link;
        const float* vh = sink.v_hat.data + d0;
        // Walk 2 r a row's first seed, 2 r + 1 its second (a mimic's); a row of two adds where they meet.
        int at[2 * $rows], body[2 * $rows], adds = 0;
        float seed[2 * $rows];
WALK_UNROLLED
        for (int r = 0; r < $rows; ++r) {
            const bool on = ((mine >> r) & 1) != 0;
            at[2 * r] = on ? dof0[r] - d0 : -1;
            at[2 * r + 1] = on && dof1[r] >= 0 ? dof1[r] - d0 : -1;
            seed[2 * r] = value0[r];
            seed[2 * r + 1] = value1[r];
            if (at[2 * r + 1] >= 0) adds |= 1 << r;
            body[2 * r] = at[2 * r] >= 0 ? LOAD_inputs(walk.dof_body.data + (d0 + at[2 * r])) : -1;
            body[2 * r + 1] = at[2 * r + 1] >= 0 ? LOAD_inputs(walk.dof_body.data + (d0 + at[2 * r + 1])) : -1;
        }
        reread |= adds;
        WALK_SWEEP(data, link, at, body, seed, [&](const int w, const int c, const float z) {
            const int r = w >> 1;
            float* const entry = Z + r * S + $entry;
            if (((adds >> r) & 1) != 0) {
                STORE_rows(entry, LOAD_rows(entry) + z);
            } else {
                STORE_rows(entry, z);
                norm[r] += z * z;
            }
        });
WALK_UNROLLED
        for (int k = 0; k < 2 * $rows; ++k)
            if (at[k] >= 0) incident[k >> 1] += seed[k] * LOAD_inputs(vh + at[k]);
        // A slipping tree's release (the predictor's border) on each of its rows (WALK_RELEASE_ON).
        if (LOAD_inputs(release.count.data + art) > 0) {
            reread |= mine;
WALK_UNROLLED
            for (int r = 0; r < $rows; ++r)
                if (((mine >> r) & 1) != 0)
                    WALK_RELEASE_ON(release, art, Z + r * S, 1, S, [&](const int c) -> int { return $place; });
        }
    }
WALK_UNROLLED
    for (int r = 0; r < $rows; ++r) {
        if (r >= count || dof0[r] < 0) continue;
        if (((reread >> r) & 1) != 0) {
            norm[r] = 0.0f;
            for (int e = 0; e < S; ++e) {
                const float zc = LOAD_rows(Z + r * S + e);
                norm[r] += zc * zc;
            }
        }
        STORE_rows(sink.diag.data + rec0 + r, norm[r] + sink.cfm);
        STORE_rows(sink.row_incident.data + rec0 + r, incident[r]);$close
    }"""

_BLOCK_CLASSES = """
        // Each row's support class (packed_rows.row_classes): its covectors' endpoints and their union.
        int cls[$rows], cursor[$rows];
WALK_UNROLLED
        for (int r = 0; r < $rows; ++r) {
            cls[r] = cursor[r] = -1;
            if (((mine >> r) & 1) == 0) continue;
            const int e0 = LOAD_inputs(sink.classes.limit_class.data + dof0[r]);
            cls[r] = row_class[r] = CLASS_OF(sink.classes, e0, dof1[r] >= 0 ? LOAD_inputs(sink.classes.limit_class.data + dof1[r]) : e0);
        }"""


@cache
def block_walker(rows: int, side: bool, tables: tuple, classes: bool = False) -> wp.Function:
    """The general placement's walker of a block of up to ``rows`` covector rows (:data:`_BLOCK`): a world's rows at
    consecutive slots from ``slot`` (``count`` of them; a row of ``dof0`` -1 is not the block's), each row's seeds its
    ``value0 e_dof0`` and, a mimic's, ``value1 e_dof1`` on articulation ``arts``. Each tree's rows walk one sweep of its
    bodies (``WALK_SWEEP``, the walk with entry points: each seed enters at its coordinate), so a world's rows run as
    independent chains of one sweep, not one chain a lane; each row's footprints, diagonal and incident are the unit
    walker's (:func:`packed_walker`). ``side``, ``tables`` and ``classes`` as :func:`packed_walker`'s."""
    walk = walk_prelude(tables, 2 * rows, record_half(side))
    body = substitute(
        _BLOCK,
        rows=rows,
        coordinate=WALK_COORDINATE,
        link=WALK_LINK,
        tree="        WALK_TREE(LOAD_inputs(walk.cls.data + art));" if len(tables) > 1 else "",
        declare=f"\n    int row_class[{rows}];\n    for (int r = 0; r < {rows}; ++r) row_class[r] = -1;"
        if classes
        else "",
        classes=substitute(_BLOCK_CLASSES, rows=rows) if classes else "",
        entry="CLASS_NEXT(sink.classes, cls[r], cursor[r], c)" if classes else "base + c",
        place="CLASS_RANK(sink.classes, cls[r], c)" if classes else "base + c",
        close=(
            "\n        STORE_rows(sink.classes.row_class.data + rec0 + r, CLASS_WORD(sink.classes, row_class[r], -1));"
            if classes
            else ""
        ),
    )
    ints, floats = wp.types.vector(rows, int), wp.types.vector(rows, float)

    def native(sink, line, slot, count, arts, dof0, value0, dof1, value1): ...

    # The block's vectors are sized at build: the signature's types are set here, not evaluated from its text.
    native.__annotations__ = {
        "sink": RowSink,
        "line": int,
        "slot": int,
        "count": int,
        "arts": ints,
        "dof0": ints,
        "value0": floats,
        "dof1": ints,
        "value1": floats,
    }
    name = f"block_walk_{rows}" + walk.name.removeprefix(f"walk_{2 * rows}") + ("_classes" if classes else "")
    native.__name__ = native.__qualname__ = name
    preludes = (walk, *((class_rank(),) if classes else ()), memory_words(_PACKED_INPUTS, _ROWS))
    return wp.func_native(dual_native(body, preludes=preludes))(native)


SUPPORT_UNIT_LANES = 16
SUPPORT_UNIT_LANES = 16
"""A world's lane group in the support writer's first launch (:func:`support_units_kernel`) at many worlds: its rows'
records and units, a lane a row; the walkers' lanes (:func:`support_threads`) do not depend on it."""


def support_lanes(worlds: int, capacity: int, device) -> int:
    """A world's lanes in the support writer's first launch: each row is its lane's alone, so where few worlds would
    idle the device the lanes fill it (:func:`.core.execution.fill_lanes`, from :data:`SUPPORT_UNIT_LANES` up to the
    row ``capacity``; one world of 64 figures wrote its every row on 16 lanes); many worlds keep
    :data:`SUPPORT_UNIT_LANES`. One thread on the CPU."""
    if not wp.get_device(device).is_cuda:
        return 1
    most = 1 << (max(int(capacity), 1) - 1).bit_length()
    return fill_lanes(worlds, device, least=SUPPORT_UNIT_LANES, most=max(most, SUPPORT_UNIT_LANES))


UNIT_BUCKETS = 16
"""The unit list's buckets (:class:`UnitList`): a world's units go to bucket ``world % UNIT_BUCKETS`` of their kind's
queue, so the lane groups' appends spread over that many counters of each kind."""


@wp.struct
class UnitList:
    """The step's units, one fixed slot each (:func:`support_units_kernel` appends, :func:`support_rows_kernel`
    walks), listed by kind so a warp of walkers runs one walker: units of four rows (a contact with its spin row),
    units of two or three (a contact's normal and pair) and units of one row, each kind a
    :class:`~newton._src.core.execution.Queue` of :data:`UNIT_BUCKETS` buckets (:class:`UnitQueues`, read here as
    :class:`~newton._src.core.execution.Buckets`). A unit is a row's seed and the rows it walks together, at least
    one row, so a world's units of one row fit its rows' ``capacity``, its wider units half of it and its units of four
    a quarter: each kind's region holds its bucket's worlds at that bound, and the list cannot overflow. An item is
    ``line * capacity + slot`` of the unit's first row. The order within a kind is the appends' arrival, on which no
    unit's rows depend."""

    quad: Buckets
    wide: Buckets
    one: Buckets
    capacity: int


class UnitQueues:
    """The unit list's queues, a kind each (units of four, of two or three, of one row), and their view
    (:attr:`list`)."""

    def __init__(self, worlds: int, capacity: int, device, *, spin_rows: bool):
        per_bucket = -(-int(worlds) // UNIT_BUCKETS)
        rows = (int(capacity) // 4 if spin_rows else 0, int(capacity) // 2, int(capacity))
        self.queues = tuple(Queue(UNIT_BUCKETS * per_bucket * n, device, buckets=UNIT_BUCKETS) for n in rows)
        self.list = UnitList()
        self.list.quad, self.list.wide, self.list.one = (queue.span(0, UNIT_BUCKETS) for queue in self.queues)
        self.list.capacity = int(capacity)

    def start(self) -> None:
        """Empty the list before the step's appends."""
        for queue in self.queues:
            queue.count.zero_()


def unit_list(worlds: int, capacity: int, device, *, spin_rows: bool) -> UnitQueues:
    """An empty unit list for ``worlds`` worlds of ``capacity`` rows each; with ``spin_rows`` (the laws let contacts
    carry spin rows) its queue of units of four holds them."""
    return UnitQueues(worlds, capacity, device, spin_rows=spin_rows)


@wp.func
def kind_total(units: Buckets) -> int:
    """A kind's units over its buckets."""
    total = int(0)
    for b in range(units.first, units.last):
        total += units.count[b]
    return total


@wp.func
def unit_total(units: UnitList) -> int:
    """The list's units over its kinds."""
    return kind_total(units.quad) + kind_total(units.wide) + kind_total(units.one)


@wp.func
def unit_entry(units: UnitList, item: int) -> int:
    """The list's ``item``-th unit: its units of four first, then of two or three, then of one row, each kind bucket
    by bucket (:func:`~newton._src.core.execution.bucket_item`)."""
    rank = item
    quads = kind_total(units.quad)
    if rank < quads:
        return bucket_item(units.quad, rank)
    rank -= quads
    wide = kind_total(units.wide)
    if rank < wide:
        return bucket_item(units.wide, rank)
    return bucket_item(units.one, rank - wide)


@cache
def support_units_kernel(max_rows: int, lanes: int, device_arch) -> wp.Kernel:
    """The support placement's units (case K1, the writer's first launch): ``dim = (worlds, lanes)``, a world's lane
    group of ``lanes`` striding over its rows, a lane a row: each contact row's records by the contact law
    (:func:`.row_build.write_contact_row`, its unit source written where its slot is reserved,
    :func:`.row_slots.reserve_world_rows`), and each unit's first row appended to the step's
    :class:`UnitList`: a contact's ``min(slots_needed, max_rows)`` rows as one unit, a joint row (a limit, a mimic)
    alone. The walkers (:func:`support_rows_kernel`) read the records after this launch."""

    def kernel(
        rows: DenseRows,
        sources: wp.array2d[int],
        counts: wp.array[int],
        data: ContactInput,
        law: PatchRowLaw,
        units: UnitList,
        writes: wp.array2d[int],
    ):
        world, lane = wp.tid()
        line = rows.first[world]
        count = wp.min(counts[world], units.capacity)
        bucket = world % UNIT_BUCKETS
        # This step writes the world's rows (.placement.CONTACT_PASS).
        if lane == 0:
            writes[1, world] = 1
        for base in range(0, count, wp.static(lanes)):
            slot = base + lane
            unit_rows = int(0)
            if slot < count:
                source = sources[line, slot]
                kind = source >> UNIT_SHIFT
                index = source & ((1 << UNIT_SHIFT) - 1)
                if kind == UNIT_CONTACT:
                    c = index // 4
                    row = index - 4 * c
                    write_contact_row(data, law, contact_frame(data, law, c), c, row)
                    if row == 0:
                        unit_rows = wp.min(data.slots_needed[c], wp.static(max_rows))
                elif kind == UNIT_LIMIT or kind == UNIT_MIMIC:
                    unit_rows = 1
            # Each unit into its kind's queue, one atomic a warp a bucket (execution.append).
            entry = line * units.capacity + slot
            if unit_rows == 1:
                append(units.one.items, units.one.count, bucket, units.one.region, entry)
            elif unit_rows == 4:
                append(units.quad.items, units.quad.count, bucket, units.quad.region, entry)
            elif unit_rows > 1:
                append(units.wide.items, units.wide.count, bucket, units.wide.region, entry)

    bounds = WRITERS["support_units"].bounds(device_arch)
    return python_kernel(kernel, f"support_units_{max_rows}_{lanes}", launch_bounds=bounds)


@wp.func
def store_contact_record(rows: DenseRows, records: wp.array3d[float], line: int, slot: int, count: int, gram: wp.mat33):
    """Store the record of the friction contact whose ``count`` rows (three, four with its spin row) start at ``slot``,
    at slot ``slot / 3`` (:func:`.sweep.friction_metric`), from its Gram ``gram``: its couplings ``(W_nt1, W_nt2,
    W_t1t2)``, its spin row's ``(W_t1s, W_t2s)`` and its tangents' and spin row's diagonals in rows, summed over the
    rows' entries in entry order as the sweeps' record stage sums them (:func:`.sweep.friction_record_stage`), by the
    one formation law (:func:`.projection_laws.friction_record`)."""
    mu_t = float(0.0)
    if count == 4:
        mu_t = rows.row_mu[line, slot + 3]
    m0, m1, m2, m3 = friction_record(
        gram[0], wp.vec3(gram[1, 0], gram[1, 1], 0.0), gram[2], rows.row_mu[line, slot + 1], mu_t, mu_t > 0.0
    )
    k = slot // 3
    for f in range(3):
        records[line, k, f] = m0[f]
    for f in range(4):
        records[line, k, 4 + f] = m1[f]
    if mu_t > 0.0:
        for f in range(4):
            records[line, k, 8 + f] = m2[f]
        records[line, k, 12] = m3[0]


@wp.func
def contact_record(rows: DenseRows, sink: RowSink, records: wp.array3d[float], line: int, slot: int, count: int):
    """The record of the contact whose unit of ``count`` rows (three, four with its spin row) starts at ``slot``, formed
    where its rows are written (:func:`store_contact_record`) from the rows in the packed rows."""
    n1 = float(0.0)
    n2 = float(0.0)
    cross = float(0.0)
    s1 = float(0.0)
    s2 = float(0.0)
    for e in range(sink.entries.shape[2]):
        zn = sink.entries[line, slot, e]
        z1 = sink.entries[line, slot + 1, e]
        z2 = sink.entries[line, slot + 2, e]
        zs = float(0.0)
        if count == 4:
            zs = sink.entries[line, slot + 3, e]
        n1 += zn * z1
        n2 += zn * z2
        cross += z1 * z2
        s1 += z1 * zs
        s2 += z2 * zs
    spin = slot + 1
    if count == 4:
        spin = slot + 3
    gram = wp.mat33(
        n1, n2, cross, s1, s2, 1.0, sink.diag[line, slot + 1], sink.diag[line, slot + 2], sink.diag[line, spin]
    )
    store_contact_record(rows, records, line, slot, count, gram)


@cache
def support_rows_kernel(
    parent: tuple[int, ...],
    first: tuple[int, ...],
    layout: str,
    *,
    torsion: bool,
    half: int = WALK_BOTH,
    device_arch,
) -> wp.Kernel:
    """The support placement's walkers (case K1, the writer's second launch): ``threads`` lanes, sized to the GPU,
    striding over the step's :class:`UnitList` (:func:`support_units_kernel`) kind by kind, units of four rows, of
    three, then of one, so a warp runs one walker. A lane walks a unit: a contact's rows from its first, a joint row
    alone.

    The class's tree (``parent``, ``first``: :func:`.factor.walk.walk_prelude`'s table) is baked into constant memory;
    the rows go into the one store, the packed rows, in their ``layout`` (:func:`_support_snippet`). A contact unit of
    three rows (four
    with its spin row, where ``torsion`` lets spin rows appear; each count its own walker) is walked together; a unit
    of one row (a normal alone, a limit, a mimic) by the one-row walker. The
    contact rows' records are the first launch's; a joint row's records and unit source are its producer's (the limit
    and mimic producers). The walker stores its footprints at their entries in the packed rows (``packed_Z``; by class at
    their ranks in its sides' masks, with the row's classes), its diagonal ``|z|^2 + cfm``,
    its incident ``J v_hat`` and its rhs by the row law (:func:`.row_kernels.row_bias`). ``half`` is the class's records'
    half (:func:`.tree_scan.classes_half`), compiled into its walks.
    """
    unit_rows = 4 if torsion else 3

    def walker(rows: int):
        registers = WRITERS["support"].registers(device_arch)
        snippet = _support_snippet(parent, first, rows, torsion and rows == 4, half, registers, layout)
        return unit_walker(f"support_walk_{rows}_{layout}", snippet)

    walk_one = walker(1)
    walk_unit = walker(unit_rows)
    # Where spin rows may appear, a contact without one walks three rows, not the spin layout's four.
    walk_three = walker(3) if torsion else walk_unit
    read_unit = unit_reader(False, unit_rows)

    def kernel(
        rows: DenseRows,
        sources: wp.array2d[int],
        units: UnitList,
        threads: int,
        data: ContactInput,
        law: PatchRowLaw,
        sink: RowSink,
        seeds: JointSeeds,
        bias: RowBias,
        records: wp.array3d[float],
    ):
        # The list's counts are read again at each unit (L1 hits): nothing but the item lives across a walk.
        item = wp.tid()
        while item < unit_total(units):
            entry = unit_entry(units, item)
            line = entry // units.capacity
            slot = entry - line * units.capacity
            unit = read_unit(rows, data, law, seeds, line, slot, sources[line, slot])
            if unit.rows == 1:
                walk_one(sink, unit)
            elif wp.static(torsion) and unit.rows == 3:
                walk_three(sink, unit)
            else:
                walk_unit(sink, unit)
            # A contact's record where the sweep reads records (the friction metric's one layout).
            if unit.rows >= 3 and records.shape[2] > 1:
                contact_record(rows, sink, records, line, slot, unit.rows)
            for r in range(unit.rows):
                incident = sink.row_incident[line, slot + r]
                row_bias(rows, bias, line, slot + r, incident)
            item += threads

    name = f"support_rows_{first[-1]}_{layout}_{abs(hash((parent, first))) % (1 << 32):08x}"
    name += "_torsion" if torsion else ""
    # The writer's line, at which no walker spills.
    return python_kernel(kernel, name, launch_bounds=WRITERS["support"].bounds(device_arch))


def support_threads(units: int, device, writer: WriterShape = WRITERS["support"]) -> int:
    """A striding writer's lanes (:func:`support_rows_kernel`; :func:`write_free_body_rows` at its own ``writer``
    shape): two waves of the blocks a multiprocessor its line keeps, at most ``units`` (the list's or the contacts'
    bound); one thread on the CPU."""
    device = wp.get_device(device)
    if not device.is_cuda:
        return 1
    block, blocks = writer.bounds(device.arch)
    return max(min(2 * blocks * block * int(device.sm_count), int(units)), 1)


# ---------------------------------------------------------------------------------------------------------------------
# The sparse diagonal (case K2): a tree beside a star, its rows into the slots sink (FL3.5)
# ---------------------------------------------------------------------------------------------------------------------
#
# A world of the sparse diagonal pairs a dense arm (its tree walks) with a star of one-coordinate keys on a fixed root.
# A row's seed on the arm walks into the row's dense part, the arm's coordinates in the walk's order; a seed on a key is
# one step to the world, z = (s . w) / ell, the key's step J entry over the root of its pivot (the J / sqrt(m) slot,
# 1 / ell = sqrt(m^-1) of the factor's diagonal), into the row's two slots. The sweep reads the dense part and the slots
# (:func:`.sweep_routes_diag.slot_rows`) and leaves the arm by the walk (:func:`.factor.walk.walk_leave_kernel`), the
# release its rows carry.

SLOT_ROWS = (
    Field("single_dof", wp.int32, ("body",), owner="forest", attr="body_single_response_dof"),
    Field("dof_offset", wp.int32, ("articulation",), owner="forest", attr="articulation_world_dof_offset"),
    Field("inverse_mass", wp.float32, ("dof",), owner="factor", attr="diagonal_inverse_mass"),
    Field("star", wp.int32, attr="diagonal_size", owner="classes"),
    Field("dense_group", wp.int32, ("world",), attr="sparse_diagonal_dense_groups", owner="placement"),
    Field("Z", wp.float32, ("group", "row", "dense"), owner="dense"),
    Field("dof", wp.int32, ("world", "row", 2), attr="sparse_diagonal_row_dof", owner="placement"),
    Field("z", wp.float32, ("world", "row", 2), attr="sparse_diagonal_row_z", owner="placement"),
    Field("incident", wp.float32, ("world", "row"), attr="row_incident", owner="placement"),
)
"""The slots sink of the sparse diagonal: each body's single response coordinate, the articulations' first world
coordinates, the factor's diagonal inverse mass (a key's ``1 / ell^2``), the star's coordinates (``star``), each world's
dense group; the rows' dense parts by group (``Z``, ``J_by_size`` of the arm's size), their two slots (a world
coordinate, -1 for none, and its footprint) and their incident velocities."""

SlotRows = field_group.struct("SlotRows", SLOT_ROWS, __name__)


def bind_slot_rows(solver) -> SlotRows:
    """The sparse diagonal's slots sink (:data:`SLOT_ROWS`) of ``solver``."""
    placement = solver.placement
    return field_group.bind(
        SlotRows,
        placement=placement,
        forest=solver.forest,
        factor=solver.factor,
        classes=solver.spec.classes,
        Z=placement.J_by_size[solver.spec.classes.dense_size],
    )


@wp.func
def key_step(slots: SlotRows, v_hat: wp.array[float], dof: int, j: float):
    """A row's ``J`` entry ``j`` on coordinate ``dof`` of a key of the star, one step to the world: its footprint ``z =
    j / ell`` (``1 / ell = sqrt(m^-1)``) and its incident velocity ``j v_hat``, in the slot of the key's world
    coordinate. A contact's seed (:func:`star_step`) and a joint row's covector (:func:`slot_header`) both take it."""
    return j * wp.sqrt(slots.inverse_mass[dof]), j * v_hat[dof]


@wp.func
def star_step(
    slots: SlotRows,
    data: ContactInput,
    v_hat: wp.array[float],
    art: int,
    body: int,
    sign: float,
    row: int,
    direction: wp.vec3,
    point: wp.vec3,
):
    """A contact's seed on the star: :func:`key_step` of the step's ``J`` entry of ``sign``'s contact row ``row`` along
    ``direction`` at ``point`` (:func:`.contact_laws.contact_row_entry`); ``(-1, 0, 0)`` for a body without a single
    response coordinate in its articulation's window."""
    coordinate = int(-1)
    value = float(0.0)
    incident = float(0.0)
    dof = slots.single_dof[body]
    if dof >= 0:
        local = dof - data.dof_start[art]
        if local >= 0 and local < slots.star:
            coordinate = slots.dof_offset[art] + local
            j = contact_row_entry(row, data.motion[dof], direction, point, data.origin[art]) * sign
            value, incident = key_step(slots, v_hat, dof, j)
    return coordinate, value, incident


@cache
def slot_header() -> wp.Function:
    """Finish the sparse diagonal's row ``unit.slot`` once the walk wrote its arm's footprints, norm and incident
    (:func:`packed_walker` with the star): each endpoint on a key of the star, one step to the world into the row's two
    slots (:func:`star_step`, merged into the first on one coordinate), its diagonal ``(|z|^2 + sum_s z_s^2) + cfm``, its
    incident velocity with the keys' and its rhs by the row law (:func:`.kernels.row_bias`). The star's position limits
    are fused: no joint row sits on a key."""

    def header(
        rows: DenseRows,
        slots: SlotRows,
        data: ContactInput,
        v_hat: wp.array[float],
        unit: RowUnit,
        bias: RowBias,
    ):
        line = unit.line
        slot = unit.slot
        row = unit.row
        coord_a = int(-1)
        z_a = float(0.0)
        coord_b = int(-1)
        z_b = float(0.0)
        incident = slots.incident[line, slot]
        if unit.dof0 < 0:
            direction = unit.frame[0]
            point = unit.point
            if unit.body_a >= 0 and unit.art_a >= 0:
                if data.response_dofs[unit.art_a] == slots.star:
                    coord_a, z_a, key = star_step(
                        slots, data, v_hat, unit.art_a, unit.body_a, 1.0, row, direction, point
                    )
                    incident += key
            if unit.body_b >= 0 and unit.art_b >= 0:
                if data.response_dofs[unit.art_b] == slots.star:
                    coord_b, z_b, key = star_step(
                        slots, data, v_hat, unit.art_b, unit.body_b, -1.0, row, direction, point
                    )
                    incident += key
        if coord_a >= 0 and coord_a == coord_b:
            z_a += z_b
            coord_b = -1
            z_b = 0.0
        slots.dof[line, slot, 0] = coord_a
        slots.dof[line, slot, 1] = coord_b
        slots.z[line, slot, 0] = z_a
        slots.z[line, slot, 1] = z_b
        sparse = float(0.0)
        if coord_a >= 0:
            sparse += z_a * z_a
        if coord_b >= 0:
            sparse += z_b * z_b
        rows.diag[line, slot] = (rows.diag[line, slot] + sparse) + rows.cfm
        slots.incident[line, slot] = incident
        row_bias(rows, bias, line, slot, incident)

    header.__name__ = header.__qualname__ = "slot_header"
    return wp.func(header)


read_row_unit = unit_reader(False)
"""The unit reader of a row a unit, without link rows (:func:`unit_reader`): the sparse diagonal's and the free
bodies'."""
read_law_unit = unit_reader(False, kinds=False)


@wp.func
def emit_rows(world: int, lane: int, lanes: int, seeds: RowSeeds):
    """A world's rows past the topology rows the one writer stored, by their law in its Jacobi tier's prologue
    (:meth:`.sweep_routes_tiers.TierSweep.dispatch`), its ``lanes`` lanes striding over them: each row's seed
    (:func:`store_seed`; a contact's kind the one writer wrote) and its rhs without the incident's part, which the
    tier's walk adds (the relative incident 0 fires no bounce)."""
    rows = seeds.rows
    line = rows.first[world]
    count = wp.min(seeds.counts[world], seeds.units.shape[1])
    # The topology's rows below the family bound are the writer's where they are few (TOPOLOGY_BESIDE).
    stored = seeds.topology[world]
    if stored > TOPOLOGY_BESIDE:
        stored = 0
    for slot in range(lane, count, lanes):
        # A lane takes the row its tier's lane reads.
        if slot >= stored:
            unit = read_law_unit(rows, seeds.data, seeds.law, seeds.joint, line, slot, seeds.units[line, slot])
            store_seed(seeds, line, slot, unit)
            row_bias(rows, seeds.bias, line, slot, rows.target[line, slot])


@cache
def slot_rows_kernel(side: bool, tables: tuple, *, device_arch) -> wp.Kernel:
    """The one writer on the sparse diagonal: a world's ``lanes`` threads stride over its rows (``dim = (worlds,
    lanes)``), every row up to the allocation's watermark (``counts``) within the capacity, a row a lane: a contact
    row's records by the contact law, then each row as its own unit (:data:`read_row_unit`), walked by the one unit
    walker with the star (:func:`packed_walker`; the spin row a torque) and finished (:func:`slot_header`). ``side``
    and ``tables`` as :func:`packed_walker`'s: the walk of the solver's classes (:func:`slot_writer`)."""
    walk = packed_walker(1, False, side, tables, star=True)
    header = slot_header()

    def write_slot_rows(
        rows: DenseRows,
        support: RowSupport,
        slots: SlotRows,
        sink: RowSink,
        counts: wp.array[int],
        lanes: int,
        data: ContactInput,
        law: PatchRowLaw,
        v_hat: wp.array[float],
        bias: RowBias,
        writes: wp.array2d[int],
    ):
        world, lane = wp.tid()
        end = wp.min(counts[world], support.units.shape[1])
        line = rows.first[world]
        # This step writes the world's rows (.placement.CONTACT_PASS).
        if lane == 0:
            writes[1, world] = 1
        for slot in range(lane, end, lanes):
            unit = read_row_unit(rows, data, law, JointSeeds(), line, slot, support.units[line, slot])
            if unit.rows > 0:
                unit.group = slots.dense_group[world]
                walk(sink, unit)
                header(rows, slots, data, v_hat, unit, bias)

    return python_kernel(write_slot_rows, "write_slot_rows", launch_bounds=WRITERS["slots"].bounds(device_arch))


def slot_writer(solver) -> wp.Kernel:
    """The sparse diagonal's one writer for the solver's walk (:func:`slot_rows_kernel`): the records' side where a
    walked joint can have two halves (:attr:`.tree_factor.TreeFactor.walk_side`) and the walking classes' paths
    (:attr:`.tree_factor.TreeFactor.walk_classes`)."""
    factor = solver.factor
    return slot_rows_kernel(factor.walk_side, walk_tables(factor.walk_classes), device_arch=solver.model.device.arch)


def row_sink(factor, forest, placement, v_hat: wp.array) -> RowSink:
    """Every placement's sink (:class:`RowSink`) as far as they share it: the walk and its release, each articulation's
    response coordinates, the predictor ``v_hat``, and the rows' ``cfm``, incident velocities and diagonals."""
    sink = RowSink()
    walk = factor.walk_view()
    sink.walk, sink.release = walk, walk.release
    sink.response_dofs = forest.articulation_response_dof_count
    sink.v_hat, sink.cfm, sink.diag = v_hat, placement.options.pgs_cfm, placement.diag
    sink.row_incident = placement.row_incident
    return sink


def packed_sink(solver) -> RowSink:
    """The packed placements' sink (:class:`RowSink`, :func:`packed_walker`): where each side's entries sit in a packed
    row (:class:`.row_records.RowSupport`) and the entries, the general placement's packed rows, or the sparse diagonal's
    dense parts by size group (:data:`SLOT_ROWS`' ``Z``) with its star's coordinates."""
    placement = solver.placement
    sink = row_sink(solver.factor, solver.forest, placement, solver.v_hat)
    sink.layout = placement.row_support()
    sink.classes = placement.row_classes
    if solver.spec.classes.support == "diagonal":
        sink.entries = placement.J_by_size[solver.spec.classes.dense_size]
        sink.star = int(solver.spec.classes.diagonal_size)
    else:
        sink.entries = placement.packed_Z
    return sink


# ---------------------------------------------------------------------------------------------------------------------
# The free bodies' rows: packed rows of the line, each side six entries
# ---------------------------------------------------------------------------------------------------------------------


@wp.func
def free_body_incident(sink: RowSink, body: int, art: int, d: wp.vec3, at: wp.vec3, torque: int) -> float:
    """A row's incident ``J v_hat`` on one free body's side (:func:`.factor.walk.free_row`; zero without a
    response)."""
    incident = float(0.0)
    if body >= 0 and art >= 0:
        if sink.response_dofs[art] > 0:
            jl, ja, _zl, _za = free_row(sink.walk.words[art], d, at - sink.walk.origin[art], torque)
            d0 = sink.walk.dof_start[art]
            for j in range(3):
                incident += jl[j] * sink.v_hat[d0 + j] + ja[j] * sink.v_hat[d0 + 3 + j]
    return incident


@wp.func
def free_body_row(sink: RowSink, unit: RowUnit):
    """A unit's one row into the free bodies' rows (:func:`free_body_sink`) from its bodies' words
    (:data:`.factor.walk.free_words`, :func:`.factor.walk.free_row`): each side's six entries ``z = L^-1 J^T`` in its
    ``a``/``b`` order (the packed rows' sides layout, the rest of the row zero), its diagonal ``|z|^2 + cfm`` and its
    incident ``J v_hat``; a side without a response (a static or kinematic body) holds none."""
    line = unit.line
    slot = unit.slot
    first = sink.layout.sides[line, slot][0]
    d = wp.vec3(unit.frame[0, 0], unit.frame[0, 1], unit.frame[0, 2])
    z = wp.vector(dtype=float, length=12)
    norm = float(0.0)
    incident = float(0.0)
    for k in range(2):
        body = unit.body_a
        art = unit.art_a
        at = unit.point
        sign = float(1.0)
        if k == 1:
            body = unit.body_b
            art = unit.art_b
            at = unit.point_b
            sign = -1.0
        if body >= 0 and art >= 0:
            if sink.response_dofs[art] > 0:
                jl, ja, zl, za = free_row(sink.walk.words[art], d * sign, at - sink.walk.origin[art], unit.torque)
                base = int(0)
                if art != first:
                    base = 6
                d0 = sink.walk.dof_start[art]
                for j in range(3):
                    z[base + j] = zl[j]
                    z[base + 3 + j] = za[j]
                    incident += jl[j] * sink.v_hat[d0 + j] + ja[j] * sink.v_hat[d0 + 3 + j]
                norm += wp.dot(zl, zl) + wp.dot(za, za)
    for e in range(sink.entries.shape[2]):
        v = float(0.0)
        if e < 12:
            v = z[e]
        sink.entries[line, slot, e] = v
    sink.diag[line, slot] = norm + sink.cfm
    sink.row_incident[line, slot] = incident


CONTACT_ROW_LANES = wp.constant(4)
"""The most lanes a contact's rows take in the free-body writer: its normal, friction pair and spin row."""


@cache
def free_body_contact_rows(split: bool = False) -> wp.Function:
    """The free bodies' contact rows' writer (``free_body_contact_rows``) for a line of packed or ``split`` records
    (:func:`.response_builds_rows.record_writers`).

    Contact ``c``'s rows ``first, first + lanes, ...`` where the allocation routed it to the free bodies (``path`` 1):
    the contact's front end read once by each of its lanes (:func:`.contact_input.contact_frame`), then each row's
    records by the contact law and the row as its own unit
    (:func:`contact_row_unit`), walked by the one unit walker into the free bodies' rows (:func:`free_body_row`; the
    spin row a torque), with its diagonal ``|z|^2 + cfm``, its incident velocity and its rhs by the row law
    (:func:`.row_kernels.row_bias`), as every writer's, then its streamed record.

    A substep that holds the rows (``hold``, :func:`.step_plan.free_row_life`) of a world that keeps its contacts' slots
    (``world_held``, :data:`.placement.CONTACT_PASS`) re-forms each row's rhs alone: its law's words at the current
    poses (:data:`.row_build.member_row_law`), its incident velocity from the bodies' words at the row's point
    (:func:`free_body_incident`, stored as the walk's), its rhs by the row law
    (:func:`.row_kernels.row_bias_words`) and its record's rhs (:func:`.response_builds_rows.record_writers`'
    ``write_held_record``, the one writer's held row's); its entries, diagonal and the rest of its record stay the
    substep's that formed them."""
    write_row_record, _, write_held_record = record_writers(split)

    def free_body_contact_rows(
        sink: RowSink,
        rows: DenseRows,
        data: ContactInput,
        law: PatchRowLaw,
        bias: RowBias,
        records: RowRecords,
        c: int,
        first: int,
        lanes: int,
        hold: int,
        world_held: wp.array[int],
    ):
        slot = data.slot[c]
        if data.path[c] != 1 or slot < 0:
            return
        world = data.world[c]
        line = sink.layout.first[world]
        # The allocation's extent: recomputing eligibility can cross a floating-point threshold.
        count = int(1)
        if data.slots_needed[c] >= 3:
            count = data.slots_needed[c]
        if first >= count:
            return
        frame = contact_frame(data, law, c)
        if hold != 0 and world_held[world] != 0:
            for row in range(first, count, lanes):
                phi, beta, target, restitution = member_row_law(data, law, frame, c, row)
                direction, point = contact_row_frame(
                    row, frame.normal, frame.tangent0, frame.tangent1, frame.point, frame.friction_point
                )
                torque = int(row == CONTACT_SPIN_ROW)
                incident = free_body_incident(sink, frame.body_a, data.art0[c], direction, point, torque)
                incident -= free_body_incident(sink, frame.body_b, data.art1[c], direction, point, torque)
                sink.row_incident[line, slot + row] = incident
                row_bias_words(rows, bias, line, slot + row, incident, phi, beta, target, restitution)
                write_held_record(records, rows, incident, line, slot + row)
            return
        for row in range(first, count, lanes):
            free_body_row(sink, contact_row_unit(data, law, frame, c, row, line, slot + row))
            incident = sink.row_incident[line, slot + row]
            row_bias(rows, bias, line, slot + row, incident)
            write_row_record(records, rows, incident, line, slot + row, False)

    name = "free_body_contact_rows" + ("_split" if split else "")
    free_body_contact_rows.__name__ = free_body_contact_rows.__qualname__ = name
    return wp.func(free_body_contact_rows)


@cache
def write_free_body_rows(device_arch, split: bool = False) -> wp.Kernel:
    """The free bodies' contact rows (the line's packed rows from ``body_base``), once their slots are reserved, built
    for the architecture ``device_arch`` and the line's record form (``split``, :func:`.row_metadata.split_records`):
    ``threads`` lanes stride over the step's contacts (:func:`free_body_contact_rows`, those the allocation routed to
    the free bodies), a contact's rows on up to :data:`CONTACT_ROW_LANES` lanes where the contacts leave the threads
    idle. Every unit's seeds walk into the free-body sink with the row law after the walk; a unit's rows are its own, so
    neither the stride nor the lanes change a row."""
    contact_rows = free_body_contact_rows(split)

    def kernel(
        sink: RowSink,
        rows: DenseRows,
        data: ContactInput,
        law: PatchRowLaw,
        threads: int,
        bias: RowBias,
        records: RowRecords,
        hold: int,
        world_held: wp.array[int],
    ):
        contacts = data.count[0]
        # A contact's lanes: as many of its rows as the threads leave each contact (a row a lane at a few contacts,
        # whose one-thread chain of four rows is the launch's time), one where the contacts fill the threads.
        lanes = wp.clamp(threads // wp.max(contacts, 1), 1, CONTACT_ROW_LANES)
        for item in range(wp.tid(), lanes * contacts, threads):
            part = item // contacts
            contact_rows(sink, rows, data, law, bias, records, item - part * contacts, part, lanes, hold, world_held)

    name = "write_free_body_rows" + ("_split" if split else "")
    return python_kernel(kernel, name, launch_bounds=WRITERS["free_body"].bounds(device_arch))


def free_body_sink(solver) -> RowSink:
    """The free bodies' sink (:class:`RowSink`, :func:`free_body_row`): the packed rows of the line from its body base
    (the free bodies' slots count from it), each side's entries after the row's first side (the packed rows' sides
    layout, whatever the dense rows' layout: :func:`.sweep_routes.free_body_rows`)."""
    placement = solver.placement
    sink = row_sink(solver.factor, solver.forest, placement, solver.v_hat)
    layout = placement.row_support()
    layout.dense = 0
    sink.layout, sink.entries = layout, placement.packed_Z
    return sink


def row_seeds(placement, tiers: int, bound: int, width: int) -> RowSeeds:
    """The one writer's EMIT sink (:class:`RowSeeds`) for the tiers of mask ``tiers`` within ``bound`` rows, ``width``
    rows a tier; without tiers its seeds are one-entry placeholders. The step binds ``dt``, ``threshold``, the law."""
    seeds = RowSeeds()
    seeds.tiers, seeds.bound, seeds.width = int(tiers), int(bound), int(width)
    device = placement.dense_first.device
    if not tiers:
        seeds.free_body_rows = wp.zeros(1, dtype=int, device=device)
    else:
        seeds.free_body_rows = placement.mf_constraint_count
        seeds.units, seeds.counts = placement.unit_source, placement.constraint_count
        seeds.topology = placement.topology_rows
    if tiers:
        # The store's rows, laid out by line as the store's fields are.
        seeds.ids = placement.line_array("ids", wp.vec4i)
        seeds.direction = placement.line_array("direction", wp.vec4)
        seeds.point = placement.line_array("point", wp.vec4)
    else:
        seeds.ids = wp.empty((1, 1), dtype=wp.vec4i, device=device)
        seeds.direction = wp.empty((1, 1), dtype=wp.vec4, device=device)
        seeds.point = wp.empty((1, 1), dtype=wp.vec4, device=device)
    return seeds
