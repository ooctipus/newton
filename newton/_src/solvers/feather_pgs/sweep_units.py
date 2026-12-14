# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Contact units and their colors: the data the colored free-body sweep runs on.

A Gauss-Seidel sweep over a world's free-body rows is a chain: each row reads
the velocities the rows before it updated. Rows that share no body commute, so
the sweep may update them at once. This module groups a world's rows into
*units* (a contact: its normal row and the friction pair that follows it) and
gives every unit a *color*, its level in row order: one past the latest color
of an earlier unit on either of its bodies. No two units of a color share a
body, and units that share one keep their row order, so a sweep that visits
the colors in order and a color's units in parallel is the row-order
Gauss-Seidel sweep itself. Each unit also records its turn: the colors of the
latest earlier unit on each of its bodies. The sweep runs a unit as soon as
those units ran, without waiting for whole colors: the same order on every
body, so the same arithmetic. The row order is a physics parameter (the iterate a
budget of sweeps reaches depends on it), and the colors keep it.

A body with many contacts (a tray under a coin tower) holds a unit in as many
colors as it has contacts. Its units per color are at most its free bodies, so
only the worlds with enough free bodies for the rule (:func:`capable_worlds`)
hold that storage, a slot each; the others keep the one-warp mapping and hold
none. The slots share one pool: at every pack each world's units are counted
and the worlds take their units and their colors' offsets in slot order
(:func:`place_slots`), so a world past its share (a unit is a contact's normal
row, and under friction patches most contacts carry no friction pair) keeps
its units where lighter worlds leave room. The pool is rows of a pool that
follows the contact pool (:meth:`~newton._src.core.contact_pool.ContactPool.follow`):
an entry for every contact the contact pool holds and one for every slot,
since a unit is a contact's normal row, so the worlds' units and one more each
never pass it, and it grows with the contacts behind fixed addresses without
bounding the contact rows the pool publishes. A world past the pool's end keeps
the one-warp mapping and sets the capacity status
(:meth:`ColoredUnits.capacity_status`). A world never takes more colors than
it has units, so its colors fit wherever its units do.

Everything is a function of the rows in row order: the units in row order,
their levels those of row order (a walk over each body's runs, whatever order
the runs are walked in), the units of a color in row order. Nothing depends on
scheduling, so the colors and the sweep are deterministic whenever the rows
are.
"""

from __future__ import annotations

import dataclasses
import re
from functools import cache
from textwrap import indent
from typing import NamedTuple

import numpy as np
import warp as wp

from ...core.contact_pool import ContactField, ContactPool
from ...core.execution import Queue, appended, fill_lanes
from ...core.memory import REFERENCE_ARCH, Buffer, Staging, arch_budget, device
from . import kernel_template, sweep_levels
from .device_preludes import SHARED_STORAGE, cuda_native, lane_group, substitute
from .field_group import Field, FieldGroup
from .kernel_template import KernelTemplate
from .row_laws import ROW_CONTACT, ROW_FRICTION, ROW_TORSION
from .row_metadata import record_parent, record_words, split_word
from .row_records import line_size
from .sweep_levels import COST_CLASSES

BUILD_WARPS = 8
"""Warps of a world's unit builder block: its threads take a batch of units, then a run each in the walk."""

GROUP_WARPS = 8
"""Warps of a grouped world's block (:func:`.sweep_routes.group_rows`, the colored mapping's block of
:data:`.sweep_routes.COLORED_THREADS`): a color's groups a warp each at once."""


@dataclasses.dataclass(frozen=True)
class ColoredRule:
    """Which worlds the colored mapping takes, decided per world at every pack from the unit builder's counts.

    A world takes it with at least ``min_units`` contact units and at least ``parallelism`` units per color on
    average (``units >= parallelism * colors``): the one-warp mapping visits a world's units one after another, the
    colored one its colors, each costing about ``parallelism`` units' time (its slowest unit, its barrier, its idle
    threads), so a world gains in proportion to its units per color past that.
    """

    min_units: int
    parallelism: float
    waves: int = 1
    """The waves the colored worlds take on the device (:meth:`at_scale`)."""

    @property
    def units_per_color(self) -> float:
        """The units per color a world needs: the parallelism of one wave of worlds, times the waves."""
        return float(self.parallelism) * int(self.waves)

    def at_scale(self, worlds: int, slots: int) -> ColoredRule:
        """The rule for ``worlds`` colored worlds on a device that holds ``slots`` colored blocks at once (one per
        SM, the colored sweep's launch bounds): past that the colored worlds run in waves while the one-warp mapping
        keeps its worlds resident, so a world needs as many times the units per color as there are waves."""
        return dataclasses.replace(self, waves=max(-(-int(worlds) // max(int(slots), 1)), 1))

    def condition(self, units: str, colors: str) -> str:
        """The rule as a native boolean of the ``units`` and ``colors`` expressions."""
        need = repr(self.units_per_color)
        return f"({units} >= {int(self.min_units)} && (float){units} >= {need}f * (float){colors})"

    @property
    def name(self) -> str:
        """The rule's kernel-name suffix."""
        return f"u{int(self.min_units)}_p" + repr(self.units_per_color).replace(".", "p")


RUN_HEAD = 36
"""Words of a world's head of :func:`dense_run_build` (``dense_runs``) before its sides' latest runs: its runs' count,
whether they take the world's group, their critical path in rows, and the build's scan (a warp's count each, then the
total)."""

RUN_WORDS = 5
"""Words of a run's record in the row store (``dense_run_rows``, a row's slot a run): its first row, its latest
earlier runs on its two sides (-1 for none, or one on its own warp, which ran before it there), its mark and its warp
(during the build, its chain's end)."""

SWEEP_WARPS = GROUP_WARPS
"""Warps of the colored sweep's block (:data:`.sweep_routes.COLORED_THREADS`), each of which takes a dense run."""


def run_head_words(max_world_dofs: int, group: int) -> int:
    """Words of a world's head of :func:`dense_run_build`: :data:`RUN_HEAD`, then each side's latest run (by its first
    coordinate), then each warp's stretch of the runs, two words a warp of the world's ``group`` of blocks. The runs'
    records are the row store's (:data:`RUN_WORDS` a row), so the head holds no capacity's."""
    return RUN_HEAD + int(max_world_dofs) + 2 * max(int(group), 1) * SWEEP_WARPS


def dense_run_line(line: str = "line") -> str:
    """Native text: a world's head of its dense rows' runs (``run_line``, its scan and its sides' latest runs) and its
    runs' records (``RUN(run, word)``) in its row store's ``line``, which :func:`dense_run_build` writes and the colored
    sweep's runs read (:func:`.sweep_routes.dense_run_share`)."""
    return f"""    int* const run_line = dense_runs.data + (size_t)world * dense_runs.shape[1];
    int* const run_scan = run_line + 3;
    int* const run_last = run_line + {RUN_HEAD};
    // A warp's stretch of the runs, the first it takes and one past its last (none: the first past the last), two words
    // a warp of the world's group at the head's end, the first warp's last.
    const auto RUN_SPAN = [&](const int of_warp) -> int* {{ return run_line + dense_runs.shape[1] - 2 * (of_warp + 1); }};
    // The runs' records, a row's slot a run of the world's line in the row store (its run of the arena where its rows
    // pass its home line): the store maps the lines the rows take, not the capacity's.
    int* const run_rec = dense_run_rows.data + (size_t){line} * {line_size("dense_run_rows")};
    const auto RUN = [&](const int run, const int word) -> int& {{ return run_rec[run * {RUN_WORDS} + word]; }};
"""


def dense_run_build(*, alone: str = "", spreads: str = "false", group: str = "1") -> str:
    """Native text: a colored world's dense rows by their runs over a sweep block's warps, from its head and records
    (:func:`dense_run_line`), its ``m_dense`` rows' sides (``row_sides`` from ``off_dense``, their articulations' first
    world coordinates). The line's rows in order, a run the rows on the same sides one after another (a contact's
    rows, a tree's limits), each run once the latest earlier run on each of its sides ran. Rows on other sides share
    no coordinate, so every coordinate takes the same updates in the same order as one warp walking the line: the
    same arithmetic, bit for bit. A run's sides are its first row's (their first world coordinates, -1 for none); its
    warp is its first side's (its tree's), so a tree's runs follow one another on one warp and wait for no other. The
    trees take the warps by their rank in run order, from the last warp the runs spread over down: the islands' units
    take the group's blocks from the first, so the two meet only when the warps run out, and while the trees number no
    more than the warps the busiest warp holds one tree (a hash of the side stacked two to five trees on some warps with
    about as many trees as warps, and the sweep waits for its busiest warp: the 1,024-robot warehouse 18% slower).

    The block's threads find the runs' first rows by a block scan, then each run's latest earlier run on each side
    (:func:`latest`, which the kernel declares: the block's threads a batch of runs at a time) and, a thread a run in
    order, the end of its longest chain of runs in rows, one past its predecessors' (the critical path, the longest).
    Where the world takes its ``group`` of blocks (``spreads``, native) and the runs' rows pass the critical path times
    the sweep block's warps (a sweep of the runs takes about the larger of their rows over the warps and their critical
    path, the list schedule's bound), the runs spread over every warp of the group (the head's second word); else over
    the block's. Each warp of the group gets its stretch of the runs (``RUN_SPAN``), which is all the sweep reads of
    the list. ``alone``: the condition of the block that builds (a native prefix, ``"rank == 0 && "``)."""
    return f"""    if ({alone}m_dense > 0) {{
        // The rows that open a run (their sides differ from the row's before), a chunk of rows a thread, then their
        // places by a block scan (each warp's count in the line's scan words).
        const auto SIDES = [&](const int row) -> int2 {{
            const wp::vec2i two = row_sides.data[off_dense + row];
            const int a = two[0] >= 0 ? articulation_world_dof_offset.data[two[0]] : -1;
            const int b = two[1] >= 0 ? articulation_world_dof_offset.data[two[1]] : -1;
            return make_int2(a, b == a ? -1 : b);
        }};
        const int chunk = (m_dense + (int)blockDim.x - 1) / (int)blockDim.x;
        const int lo = min(tid * chunk, m_dense), hi = min(lo + chunk, m_dense);
        // A count a thread's place among the block's, the threads in order (a block scan; each warp's sum in the line's
        // scan words, the total in the last).
        const auto SCAN = [&](const int count) -> int {{
            int scan = count;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {{
                const int y = __shfl_up_sync(0xffffffffu, scan, o);
                if (lane >= o) scan += y;
            }}
            __syncthreads();
            if (lane == 31) run_scan[warp] = scan;
            __syncthreads();
            if (tid == 0) {{
                int total = 0;
                for (int w = 0; w < (int)(blockDim.x >> 5); ++w) {{
                    const int t = run_scan[w];
                    run_scan[w] = total;
                    total += t;
                }}
                run_scan[32] = total;
            }}
            __syncthreads();
            return run_scan[warp] + scan - count;
        }};
        int opens = 0;
        int2 before = lo > 0 && lo < hi ? SIDES(lo - 1) : make_int2(-2, -2);
        for (int row = lo; row < hi; ++row) {{
            const int2 here = SIDES(row);
            opens += here.x != before.x || here.y != before.y;
            before = here;
        }}
        int at = SCAN(opens);
        const int runs = run_scan[32];
        if (tid == 0) run_line[0] = runs;
        before = lo > 0 && lo < hi ? SIDES(lo - 1) : make_int2(-2, -2);
        for (int row = lo; row < hi; ++row) {{
            const int2 here = SIDES(row);
            if (here.x != before.x || here.y != before.y) RUN(at++, 0) = row;
            before = here;
        }}
        __syncthreads();
        // No run yet on any of their sides (the latest table's rows from zero), none marked, and no warp of the group
        // with a stretch.
        for (int k = tid; k < runs; k += (int)blockDim.x) {{
            const int2 two = SIDES(RUN(k, 0));
            if (two.x >= 0) run_last[two.x] = 0;
            if (two.y >= 0) run_last[two.y] = 0;
            RUN(k, 3) = 0;
        }}
        for (int w = tid; w < {group} * {SWEEP_WARPS}; w += (int)blockDim.x) {{
            RUN_SPAN(w)[0] = runs;
            RUN_SPAN(w)[1] = 0;
        }}
        __syncthreads();
        // Each run's latest earlier run on each side (LATEST, the runs in order), then its chain's end, its longest chain
        // of runs in rows ending with its own (in its warp's word until its warp is known, zero until it is out): a
        // thread a run in order, polling its predecessors' ends (relaxed, the block's scope). The longest chain is the
        // critical path.
        LATEST(0, runs, [&](const int k) {{ return SIDES(RUN(k, 0)); }}, run_last, -1,
               [&](const int k, const int2, const int prev_a, const int prev_b) {{
                   RUN(k, 1) = prev_a;
                   RUN(k, 2) = prev_b;
                   RUN(k, 4) = 0;
               }});
        int path = 0;
        for (int k = tid; k < runs; k += (int)blockDim.x) {{
            const int prev_a = RUN(k, 1), prev_b = RUN(k, 2);
            int end_a = 0, end_b = 0;
            if (prev_a >= 0) do asm volatile("ld.relaxed.cta.s32 %0, [%1];" : "=r"(end_a) : "l"(&RUN(prev_a, 4)) : "memory"); while (end_a == 0);
            if (prev_b >= 0) do asm volatile("ld.relaxed.cta.s32 %0, [%1];" : "=r"(end_b) : "l"(&RUN(prev_b, 4)) : "memory"); while (end_b == 0);
            const int chain = max(end_a, end_b) + (k + 1 < runs ? RUN(k + 1, 0) : m_dense) - RUN(k, 0);
            asm volatile("st.relaxed.cta.s32 [%0], %1;" ::"l"(&RUN(k, 4)), "r"(chain) : "memory");
            path = max(path, chain);
        }}
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) path = max(path, __shfl_xor_sync(0xffffffffu, path, o));
        if (lane == 0) run_scan[warp] = path;
        __syncthreads();
        if (tid == 0) {{
            for (int w = 1; w < (int)(blockDim.x >> 5); ++w) path = max(path, run_scan[w]);
            run_line[2] = path;
            // The runs take the group where the world takes it and the sweep block's warps bound them: their rows over
            // its warps pass their critical path (a sweep takes about the larger of the two).
            run_line[1] = ({spreads}) && m_dense > path * {SWEEP_WARPS} ? 1 : 0;
        }}
        __syncthreads();
        // Each run's warp: its tree's (its first side's), by the tree's rank among the line's trees in run order counted
        // from the last warp the runs spread over down, so a tree's runs follow one another on one warp and no warp
        // takes a second tree before every warp has one. A run's tree opens at its earliest run with its first side
        // (the chain of latest earlier runs on that side, walked back): the opener's mark -1, a later run's -2 less its
        // opener; the openers' ranks by a block scan, a chunk of runs a thread; the later runs copy their opener's warp.
        const int spread = run_line[1] != 0 ? {group} * {SWEEP_WARPS} : {SWEEP_WARPS};
        const auto FIRST = [&](const int2 two) -> int {{ return two.x >= 0 ? two.x : max(two.y, 0); }};
        const int run_chunk = (runs + (int)blockDim.x - 1) / (int)blockDim.x;
        const int run_lo = min(tid * run_chunk, runs), run_hi = min(run_lo + run_chunk, runs);
        int trees = 0;
        for (int k = run_lo; k < run_hi; ++k) {{
            const int2 two = SIDES(RUN(k, 0));
            const int side = FIRST(two);
            int opener = -1;
            for (int p = two.x == side ? RUN(k, 1) : RUN(k, 2); p >= 0;) {{
                const int2 sides = SIDES(RUN(p, 0));
                if (FIRST(sides) == side) opener = p;
                p = sides.x == side ? RUN(p, 1) : RUN(p, 2);
            }}
            RUN(k, 4) = -2 - opener;
            trees += opener < 0;
        }}
        int rank = SCAN(trees);
        for (int k = run_lo; k < run_hi; ++k)
            if (RUN(k, 4) == -1) RUN(k, 4) = spread - 1 - rank++ % spread;
        __syncthreads();
        for (int k = tid; k < runs; k += (int)blockDim.x) {{
            const int opener = -2 - RUN(k, 4);
            if (opener >= 0) RUN(k, 4) = RUN(opener, 4);
        }}
        __syncthreads();
        // A latest earlier run on the run's own warp ran before it there, in order: the run waits only for the others.
        // Each warp's stretch bounds its runs: a tree takes its warp by its rank in run order, so a warp's runs lie in
        // one stretch of the list, and the sweep reads that stretch (a warp scanning the whole list paid 13 us a sweep
        // for it in the 1,024-robot warehouse, a warp that held no run as much as any other).
        for (int k = tid; k < runs; k += (int)blockDim.x) {{
            const int own = RUN(k, 4), prev_a = RUN(k, 1), prev_b = RUN(k, 2);
            if (prev_a >= 0 && RUN(prev_a, 4) == own) RUN(k, 1) = -1;
            if (prev_b >= 0 && RUN(prev_b, 4) == own) RUN(k, 2) = -1;
            atomicMin(&RUN_SPAN(own)[0], k);
            atomicMax(&RUN_SPAN(own)[1], k + 1);
        }}
        __syncthreads();
    }}
"""


RUN_LATER = -2
"""The turn mark (``color_after``'s first word) of a unit that continues its body pair's run: the run's units, at most a
warp of them (32), are consecutive in color order and in row order, at one level, and its first unit's turn is theirs (a
world levelled by its body pairs, :func:`build_units_kernel`)."""


LAST_LEVEL = "unit_nodes.data[(size_t)unit_slot * unit_nodes.shape[1] + ({})]"
"""A body's last level in its world's colors (its latest unit's, by the body's first coordinate's slot, ``dof / 6``): the
builder's ``node_level`` after its walk, the first of its slot's line of ``unit_nodes``, which the group form's
runs read (:func:`.sweep_routes._colored_units`: a body's last run of a sweep stores its velocity line)."""


def takes_group(units: str, colors: str, runs: str) -> str:
    """Whether a colored world takes its group of blocks at a pass, as a native boolean of its ``units`` and ``colors``
    (the builder's counts) and of whether its dense rows' runs take the group (``runs``, :func:`dense_run_build`'s
    second word, built where the world may take it): where its units pass its block's threads (:data:`GROUP_WARPS`
    warps, the colored block's :data:`.sweep_routes.COLORED_THREADS`) times its colors, or its runs' rows pass its
    warps times their critical path. Both forms read it (:func:`group_word`).

    A color's units share no body, so they run at once over the threads that take the world's places, a block's
    threads a round. Units past the threads times the colors are colors that on average take more than one round on
    one block: the group's blocks take them at once. Units within them fit a round a color on the block, where the
    group would only add its device-wide waits to every turn (measured: the 4k cube piles 16-19% faster on the group,
    37,498 units past 256 x 82 colors; the 1k pile, 8,204 units within 256 x 49, and the chain fan, 14,360 within
    256 x 708, 18-19% slower on it). The runs the same: a warp takes a run, so runs past the warps times their path
    take more than their path on one block (the warehouse's 2,733 dense rows of 4,107 robots, past 8 x their path of
    42 rows, with its 3,460 units within 256 x 44 colors: 2.3x slower on one block). The widths are the data's; the
    threads and warps are the block's."""
    return f"(({units}) > {32 * GROUP_WARPS} * ({colors}) || ({runs}))"


def takes_rounds(open_units: str, pushing: str, runs: str) -> str:
    """Whether a world that takes its group of blocks takes it in its rounds form (:attr:`.sweep_routes.GeneralSweep.
    rounds`), as a native boolean of the builder's counts: its units that keep zero at the predictor (``open_units``,
    a normal row's right-hand side at ``du = 0`` positive), its others (``pushing``) and its runs (``runs``).

    A run's rounds pass at once its units that change nothing at its velocity and step the rest one after another, so a
    run takes a round per unit that pushes and one more, where the chain steps every unit; a round costs about a chain
    step (an open unit's step is its test). The rounds take fewer steps where the open units outnumber the rounds, the
    pushing units plus the runs (measured: both chain fans 12 times past it, 54-63% less time on the rounds; every cube
    pile, the warehouse and the baggage hall at 0.25-0.71 of it, 1.6-4.9% slower on the rounds). The counts are the
    data's."""
    return f"(({open_units}) > ({pushing}) + ({runs}))"


def group_word(world: str = "world") -> str:
    """Native text: the word of ``world`` that holds its colored form at the pass: 0 its block, 1 its group of blocks
    (:func:`takes_group`), -1 the group's rounds form (:func:`takes_rounds`): whether it takes the group, signed by
    whether in rounds. The last of its ``island_first`` line (where its islands take the blocks each block's first run, then the runs' count, whether
    its islands take them, whether a patch ring leaves its run, then the form), which the builder writes at a pass's
    first step and every form reads."""
    return f"island_first.data[(size_t)({world}) * island_first.shape[1] + island_first.shape[1] - 1]"


COLORED_RULE = ColoredRule(min_units=32, parallelism=1.75)
"""The crossover of the two mappings: a world takes the colored one from 32 units at 1.75 units a color, scaled with
the waves of worlds (:meth:`ColoredRule.at_scale`)."""

WORLD_FIELDS = FieldGroup(
    # The world's storage slot, -1 for a world that cannot take the colored mapping (:func:`capable_worlds`).
    Field("world_slot", wp.int32, ("world",)),
    Field("unit_count", wp.int32, ("world",)),
    Field("color_count", wp.int32, ("world",)),
)
"""Every world's slot and unit and color counts (a candidate's, as the unit builder last walked it)."""

SLOT_PLACES = FieldGroup(
    # Each slot's entries of the pool at the last pack: its world's units and one more (its colors' offsets), zero for
    # a slot whose world is no candidate or takes no units; and their exclusive scan in slot order, the slot's first
    # entry (:func:`count_units`, :func:`place_slots`).
    Field("slot_need", wp.int32, ("slot",)),
    # Row 0: each slot's first entry (``slot_first``); rows 1 to 3 (``slot_staged``): whether the stage staged the slot
    # at an earlier step of the collision pass (its fixed words are the pass's), at the last step (its rows' entries
    # are the last step's) and at this step (the stage's): :func:`stage_slots`, :func:`clear_need`. One allocation, its
    # rows the two fields (:class:`ColoredUnits`).
    Field("slot_first", wp.int32, (4, "slot")),
)
"""Where each slot's world keeps its units in the pool: chosen once a world at every pack, from its counted units."""

UNIT_FIELDS = FieldGroup(
    # First row and row count of each unit, in row order.
    Field("unit_row", wp.int32, ("pool",)),
    Field("unit_rows", wp.int32, ("pool",)),
    # The first coordinates of the unit's bodies, each whole (``dof_a << 32 | dof_b``, -1 for none): a world of any
    # size takes units.
    Field("unit_dofs", wp.int64, ("pool",)),
    Field("unit_color", wp.int32, ("pool",)),
    # The unit's place among its color's units in row order (first its place among its ranking block's; before a
    # one-block world's level pass, its place among its body pair's units), and the colors of its latest earlier unit on
    # each of its bodies (-1 for none) (the builder's scratch).
    Field("unit_rank", wp.int32, ("pool",)),
    Field("unit_after", wp.int32, ("pool", 2)),
    # Each unit's island (its root body), then where a world's islands take the sweep's group of blocks its block; the
    # levels' counts over the ranking blocks, then the units of each (block, color) and their first places, then the
    # group's runs (the builder's scratch).
    Field("unit_block", wp.int32, ("pool",)),
    Field("unit_keys", wp.int32, ("pool",)),
    # Colors: offsets into color_slot (count + 1 of them; at most one color per unit), and the units of each color in
    # row order, each as the record the sweep reads: first row, row count and its bodies' first coordinates (before the
    # places, the walk's words of each run's first unit: its predecessors, then its tail and island).
    Field("color_offset", wp.int32, ("pool",)),
    Field("color_slot", wp.int32, ("pool", 4)),
    # Each unit's turn on its bodies, by place: the colors of the latest earlier unit on its first and its second body
    # (-1 for none). The sweep runs a unit once its bodies' units of those colors ran, so one past the larger is its
    # color.
    Field("color_after", wp.int32, ("pool", 2)),
    # A group world's runs in place order (a body pair's units at one level, at most a warp of them, or a unit): each
    # run's first place, then the units' end; the group form's warps take them a run a round
    # (:func:`.sweep_routes._colored_units`).
    Field("color_runs", wp.int32, ("pool",)),
)
"""The units and colors of every slot's world, in one pool: a world's units and its colors' offsets from its slot's
first entry (:data:`SLOT_PLACES`; ``pool``: the contact pool's rows, :class:`ColoredUnits`)."""

RING_MEMBERS = 8
"""Other normals of a patch ring a slot stages for its friction pair's pooled load; a larger ring walks its links."""


class SlotLayout(NamedTuple):
    """A color slot's fields per unit of at most ``rows`` rows: a contact's normal row and friction pair, and in a layout
    with spin rows its spin row where it has one (:func:`slot_layout`, :func:`.sweep.spin_row`; a friction unit without
    one stages a zero fourth row).

    ``fields`` floats: each row ``r``'s twelve ``Z`` entries at ``r * 12 + side * 6 + k`` (its packed row), then the first
    tangent's friction coefficient (at ``mu``), the normal row's regularization weight (``weight``) and a spin row's
    torsional coefficient (``spin_mu``). ``words`` words: each row ``r``'s bits of its stored inverse diagonal, of its
    right-hand side, and its type and parent word (its header's words 1 to 3, :func:`.row_metadata.pack_row_record`) at ``r * 3``, then from
    ``ring`` a friction unit's patch ring: the other normal rows of its ring in ring order (two 16-bit rows a word,
    0xFFFF past the last), then their count (-1 for a ring larger than :data:`RING_MEMBERS`)."""

    rows: int
    fields: int
    words: int
    mu: int
    weight: int
    spin_mu: int
    ring: int


def slot_layout(torsion: bool) -> SlotLayout:
    """The slot layout of units that may have spin rows (``torsion``: :func:`.sweep.spin_row`) or have none."""
    rows = 4 if torsion else 3
    entries, ring = 12 * rows, 3 * rows
    words = ring + RING_MEMBERS // 2 + 1
    return SlotLayout(rows, entries + 2 + torsion, words, entries, entries + 1, entries + 2, ring)


_RING_MEMBERS = wp.constant(RING_MEMBERS)
_ROW_CONTACT = wp.constant(int(ROW_CONTACT))
_SWEEP_WARPS = wp.constant(SWEEP_WARPS)

SLOT_FIELDS = FieldGroup(
    # A world's block of each, from its slot's first entry: field f of its unit at place p at (first * fields) + f *
    # need + p, flat (need: its entries, SLOT_PLACES), so a warp's units read each field in one transaction and a
    # world's fields lie together, as a slot's did.
    Field("slot_data", wp.float32, ("slot_field", "pool")),
    Field("slot_words", wp.int32, ("slot_word", "pool")),
)
"""A world's units' rows as the colored sweep reads them: by color slot, field by field (:func:`stage_slots`), in a
:class:`SlotLayout`, and their friction records; each world's block from its slot's first entry, its fields strided by
its entries."""


@cache
def stage_slots(material: bool, split: bool = False) -> wp.Kernel:
    """The slot staging kernel of the laws (``material``: an authored contact row steps by its stored weight, a constant of the plan
    that every sweep compiles in, :class:`.sweep.RowLaws`) and of the line's record form (``split``,
    :func:`.row_metadata.split_records`: a free row's record holds its parent in a word of its last quad)."""
    free_words = record_words(True, split)
    parent_word = split_word(free_words, 1) if split else 3

    @wp.func
    def ring_link(row_record: wp.array2d[wp.int32], mf_line: int, record: int) -> int:
        # A row's parent from its record (-1 for none): a packed record's kind word's high half (0xFFFF none), a split
        # record's word of its own.
        if wp.static(split):
            return row_record[mf_line, record + wp.static(parent_word)]
        link = (row_record[mf_line, record + 3] >> 16) & 0xFFFF
        return wp.where(link == 0xFFFF, -1, link)

    @wp.func
    def stage_unit(
        p: int,
        first: int,
        data: int,
        words_at: int,
        need: int,
        mf_line: int,
        color_slot: wp.array2d[wp.int32],
        row_record: wp.array2d[wp.int32],
        dense_record_words: int,
        packed_Z: wp.array3d[float],
        mf_row_mu: wp.array2d[float],
        mf_row_w: wp.array2d[float],
        body_bases: wp.array[int],
        layout_rows: int,
        slot_data: wp.array[float],
        slot_words: wp.array[wp.int32],
        keep: int,
    ):
        # The unit at place p of its world: its color slot at the world's first entry plus p; field f of the world's
        # block at data (words_at for the words) + f * need + p. The line's free rows from its body base, their records
        # after its dense rows'. What the slot keeps (``keep``): nothing (0), its collision pass's fixed words (1), and
        # its rows' entries and inverse diagonals too (2: the rows' rhs alone).
        body_base = body_bases[mf_line]
        free_records = body_base * dense_record_words
        row = color_slot[first + p, 0]
        rows = color_slot[first + p, 1] & 7
        for r in range(4):
            if r < rows:
                record = free_records + (row + r) * wp.static(free_words)
                if keep < 2:
                    for k in range(12):
                        slot_data[data + (r * 12 + k) * need + p] = packed_Z[mf_line, body_base + row + r, k]
                    slot_words[words_at + (r * 3) * need + p] = row_record[mf_line, record + 1]
                slot_words[words_at + (r * 3 + 1) * need + p] = row_record[mf_line, record + 2]
                if keep == 0:
                    slot_words[words_at + (r * 3 + 2) * need + p] = row_record[mf_line, record + 3]
            elif r == 3 and rows == 3 and layout_rows > 3 and keep == 0:
                # A friction contact without a spin row in a layout with spin rows: a zero row, whose terms and
                # couplings are zero (:func:`.sweep.spin_row`).
                for k in range(12):
                    slot_data[data + (r * 12 + k) * need + p] = 0.0
        entries = layout_rows * 12
        # The normal row's stored weight (an authored material's) where the laws have material contacts; 1 elsewhere.
        weight = float(1.0)
        if wp.static(material):
            weight = mf_row_w[mf_line, body_base + row]
        if wp.static(material) or keep == 0:
            slot_data[data + (entries + 1) * need + p] = weight
        if keep != 0:
            return
        mu = float(0.0)
        if rows >= 3:
            mu = mf_row_mu[mf_line, body_base + row + 1]
        slot_data[data + (entries) * need + p] = mu
        if layout_rows > 3:
            # The spin row's torsional coefficient (contact torsion).
            spin_mu = float(0.0)
            if rows > 3:
                spin_mu = mf_row_mu[mf_line, body_base + row + 3]
            slot_data[data + (entries + 2) * need + p] = spin_mu
        if rows >= 3:
            # The friction pair's patch ring: its normal's ring successors in ring order (the pooled load's walk). A
            # ring the slot cannot hold (more members than it has halves, or a member past a half's 16 bits) is
            # walked by the sweep (members -1).
            words = wp.vec4i(-1, -1, -1, -1)
            members = int(0)
            hop = int(0)
            rows_cap = (row_record.shape[1] - free_records) // wp.static(free_words)
            r = ring_link(row_record, mf_line, free_records + row * wp.static(free_words))
            while r >= 0 and r != row and hop < rows_cap:
                if members == _RING_MEMBERS or r >= 0xFFFF:
                    members = -1
                    break
                # Two 16-bit rows a word, low half first; an unused half stays 0xFFFF.
                if members % 2 == 0:
                    words[members // 2] = (r & 0xFFFF) | (-65536)
                else:
                    words[members // 2] = (words[members // 2] & 0xFFFF) | (r << 16)
                members += 1
                hop += 1
                r = ring_link(row_record, mf_line, free_records + r * wp.static(free_words))
            ring = layout_rows * 3
            for k in range(_RING_MEMBERS // 2):
                slot_words[words_at + (ring + k) * need + p] = words[k]
            slot_words[words_at + (ring + _RING_MEMBERS // 2) * need + p] = members

    @wp.kernel(enable_backward=False, module="unique")
    def stage(
        mf_first: wp.array[int],
        colored_count: wp.array[int],
        colored_worlds: wp.array[int],
        world_slot: wp.array[wp.int32],
        slot_first: wp.array[wp.int32],
        slot_need: wp.array[wp.int32],
        unit_count: wp.array[wp.int32],
        color_slot: wp.array2d[wp.int32],
        row_record: wp.array2d[wp.int32],
        dense_record_words: int,
        packed_Z: wp.array3d[float],
        mf_row_mu: wp.array2d[float],
        mf_row_w: wp.array2d[float],
        body_base: wp.array[int],
        layout_rows: int,
        fields: int,
        words: int,
        stride: int,
        rows_held: int,
        world_held: wp.array[int],
        slot_staged: wp.array2d[wp.int32],
        slot_data: wp.array[float],
        slot_words: wp.array[wp.int32],
    ):
        """Gather each colored world's unit rows into its block of the pool's :data:`SLOT_FIELDS` (flat): from its slot's
        first entry ``first``, ``fields`` (``words``) fields of its ``need`` entries, field-major, so a world's fields lie
        together as a slot's did (one thread per item of the colored bucket, ``colored_count[0]`` worlds of
        ``colored_worlds``, and unit, the launch's second dimension, ``stride`` threads, striding a world's units), in
        the :class:`SlotLayout` of units of at most ``layout_rows`` rows.

        A unit stages only what its rows hold: its pair's friction coefficient when it has a friction pair, its spin row's
        when it has one, and its normal row's weight from ``mf_row_w`` only where the laws have material contacts; otherwise the
        solver binds a one-element stand-in for the weights, and the row's weight is 1.
        The coefficients, weights and packed rows are the line's, the free bodies' row ``i`` at its body base plus
        ``i``; a
        row's twelve entries in the sides layout (:func:`.sweep_routes.free_body_rows`): a capable world holds two
        free bodies, so its line holds twelve (:func:`capable_worlds`, asserted at the plan by :class:`ColoredUnits`).

        A unit's type and parent words, coefficients, weight where the laws have no material contacts, zero spin row and patch
        ring are its collision pass's: a slot staged at an earlier step of the pass (``slot_staged[0]``) keeps them and
        takes each row's moving words alone (its entries, inverse diagonal and right-hand side, and its weight where
        the laws have material contacts). On a substep that holds the rows (``rows_held``,
        :func:`.step_plan.free_row_life`) a slot staged at the last step (``slot_staged[1]``) of a world that keeps its
        contacts' slots (``world_held``) holds its rows' entries and inverse diagonals, the writer's
        (:func:`.walk_rows.free_body_contact_rows`), and takes their right-hand sides (and stored weights where the laws
        have material contacts) alone. Each staged slot records it (``slot_staged[2]``).
        """
        item, p = wp.tid()
        if item >= colored_count[0]:
            return
        world = colored_worlds[item]
        slot = world_slot[world]
        first = slot_first[slot]
        need = slot_need[slot]
        mf_line = mf_first[world]
        units = unit_count[world]
        keep = wp.where(slot_staged[0, slot] != 0, 1, 0)
        if rows_held != 0 and slot_staged[1, slot] != 0 and world_held[world] != 0:
            keep = 2
        if p == 0:
            slot_staged[2, slot] = 1
        while p < units:
            stage_unit(
                p,
                first,
                fields * first,
                words * first,
                need,
                mf_line,
                color_slot,
                row_record,
                dense_record_words,
                packed_Z,
                mf_row_mu,
                mf_row_w,
                body_base,
                layout_rows,
                slot_data,
                slot_words,
                keep,
            )
            p += stride

    return stage


UNIT_ROWS = 3
"""Free-body rows a slot's share of the pool counts per unit (:func:`unit_capacity`): a contact's normal row and its
friction pair."""


def unit_capacity(mf_rows: int) -> int:
    """A slot's share for worlds of ``mf_rows`` free-body rows, the stride of its units' staged records in its line
    and the stage's lanes a slot: one unit per :data:`UNIT_ROWS` rows. A unit is a contact's normal row, and under
    friction patches only a patch's anchor carries a friction pair, so a world may hold up to ``mf_rows`` units: a world
    past its share takes the pool's entries lighter worlds leave (:class:`ColoredUnits`)."""
    return max(int(mf_rows) // UNIT_ROWS, 1)


@dataclasses.dataclass(frozen=True)
class UnitPlan:
    """Shapes of the unit data: every world's counts, per slot (a world that can take the colored mapping) its place in
    the pool, and the pool of every slot's units and colors (``pool`` entries: :class:`ColoredUnits`), in its
    ``layout``."""

    worlds: int
    slots: int
    pool: int
    layout: SlotLayout

    @property
    def sizes(self) -> dict[str, int]:
        layout = self.layout
        return {
            "world": self.worlds,
            "slot": self.slots,
            "pool": self.pool,
            "slot_field": layout.fields,
            "slot_word": layout.words,
        }


def grouped_worlds(model, forest, rows: int) -> tuple[np.ndarray, ColoredRule]:
    """The worlds that can take the dense line by colors of groups (:class:`.row_slots.RowGroups`) and their rule: on
    CUDA, a world of ``rows`` dense rows a line, no free rigid body (whose resting stacks rock under first-fit colors)
    and trees with coordinates that fill the grouped block: a color holds at most a group a tree, so a world needs
    a tree for each of the block's warps (:data:`GROUP_WARPS`; with fewer, every color leaves warps idle
    and one warp walking its rows serves it) and the colored mapping's units a color (:func:`capable_worlds`), the
    rule scaled by the waves of grouped blocks, one a multiprocessor (a block of :data:`.sweep_routes.COLORED_THREADS`
    at every register a thread may hold)."""
    rule = COLORED_RULE
    if not model.device.is_cuda:
        return np.zeros(0, dtype=np.int32), rule
    worlds = max(int(forest.world_count), 1)
    trees = np.bincount(forest.articulation_world[forest.response_dof_count > 0], minlength=worlds)[:worlds]
    free = np.asarray(forest.free_rigid_per_world)[:worlds]
    trees = np.where((free > 0) | (trees < GROUP_WARPS), 0, trees)
    capable = capable_worlds(trees, rows, rule)
    if capable.size > 0:
        rule = rule.at_scale(capable.size, device(model.device).sms)
        capable = capable_worlds(trees, rows, rule)
    return capable, rule


def capable_worlds(free_bodies, mf_rows: int, rule: ColoredRule = COLORED_RULE):
    """The worlds that can take the colored mapping, from the model at construction: a world's units per color are
    at most its free bodies (each color holds a unit of the busiest body, at least ``units / bodies`` units share
    one), so it needs ``rule.units_per_color`` of them and at least two (a world of one runs a unit a color, never
    two at once), and a row capacity of ``rule.min_units`` (a unit has a row). Two free bodies hold twelve
    coordinates, so a capable world's line holds a unit's twelve entries (:class:`ColoredUnits`).

    Args:
        free_bodies: Free rigid bodies per world (array of the worlds).
        mf_rows: Free-body row capacity per world.
        rule: The colored rule.

    Returns:
        The capable worlds' indices, in world order.
    """
    if int(mf_rows) < int(rule.min_units):
        return np.zeros(0, dtype=np.int32)
    return np.flatnonzero(np.asarray(free_bodies) >= max(rule.units_per_color, 2)).astype(np.int32)


_LATEST = """    // The latest earlier item on each side of each of the items ``lo`` to ``hi`` (in order), the block's $threads threads a
    // batch at a time: among the batch's (their sides, ``sides_of(item)``, -1 for none, in shared memory), else among the
    // block's earlier batches' (``row``, by side: its latest item plus one, zero before; the batch's left after it), else
    // ``none``. A batch's items find their mates on a side through the side's chain: each side an item holds joins its
    // slot's chain (a hash of the side over the $threads slots of ``batch_heads``, a link of ``batch_links`` an item's
    // side), and the item takes the latest earlier mate on the side along that chain, so it reads its slot's occupants,
    // not the batch (where the sides differ, the warehouses' robots, a scan of the batch read every earlier place and
    // found none: two thirds of the dense runs' build). The answer is the definition's, whatever order the chains take.
    // ``found(item, sides, prev_a, prev_b)`` takes each item (-1 for a side it does not hold); a walk over the items
    // follows each one's predecessors (the unit runs' levels, the dense runs' chains).
    const auto LATEST = [&](const int lo, const int hi, const auto& sides_of, int* const row, const int none,
                            const auto& found) {
        const auto SLOT = [](const int side) -> int {
            return (int)(((unsigned long long)((unsigned)side * 2654435769u) * $threads) >> 32);
        };
        batch_heads[tid] = -1;
        __syncthreads();
        for (int base = lo; base < hi; base += $threads) {
            const int item = base + tid;
            const int2 two = item < hi ? sides_of(item) : make_int2(-1, -1);
            batch_sides[tid] = two;
            if (two.x >= 0) batch_links[2 * tid] = atomicExch(&batch_heads[SLOT(two.x)], 2 * tid);
            if (two.y >= 0) batch_links[2 * tid + 1] = atomicExch(&batch_heads[SLOT(two.y)], 2 * tid + 1);
            __syncthreads();
            if (item < hi) {
                const auto PREV = [&](const int side) -> int {
                    if (side < 0) return -1;
                    int mate = -1;
                    for (int at = batch_heads[SLOT(side)]; at >= 0; at = batch_links[at]) {
                        const int j = at >> 1;
                        const int2 other = batch_sides[j];
                        if (j < tid && j > mate && (other.x == side || other.y == side)) mate = j;
                    }
                    if (mate >= 0) return base + mate;
                    const int held = row[side];
                    return held > 0 ? held - 1 : none;
                };
                found(item, two, PREV(two.x), PREV(two.y));
            }
            __syncthreads();
            if (two.x >= 0) atomicMax(&row[two.x], item + 1);
            if (two.y >= 0) atomicMax(&row[two.y], item + 1);
            batch_heads[tid] = -1;
            __syncthreads();
        }
    };"""


@cache
def latest(threads: int) -> tuple[str, tuple[Buffer, ...]]:
    """The predecessor step over a block of ``threads`` threads, ``LATEST(lo, hi, sides_of, row, none, found)``: the
    one step of every kernel that builds runs, the unit builder (its units' runs, :func:`build_units_kernel`) and each
    kernel that builds a world's dense runs (:func:`dense_run_build`: the builder, and the colored sweep of a world
    whose contacts are regions, which builds its own).

    Returns its declaration, after the block's shared arrays (``tid``: the thread's index in its block), and those
    arrays: a batch's sides, an ``int2`` a thread, its sides' chains' heads, a slot a thread, and their links, two a
    thread."""
    threads = int(threads)
    return substitute(_LATEST, threads=threads), (
        Buffer("batch_sides", "int2", threads),
        Buffer("batch_heads", "int", threads),
        Buffer("batch_links", "int", 2 * threads),
    )


_BUILD_SOURCE = r"""
    // Shared scratch (declared by build_staging): the warps' counts, the level pass's turn word and a batch's bodies (or
    // levels).
SHARED_DECLARATIONS
    const int lane = LANE;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int m_mf = min(mf_constraint_count.data[world], MF_ROWS);
    const int end = min(mf_contact_rows_end.data[world], m_mf);
    const int mf_line = mf_first.data[world];
    __builtin_assume(mf_line >= 0);
    // The free bodies' records (row_metadata.pack_row_record), after the line's dense rows' (from its body base).
    const int off_meta = mf_line * (row_record.strides[0] / (int)sizeof(*row_record.data))
        + body_base.data[mf_line] * dense_record_words;
    // The world's slot (a candidate's: the claim stage's) places its units and its colors' offsets in the pool, from
    // the slot's first entry (place_slots, from its counted units); a world with fewer contact rows than the rule's
    // units keeps the one-warp sweep: no units, the general bucket.
    const int slot = world_slot.data[world];
    const int off_mf = slot_first.data[slot];
    const int off_color = off_mf;
    // The pool's entries from the world's first: its units and its colors' offsets, one more.
    const int room = unit_row.shape[0] - off_mf - 1;
    // The world's dense rows' runs, the step's (dense_run_build): its first block builds them where the world takes the
    // colored mapping, over its group's warps where it takes the group at the pass (``spreads``) and they are wide.
    const int m_dense = min(world_constraint_count.data[world], DENSE_ROWS);
    const int line = mf_line;
    const int off_dense = line * ROW_SIDES_LINE;
LATEST_STEP
DENSE_RUN_LINE
    const auto DENSE_RUNS = [&](const bool spreads) {
DENSE_RUN_BUILD
    };
    // The claim: a world whose units fit the pool takes the colored mapping where the rule takes its units, or where
    // its dense rows' runs are wider than its block (WIDE: their rows past the sweep block's warps times their critical
    // path, the measure TAKES_GROUP's runs read), with any number of units, none included. It builds its runs where it
    // may take it (``runs_may``: the rule, or more dense rows than the block's warps, a run a row at least).
    const bool runs_may = m_dense > SWEEP_WARPS;
    const auto WIDE = [&]() -> bool {
        return runs_may && m_dense > *reinterpret_cast<volatile int*>(&run_line[2]) * SWEEP_WARPS;
    };
    if (pass_words.data[0] != 0) {
        // A later step of the collision pass: the world's units, colors and form are the pass's (its rows' slots are),
        // and only its claim and its dense rows' runs are the step's. A world that keeps its contacts' slots
        // (``world_held``) where no step adds a row (KEPT_RUNS: no limit rows) keeps the last step's runs (its claim
        // built them there, from the same rows), and clears only their marks (the sweep's stamps restart each step).
        if (rank > 0) return;
        const int units = unit_count.data[world];
        const bool rule = end >= MIN_UNITS && COLORED(units, color_count.data[world]);
        if (units <= room && (rule || runs_may)) {
            if (KEPT_RUNS && world_held.data[world] != 0) {
                if (m_dense > 0) {
                    for (int k = tid; k < run_line[0]; k += (int)blockDim.x) RUN(k, 3) = 0;
                }
            } else {
                DENSE_RUNS(sweep_blocks > 1 && GROUP_WORD != 0);
            }
        }
        const bool colored = units <= room && (rule || WIDE());
        if (tid == 0) {
            APPEND_CLAIM(colored ? colored_bucket : GENERAL_CLAIM)
        }
        return;
    }
    if (end < MIN_UNITS && !runs_may) {
        // Fewer contact rows than the rule's units and dense rows no wider than the block: no units, the one-warp
        // sweep. A world whose runs may be wide builds its units whatever their count, none included.
        if (rank == 0 && tid == 0) {
            unit_count.data[world] = 0;
            color_count.data[world] = 0;
            APPEND_CLAIM(GENERAL_CLAIM)
        }
        return;
    }

    // The world's group: as many of its blocks as its rows give a thread each, at most its ``group`` (``spread``),
    // each a run of the rows (the others return). They count their units, take their places in row order, then find
    // their islands, level them and place them. They meet through counts (``unit_meets``: the counts in and every
    // later pass, the units written, the units placed; then each block's count or share of an ordered pass, and its
    // largest value).
    const int spread = min(group, max((end + THREADS - 1) / THREADS, 1));
    if (rank >= spread) return;
    int* const meets = unit_meets.data + (size_t)slot * unit_meets.shape[1];
    const auto MEET = [&](const int word, const int count) {
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(&meets[word], 1);
            const volatile int* const met = &meets[word];
            while (*met < count) { }
            __threadfence();
        }
        __syncthreads();
    };
    const int share = (end + spread - 1) / spread;
    const int lo = min(rank * share, end), hi = min(lo + share, end);
    int units = 0, all = 0;
    if (spread > 1) {
        // Each block's units, then the units before its run.
        int counted = 0;
        for (int row = lo + tid; row < hi; row += THREADS)
            counted += (row_record.data[off_meta + row * FREE_WORDS + 3] & 0xFFFF) == CONTACT;
        counted = __reduce_add_sync(0xffffffffu, counted);
        if (lane == 0) warp_count[warp] = counted;
        __syncthreads();
        if (tid == 0) {
            int total = 0;
            for (int w = 0; w < WARPS; ++w) total += warp_count[w];
            meets[3 + rank] = total;
        }
        MEET(0, spread);
        int before = 0, total = 0;
        for (int r = lane; r < spread; r += 32) {
            const int count = reinterpret_cast<volatile int*>(meets)[3 + r];
            total += count;
            if (r < rank) before += count;
        }
        units = __reduce_add_sync(0xffffffffu, before);
        all = __reduce_add_sync(0xffffffffu, total);
        // A world past the pool's room: none written (the world's block records it below).
        if (all > room) {
            if (rank > 0) return;
            units = all;
        }
    }
    __syncthreads();

    // Units in row order: a contact normal row and the friction rows after it whose parent it is. Each warp takes
    // 32 rows of a chunk; the warps' counts give each its first slot.
    if (units <= room) {
    for (int base = lo; base < hi; base += THREADS) {
        const int row = base + tid;
        bool head = false;
        if (row < hi) head = (row_record.data[off_meta + row * FREE_WORDS + 3] & 0xFFFF) == CONTACT;
        int counted = 0;
        const int order = ORDERED(counted, head);
        if (lane == 0) warp_count[warp] = counted;
        __syncthreads();
        int first = units, total = 0;
        for (int w = 0; w < WARPS; ++w) {
            if (w < warp) first += warp_count[w];
            total += warp_count[w];
        }
        // The pool holds the world's units within its room: a world with more counts them and keeps the one-warp
        // sweep.
        if (head && first + order < room) {
            const int unit = first + order;
            int rows = 1;
            while (row + rows < end && rows < 3) {
                const int packed = row_record.data[off_meta + (row + rows) * FREE_WORDS + 3];
                if ((packed & 0xFFFF) != FRICTION || ROW_PARENT(row + rows, packed) != row) break;
                ++rows;
            }
            const long long dofs = ROW_DOFS(row);
            unit_row.data[off_mf + unit] = row;
            unit_rows.data[off_mf + unit] = rows;
            unit_dofs.data[off_mf + unit] = dofs;
        }
        units += total;
        __syncthreads();
    }
    }
    // The world's bodies by their first coordinate's slot (dof / 6): their last levels (LAST_LEVEL, the walk's); their
    // island parents and sizes, then the islands' first places; and each block's row of their latest heads (``latest``,
    // the walk's predecessors, zero between builds). The pool's colors' offsets and its keys (the levels' counts over
    // the ranking blocks, then where the islands take blocks the (block, color) keys, then the group's runs) start
    // from zero. Every block of the group writes its share before the units' meet, which orders them before any later
    // pass.
    int* const node_level = unit_nodes.data + (size_t)slot * unit_nodes.shape[1];
    int* const parent = node_level + NODES;
    int* const sizes = parent + NODES;
    int* const shares = sizes + NODES;
    int* const keys_at = unit_keys.data + off_mf;
    {
        const int held = spread > 1 ? all : units;
        if (held <= room) {
            for (int n = rank * THREADS + tid; n < NODES; n += spread * THREADS) {
                parent[n] = n;
                sizes[n] = 0;
                node_level[n] = -1;
            }
            for (int k = rank * THREADS + tid; k <= held; k += spread * THREADS) {
                color_offset.data[off_color + k] = 0;
                if (k < held) keys_at[k] = 0;
            }
        }
    }
    // The world's units once every block wrote its run (the others returned past the pool's room).
    if (spread > 1) {
        if (all <= room) MEET(1, spread);
        units = all;
    } else {
        __syncthreads();
    }
    if (rank == 0 && units > room) {
        // Past the pool's end: the one-warp sweep keeps the world, and the units' capacity status records it once.
        if (tid == 0) {
            unit_count.data[world] = units;
            color_count.data[world] = 0;
            APPEND_CLAIM(GENERAL_CLAIM)
            if (atomicOr(&unit_status.data[0], 1) == 0)
                printf("Warning: FeatherPGS colored sweep: world %d has %d contact units, past the unit pool's %d "
                       "entries from its first; the one-warp mapping keeps it.\n", world, units, max(room, 0));
            for (int w = 0; w < 3 + spread; ++w) meets[w] = 0;
        }
        return;
    }
    // The passes over the units take as many of the group's blocks as the units give a thread each (``passes``; the
    // others count in and return): a block more pays the passes' meets. They meet at word 0 (which the units' count
    // met at once where the group is more than one block); a world of one block meets at its barrier.
    const int passes = min(spread, max((units + THREADS - 1) / THREADS, 1));
    if (rank >= passes) {
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(&meets[1], 1);
        }
        return;
    }
    int met = spread > 1 ? spread : 0;
    const auto GROUP_MEET = [&]() {
        if (passes > 1) MEET(0, met += passes);
        else __syncthreads();
    };
    const int first = rank * THREADS + tid, stride = passes * THREADS;
    // An exclusive scan in place of ``n`` values over the group, each block a run of them (its largest value too);
    // ``placed(k, place)`` sees each value's place as it is written, before the scan's last meet.
    const auto GROUP_SCAN = [&](int* const values, const int n, const auto& placed) -> int {
        const int share = (n + passes - 1) / passes;
        const int lo = min(rank * share, n), hi = min(lo + share, n);
        const int chunk = (hi - lo + THREADS - 1) / THREADS;
        const int a = min(lo + tid * chunk, hi), b = min(a + chunk, hi);
        int sum = 0, most = 0;
        for (int k = a; k < b; ++k) {
            sum += values[k];
            most = max(most, values[k]);
        }
        const int below = SCAN(sum);
        MAXIMUM(most);
        if (lane == 31) warp_count[warp] = below + sum;
        if (lane == 0) warp_count[WARPS + warp] = most;
        __syncthreads();
        int carry = below, total = 0;
        most = 0;
        for (int w = 0; w < WARPS; ++w) {
            if (w < warp) carry += warp_count[w];
            total += warp_count[w];
            most = max(most, warp_count[WARPS + w]);
        }
        if (passes > 1) {
            if (tid == 0) {
                meets[3 + rank] = total;
                meets[3 + passes + rank] = most;
            }
            GROUP_MEET();
            int before = 0;
            most = 0;
            for (int r = lane; r < passes; r += 32) {
                const volatile int* const shares = meets;
                if (r < rank) before += shares[3 + r];
                most = max(most, shares[3 + passes + r]);
            }
            carry += __reduce_add_sync(0xffffffffu, before);
            most = __reduce_max_sync(0xffffffffu, most);
        }
        for (int k = a; k < b; ++k) {
            const int value = values[k];
            values[k] = carry;
            placed(k, carry);
            carry += value;
        }
        GROUP_MEET();
        return most;
    };
    // A unit's bodies by their first coordinates' slots (dof / 6), -1 for none.
    const auto BODIES = [&](const long long dofs) -> int2 {
        const int a = (int)(dofs >> 32);
        int b = (int)(unsigned int)(dofs & 0xFFFFFFFFll);
        if (b == a) b = -1;
        return make_int2(a >= 0 ? a / 6 : -1, b >= 0 ? b / 6 : -1);
    };
    const auto HEADS = [&](const int unit) -> bool {
        return unit == 0 || unit_dofs.data[off_mf + unit - 1] != unit_dofs.data[off_mf + unit];
    };
    // Islands, where the world can take its group of blocks (its islands may then take the blocks, below): the bodies'
    // union-find, the lowest root winning whatever order the unions run in.
    const auto FIND = [&](int x) -> int {
        volatile int* const up = parent;
        for (;;) {
            const int p = up[x];
            if (p == x) return x;
            const int g = up[p];
            if (g != p) up[x] = g;  // halving: a node only ever moves closer to its root
            x = g;
        }
    };
    const auto JOIN = [&](int a, int b) {
        for (;;) {
            a = FIND(a);
            b = FIND(b);
            if (a == b) return;
            if (a > b) { const int t = a; a = b; b = t; }
            if (atomicCAS(&parent[b], b, a) == b) return;
        }
    };
    // Where the world can take its group of blocks it is levelled by its body pairs, a pair's units a level a warp of
    // them (32), whose lanes chain them (sweep_routes._colored_units): its runs. It keeps them where they are wider
    // than its block (TAKES_GROUP's units); then it takes the group, whose form alone reads runs, and the colored rule's
    // verdict is its contacts' (their levels are at most the runs' times a warp: past 256 units a run level, they hold
    // 8 a color, past one wave's 1.75). A world within its block's width by its runs is levelled again by its units,
    // which the block form reads (the group's alone reads runs); any other world is levelled by its units.
    //
    // A world on one block levels its units in row order on it (the level pass, its warps in turn), counting each
    // level's units and ranking each unit among them as it goes: on one block its batches in turn take less time than a
    // walk's hops (the coins' worlds: 4,691 units, 297 levels). Where it can take its group of blocks, its islands are
    // its bodies' union-find over its units, each unit's place in its body pair's units beside (in its rank, which the
    // level pass stores after reading it). A world over several blocks levels its runs by the walk.
    int colors = 0;
    if (passes == 1) {
        if (sweep_blocks > 1) {
            for (int unit = tid; unit < units; unit += THREADS) {
                if (!HEADS(unit)) continue;
                const long long dofs = unit_dofs.data[off_mf + unit];
                for (int k = 0; unit + k < units && unit_dofs.data[off_mf + unit + k] == dofs; ++k) unit_rank.data[off_mf + unit + k] = k;
                const int2 two = BODIES(dofs);
                if (two.x >= 0 && two.y >= 0) JOIN(two.x, two.y);
            }
            __syncthreads();
            for (int unit = tid; unit < units; unit += THREADS) {
                const int2 two = BODIES(unit_dofs.data[off_mf + unit]);
                const int root = FIND(two.x >= 0 ? two.x : two.y);
                unit_block.data[off_mf + unit] = root;
                atomicAdd(&sizes[root], 1);
            }
        }
        __syncthreads();
        bool pairs = sweep_blocks > 1;
        for (;;) {
            {
LEVEL_PASS
                colors = levels;
            }
            __syncthreads();
            if (!pairs || (COLORED(units, colors) && TAKES_GROUP(units, colors, false))) break;
            for (int n = tid; n < NODES; n += THREADS) node_level[n] = -1;
            for (int k = tid; k <= units; k += THREADS) color_offset.data[off_color + k] = 0;
            __syncthreads();
            pairs = false;
        }
    } else {
        // Levels by runs: a run is a body pair's units, consecutive in row order (a unit, at the least). A run's head is one
        // past the tails of its predecessors, the latest earlier runs on its bodies; its tail is its head plus its warps
        // of units less one where the world is levelled by its pairs (each warp of its units takes one level), else its
        // head plus its units less one (its units chain on both bodies). A unit's level is its run's head plus its warp
        // in the run (by units: its place), its turn its predecessors' tails or its warp's before it, so each body's
        // units keep their row order: the levels of row order, bit for bit, whatever order the runs are walked in.
        //
        // The predecessors first: each block takes a run of the units in row order (LATEST over its heads, its row of
        // ``latest`` by body, zero between builds), a head whose body none of its block's earlier heads holds marking it for
        // the blocks before. A head's words (``WALK``, in its place's color slot, which the places write last): its
        // predecessors, then its tail and its island (one 64-bit word, -1 until it ran).
        int* const latest = shares;
        int* const walk_words = color_slot.data + (size_t)off_mf * 4;
        const auto WALK = [&](const int head, const int word) -> int& { return walk_words[head * 4 + word]; };
        {
            const int lo = (int)((long long)rank * units / passes), hi = (int)((long long)(rank + 1) * units / passes);
            // A head marks a body none of its block's earlier heads holds: -2 less its block.
            LATEST(lo, hi, [&](const int unit) { return HEADS(unit) ? BODIES(unit_dofs.data[off_mf + unit]) : make_int2(-1, -1); },
                   latest + (size_t)rank * NODES, -2 - rank, [&](const int unit, const int2, const int prev_a, const int prev_b) {
                       if (!HEADS(unit)) return;
                       WALK(unit, 0) = prev_a;
                       WALK(unit, 1) = prev_b;
                       *reinterpret_cast<long long*>(&WALK(unit, 2)) = -1;
                   });
        }
        GROUP_MEET();
        // Each body's latest head before each block (the latest table's exclusive maximum over the blocks, in place) and its
        // last head (in its latest level's word until the walk ran).
        for (int n = first; n < NODES; n += stride) {
            int held = 0;
            for (int r0 = 0; r0 < passes; r0 += 8) {
                int rows[8];
    #pragma unroll
                for (int k = 0; k < 8; ++k) rows[k] = r0 + k < passes ? latest[(size_t)(r0 + k) * NODES + n] : 0;
    #pragma unroll
                for (int k = 0; k < 8; ++k)
                    if (r0 + k < passes) {
                        latest[(size_t)(r0 + k) * NODES + n] = held;
                        held = max(held, rows[k]);
                    }
            }
            node_level[n] = held - 1;
        }
        GROUP_MEET();
        // The walk: a thread a head, the heads in row order over the group's threads, so the earliest that has not run always
        // runs. A head polls its predecessors' words (relaxed, at the device's scope over more blocks, else the block's) and
        // publishes its own. Its island is its predecessors' (the smaller where they differ: there it joins the two, after
        // its word is out), else its first body's: the islands are the bodies' (where the world can take its group).
        const auto WALK_RUNS = [&](const bool pairs, const bool join) -> int {
            int levels = 0;
            for (int unit = first; unit < units; unit += stride) {
                if (!HEADS(unit)) continue;
                const long long dofs = unit_dofs.data[off_mf + unit];
                const int2 two = BODIES(dofs);
                int prev_a = WALK(unit, 0), prev_b = WALK(unit, 1);
                if (prev_a <= -2) prev_a = WALK(unit, 0) = latest[(size_t)(-2 - prev_a) * NODES + two.x] - 1;
                if (prev_b <= -2) prev_b = WALK(unit, 1) = latest[(size_t)(-2 - prev_b) * NODES + two.y] - 1;
                int length = 1;
                while (unit + length < units && unit_dofs.data[off_mf + unit + length] == dofs) ++length;
                long long word_a = -1, word_b = -1;
                const long long* const at_a = reinterpret_cast<const long long*>(&WALK(max(prev_a, 0), 2));
                const long long* const at_b = reinterpret_cast<const long long*>(&WALK(max(prev_b, 0), 2));
                if (passes > 1) {
                    if (prev_a >= 0) do asm volatile("ld.relaxed.gpu.s64 %0, [%1];" : "=l"(word_a) : "l"(at_a) : "memory"); while ((int)word_a < 0);
                    if (prev_b >= 0) do asm volatile("ld.relaxed.gpu.s64 %0, [%1];" : "=l"(word_b) : "l"(at_b) : "memory"); while ((int)word_b < 0);
                } else {
                    if (prev_a >= 0) do asm volatile("ld.relaxed.cta.s64 %0, [%1];" : "=l"(word_a) : "l"(at_a) : "memory"); while ((int)word_a < 0);
                    if (prev_b >= 0) do asm volatile("ld.relaxed.cta.s64 %0, [%1];" : "=l"(word_b) : "l"(at_b) : "memory"); while ((int)word_b < 0);
                }
                const int after_a = prev_a >= 0 ? (int)word_a : -1, after_b = prev_b >= 0 ? (int)word_b : -1;
                const int level = max(after_a, after_b) + 1;
                const int tail = pairs ? level + (length - 1) / 32 : level + length - 1;
                const int island_a = prev_a >= 0 ? (int)(word_a >> 32) : -1, island_b = prev_b >= 0 ? (int)(word_b >> 32) : -1;
                const int island = island_a >= 0 && island_b >= 0 ? min(island_a, island_b)
                    : island_a >= 0 ? island_a : island_b >= 0 ? island_b : two.x >= 0 ? two.x : two.y;
                const long long word = ((long long)island << 32) | (unsigned)tail;
                long long* const own = reinterpret_cast<long long*>(&WALK(unit, 2));
                if (passes > 1) asm volatile("st.relaxed.gpu.s64 [%0], %1;" ::"l"(own), "l"(word) : "memory");
                else asm volatile("st.relaxed.cta.s64 [%0], %1;" ::"l"(own), "l"(word) : "memory");
                if (join && island_a >= 0 && island_b >= 0 && island_a != island_b) JOIN(island_a, island_b);
                // Where a warp of a run's units takes one level, its later units carry the turn mark RUN_LATER (its first
                // unit takes their turn), and its first unit follows the warp before it on both bodies.
                for (int k = 0; k < length; ++k) {
                    const int id = unit + k, color = pairs ? level + k / 32 : level + k;
                    const bool later = pairs && k % 32 != 0;
                    const int held = later ? color : color - 1;
                    unit_color.data[off_mf + id] = color;
                    unit_after.data[(off_mf + id) * 2] = k == 0 ? after_a : later ? RUN_LATER : two.x >= 0 ? held : -1;
                    unit_after.data[(off_mf + id) * 2 + 1] = k == 0 ? after_b : two.y >= 0 ? held : -1;
                }
                levels = max(levels, tail + 1);
            }
            MAXIMUM(levels);
            if (lane == 0) warp_count[warp] = levels;
            __syncthreads();
            if (tid == 0) {
                int most = 0;
                for (int w = 0; w < WARPS; ++w) most = max(most, warp_count[w]);
                meets[3 + passes + rank] = most;
            }
            GROUP_MEET();
            int most = 0;
            for (int r = lane; r < passes; r += 32) most = max(most, reinterpret_cast<volatile int*>(meets)[3 + passes + r]);
            MAXIMUM(most);
            return most;
        };
        bool pairs = sweep_blocks > 1;
        colors = WALK_RUNS(pairs, sweep_blocks > 1);
        if (pairs && !(COLORED(units, colors) && TAKES_GROUP(units, colors, false))) {
            for (int unit = first; unit < units; unit += stride)
                if (HEADS(unit)) *reinterpret_cast<long long*>(&WALK(unit, 2)) = -1;
            GROUP_MEET();
            pairs = false;
            colors = WALK_RUNS(false, false);
        }
        // Each body's last level (LAST_LEVEL), and the latest table back to zero.
        for (int n = first; n < NODES; n += stride) {
            const int last = node_level[n];
            node_level[n] = last >= 0 ? WALK(last, 2) : -1;
        }
        for (int k = first; k < passes * NODES; k += stride) latest[k] = 0;
        // Each unit's island (its run's island's root) and each island's units, a warp's runs of one island at once.
        if (sweep_blocks > 1)
            for (int base = rank * THREADS + warp * 32; base < units; base += stride) {
                const int unit = base + lane;
                int root = -1, length = 0;
                if (unit < units && HEADS(unit)) {
                    root = FIND(WALK(unit, 3));
                    const long long dofs = unit_dofs.data[off_mf + unit];
                    for (length = 1; unit + length < units && unit_dofs.data[off_mf + unit + length] == dofs; ++length) {}
                    for (int k = 0; k < length; ++k) unit_block.data[off_mf + unit + k] = root;
                }
                const unsigned peers = __match_any_sync(0xffffffffu, root);
                if (root >= 0) {
                    const int sum = __reduce_add_sync(peers, length);
                    if ((peers & ((1u << lane) - 1u)) == 0) atomicAdd(&sizes[root], sum);
                }
            }
        // Places: each unit's rank among its level's units in row order. Each of ``rankers`` blocks takes a run of the units
        // (as many as the world's units hold a row of its levels' counts for: ``keys_at``, a level's counts over the blocks
        // in a row, zero before), its threads' batch at a time: the batch's earlier units of its level (by the warps'
        // matches, then the earlier warps' levels in shared memory), then its block's earlier batches' count. Then a warp a
        // level scans its counts over the blocks, in place, and leaves its total in the level's offset.
        const int rankers = min(passes, units / max(colors, 1));
        const int rank_lo = (int)((long long)rank * units / max(rankers, 1));
        const int rank_hi = (int)((long long)(rank + 1) * units / max(rankers, 1));
        if (rank < rankers) {
            int* const batch_levels = reinterpret_cast<int*>(batch_sides);
            for (int base = rank_lo; base < rank_hi; base += THREADS) {
                const int unit = base + tid;
                const int level = unit < rank_hi ? unit_color.data[off_mf + unit] : -1;
                batch_levels[tid] = level;
                const unsigned peers = __match_any_sync(0xffffffffu, level);
                __syncthreads();
                int before = __popc(peers & ((1u << lane) - 1u));
                for (int j = 0; j < (warp << 5); ++j) before += batch_levels[j] == level;
                const int held = unit < rank_hi ? keys_at[level * rankers + rank] : 0;
                __syncthreads();
                if (unit < rank_hi) {
                    if ((peers >> lane) == 1u) atomicAdd(&keys_at[level * rankers + rank], __popc(peers));
                    unit_rank.data[off_mf + unit] = held + before;
                }
                __syncthreads();
            }
        }
        GROUP_MEET();
        for (int c = (rank * THREADS + tid) >> 5; c < colors; c += stride >> 5) {
            int carry = 0;
            for (int r0 = 0; r0 < rankers; r0 += 32) {
                const int r = r0 + lane;
                const int count = r < rankers ? keys_at[c * rankers + r] : 0;
                const int below = SCAN(count);
                if (r < rankers) keys_at[c * rankers + r] = carry + below;
                carry += __shfl_sync(0xffffffffu, below + count, 31);
            }
            if (lane == 0) color_offset.data[off_color + c] = carry;
        }
        GROUP_MEET();
        if (rank < rankers) {
            for (int unit = rank_lo + tid; unit < rank_hi; unit += THREADS)
                unit_rank.data[off_mf + unit] += keys_at[unit_color.data[off_mf + unit] * rankers + rank];
            // The block's counts back to zero for the islands' keys (its block alone reads them past the meet above).
            __syncthreads();
            for (int c = tid; c < colors; c += THREADS) keys_at[c * rankers + rank] = 0;
        }
    }
    if (rank == 0 && tid == 0) color_count.data[world] = colors;
    const auto UNPLACED = [](const int, const int) {};
    // Color offsets: an exclusive scan of the counts, in place; offset ``colors`` is the unit count.
    GROUP_SCAN(color_offset.data + off_color, colors + 1, UNPLACED);
    // The islands' first places in root order (the islands' order) and the largest island's units.
    const int largest = sweep_blocks > 1 ? GROUP_SCAN(sizes, NODES, UNPLACED) : 0;
    const int world_colors = colors;
    // The world's form at the pass where it takes the colored mapping, after its first block built its dense rows'
    // runs (the step's): its group of blocks where its units' colors or its runs are wider than its block
    // (TAKES_GROUP); its form's word (GROUP_WORD) at the build's end, once its runs are counted.
    // A world the rule refuses takes it where its dense rows' runs are wide (WIDE, read after the meet).
    const bool rule = COLORED(units, colors);
    if ((rule || runs_may) && rank == 0) DENSE_RUNS(sweep_blocks > 1);
    bool takes = false;
    if (sweep_blocks > 1) GROUP_MEET();
    const bool colored = rule || WIDE();
    if (sweep_blocks > 1)
        takes = colored && TAKES_GROUP(units, world_colors, m_dense > 0 && *reinterpret_cast<volatile int*>(&run_line[1]) != 0);
    // Islands to blocks, where the world takes its sweep's group of ``sweep_blocks`` blocks (``takes``; the block form
    // reads no islands) and every island's units
    // fit a block's threads at each of the world's colors, each island a block by its first place (whole islands,
    // balanced by units) and the units placed by (block, color), each block's first place in ``island_first`` (its
    // last word: whether the world's islands take blocks). The islands take as many of the group's blocks as their
    // (block, color) keys fit the world's units' scratch (a key a unit at most); the blocks past them take no places.
    bool by_island = false;
    if (sweep_blocks > 1) {
        const int island_blocks = min(sweep_blocks, units / max(world_colors, 1));
        const int keys = island_blocks * world_colors;
        by_island = takes && largest <= THREADS * world_colors && island_blocks > 0;
        if (by_island) {
            // The keys are zero (the build's start, each run's row cleared after its ranks).
            for (int unit = first; unit < units; unit += stride) {
                const int block = (int)((long long)sizes[unit_block.data[off_mf + unit]] * island_blocks / units);
                unit_block.data[off_mf + unit] = block;
                atomicAdd(&keys_at[block * world_colors + unit_color.data[off_mf + unit]], 1);
            }
            GROUP_MEET();
            // The (block, color) keys' first places; each block's first, its color 0's, written as the scan places
            // it, so the scan's last meet orders every first before a ticket moves the keys.
            int* const firsts = island_first.data + (size_t)world * island_first.shape[1];
            for (int b = island_blocks + first; b <= sweep_blocks; b += stride) firsts[b] = units;
            GROUP_SCAN(keys_at, keys, [&](const int k, const int place) {
                if (k % world_colors == 0) firsts[k / world_colors] = place;
            });
        }
        // Whether a patch ring leaves its run (a unit's ring successor, its patch's next normal row, heads a unit of
        // another run): the group form then orders the rings' impulses by its turns (sweep_routes._colored_units).
        bool crossing = false;
        if (takes) {
            for (int unit = first; unit < units; unit += stride) {
                const int row = unit_row.data[off_mf + unit];
                const int next = ROW_PARENT(row, row_record.data[off_meta + row * FREE_WORDS + 3]);
                if (next < 0 || next == row) continue;
                // The run's units toward the successor's, by their first rows (a run's later units are RUN_LATER).
                int v = unit;
                bool inside;
                if (next > row) {
                    ++v;
                    while (v < units && unit_after.data[(off_mf + v) * 2] == RUN_LATER && unit_row.data[off_mf + v] < next) ++v;
                    inside = v < units && unit_after.data[(off_mf + v) * 2] == RUN_LATER && unit_row.data[off_mf + v] == next;
                } else {
                    while (unit_after.data[(off_mf + v) * 2] == RUN_LATER && unit_row.data[off_mf + v - 1] > next) --v;
                    inside = unit_after.data[(off_mf + v) * 2] == RUN_LATER && unit_row.data[off_mf + v - 1] == next;
                }
                crossing |= !inside;
            }
            // Into the meets' third word (zero between builds), which the world's block reads at the build's end.
            if (__any_sync(0xffffffffu, crossing) && lane == 0) atomicOr(&meets[2], 1);
        }
        if (rank == 0 && tid == 0) island_first.data[(size_t)world * island_first.shape[1] + sweep_blocks + 1] = by_island;
    }
    // Each color's units in row order, a run's together from its first unit's: a unit's position is its color's offset
    // plus its rank (a run's ranks follow one another); where the world's islands take blocks, its (block, color)'s
    // first place and its run's tickets at once (the runs of one color share no body: their order is free).
    for (int head = first; head < units; head += stride) {
        if (unit_after.data[(off_mf + head) * 2] == RUN_LATER) continue;
        int length = 1;
        while (head + length < units && unit_after.data[(off_mf + head + length) * 2] == RUN_LATER) ++length;
        const int color = unit_color.data[off_mf + head];
        const int start = by_island
            ? atomicAdd(&keys_at[unit_block.data[off_mf + head] * world_colors + color], length)
            : color_offset.data[off_color + color] + unit_rank.data[off_mf + head];
        for (int k = 0; k < length; ++k) {
            const int unit = head + k, position = start + k;
            const long long dofs = unit_dofs.data[off_mf + unit];
            const int at = (off_mf + position) * 4;
            color_slot.data[at] = unit_row.data[off_mf + unit];
            color_slot.data[at + 1] = unit_rows.data[off_mf + unit];
            color_slot.data[at + 2] = (int)(dofs >> 32);
            color_slot.data[at + 3] = (int)(unsigned int)(dofs & 0xFFFFFFFFll);
            color_after.data[(off_mf + position) * 2] = unit_after.data[(off_mf + unit) * 2];
            color_after.data[(off_mf + position) * 2 + 1] = unit_after.data[(off_mf + unit) * 2 + 1];
        }
    }
    // A group world's runs in place order, for its warps (a run a round): each run's first place, then the units' end
    // (color_runs), from a scan of the runs' first places; the runs' count after each block's first place in its
    // island_first line, and where the islands take the blocks each block's first run in place of its first place.
    // Beside the runs, its units that keep zero at the predictor (their normal row's right-hand side positive), into
    // the meets' last word (zero between builds), which the world's block reads with the runs' count at the end.
    if (takes) {
        GROUP_MEET();
        int open = 0;
        for (int p = first; p <= units; p += stride) {
            keys_at[p] = p < units && color_after.data[(off_mf + p) * 2] != RUN_LATER;
            open += p < units && __int_as_float(row_record.data[off_meta + unit_row.data[off_mf + p] * FREE_WORDS + 2]) > 0.0f;
        }
        open = __reduce_add_sync(0xffffffffu, open);
        if (lane == 0 && open > 0) atomicAdd(&meets[unit_meets.shape[1] - 1], open);
        GROUP_MEET();
        GROUP_SCAN(keys_at, units + 1, [&](const int p, const int run) {
            if (p == units || color_after.data[(off_mf + p) * 2] != RUN_LATER) color_runs.data[off_mf + run] = p;
        });
        int* const firsts = island_first.data + (size_t)world * island_first.shape[1];
        if (rank == 0)
            for (int b = tid; b <= sweep_blocks; b += THREADS)
                firsts[b] = by_island ? keys_at[min(firsts[b], units)] : b == sweep_blocks ? keys_at[units] : 0;
    }
    if (spread > 1) {
        // The others count in and return; the world's block waits for them and clears the meets.
        if (rank > 0) {
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&meets[1], 1);
            }
            return;
        }
        __syncthreads();
        if (tid == 0) {
            const volatile int* const met = &meets[1];
            while (*met < 2 * spread - 1) { }
            __threadfence();
        }
    } else {
        __syncthreads();
    }
    if (tid == 0) {
        // The rings' word and the form's (TAKES_ROUNDS of the open units, the others and the runs' count), then the
        // meets from zero for the next build.
        if (sweep_blocks > 1) {
            const volatile int* const counts = meets;
            island_first.data[(size_t)world * island_first.shape[1] + sweep_blocks + 2] = counts[2] != 0;
            const int open = counts[unit_meets.shape[1] - 1];
            GROUP_WORD = takes ? (TAKES_ROUNDS(open, units - open, keys_at[units]) ? -1 : 1) : 0;
        }
        for (int w = 0; w < 3 + spread; ++w) meets[w] = 0;
        meets[unit_meets.shape[1] - 1] = 0;
        unit_count.data[world] = units;
        APPEND_CLAIM(colored ? colored_bucket : GENERAL_CLAIM)
    }
#endif
"""


_UNIT_RESOURCES = """            const int id = unit;
            const long long dofs = valid ? unit_dofs.data[off_mf + id] : 0ll;
            const int2 two = valid ? BODIES(dofs) : make_int2(-1, -1);
            const int node_a = two.x, node_b = two.y;
            // Levelled by body pairs, a unit past a warp's first of its pair's units (its place, in its rank) continues its
            // run at its level.
            const int unit_step = pairs && valid && unit_rank.data[off_mf + id] % 32 != 0 ? 0 : 1;"""
"""A unit's resources in a one-block world's level pass: its bodies by their first coordinates' slots; its step past its
predecessors (``pairs``: 0 where it continues its body pair's run within a warp of its units)."""

_LEVEL_PASS = sweep_levels.level_pass(
    units="units",
    resources=_UNIT_RESOURCES,
    counts="color_offset.data[off_color + {}]",
    store="unit_color.data[off_mf + id] = level;"
    "\n                unit_rank.data[off_mf + id] = rank;"
    # A run's later units carry the turn mark RUN_LATER: their run's first unit takes their turn.
    "\n                unit_after.data[(off_mf + id) * 2] = unit_step ? after_a : RUN_LATER;"
    "\n                unit_after.data[(off_mf + id) * 2 + 1] = after_b;",
    after=True,
    turns="colors_s[0]",
    step="unit_step",
)


@cache
def build_staging(dofs: int) -> Staging:
    """The unit builder's shared working set for a world of ``dofs`` coordinates."""
    return Staging(
        (
            Buffer("warp_count", "int", 2 * BUILD_WARPS),
            Buffer("colors_s", "int", 1),
            *latest(32 * BUILD_WARPS)[1],
        ),
        threads=32 * BUILD_WARPS,
    )


_UNIT_ROWS = """            while (row + rows < end && rows < 3) {
                const int packed = row_record.data[off_meta + (row + rows) * FREE_WORDS + 3];
                if ((packed & 0xFFFF) != FRICTION || ROW_PARENT(row + rows, packed) != row) break;"""
"""The unit builder's rows of a unit after its normal: its friction pair."""

_SPIN_UNIT_ROWS = """            while (row + rows < end && rows < 4) {
                const int packed = row_record.data[off_meta + (row + rows) * FREE_WORDS + 3];
                if ((packed & 0xFFFF) != (rows < 3 ? FRICTION : TORSION) || ROW_PARENT(row + rows, packed) != row) break;"""
"""Under contact torsion: its friction pair, then its spin row."""


def _append_claim(match: re.Match) -> str:
    """``APPEND_CLAIM(bucket)`` in the builder's source: the world appended to the claims' ``bucket``, the one append's
    statements (:func:`~newton._src.core.execution.appended`) in a block of their own."""
    pad = match.group(1)
    statements = appended("claim_items", "claim_count", "claim", "claim_region", "world").strip("\n")
    inner = "\n".join(
        f"{pad}    {line.strip()}" if not line.startswith("#") else line for line in statements.splitlines()
    )
    # Only a world a row of which can act is claimed (its acts word; none: every world).
    acting = "acts.shape[0] == 0 || acts.data[world] != 0"
    return f"{pad}if ({acting}) {{\n{pad}    const int claim = {match.group(2)};\n{inner}\n{pad}}}\n"


def build_units_kernel(
    mf_rows: int,
    dofs: int,
    *,
    rule: ColoredRule = COLORED_RULE,
    device_arch=REFERENCE_ARCH,
    torsion: bool = False,
    split: bool = False,
    dense_rows: int = 0,
    kept_runs: bool = False,
) -> wp.Kernel:
    """The unit builder of worlds with ``mf_rows`` free-body rows, ``dense_rows`` dense rows and ``dofs`` coordinates, each world's units in the
    pool from its slot's first entry (:data:`SLOT_PLACES`); under contact ``torsion`` a unit's spin row follows its pair;
    the free rows' records packed or ``split`` (:func:`.row_metadata.split_records`); ``kept_runs``: no step of a
    collision pass adds a dense row (no limit rows), so a later step keeps the dense rows' runs of a world that keeps its
    contacts' slots.

    A group of ``unit_blocks`` blocks of :data:`BUILD_WARPS` warps per world of the claims' candidate bucket (a world
    with a slot, :func:`.sweep_levels.claim_worlds`; :func:`unit_blocks`): launch tiled over the bucket's capacity, the
    slots, times the group, with ``block_dim=32 * BUILD_WARPS``. A world takes as many of its group's blocks as its rows
    give a thread each: they count and write its units in row order, find their islands and place them; its first block levels them. Inputs: ``mf_constraint_count``, ``mf_contact_rows_end`` and the free bodies' records
    (``row_record`` after the line's dense rows' records, ``dense_record_words`` a row to its body base ``body_base``,
    :func:`.row_metadata.record_layout`); outputs:
    :data:`WORLD_FIELDS` (``world_slot`` is read) and its :data:`UNIT_FIELDS` in the pool, and each world appended to the
    claims' colored bucket or their general one by ``rule`` (:func:`~newton._src.core.execution.append`'s
    statements; the general one is the sweep's cost class of the world, ``world_cost``, from ``general_bucket`` on,
    :func:`.sweep_levels.cost_bucket`). A world with fewer contact rows than the rule's units takes no units, and a
    world of more units than the pool holds from its first entry sets ``unit_status``: the one-warp sweep keeps both. Its shared working set (:func:`build_staging`)
    must fit the stage budget of the architecture ``device_arch`` it is built for (:func:`.memory.arch_budget`).
    """
    staging = build_staging(dofs)
    staging.check("the unit builder", arch_budget(device_arch))
    free_words = record_words(True, split)
    if split:
        # A split record (row_metadata.pack_row_record): its first side's coordinate whole in its first word, the
        # second's and its parent in its last quad; a unit holds its sides whole, a packed record's halves widened.
        row_parent = f"row_record.data[off_meta + (ROW) * FREE_WORDS + {split_word(free_words, 1)}]"
        row_dofs = (
            f"((((long long)row_record.data[off_meta + (ROW) * FREE_WORDS]) << 32)"
            f" | (long long)(unsigned int)row_record.data[off_meta + (ROW) * FREE_WORDS + {split_word(free_words, 0)}])"
        )
    else:
        row_parent = f"({record_parent('PACKED_WORD', mf_rows)})"
        row_dofs = (
            "((((long long)(row_record.data[off_meta + (ROW) * FREE_WORDS] >> 16)) << 32)"
            " | (long long)(unsigned int)((row_record.data[off_meta + (ROW) * FREE_WORDS] << 16) >> 16))"
        )
    body = _BUILD_SOURCE
    if torsion:
        body = f"#define TORSION {int(ROW_TORSION)}\n" + body.replace(_UNIT_ROWS, _SPIN_UNIT_ROWS)
        body = body.replace("#endif", "#undef TORSION\n#endif")
    source = (
        f"#define MF_ROWS {mf_rows}\n#define FREE_WORDS {free_words}\n#define MIN_UNITS {int(rule.min_units)}\n"
        f"#define WARPS {BUILD_WARPS}\n#define COLORED(N_UNITS, N_COLORS) {rule.condition('(N_UNITS)', '(N_COLORS)')}\n"
        f"#define TAKES_GROUP(N_UNITS, N_COLORS, RUNS) {takes_group('N_UNITS', 'N_COLORS', 'RUNS')}\n"
        f"#define TAKES_ROUNDS(OPEN, PUSHING, RUNS) {takes_rounds('OPEN', 'PUSHING', 'RUNS')}\n"
        f"#define GROUP_WORD {group_word()}\n#define DENSE_ROWS {int(dense_rows)}\n#define RUN_LATER ({RUN_LATER})\n"
        f"#define SWEEP_WARPS {SWEEP_WARPS}\n"
        f"#define ROW_SIDES_LINE {line_size('row_sides')}\n#define KEPT_RUNS {int(kept_runs)}\n"
        f"#define THREADS {32 * BUILD_WARPS}\n#define NODES {dofs // 6 + 1}\n"
        f"#define CONTACT {int(ROW_CONTACT)}\n#define FRICTION {int(ROW_FRICTION)}\n"
        f"#define ROW_PARENT(ROW, PACKED_WORD) {row_parent}\n#define ROW_DOFS(ROW) {row_dofs}\n"
        # The general sweep's cost class of the world (sweep_levels.cost_bucket), from the general one on.
        f"#define GENERAL_CLAIM (general_bucket + {COST_CLASSES - 1} - min(max(world_cost.data[world], 0), {COST_CLASSES - 1}))\n"
        + body.replace("SHARED_DECLARATIONS", staging.declarations())
        .replace("LEVEL_PASS", _LEVEL_PASS)
        .replace("LATEST_STEP", latest(32 * BUILD_WARPS)[0])
        .replace("DENSE_RUN_LINE", dense_run_line())
        .replace("DENSE_RUN_BUILD", indent(dense_run_build(spreads="spreads", group="sweep_blocks"), "    "))
        .replace(
            "#endif",
            "#undef MF_ROWS\n#undef FREE_WORDS\n#undef MIN_UNITS\n#undef COLORED\n#undef TAKES_GROUP\n#undef TAKES_ROUNDS\n#undef GROUP_WORD\n#undef RUN_LATER\n#undef SWEEP_WARPS\n#undef DENSE_ROWS\n#undef ROW_SIDES_LINE\n#undef KEPT_RUNS\n#undef WARPS\n#undef THREADS\n#undef NODES\n"
            "#undef CONTACT\n#undef FRICTION\n#undef ROW_PARENT\n#undef ROW_DOFS\n#undef GENERAL_CLAIM\n#endif",
        )
    )
    # The appends last: their statements hold a preprocessor branch of their own.
    source = re.sub(r"( *)APPEND_CLAIM\((.*)\)\n", _append_claim, source)
    params = kernel_template.params(
        ("mf_constraint_count", wp.array[int]),
        ("mf_first", wp.array[int]),
        ("mf_contact_rows_end", wp.array[int]),
        ("row_record", wp.array2d[int]),
        ("dense_record_words", int),
        ("body_base", wp.array[int]),
        *WORLD_FIELDS,
        ("slot_first", wp.array[wp.int32]),
        *UNIT_FIELDS,
        ("unit_status", wp.array[int]),
        # The claims (execution.Queue) the builder appends each world to: its colored bucket or its general one.
        ("claim_items", wp.array[int]),
        ("claim_count", wp.array[int]),
        ("claim_region", int),
        ("colored_bucket", int),
        ("general_bucket", int),
        ("world_cost", wp.array[wp.int32]),
        ("acts", wp.array[wp.int32]),
        ("pass_words", wp.array[wp.int32]),
        # A world's group of blocks (``unit_blocks`` a world): their meets, and by its bodies' first coordinates' slots
        # (``dof // 6``) their last levels (LAST_LEVEL), island parents and sizes, then each block's row of their latest
        # heads (the walk's predecessors).
        ("unit_meets", wp.array2d[wp.int32]),
        ("unit_nodes", wp.array2d[wp.int32]),
        # The sweep's blocks a world and, where its islands take them, each block's first run (island_first).
        ("sweep_blocks", int),
        ("island_first", wp.array2d[wp.int32]),
        # The dense rows' runs (dense_run_build): the rows' counts and sides, the articulations' first coordinates,
        # the runs' heads and records, and whether each world keeps its contacts' slots (the pass's runs).
        ("world_constraint_count", wp.array[int]),
        ("row_sides", wp.array2d[wp.vec2i]),
        ("articulation_world_dof_offset", wp.array[int]),
        ("dense_runs", wp.array2d[int]),
        ("dense_run_rows", wp.array3d[int]),
        ("world_held", wp.array[int]),
    )
    return KernelTemplate(
        f"sweep_units_{mf_rows}_{dense_rows}_{dofs}_{rule.name}_w{BUILD_WARPS}"
        + ("_torsion" if torsion else "")
        + ("_split" if split else "")
        + ("_kept" if kept_runs else ""),
        params,
        cuda_native(source, preludes=(lane_group(32), SHARED_STORAGE)),
        dispatch=kernel_template.items(
            "world", queue=("candidate_count", "candidate_stride", "candidate_worlds"), ranks="unit_blocks"
        ),
        composed=True,
        native_name="sweep_units_native",
        launch_bounds=(32 * BUILD_WARPS, 1),
        stage=staging.dynamic_bytes(device_arch),
    ).kernel()


def unit_blocks(slots: int, device) -> int:
    """Blocks a world of the unit builder (:func:`build_units_kernel`): as many as the device's multiprocessors hold
    over the slots' worlds, a block each, so a group's blocks are resident together; one on the CPU."""
    device = wp.get_device(device)
    if not device.is_cuda:
        return 1
    return max(int(device.sm_count) // max(int(slots), 1), 1)


PLACE_THREADS = 256
"""Threads of a block that counts as many of a world's rows, and of the one block that places the slots
(:func:`place_slots`)."""


@wp.kernel(enable_backward=False, module="unique")
def count_units(
    candidate_count: wp.array[int],
    candidate_worlds: wp.array[int],
    world_slot: wp.array[wp.int32],
    mf_constraint_count: wp.array[int],
    mf_first: wp.array[int],
    mf_contact_rows_end: wp.array[int],
    row_record: wp.array2d[int],
    dense_record_words: int,
    body_base: wp.array[int],
    free_words: int,
    mf_rows: int,
    min_units: int,
    constraint_count: wp.array[int],
    dense_rows: int,
    chunks: int,
    pass_words: wp.array[wp.int32],
    slot_need: wp.array[wp.int32],
):
    """Each candidate world's units, as the unit builder counts them (a contact normal row among its free rows before
    their contact rows' end; none under ``min_units`` such rows unless its ``constraint_count`` dense rows, at most
    ``dense_rows``, pass the sweep block's warps, where its dense rows' runs may take the colored mapping), and one
    more: its entries of the pool, added at its slot (``slot_need``, zero beforehand). A candidate's ``chunks`` blocks of :data:`PLACE_THREADS` (launch tiled over
    the slots and the blocks that fill the device, :func:`.core.execution.fill_lanes`) stride over its live rows, a
    thread a row at a time, and each adds its count once, so a world of many rows counts them over the device, not on
    one block, and the launch follows the device, not the row capacity. A later step of the collision pass keeps the
    pass's counts (``pass_words[0]``, :data:`.placement.CONTACT_PASS`)."""
    item, chunk, t = wp.tid()
    if item >= candidate_count[0] or pass_words[0] != 0:
        return
    world = candidate_worlds[item]
    end = wp.min(mf_contact_rows_end[world], wp.min(mf_constraint_count[world], mf_rows))
    first = chunk * wp.block_dim()
    if (end < min_units and wp.min(constraint_count[world], dense_rows) <= _SWEEP_WARPS) or (
        first >= end and chunk > 0
    ):
        return
    head = int(0)
    row = first + t
    line = mf_first[world]
    free_records = body_base[line] * dense_record_words
    while row < end:
        if (row_record[line, free_records + row * free_words + 3] & 0xFFFF) == _ROW_CONTACT:
            head += 1
        row += chunks * wp.block_dim()
    total = wp.tile_sum(wp.tile(head))
    if t == 0:
        # The first block adds the world's colors' one more.
        wp.atomic_add(slot_need, world_slot[world], wp.int32(wp.tile_extract(total, 0) + wp.where(chunk == 0, 1, 0)))


@wp.kernel(enable_backward=False, module="unique")
def clear_need(pass_words: wp.array[wp.int32], slot_need: wp.array[wp.int32], slot_staged: wp.array2d[wp.int32]):
    """Zero each slot's entries before a collision pass's first step counts them (:func:`count_units`); a later step
    of the pass keeps them, which the sweeps read, and the fixed words of a slot staged at an earlier step of the pass
    (:func:`stage_slots`)."""
    slot = wp.tid()
    held = pass_words[0] != 0
    slot_staged[0, slot] = wp.where(held, slot_staged[0, slot] | slot_staged[2, slot], 0)
    slot_staged[1, slot] = wp.where(held, slot_staged[2, slot], 0)
    slot_staged[2, slot] = 0
    if not held:
        slot_need[slot] = 0


@wp.kernel(enable_backward=False, module="unique")
def place_slots(
    slot_count: int, pass_words: wp.array[wp.int32], slot_need: wp.array[wp.int32], slot_first: wp.array[wp.int32]
):
    """Each slot's first entry of the pool: the exclusive scan of the slots' entries in slot order, the worlds' order
    (one block of :data:`PLACE_THREADS`, launch tiled over one item). A world thus keeps its units wherever lighter
    worlds before it leave room, and the same counts place it the same way on every run. A later step of the
    collision pass keeps the pass's places."""
    _item, t = wp.tid()
    if pass_words[0] != 0:
        return
    carry = int(0)
    chunk = int(0)
    while chunk < slot_count:
        i = chunk + t
        need = int(0)
        if i < slot_count:
            need = int(slot_need[i])
        tile = wp.tile(need)
        before = wp.untile(wp.tile_scan_exclusive(tile))
        if i < slot_count:
            slot_first[i] = wp.int32(carry + before)
        carry += wp.tile_extract(wp.tile_sum(tile), 0)
        chunk += wp.block_dim()


class ColoredUnits:
    """The units and colors of the worlds the colored sweep may take, built from the packed rows at every pack.

    Only the capable worlds (:func:`capable_worlds`) hold storage, a slot each; the others always keep the one-warp
    mapping. Every world holds its slot and counts (:data:`WORLD_FIELDS`). The slots' worlds keep their units in one
    pool, each from its slot's first entry (:data:`SLOT_PLACES`): rows of a pool that follows the contact pool
    (``contact_pool``), an entry a contact and one a slot (a unit is a contact's normal row, so every world's units and
    one more fit), which grow with the contacts behind fixed addresses (CUDA virtual memory), so a graph that captured
    the build replays on, and which never bound the contact rows the contact pool publishes; a
    world past the pool's end keeps the one-warp mapping and sets the capacity status (:meth:`capacity_status`). The
    mapping is
    a claim: the builder walks the claims' candidate bucket (the worlds with rows and a slot,
    :func:`.sweep_levels.claim_worlds`) and appends each to the colored bucket or the general one.

    Args:
        world_count: Worlds of the solver.
        mf_rows: Free-body row capacity per world (a slot's share: :func:`unit_capacity`).
        contact_pool: The contact pool the units' own pool follows (:meth:`.ContactPool.follow`).
        dofs: Coordinates per world.
        device: The solver's CUDA device.
        worlds: The capable worlds, in world order: slot ``k`` holds world ``worlds[k]``.
        rule: Which of them take the colored mapping at a pack (:class:`ColoredRule`).
        torsion: Contact torsion: a unit's spin row follows its friction pair (:func:`slot_layout`).
        material: The laws have material contacts: a unit stages its normal row's stored weight (:func:`stage_slots`).
        claims: The step's claims (:attr:`.sweep_plan.Sweep.claims`).
        buckets: Its candidate and colored buckets and the general sweep's first cost class.
        world_cost: The bits of each world's own cycles in the general sweep's last call (its cost class).
        support: The line's packed rows' entries (:func:`.packed_rows.support_width`): twelve or more, since a capable
            world holds two free bodies (:func:`capable_worlds`); :func:`stage_slots` reads twelve unguarded.
        group: The sweep's blocks a world.
        split: The free rows' records are split (:func:`.row_metadata.split_records`).
        dense_runs: The colored sweep's dense rows' runs (their heads and records, :func:`dense_run_line`), which the
            builder builds every step (:func:`dense_run_build`), and its dense rows' bound.
        kept_runs: No step of a collision pass adds a dense row (no limit rows): a later step keeps the runs of a world
            that keeps its contacts' slots (:func:`build_units_kernel`).
        world_offset: Each articulation's first world coordinate (the runs' sides).
    """

    def __init__(
        self,
        world_count: int,
        mf_rows: int,
        dofs: int,
        device,
        *,
        contact_pool,
        worlds,
        rule: ColoredRule = COLORED_RULE,
        torsion: bool = False,
        material: bool = False,
        claims: Queue,
        buckets: tuple[int, int, int],
        world_cost: wp.array,
        support: int = 12,
        group: int = 1,
        split: bool = False,
        dense_runs: tuple[wp.array, wp.array, int],
        world_offset: wp.array,
        kept_runs: bool = False,
    ):
        if int(support) < 12:
            raise ValueError(f"a colored world's line holds two free bodies' twelve entries, not {support}")
        self.world_count, self.mf_rows = int(world_count), int(mf_rows)
        self.claims = claims
        self.candidate, self.colored, self.general = buckets
        self.world_cost = world_cost
        self.unit_capacity = unit_capacity(self.mf_rows)
        slot_world = np.asarray(worlds, dtype=np.int32)
        self.slot_count = int(slot_world.size)
        # The count's blocks of a slot follow the device's fill, bounded by the row capacity, never sized by it: they
        # stride over the slot's live rows.
        rows = -(-max(self.mf_rows, 1) // PLACE_THREADS) * PLACE_THREADS
        self.count_chunks = fill_lanes(self.slot_count, device, least=PLACE_THREADS, most=rows) // PLACE_THREADS
        self.layout = slot_layout(torsion)
        sizes = UnitPlan(self.world_count, self.slot_count, 1, self.layout).sizes
        self.units = {
            field.name: wp.zeros(field.shape(sizes), dtype=field.dtype, device=device)
            for field in (*WORLD_FIELDS, *SLOT_PLACES)
        }
        places = self.units["slot_first"]
        self.units["slot_first"], self.units["slot_staged"] = places[0], places[1:]
        world_slot = np.full(self.world_count, -1, dtype=np.int32)
        world_slot[slot_world] = np.arange(self.slot_count, dtype=np.int32)
        self.units["world_slot"] = wp.array(world_slot, dtype=wp.int32, device=device)
        self.slots = {}
        # The pool's fields as rows of a pool of their own that follows the contact pool (ContactPool.follow): a
        # field's values an entry (its other dimensions) per contact, and as many past them for the slots' one more
        # each. A member of the contact pool would bound the rows it publishes by the units' few rows a granule (276
        # bytes a row); a follower grows to them instead. Its views are published by _on_unit_rows.
        self._pooled = tuple((field, int(np.prod(field.shape(sizes)))) for field in (*UNIT_FIELDS, *SLOT_FIELDS))
        self.pool = 0
        self._contacts = ContactPool(device=device, rows=contact_pool.ready, fixed=contact_pool.fixed)
        contact_pool.follow(self._contacts)
        self._unit_rows = self._contacts.rows(
            tuple(
                ContactField(field.name, field.dtype, per_contact=entry, extra=entry * self.slot_count)
                for field, entry in self._pooled
            ),
            on_rows=self._on_unit_rows,
        )
        # Sticky: 1 once a world's units passed its slot's (the build's device status).
        self.status = wp.zeros(1, dtype=wp.int32, device=device)
        # Each slot's group of blocks (unit_blocks): their meets (two counts and the rings' word, then each block's units
        # or share of an ordered pass, then its largest value, then the open units' count) and, by the world's bodies,
        # their last levels, island parents and sizes, then each block's row of their latest heads (zero between builds).
        self.blocks = unit_blocks(self.slot_count, device)
        self.meets = wp.zeros((self.slot_count, 4 + 2 * self.blocks), dtype=wp.int32, device=device)
        self.nodes = wp.zeros(
            (self.slot_count, (3 + self.blocks) * (int(dofs) // 6 + 1)), dtype=wp.int32, device=device
        )
        # The sweep's blocks a world (its group) and, where a world's islands take them, each block's first run; the
        # runs' count, whether the islands take the blocks, whether a patch ring leaves its run, then whether the world
        # takes the group (group_word; the builder's, the sweep reads them).
        self.group = int(group)
        self.island_first = wp.zeros((self.world_count, self.group + 4), dtype=wp.int32, device=device)
        self.dense_runs, self.dense_run_rows, dense_rows = dense_runs
        self.dense_rows = int(dense_rows)
        self.world_offset = world_offset
        self.rule = rule
        # The free rows' records, packed or split (row_metadata.split_records): the builder, the count and the stage
        # read either.
        self.free_words = record_words(True, bool(split))
        self.stage_kernel = stage_slots(bool(material), bool(split))
        self.build_kernel = build_units_kernel(
            self.mf_rows,
            int(dofs),
            rule=rule,
            device_arch=device.arch,
            torsion=torsion,
            split=bool(split),
            dense_rows=int(dense_rows),
            kept_runs=bool(kept_runs),
        )
        self.kept_runs = bool(kept_runs)
        self.device = device

    def build(
        self,
        mf_constraint_count,
        mf_first,
        mf_contact_rows_end,
        row_record,
        dense_record_words: int,
        packed_Z,
        mf_row_mu,
        mf_row_w,
        body_base,
        world_acts,
        pass_words,
        constraint_count,
        row_sides,
        world_held,
        rows_held: bool,
    ) -> None:
        """Build each candidate world's units and colors, claim it for the colored mapping or the general one where a
        row of it can act (``world_acts``), and stage the colored worlds' rows by color slot (the row weights
        ``mf_row_w`` only where the laws have material contacts: :func:`stage_slots`). Both launches walk their bucket on a grid
        of its capacity, the slots. The units and colors are a function of the contact set, a collision pass's: a later
        step of the pass (``pass_words[0]``, :data:`.placement.CONTACT_PASS`) keeps them and their form and only claims,
        stages and builds the colored worlds' dense rows' runs (``constraint_count`` rows a world, their ``row_sides``),
        which follow the step's rows. A substep that holds its free-body rows (``rows_held``,
        :func:`.step_plan.free_row_life`) stages their right-hand sides alone where it can (:func:`stage_slots`)."""
        units, claims = self.units, self.claims
        candidates, candidate_worlds = claims.bucket(self.candidate)
        colored, colored_worlds = claims.bucket(self.colored)
        # Each candidate world's entries of the pool, then each slot's first entry (in slot order: the worlds').
        wp.launch(
            clear_need,
            dim=self.slot_count,
            inputs=[pass_words],
            outputs=[units["slot_need"], units["slot_staged"]],
            device=self.device,
        )
        wp.launch_tiled(
            count_units,
            dim=[self.slot_count, self.count_chunks],
            inputs=[
                candidates,
                candidate_worlds,
                units["world_slot"],
                mf_constraint_count,
                mf_first,
                mf_contact_rows_end,
                row_record,
                int(dense_record_words),
                body_base,
                self.free_words,
                self.mf_rows,
                int(self.rule.min_units),
                constraint_count,
                self.dense_rows,
                self.count_chunks,
                pass_words,
            ],
            outputs=[units["slot_need"]],
            block_dim=PLACE_THREADS,
            device=self.device,
        )
        wp.launch_tiled(
            place_slots,
            dim=[1],
            inputs=[self.slot_count, pass_words, units["slot_need"]],
            outputs=[units["slot_first"]],
            block_dim=PLACE_THREADS,
            device=self.device,
        )
        wp.launch_tiled(
            self.build_kernel,
            dim=[self.slot_count * self.blocks],
            inputs=[
                self.blocks,
                candidates,
                self.slot_count,
                candidate_worlds,
                mf_constraint_count,
                mf_first,
                mf_contact_rows_end,
                row_record,
                int(dense_record_words),
                body_base,
            ],
            outputs=[
                *(units[field.name] for field in WORLD_FIELDS),
                units["slot_first"],
                *(units[field.name] for field in UNIT_FIELDS),
                self.status,
                claims.items,
                claims.count,
                claims.region,
                self.colored,
                self.general,
                self.world_cost,
                world_acts,
                pass_words,
                self.meets,
                self.nodes,
                self.group,
                self.island_first,
                constraint_count,
                row_sides,
                self.world_offset,
                self.dense_runs,
                self.dense_run_rows,
                world_held,
            ],
            block_dim=32 * BUILD_WARPS,
            device=self.device,
        )
        # A thread per unit of a slot's share, striding past it: a unit's gather is a chain of loads, which a lane a
        # unit hides (2,048 lanes a slot, the device's fill, cost the clutter hardware's stage 12% at 5k units a world).
        wp.launch(
            self.stage_kernel,
            dim=(self.slot_count, self.unit_capacity),
            inputs=[
                mf_first,
                colored,
                colored_worlds,
                units["world_slot"],
                units["slot_first"],
                units["slot_need"],
                units["unit_count"],
                units["color_slot"],
                row_record,
                int(dense_record_words),
                packed_Z,
                mf_row_mu,
                mf_row_w,
                body_base,
                self.layout.rows,
                self.layout.fields,
                self.layout.words,
                self.unit_capacity,
                int(rows_held),
                world_held,
            ],
            outputs=[units["slot_staged"], self.slots["slot_data"].flatten(), self.slots["slot_words"].flatten()],
            device=self.device,
        )

    def _shaped(self, views: dict[str, wp.array]) -> dict[str, wp.array]:
        """The pool's fields of ``views`` (flat rows of the contact pool) in their fields' shapes, by name."""
        shaped = {}
        for field, entry in self._pooled:
            flat = views[field.name]
            sizes = UnitPlan(self.world_count, self.slot_count, int(flat.shape[0]) // entry, self.layout).sizes
            shaped[field.name] = wp.array(ptr=flat.ptr, dtype=field.dtype, shape=field.shape(sizes), device=flat.device)
        return shaped

    def _on_unit_rows(self, rows) -> None:
        """Publish the pool's fields at their reserved entries (:attr:`.ContactRows.reserved`: fixed addresses in CUDA
        virtual memory, of which the contacts' and the slots' entries are mapped; elsewhere the current arrays), each in
        its field's shape. A unit is a contact's normal row, so no world's units pass the mapped entries."""
        staged = {field.name for field in SLOT_FIELDS}
        for name, view in self._shaped(rows.reserved).items():
            (self.slots if name in staged else self.units)[name] = view
        self.pool = int(self.units["unit_row"].shape[0])

    def host(self) -> dict[str, np.ndarray]:
        """The units' arrays on the host (a readback): every world's and slot's, and the pool's mapped entries."""
        mapped = self._shaped(self._unit_rows.views)
        return {name: mapped.get(name, array).numpy() for name, array in {**self.units, **self.slots}.items()}

    @property
    def nbytes(self) -> int:
        """Device memory of the units, colors and staged slots [B]: the pool's mapped rows and the per-world arrays."""
        pooled = {field.name for field, _ in self._pooled}
        arrays = [array for name, array in self.units.items() if name not in pooled]
        return sum(array.capacity for array in (*arrays, self.status)) + int(self._unit_rows.mapped_bytes())

    def capacity_status(self) -> bool:
        """Whether a world's units passed the pool's end since construction: the one-warp mapping kept that world at
        that pack (a host readback)."""
        return bool(self.status.numpy()[0])

    def operands(self) -> dict:
        """The colored sweep's operands by name (:data:`.sweep_routes.COLORED_ABI`, after the matrix-free sweep's)."""
        names = (
            "world_slot",
            "slot_first",
            "slot_need",
            "color_count",
            "color_offset",
            "color_slot",
            "color_after",
            "color_runs",
        )
        return {
            **{name: self.units[name] for name in names},
            **self.slots,
            "island_first": self.island_first,
            "unit_nodes": self.nodes,
        }

    def stats(self) -> list[dict]:
        """The last build's units, colors, largest color and mapping of each candidate world that took units, in world
        order (a host readback)."""

        def bucket(b: int) -> np.ndarray:
            count, items = self.claims.bucket(b)
            return items.numpy()[: int(count.numpy()[0])]

        host = self.host()
        counts, colors, offsets = host["unit_count"], host["color_count"], host["color_offset"]
        slots, firsts = host["world_slot"], host["slot_first"]
        colored = set(bucket(self.colored).tolist())
        worlds = []
        for world in sorted(bucket(self.candidate).tolist()):
            if counts[world] == 0:
                continue
            slot = int(slots[world])
            first = int(firsts[slot])
            sizes = offsets[first + 1 : first + colors[world] + 1] - offsets[first : first + colors[world]]
            worlds.append(
                {
                    "world": world,
                    "slot": slot,
                    "units": int(counts[world]),
                    "colors": int(colors[world]),
                    "largest_color": int(sizes.max()) if colors[world] else 0,
                    "colored": world in colored,
                }
            )
        return worlds
