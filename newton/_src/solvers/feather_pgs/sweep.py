# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The sweep emitter: FeatherPGS's projected Gauss-Seidel and Jacobi sweeps from one generator.

A sweep is a configuration ``Sweep(mapping, staging, blocks, update, laws, exit, publication)``:

- the **mapping** says which threads own a problem (a world, or a lane group per world) and how many lanes update
  one row together (:class:`.response_operator.Lanes`);
- the **staging** declares the block's shared working set (:class:`.memory.Staging`);
- each **row block** pairs a row store (where a row's impulse, type, parent, friction coefficient, right-hand side
  and diagonal live: :class:`WorldRows`, one accessor for both row classes) with a response operator
  (:mod:`.response_operator`) and the row kinds it visits;
- the **row visit** admits a row of a row loop (:func:`row_visit`): a friction pair at its first tangent (:func:`admit_pair`), the diagonal check and the pair's disk on the patch
  ring's pooled load (:func:`friction_radius`), then the operator's residual;
- the **row law** is one function, :func:`row_update`: step, regularization, the projection of each row kind
  (unilateral, friction pair, bilateral), the change vote (:func:`change_vote`) and the
  apply. Every block of every sweep runs it;
- the **contact unit** is a contact normal and its friction pair visited by the row law on the unit's Gram block
  (:func:`contact_unit`, :class:`UnitZ`): the placement reduces the unit's terms once and applies its changes
  once, the pair's terms moved by the normal's change;
- the **Jacobi law** steps every row of a world at once instead, a lane each (:class:`JacobiRows`,
  :func:`jacobi_sweeps`): the scaled step from the extrapolated impulses, bounded over the rows that can move (an idle
  row joins when its residual turns negative), isotropic in each friction block's scaled coordinates, the radial
  projection of each block onto its disk or ball, Nesterov's momentum with adaptive restart and the relative change
  vote, the operator forming each row's residual from the impulses;
- the **exit** is the exit law (:mod:`.solve_policy`): each change votes against the rounding floor of its update
  (:func:`change_vote`) and the end of the sweep stops a world none of whose updates was loud (:func:`end_sweep`);
- the **publication** writes the impulses and velocities back.

Only the response operator and the lane layout fix a row's floating-point order, so a configuration that keeps a
sweep's operator and layout reproduces its results.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import ClassVar, Protocol

import warp as wp

from ...core.execution import Work, shape
from ...core.memory import Buffer, Place, Staging, arch_budget, built_for
from .device_preludes import BLOCK_THREADS, RING, SHARED_STORAGE, DevicePrelude, VirtualLanes, group_native, lane_group
from .kernel_template import Dispatch, KernelTemplate
from .law_source import law_preludes
from .projection_laws import CONE_LAW, PROJECTION_LAW, RECORD_LAW
from .response_operator import Lanes, ResponseOperator, Velocity
from .row_inputs import RowArgument
from .row_laws import (
    CONTACT_OMEGA_DT,
    ROW_CONTACT,
    ROW_FRICTION,
    ROW_JOINT_LIMIT,
    ROW_TORSION,
    contact_spring,
)
from .row_metadata import (
    RECORDS,
    load_row_record,
    record_field,
    record_kind,
    record_parent,
    record_ref,
    record_words,
    soft_bit,
    split_word,
    staged_rhs,
    unpack_mf_header,
    validate_record_rows,
)
from .row_records import line_size
from .solve_policy import DEFAULT_POLICY, Change, SolvePolicy, bound, sweep_exit, terms_bound, vote


def indent(text: str, prefix: str) -> str:
    """Prefix every non-empty line of ``text``."""
    return "\n".join(prefix + line if line.strip() else line for line in text.split("\n"))


# ---------------------------------------------------------------------------------------------------------------------
# Row stores: where a row's state and metadata live
# ---------------------------------------------------------------------------------------------------------------------


SPILL = "lam_mf"
"""The free rows' impulses where they have slots (:attr:`WorldRows.slots`): the staged ones where the world's live rows
fit them, else the world's in place, chosen once a world."""

STAGED_RUN = "mf_staged"
"""Whether the world's live free rows fit their staged slots (:attr:`WorldRows.slots`)."""

FREE_HEAD = "free_head"
"""A two-head sweep's launch operand: the head its stage holds, the stage's (:attr:`WorldRows.slots`) or the wide one
(:attr:`WorldRows.wide`)."""


@dataclasses.dataclass(frozen=True)
class WorldRows:
    """A world's rows of one class in the row store's line: the dense class's from ``off_dense``, the free bodies'
    (``free``) from ``off_mf``, ``capacity`` slots each, read by the class's staging policy.

    ``metadata`` says where a row's record (:func:`.row_metadata.pack_row_record`) is read:

    - :attr:`~.memory.Place.SHARED`: the record's words a staged row reads are staged in shared memory, word-major
      (``s_rec_dense``, :attr:`staged_words`): its right-hand side (the law's bias plus the row's incident velocity
      ``row_incident``: its residual at ``du = 0``), its diagonal, its kind and parent word and its friction
      coefficient; its sides are the row store's (``row_sides``);
    - :attr:`~.memory.Place.STREAMED`: the rows' records stream (``row_record``), the class's from
      ``off_rec_dense`` or ``off_rec_mf``. A row loop loads the visited row's record a row ahead into registers
      (``rec_a``, ``rec_b``: :func:`rows_block`, or :meth:`visit`), which every read of row ``i`` takes; any other
      row's read takes its record's word. The free rows always stream their headers (``rec_a``,
      :func:`.row_metadata.pack_row_record`), with their diagonal's inverse; the dense rows' records keep ``A_ii``.

    Impulses are staged (``s_lam_dense``, ``s_lam_mf``) or, with ``stream``, in place (``g_lam_dense``, ``g_lam_mf``).
    With ``window`` a run's records and impulses are read at its warp's window (:attr:`window`).
    A dense row's first lane stores its impulse after every lane's reads, which read it directly; a staged free row's
    every lane (every row's with ``every_lane``) stores what it computed and reads its own stores; a streamed free row's
    first lane stores without a barrier, and every lane reads it by broadcast. With ``slots``, a world whose live free
    rows fit ``slots`` stages their impulses and a world past them keeps every one in place (the spill), read and
    stored through one pointer (``lam_mf``) as a staged row's: the same values at either place. With ``wide`` too, the
    sweep launches at each head (its :data:`FREE_HEAD`) and a world is swept by the launch whose head holds its live
    rows, past both by the first's (:meth:`admission`).
    """

    capacity: int
    metadata: Place = Place.SHARED
    free: bool = False
    stream: bool = False
    lanes: Lanes = dataclasses.field(default_factory=Lanes)
    every_lane: bool = False
    sides: str | None = None
    """A staged row's sides staged too, its record's two words (first coordinates, then ``"widths"`` or the support
    ``"classes"``): a visit's coordinates decode from the stage, as a streamed record's do."""
    split: bool = False
    """The line's records are split (:func:`.row_metadata.split_records`): each side's first world coordinate and the
    row's parent in a word of their own, the record's last quad."""
    slots: int = 0
    """The staged impulses' count where a world past it keeps its impulses in place
    (:attr:`.sweep_routes.RowPlaces.free_slots`); ``0``: every row's at its place."""
    wide: int = 0
    """The wide head's count (:attr:`.sweep_routes.RowPlaces.wide_slots`), which a second launch stages; ``0``: none."""
    head: int = 0
    """The dense rows the stage holds (:attr:`.sweep_routes.RowPlaces.dense_rows`): their staged metadata at its word
    stride and their impulses; the launch sweeps the worlds whose live rows it holds and that pass ``floor``. ``0``: the
    capacity."""
    floor: int = 0
    """The dense rows of the worlds an earlier launch's head holds (:attr:`.sweep_routes.RowPlaces.dense_floor`)."""
    pipelined: bool = True
    """Streamed records load a row ahead, with the impulses the next visit reads (:func:`_visit_pipeline`); without it
    the rows run in plain slot order, each visit loading its own record (:func:`_plain_run`: a grouped run, whose
    warp's latency the block's other warps hide, :func:`.sweep_routes.group_rows`)."""
    fenced: bool = False
    """In place (``stream``), each row's impulse is stored only by the warp whose run holds the row, and the runs' fences
    (or the block's barriers) order every other reader: reads go through a cached view (:attr:`readings`), stores
    through the strong one, which writes through at once, so no read of a line waits for a store's write-back."""
    window: bool = False
    """A run's rows are read at its warp's window in the block's stage (:func:`.sweep_routes.group_rows`): their
    records (``win_rec``) and impulses (``win_lam``), with their entries (``win_z``, the run's operator's), copied there
    at the run's start, each view from the class's row 0 (only the run's rows and the rows its tests read past it lie in
    the window); a store writes the window and the line (in place, ``stream``), which the next sweep's copy and the way
    back read."""

    VISITED: ClassVar[str] = "i"
    """The row a row loop visits, whose record the loop holds in registers."""

    def __post_init__(self):
        validate_record_rows(self.capacity, self.split)
        if self.metadata not in (Place.SHARED, Place.STREAMED) or (self.free and not self.record):
            raise ValueError(f"a row's metadata is staged or streams (the free bodies' streams), got {self.metadata}")
        if self.stream and self.every_lane:
            raise ValueError("a class whose every lane reads its own stores stages its impulses")
        if self.spilled and (self.stream or not self.free):
            raise ValueError("the free rows' staged impulses spill past their slots, no other class's")
        if self.wide and self.wide <= self.slots:
            raise ValueError("a wide head holds more slots than the stage's")
        if (self.head or self.floor) and self.free:
            raise ValueError("the dense rows keep heads of their own; the free rows' spill past their slots")
        if self.head and not self.floor < self.head <= self.capacity:
            raise ValueError(f"a dense head of {self.head} rows passes {self.floor} and holds at most the capacity")
        if self.window and (self.free or not self.record or not self.fenced):
            raise ValueError("a window holds a grouped run's dense rows, whose records stream and impulses are fenced")

    @property
    def staged_rows(self) -> int:
        """The rows the stage holds: the dense head (:attr:`head`), else the capacity."""
        return self.head or self.capacity

    @property
    def spilled(self) -> bool:
        """Whether the impulses keep a head staged and the rest in place (:attr:`slots`, :attr:`wide`)."""
        return bool(self.slots or self.wide)

    @property
    def record(self) -> bool:
        return self.metadata is Place.STREAMED

    @property
    def staged_words(self) -> tuple[int, ...]:
        """The record words a staged row reads, in their stage's order: right-hand side, diagonal, kind and parent,
        friction coefficient, and with :attr:`sides` its sides' words."""
        head = tuple(record_field(f) for f in ("rhs", "diagonal", "kind", "mu"))
        sides = (record_field("sides"), record_field("widths")) if self.sides else ()
        if self.split:
            return (*head, self.parent_word, *((*sides, self.side_b_word) if self.sides else ()))
        return (*head, *sides)

    def field(self, name: str) -> int:
        """The word of the class's record that holds ``name`` (:func:`.row_metadata.record_field`)."""
        return record_field(name, self.free)

    @property
    def apart(self) -> bool:
        """Whether the class's records lie apart (:func:`.row_metadata.record_ref`): a dense row's in the line's
        arrays, its fixed quads in the records and its moving quad in its own; a free row's header and a window's
        records lie row by row whole."""
        return not (self.free or self.window)

    @property
    def side_b_word(self) -> int:
        """The word of a split record that holds its second side's first world coordinate
        (:func:`.row_metadata.split_word`)."""
        return split_word(self.words, 0)

    @property
    def parent_word(self) -> int:
        """The word of a split record that holds its parent (:func:`.row_metadata.split_word`)."""
        return split_word(self.words, 1)

    def ring_word(self, first: str, slot: str) -> str:
        """Word ``slot`` of the patch ring whose first normal is row ``first`` (:func:`ring_slot`), in the two words a
        split record's last quad leaves free (:func:`.row_metadata.pack_row_record` writes them zero): slot ``p`` in
        row ``first + p / 2``'s word ``p % 2`` of them, so a ring of up to six normals keeps its words in its own rows.
        The visited row's slot 0 is its register's."""
        if not self.split:
            raise ValueError("a patch ring's words are a split record's free words")
        ring = split_word(self.words, 2)
        if first == self.VISITED and slot == "0":
            return self.word(first, ring)
        return record_ref(
            f"({first}) + (({slot}) >> 1)",
            ring,
            self.records,
            self.words,
            self.record_store,
            self.apart,
            f"(({slot}) & 1)",
        )

    @property
    def own_stores(self) -> bool:
        """Every lane stores the impulse it computed and reads its own stores (a staged free row, ``every_lane``)."""
        return self.every_lane or (self.free and not self.stream)

    @property
    def owned(self) -> bool:
        """The row's first lane owns its stored impulse, which other lanes read directly: its stores wait for them.
        A free row's every read takes its own lane's store or the first lane's by broadcast."""
        return not (self.free or self.every_lane)

    @property
    def base(self) -> str:
        """The class's first row in the world's line."""
        return "off_mf" if self.free else "off_dense"

    @property
    def records(self) -> str:
        """The class's first record in the line's records (none in a window, whose view is from the class's row 0)."""
        if self.window:
            return ""
        return "off_rec_mf" if self.free else "off_rec_dense"

    @property
    def record_store(self) -> str:
        """Where the rows' records are read: the line's, or the run's window (:attr:`window`)."""
        return "win_rec" if self.window else RECORDS

    @property
    def impulses(self) -> str:
        """The staged impulses (or, with ``stream``, the world's in place)."""
        return f"{'g' if self.stream else 's'}_lam_{'mf' if self.free else 'dense'}"

    @property
    def words(self) -> int:
        """Words of a row's record (:func:`.row_metadata.record_words`): a free row's header, a dense row's two."""
        return record_words(self.free, self.split)

    @property
    def registers(self) -> tuple[str, ...]:
        """The visited row's record registers, a quad each: ``rec_a`` (the header), then ``rec_b`` and ``rec_c``."""
        return tuple(f"rec_{'abc'[q]}" for q in range(self.words // 4))

    def word(self, row: str, word: int) -> str:
        """Word ``word`` of row ``row``'s record: a staged row's from the stage, the visited row's from its registers."""
        if not self.record:
            return f"s_rec_dense[{self.staged_words.index(word) * self.staged_rows} + ({row})]"
        if row == self.VISITED:
            if word >= self.words:
                raise ValueError(f"a record of {self.words} words has no word {word}")
            return f"rec_{'abc'[word // 4]}.{'xyzw'[word % 4]}"
        return record_ref(row, word, self.records, self.words, self.record_store, self.apart)

    def load_record(self, names: tuple[str, ...], row: str, indent: str) -> str:
        """Load row ``row``'s record into the ``int4`` locals ``names`` (one a header's, two a dense record's)."""
        return load_row_record(names, row, self.records, indent, self.words, self.record_store, self.apart)

    def visit(self, row: str = "i") -> str:
        """Declare the visited row's record registers for a loop that does not load them a row ahead."""
        if not self.record:
            return ""
        return f"int4 {', '.join(self.registers)};\n" + self.load_record(self.registers, row, "")

    def rhs_of(self, row: str) -> str:
        return f"__int_as_float({self.word(row, self.field('rhs'))})"

    def diag(self, row: str) -> str:
        return f"__int_as_float({self.word(row, self.field('diagonal'))})"

    def idle_key(self, row: str) -> str:
        """Row ``row``'s idle key (:func:`.projection_laws.idle_key`) as its streamed record holds it, formed by the
        writer (:func:`.row_metadata.pack_row_record`)."""
        return f"__int_as_float({self.word(row, self.field('key'))})"

    def idle_root(self, row: str) -> str:
        """Row ``row``'s idle root (:func:`.projection_laws.idle_root`) as its streamed record holds it, formed by the
        writer (:func:`.row_metadata.pack_row_record`)."""
        return f"__int_as_float({self.word(row, self.field('root'))})"

    def inverse(self, row: str) -> str:
        """A free row's stored inverse diagonal."""
        return f"__int_as_float({self.word(row, self.field('diagonal'))})"

    def diagonal(self, own: str) -> Diagonal:
        """The rows' diagonals as the class keeps them (the visited row ``i``'s read into ``own``): a free row's
        stored inverse, which its step multiplies by, or the dense rows' value, which a step divides by."""
        if self.free:
            return Diagonal(inverse=lambda row: own if row == "i" else self.inverse(row))
        return Diagonal(lambda row: own if row == "i" else self.diag(row))

    def mu(self, row: str) -> str:
        if self.free:
            return f"world_row_mu.data[off_mf + {row}]"
        return f"__int_as_float({self.word(row, self.field('mu'))})"

    def weight(self, row: str) -> str:
        return f"world_row_w.data[{self.base} + {row}]"

    def eps(self, row: str) -> str:
        return f"world_row_eps.data[{self.base} + {row}]"

    def kind(self, row: str, *, scan: bool = False) -> str:
        return f"({self.word(row, self.field('kind'))} & 0xFFFF)"

    def parent(self, row: str, *, enclosed: bool = False) -> str:
        if self.split:
            return self.word(row, self.parent_word)
        decoded = self.parent_of(self.word(row, self.field("kind")))
        return f"({decoded})" if enclosed else decoded

    def sides_of(self, row: str) -> tuple[str, str] | None:
        """Row ``row``'s sides' first world coordinates as a split record or its stage holds them (each a word); None
        where they share the packed word (word 0's halves)."""
        if not self.split:
            return None
        return self.word(row, self.field("sides")), self.word(row, self.side_b_word)

    def side_coordinates(self, row: str) -> tuple[str, str]:
        """Row ``row``'s sides' first world coordinates (the second -1 for none), of a split record or a packed one
        (word 0's halves)."""
        split = self.sides_of(row)
        if split is not None:
            return split
        word = self.word(row, self.field("sides"))
        return f"(({word}) >> 16)", f"((({word}) << 16) >> 16)"

    def parent_of(self, packed: str) -> str:
        """A row's parent from its record's packed ``kind | parent << 16`` word."""
        return record_parent(packed, self.capacity)

    def live_head(self, row: str) -> tuple[str, str, str, str]:
        """Row ``row``'s kind, diagonal, parent and right-hand side as the live order's test reads them, from its
        words (:func:`record_head`)."""
        kind, diagonal, _, rhs = record_head(lambda field: self.word(row, self.field(field)), self.parent_of)
        return kind, diagonal, self.parent(row), rhs

    def visited_parent(self) -> str:
        """The visited free row's parent: from its kind word ``packed_tp`` (:meth:`unpack_header`), or a split
        record's word."""
        return self.parent(self.VISITED) if self.split else self.parent_of("packed_tp")

    def unpack_header(self, indent: str) -> str:
        """Declare the visited free row's fields from its record's registers (:func:`.row_metadata.unpack_mf_header`)."""
        return unpack_mf_header("rec_a", indent, self.registers[-1] if self.split else None)

    def scan(self) -> tuple[Callable[[str], str], Callable[[str], str]]:
        """A row's kind and parent as a scan over the rows reads them (:func:`friction_metric_stage`)."""
        return (lambda row: f"({self.kind(row, scan=True)})"), self.parent

    def spin_of(self, parent: str, end: str) -> str:
        """The spin row of the contact whose normal is row ``parent``, of rows ``[0, end)`` (:func:`spin_row`)."""
        return spin_row(parent, end, lambda row: f"({self.kind(row)})")

    def load(self, row: str) -> str:
        """Row ``row``'s impulse on every lane: read directly, or, a streamed free row's, the first lane's by
        broadcast."""
        if self.own_stores or self.owned:
            return self.peek(row)
        return self.lanes.broadcast(f"{self.impulses}[{row}]")

    def peek(self, row: str) -> str:
        """Row ``row``'s impulse read directly (every lane reads the staged value, or a spilled row's in place)."""
        if self.spilled:
            return f"{SPILL}[{row}]"
        return f"{self.readings}[{row}]"

    @property
    def readings(self) -> str:
        """The view the impulses are read through: a run's window, the cached one of :attr:`fenced` rows, else the
        impulses'."""
        if self.window:
            return "win_lam"
        return f"{self.impulses}_cached" if self.stream and self.fenced else self.impulses

    def store(self, row: str, value: str) -> str:
        if self.spilled:
            return f"{SPILL}[{row}] = {value};"
        if self.own_stores:
            return f"{self.impulses}[{row}] = {value};"
        if self.window:
            stores = f"const float stored = {value}; win_lam[{row}] = stored; {self.impulses}[{row}] = stored;"
            return self.lanes.first(f"{{ {stores} }}")
        return self.lanes.first(f"{self.impulses}[{row}] = {value};")

    def ring_load(self, parent: str, load: str | None = None) -> str:
        """The pooled normal load of the patch ring of normal row ``parent``, from ``load`` (its impulse)."""
        if self.free:
            member = self.parent("patch_row")
            impulse = self.load("patch_row")
            return (
                f"RING_LOAD({load or self.load(parent)}, {parent}, {self.capacity},\n"
                f"    [&](int patch_row) {{ return {member}; }},\n"
                f"    [&](int patch_row) {{ return {impulse}; }})"
            )
        return (
            f"RING_LOAD({load or self.peek(parent)}, {parent}, {self.capacity},\n"
            f"    [&](int patch_row) {{ return {self.parent('patch_row', enclosed=True)}; }},\n"
            f"    [&](int patch_row) {{ return {self.peek('patch_row')}; }})"
        )

    def ring_any(self, first: str, predicate: str) -> str:
        """Whether ``predicate(row)`` holds for a normal of the patch ring that row ``first``'s parent word links."""
        parent = self.parent("patch_row", enclosed=True)
        return f"RING_ANY({first}, {self.capacity}, [&](int patch_row) {{ return {parent}; }}, {predicate})"

    # -- staging ---------------------------------------------------------------------------------------------------

    def buffers(self) -> tuple[Buffer, ...]:
        """The rows' stage, each buffer with its place where the stage declines it: impulses in place, records streamed."""
        # The free rows' impulses may keep a head of their rows staged, the rest in place (memory.stage).
        impulses = (
            ()
            if self.stream
            else (
                Buffer(
                    self.impulses,
                    "float",
                    self.wide or self.slots or self.staged_rows,
                    alternative=Place.GLOBAL,
                    spill=self.free and not self.spilled,
                ),
            )
        )
        staged = Buffer("s_rec_dense", "int", len(self.staged_words) * self.staged_rows, alternative=Place.STREAMED)
        return impulses if self.record else (*impulses, staged)

    def declaration(self) -> str:
        """The streamed impulses' view of the world's line; with slots, the staged run's or the line's (the spill)."""
        if self.spilled:
            return (
                f"    const bool {STAGED_RUN} = m_mf <= {FREE_HEAD if self.wide else self.slots};\n"
                f"    float* {SPILL} = {STAGED_RUN} ? {self.impulses} : &world_impulses.data[{self.base}];"
            )
        if self.stream:
            view = f"    volatile float* {self.impulses} = (volatile float*)(&world_impulses.data[{self.base}]);"
            if self.fenced:
                view += f"\n    const float* const {self.readings} = &world_impulses.data[{self.base}];"
            return view
        return ""

    def _staged(self, row: str, statement: str) -> str:
        """``statement`` for row ``row`` where its impulse is staged (a world whose live rows fit the slots)."""
        return f"if ({STAGED_RUN}) {statement}" if self.spilled else statement

    def admission(self, live: str = "m_dense") -> str:
        """With a wide head, the world's return from a launch that is not its own: the wide launch's world is one whose
        live rows (``m_mf``) pass the stage's head and fit the wide one; every other world is the first launch's. A
        dense head's launch takes the worlds whose live dense rows (``live``) pass its floor and fit its head."""
        if not self.free:
            bounds = ([f"{live} <= {self.floor}"] if self.floor else []) + (
                [f"{live} > {self.head}"] if self.head else []
            )
            return f"    if ({' || '.join(bounds)}) return;\n" if bounds else ""
        if not self.wide:
            return ""
        return f"    if ((m_mf > {self.slots} && m_mf <= {self.wide}) != ({FREE_HEAD} > {self.slots})) return;\n"

    def loads(self, row: str = "i") -> str:
        """Stage row ``row``'s impulse and metadata."""
        staged = f"{self.impulses}[{row}] = world_impulses.data[{self.base} + {row}];"
        lines = [] if self.stream else [self._staged(row, staged)]
        if not self.record:
            at = f"off_dense + ({row})"
            # The staged words mirror the record's (row_metadata.pack_row_record): a split one's parent in a word.
            parent = f"world_row_parent.data[{at}]"
            kind = record_kind(f"world_row_type.data[{at}]", "-1" if self.split else parent)
            words = {
                self.field("diagonal"): f"__float_as_int(world_diag.data[{at}])",
                self.field("rhs"): staged_rhs(
                    f"rhs_bias.data[{at}]", f"row_incident.data[{at}]", f"world_row_type.data[{at}]"
                ),
                self.field("kind"): kind,
                self.field("mu"): f"__float_as_int(world_row_mu.data[{at}])",
            }
            if self.split:
                words[self.parent_word] = parent
            if self.sides:
                # The record's words (row_metadata.pack_row_record): each side's first world coordinate, -1 for none,
                # then the sides' widths or the row's classes.
                lines.append(f"const wp::vec2i sides = row_sides.data[{at}];")
                first = "(sides[{0}] >= 0 ? articulation_world_dof_offset.data[sides[{0}]] : -1)"
                if self.split:
                    words[self.field("sides")], words[self.side_b_word] = first.format(0), first.format(1)
                else:
                    words[self.field("sides")] = f"({first.format(0)} << 16) | ({first.format(1)} & 0xFFFF)"
                width = "(sides[{0}] >= 0 ? response_dofs.data[sides[{0}]] : 0)"
                words[self.field("widths")] = (
                    f"row_classes.data[{at}]"
                    if self.sides == "classes"
                    else f"{width.format(0)} | ({width.format(1)} << 16)"
                )
            lines += [f"{self.word(row, word)} = {words[word]};" for word in self.staged_words]
        return "\n".join(lines)

    def stores(self, row: str = "i") -> str:
        """Publish row ``row``'s staged impulse."""
        if self.stream:
            return ""
        return self._staged(row, f"world_impulses.data[{self.base} + {row}] = {self.impulses}[{row}];")


def spin_row(parent: str, end: str, kind: Callable[[str], str], *, spin: str = str(ROW_TORSION)) -> str:
    """The rows of a contact, read from the data: the spin row of the contact whose normal is row ``parent``, or -1.

    A friction contact's rows are its normal, its pair and, where its region has a footprint or contact torsion gives
    every contact one, its spin row (:func:`.friction_patches.patch_spin_rows`), in that order. A spin row only ever
    follows its own pair, so the contact has one exactly when the row after the pair, ``parent + 3``, is one: ``kind``
    reads a row's kind from the sweep's row store (``spin`` the kind of a spin row there), and ``end`` bounds the rows it
    holds. Every sweep whose laws allow spin rows reads a contact's rows through this test, and a contact without a spin
    row solves its pair as the triple of a zero spin coefficient, which is the pair's law bit for bit
    (:func:`.projection_laws.friction_ball`).
    """
    row = f"({parent}) + 3"
    return f"({row} < ({end}) && {kind(row)} == {spin} ? {row} : -1)"


class RowStore(Protocol):
    """Where a world's rows live, as the row law and a sweep's phases read them: every accessor is native text at a
    row index. Two stores answer it: :class:`WorldRows` (a class's rows in the row store's line, staged or streamed by
    the class's policy: the matrix-free and sparse-diagonal sweeps) and :class:`StagedRows` (a world's rows staged
    whole: the sparse sweep)."""

    lanes: Lanes
    owned: bool
    """The row's first lane owns its stored impulse, which other lanes read: its stores wait for their reads
    (:attr:`RowContext.owned`). Otherwise every lane reads its own stores, or the first lane's by broadcast."""

    def load(self, row: str) -> str:
        """Row ``row``'s impulse on every lane."""

    def peek(self, row: str) -> str:
        """Row ``row``'s impulse as stored."""

    def store(self, row: str, value: str) -> str:
        """Row ``row``'s impulse store, by the lanes that own it."""

    def rhs_of(self, row: str) -> str: ...

    def diag(self, row: str) -> str: ...

    def diagonal(self, own: str) -> Diagonal:
        """The rows' diagonals as the store keeps them (:class:`Diagonal`), the visited row ``i``'s read into ``own``:
        a stored reciprocal is multiplied by, a value divided by."""

    def mu(self, row: str) -> str: ...

    def weight(self, row: str) -> str: ...

    def eps(self, row: str) -> str: ...

    def kind(self, row: str, *, scan: bool = False) -> str: ...

    def parent(self, row: str, *, enclosed: bool = False) -> str: ...

    def ring_load(self, parent: str, load: str | None = None) -> str:
        """The pooled normal load of the patch ring of normal row ``parent``, from ``load`` (its impulse)."""

    def ring_any(self, first: str, predicate: str) -> str: ...

    def spin_of(self, parent: str, end: str) -> str:
        """The spin row of the contact whose normal is row ``parent``, of rows ``[0, end)`` (:func:`spin_row`)."""

    def scan(self) -> tuple[Callable[[str], str], Callable[[str], str]]:
        """A row's kind and parent as a scan over the rows reads them (:func:`friction_metric_stage`)."""

    def visit(self, row: str = "i") -> str:
        """What a loop over the rows declares before it reads row ``row`` (a streamed record's registers)."""


@dataclasses.dataclass(frozen=True)
class StagedRows:
    """A world's rows staged whole (the sparse sweep's store).

    Impulses, right-hand sides (``rhs_bias + row_incident``), diagonals and kinds are staged per world (``s_impulse``,
    ``s_rhs``, ``s_diag``, ``s_type``); every lane reads them and the first lane stores the impulses. With
    ``reciprocal`` the diagonals' reciprocals are staged too (``s_inverse``): a row's diagonal is fixed for the solve,
    so its reciprocal is formed once, at staging, and a row's step multiplies by it (the exit law reads the diagonal
    itself); without, a step divides. Parents, friction coefficients, weights and compliances stream from the row
    store's line from ``line``, the kernel's local for the world's first row; ``count`` is its local for the world's
    row count, which bounds a patch ring's walk.

    With ``triples`` (contact torsion, a sweep that solves friction triples in a phase of their own) a triple's pair
    (a contact with a spin row, :func:`spin_row`) is staged as the spin row's kind: the row loop and the active scan
    skip the triple's three rows, and the triple phase finds its normal by the staged kinds.
    """

    capacity: int
    lanes: Lanes
    line: str = "offset"
    count: str = "count"
    reciprocal: bool = True
    triples: bool = False

    owned: ClassVar[bool] = True
    """The first lane stores the staged impulses, which every lane reads."""
    record: ClassVar[bool] = False
    """The rows are staged whole, not streamed as records."""

    def load(self, row: str) -> str:
        return f"s_impulse[{row}]"

    def peek(self, row: str) -> str:
        return f"s_impulse[{row}]"

    def store(self, row: str, value: str) -> str:
        return self.lanes.first(f"s_impulse[{row}] = {value};")

    def rhs_of(self, row: str) -> str:
        return f"s_rhs[{row}]"

    def diag(self, row: str) -> str:
        return f"s_diag[{row}]"

    def inverse(self, row: str) -> str:
        return f"s_inverse[{row}]"

    def live_head(self, row: str) -> tuple[str, str, str, str]:
        """Row ``row``'s kind, diagonal, parent and right-hand side as the live order's test reads them."""
        return f"static_cast<int>({self.kind(row)})", self.diag(row), self.parent(row), self.rhs_of(row)

    def diagonal(self, own: str) -> Diagonal:
        return Diagonal(lambda row: own if row == "i" else self.diag(row), self.inverse if self.reciprocal else None)

    def kind(self, row: str, *, scan: bool = False) -> str:
        return f"s_type[{row}]"

    def parent(self, row: str, *, enclosed: bool = False) -> str:
        return f"world_row_parent.data[{self.line} + {row}]"

    def mu(self, row: str) -> str:
        return f"world_row_mu.data[{self.line} + {row}]"

    def weight(self, row: str) -> str:
        return f"world_row_w.data[{self.line} + {row}]"

    def eps(self, row: str) -> str:
        return f"world_row_eps.data[{self.line} + {row}]"

    def ring_load(self, parent: str, load: str | None = None) -> str:
        return f"RING_LOAD({load or self.load(parent)}, {parent}, {self.count}, ring_parent, ring_impulse)"

    def ring_any(self, first: str, predicate: str) -> str:
        return f"RING_ANY({first}, {self.count}, ring_parent, {predicate})"

    def visit(self, row: str = "i") -> str:
        return ""

    def spin_of(self, parent: str, end: str) -> str:
        return spin_row(parent, end, lambda row: f"static_cast<int>({self.kind(row)})")

    def scan(self) -> tuple[Callable[[str], str], Callable[[str], str]]:
        return (lambda row: f"static_cast<int>({self.kind(row)})"), self.parent

    # -- staging ---------------------------------------------------------------------------------------------------

    def buffers(self) -> tuple[Buffer, ...]:
        rows = self.capacity
        inverse = (Buffer("s_inverse", "float", rows),) if self.reciprocal else ()
        return (
            Buffer("s_impulse", "float", rows),
            Buffer("s_rhs", "float", rows),
            Buffer("s_diag", "float", rows),
            *inverse,
            Buffer("s_type", "unsigned char", rows),
        )

    def rings(self, pad: str) -> str:
        """The patch rings' accessors :meth:`ring_load` walks."""
        return (
            f"{pad}// A contact normal's patch ring links the region's next normal (-1 ends a point contact).\n"
            f"{pad}const auto ring_parent = [&](int r) {{ return {self.parent('r')}; }};\n"
            f"{pad}const auto ring_impulse = [&](int r) {{ return {self.load('r')}; }};"
        )

    def loads(self, pad: str) -> str:
        """Stage the world's rows, a lane a row (with ``triples``, ``world_triples``: whether the world holds one)."""
        lane, width, line, count = self.lanes.lane, self.lanes.width, self.line, self.count
        kind = f"static_cast<unsigned char>(world_row_type.data[{line} + i])"
        triple = ""
        if self.triples:
            kind = "static_cast<unsigned char>(kind)"
            spin = spin_row("parent", count, lambda row: f"world_row_type.data[{line} + {row}]")
            triple = (
                f"{pad}    int kind = world_row_type.data[{line} + i];\n"
                f"{pad}    if (kind == {ROW_FRICTION}) {{\n"
                f"{pad}        const int parent = world_row_parent.data[{line} + i];\n"
                f"{pad}        if ({spin} >= 0) kind = {ROW_TORSION};\n"
                f"{pad}    }}\n"
                f"{pad}    if (kind == {ROW_TORSION}) staged_triples = true;\n"
            )
        diagonal = f"{pad}    s_diag[i] = world_diag.data[{line} + i];\n"
        if self.reciprocal:
            diagonal = (
                f"{pad}    const float diagonal = world_diag.data[{line} + i];\n"
                f"{pad}    s_diag[i] = diagonal;\n"
                f"{pad}    s_inverse[i] = 1.0f / diagonal;\n"
            )
        # Whether the world holds a friction triple (a spin row): the triple phase runs only where one does.
        present = f"\n{pad}const bool world_triples = ANY(staged_triples);\n" if self.triples else ""
        return (
            (f"{pad}bool staged_triples = false;\n" if self.triples else "")
            + f"{pad}for (int i = {lane}; i < {count}; i += {width}) {{\n"
            f"{pad}    s_impulse[i] = world_impulses.data[{line} + i];\n"
            f"{pad}    s_rhs[i] = __int_as_float({staged_rhs(f'rhs_bias.data[{line} + i]', f'row_incident.data[{line} + i]', f'world_row_type.data[{line} + i]')});\n"
            f"{diagonal}{triple}{pad}    s_type[i] = {kind};\n"
            f"{pad}}}{present}"
        )

    def stores(self, pad: str) -> str:
        """Publish the world's staged impulses."""
        lane, width = self.lanes.lane, self.lanes.width
        return f"{pad}for (int i = {lane}; i < {self.count}; i += {width}) world_impulses.data[{self.line} + i] = s_impulse[i];"


# ---------------------------------------------------------------------------------------------------------------------
# The row law
# ---------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RowLaws:
    """The physics a sweep's rows obey, beyond each row kind's projection.

    Args:
        regularize: Contact rows step by their weights (:func:`soft_weight`, :func:`row_weight`): every sweep's but the
            joint limits' alone.
        material: Material contacts exist: a contact row of compliance ``eps > 0`` takes the weight ``d / (d + eps)``
            from the diagonal the placement forms, an authored one its stored weight (:func:`row_weight`).
        torsion: Spin rows may follow friction pairs (:func:`spin_row`): the row loops skip the spin rows, and a
            pair's visit solves the friction triple, the pair and its contact's spin row (if any) on their elliptic
            cone (:func:`friction_pair`).
        policy: The solve policy: the readout beside the exit law.
        spring: The spring ``w`` of the contact rows a loop visits (:func:`.row_laws.contact_omega_dt`), which their
            soft weight and rest compile (:func:`soft_weight`, :func:`soft_rest`): a configuration's laws hold the dense
            rows', a loop over the free bodies' rows takes ``free_spring`` (:meth:`visiting`).
        free_spring: The free-body contact rows' spring ``w``.
    """

    regularize: bool = True
    material: bool = False
    torsion: bool = False
    policy: SolvePolicy = DEFAULT_POLICY
    spring: float = CONTACT_OMEGA_DT
    free_spring: float = CONTACT_OMEGA_DT

    def visiting(self, free: bool) -> RowLaws:
        """The laws a loop over one row class compiles: the free bodies' spring where it visits their rows (``free``)."""
        return dataclasses.replace(self, spring=self.free_spring) if free else self


def soft_weight(rhs: str, laws: RowLaws) -> str:
    """A contact normal's weight from the verdict its rhs word ``rhs`` carries (:func:`.row_metadata.rhs_soft`): the
    soft law's at the loop's spring (:func:`.row_laws.contact_spring`, :attr:`RowLaws.spring`), a native literal, or 1
    for a rigid row."""
    return f"({soft_bit(rhs)} ? {contact_spring(laws.spring)[2]!r}f : 1.0f)"


def soft_rest(rhs: str, impulse: str, laws: RowLaws) -> str:
    """What a contact normal's step reads less of its residual at ``impulse``, by the verdict its rhs word ``rhs``
    carries: ``g cfm lambda`` for a soft row (``g`` the loop's spring's, :attr:`RowLaws.spring`), 0 for a rigid one.

    A row steps on its stored diagonal ``A_ii = d + cfm`` (``cfm`` the sweeps' operand, the rows' step
    regularization), so the regularized step alone rests at ``r = -g A_ii lambda``; read less ``g cfm lambda`` it rests
    at the law's ``-g d lambda`` whatever ``cfm``, as the region sweep's relative compliance does."""
    return f"({soft_bit(rhs)} ? {contact_spring(laws.spring)[1]!r}f * cfm * {impulse} : 0.0f)"


def row_weight(law: str, eps: str, diagonal: str, stored: str) -> str:
    """A contact row's weight where the laws have material contacts: ``d / (d + eps)`` for a material row of
    compliance ``eps > 0`` and diagonal ``d``, an authored one's ``stored`` weight (``eps < 0``), else its law's
    weight ``law`` (:func:`soft_weight`).

    The regularized step (:func:`.projection_laws.regularized_delta`) with ``d / (d + eps)`` is the material row's
    exact Gauss-Seidel step, ``-(r + eps lambda) / (d + eps)``, whichever diagonal the placement forms. Emitted only
    where the laws have material contacts, so no other sweep's text changes.
    """
    return f"({eps} > 0.0f ? ({diagonal}) / (({diagonal}) + {eps}) : ({eps} < 0.0f ? {stored} : {law}))"


def weight_arguments(material: bool) -> tuple[RowArgument, ...]:
    """The operands a sweep whose ABI holds no row weights takes once its laws have material contacts: the rows'
    stored weights (an authored material's)."""
    return (RowArgument("world_row_w", wp.array2d[float]),) if material else ()


def material_arguments(material: bool) -> tuple[RowArgument, ...]:
    """The operands of a sweep with material contacts: the rows' compliance (the row store's, both classes'), zero but
    on a material contact's normal."""
    if not material:
        return ()
    return (RowArgument("world_row_eps", wp.array2d[float]),)


def change_vote(laws: RowLaws, changes: tuple[Change, ...], pad: str) -> str:
    """The exit law's vote on one update's ``changes`` (:func:`.solve_policy.vote`): a loud change keeps the world
    sweeping."""
    return vote(laws.policy, changes, flag="iteration_changed", pad=pad)


@dataclasses.dataclass(frozen=True)
class Diagonal:
    """A row's diagonal ``A_ii`` as its row store keeps it, which the row law reads: the value (``diagonal``) and,
    where the store keeps or the sweep stages it, its reciprocal (``inverse``), each a callable from a row index to the
    native expression.

    The Gauss-Seidel step multiplies by the reciprocal when there is one and divides by the value otherwise; the exit
    law reads the value when there is one (velocity units) and the reciprocal otherwise (impulse units).
    """

    diagonal: Callable[[str], str] | None = None
    inverse: Callable[[str], str] | None = None

    def value(self, row: str) -> str:
        """``A_ii`` of row ``row`` (zero for a zero reciprocal)."""
        if self.diagonal is not None:
            return self.diagonal(row)
        inverse = self.inverse(row)
        return f"{inverse} > 0.0f ? 1.0f / {inverse} : 0.0f"

    def bound(self, rhs: str, terms: str, impulse: str, row: str) -> str:
        """The exit law's bound of row ``row`` at ``impulse`` (:func:`.solve_policy.bound`), in the form the store
        gives without a division: velocity units from a value, impulse units from a reciprocal."""
        if self.diagonal is not None:
            return bound(rhs, terms, impulse, diagonal=self.diagonal(row))
        return bound(rhs, terms, impulse, step=self.inverse(row))

    def change(self, delta: str, bound: str, kind: str, row: str) -> Change:
        """Row ``row``'s change ``delta`` against its :meth:`bound`, as the exit law votes it."""
        return Change(delta, bound, kind, self.value(row), scaled=self.diagonal is not None)

    def step(self, residual: str, row: str) -> str:
        """The Gauss-Seidel step ``-r / A_ii``."""
        if self.inverse is not None:
            return f"-{residual} * {self.inverse(row)}"
        return f"-{residual} / {self.diagonal(row)}"


@dataclasses.dataclass(frozen=True, kw_only=True)
class RowContext:
    """What :func:`row_update` reads of a row: its kind, impulse, metadata, diagonal and response operator.

    The expressions are native code at the row index ``row``; ``kind`` is a
    local the block has already declared, or a known kind. Only friction rows read a row's friction coefficient,
    parent and patch ring (``mu``, ``parent``, ``ring_load``), and only laws with material contacts its stored weight.
    """

    row: str
    kind: str
    operator: ResponseOperator
    diagonal: Diagonal
    """The rows' diagonals as the row store keeps them."""
    load: Callable[[str], str]
    store: Callable[[str, str], str]
    rhs: Callable[[str], str]
    lanes: Lanes
    mu: Callable[[str], str] | None = None
    weight: Callable[[str], str] | None = None
    parent: str | None = None
    ring_load: Callable[..., str] | None = None
    """The pooled normal load of the patch ring of normal row ``parent``: ``ring_load(parent)`` from the row's stored
    impulse, ``ring_load(parent, load)`` from ``load`` (a contact unit's normal in a register, :func:`contact_unit`)."""
    eps: Callable[[str], str] | None = None
    """A row's compliance, where the laws have material contacts (:attr:`RowLaws.material`)."""
    contact_kinds: tuple[int, ...] = (ROW_CONTACT, ROW_JOINT_LIMIT)
    record: Callable[[str, str], str] | None = None
    """An impulse-space operator's record of the impulse a row applied (``s_app[row] += delta``)."""
    friction: bool = True
    """The rows include friction pairs; a block whose rows never do (no contacts) omits the pair's admission,
    projection, store and apply."""
    pair_law: str = "ProjectionLaw::friction_pair("
    """The friction pair's law, up to its first argument: :func:`.projection_laws.friction_pair`, or a law of the same
    arguments after leading ones of its own (a cache of the pair's metric)."""
    triple_law: str = "ConeLaw::friction_triple("
    """The friction triple's law, up to its first argument: :func:`.projection_laws.friction_triple`, or a law of the
    same arguments after a leading ``int`` of its own (a cache of the triple's metric, :func:`cached_triple_law`)."""
    formed: Callable[[str], str] | None = None
    """The address of the launch's record of the contact whose normal is ``row`` (:func:`friction_record_stage`): a
    friction visit loads it with its rows and reduces no Gram term; its laws read it (:func:`formed_friction_laws`)."""
    owned: bool = True
    """The row's first lane owns the stored impulses: the lanes synchronize before the stores (every lane has read
    the impulses the first lane overwrites; :attr:`first_store`); the applies after them read no impulse, and the
    row's closing barrier (:meth:`sync`) orders the stores before the next row's reads. Otherwise every lane stores
    what it computed, as every other lane does, and reads only its own stores."""
    first_store: str | None = None
    """For rows that read their impulses from registers loaded before them (a contact unit's, :func:`contact_unit`),
    the condition under which a row's stores are the first since those loads: only these wait for the lanes. ``None``:
    every row's stores wait."""
    synced: bool = True
    """The lanes synchronize after a row's stores and apply (:meth:`sync`). A contact unit's rows defer their applies
    and read no store of the unit, so its placement synchronizes once, after the unit's apply."""
    spin_row: Callable[[str], str] | None = None
    """The spin row of the contact whose normal is row ``parent`` (-1 for none), as the row store reads it
    (:func:`spin_row`), where the laws allow spin rows."""
    reach: str | None = None
    """The register that bounds the norm of the velocity the rows read, which every apply grows (the live order's
    bound, :func:`idle_reach`); ``None`` where the row loop keeps no bound."""
    root: Callable[[str], str] | None = None
    """A row's bound of ``sqrt(A_ii)`` as its streamed record holds it (:meth:`WorldRows.idle_root`); ``None``: the
    growth forms it from the row's diagonal."""
    pair_residual: bool = False
    """A friction pair reduces its first tangent's residual again with the pair's terms
    (:func:`_pair_terms` with ``own``) and solves on it in place of the row's: the free-body loop's
    friction step."""

    @classmethod
    def of(
        cls,
        rows: RowStore,
        op,
        *,
        end: str,
        own: str = "denom",
        metric: str | None = None,
        formed: Callable[[str], str] | None = None,
        **choices,
    ) -> RowContext:
        """The context of row ``i`` of a row loop over a store's rows ``[0, end)``: every row accessor is the store's
        (:class:`RowStore`), its ownership included, the visited row's diagonal read into the local ``own``, its kind
        into ``row_type`` and a friction row's parent into ``parent``, the friction laws ``metric``'s and ``formed``'s
        (:func:`friction_laws`). ``choices`` sets the context's other fields."""
        return cls(
            row="i",
            kind="row_type",
            operator=op,
            diagonal=rows.diagonal(own),
            load=rows.load,
            store=rows.store,
            rhs=rows.rhs_of,
            mu=rows.mu,
            weight=rows.weight,
            eps=rows.eps,
            parent="parent",
            ring_load=rows.ring_load,
            lanes=rows.lanes,
            owned=rows.owned,
            spin_row=lambda contact: rows.spin_of(contact, end),
            **friction_laws(metric, formed),
            **choices,
        )

    def sync(self) -> str:
        """The barrier after a row's stores and apply: needed when the lanes share them (the first lane's impulses, or
        an apply to the velocity or a maintained residual); nothing for one thread."""
        return self.lanes.sync() if self.owned or self.operator.applies else ""

    def store_barrier(self) -> str:
        """The barrier before a row's stores where its first lane owns them: every lane has read the impulses it
        overwrites (:attr:`first_store`); nothing otherwise."""
        barrier = self.lanes.sync() if self.owned else ""
        return f"if ({self.first_store}) {barrier}" if barrier and self.first_store else barrier


IDLE_MARGIN = "1.0009765625f"
"""``1 + 2^-10``: the live order's factor over its bound, far above the rounding of the bound's own sums and of a
row's residual (a 16-term sum, a few ulp)."""

IDLE_FLOOR = "8.673617379884035e-19f"
"""``2^-60``: what the bound adds for the velocity's coordinates whose squares underflow (each below ``2^-74``)."""


def idle_reach(name: str, velocity: Velocity, count: str, lanes: Lanes, pad: str) -> str:
    """Declare ``name``, a bound of the norm of the velocity a row loop's rows read: the velocity's ``count``
    coordinates' norm at the loop's start, over the lanes, times :data:`IDLE_MARGIN`, plus :data:`IDLE_FLOOR`; a
    relaxation that is not positive leaves it NaN, which passes no row (:class:`LiveOrder`). Every lane holds the same value (the
    lanes' sums reduce to one), and every apply grows it (:func:`idle_growth`)."""
    lines = [
        "float idle_sq = 0.0f;",
        f"for (int d = {lanes.lane if lanes.parallel else '0'}; d < {count}; d += {lanes.width}) {{",
        f"    const float x = {velocity.at('d')};",
        "    idle_sq += x * x;",
        "}",
        lanes.reduce("idle_sq"),
        f"float {name} = omega > 0.0f ? sqrtf(idle_sq) * {IDLE_MARGIN} + {IDLE_FLOOR} : __int_as_float(0x7fc00000);",
    ]
    return indent("\n".join(line for line in lines if line), pad)


def idle_growth(ctx: RowContext, changes: tuple[tuple[str, str], ...]) -> str:
    """Grow the live order's bound by an apply of ``changes`` (``(row, delta)``; a row named ``"sib"`` exists where
    ``sib >= 0``): each row moves the velocity by at most ``|delta| sqrt(A_ii)`` (``A_ii = |Z|^2 + cfm``; the root's
    bound :func:`.projection_laws.idle_root`), the apply's rounding inside the margin."""
    if ctx.reach is None:
        return ""
    terms = []
    for row, delta in changes:
        name = ctx.row if row == "row" else row
        root = ctx.root(name) if ctx.root else f"IdleLaw::idle_root({ctx.diagonal.value(name)})"
        term = f"fabsf({delta}) * {root}"
        terms.append(f"(sib >= 0 ? {term} : 0.0f)" if row == "sib" else term)
    return f"{ctx.reach} = ({ctx.reach} + {' + '.join(terms)}) * {IDLE_MARGIN};"


def row_update(ctx: RowContext, laws: RowLaws, *, residual: str, pad: str) -> str:
    """The projected Gauss-Seidel update of one row, after its residual's velocity term ``residual`` is reduced.

    The row's kind selects its projection (unilateral, friction pair,
    bilateral); a first tangent solves its pair on
    the disk of ``radius`` (declared by the block). Then one tail for every
    kind: the impulses are stored (the row's first lane owns them), an
    impulse-space operator records what it applied, and the changes are voted
    and applied, the second tangent's before the row's own.
    """
    op, diag, row, kind = ctx.operator, ctx.diagonal, ctx.row, ctx.kind
    lines = [
        f"float old_impulse = {ctx.load(row)};",
        f"float residual = {residual} + {ctx.rhs(row)};",
        f"float row_bound = {_row_bound(ctx, op.terms(residual, ctx.rhs(row), whole=False))};",
    ]
    step = diag.step("residual", row)
    if laws.regularize:
        weight = soft_weight(ctx.rhs(row), laws)
        if laws.material:
            weight = row_weight(weight, ctx.eps(row), diag.value(row), ctx.weight(row))
        rest = diag.step(f"(residual - {soft_rest(ctx.rhs(row), 'old_impulse', laws)})", row)
        lines += [
            f"float delta = {step};",
            f"if ({kind} == {ROW_CONTACT})",
            f"    delta = ProjectionLaw::regularized_delta({rest}, {weight}, old_impulse);",
            "float new_impulse = ProjectionLaw::relaxed_step(old_impulse, delta, omega);",
        ]
    else:
        lines.append(f"float new_impulse = ProjectionLaw::relaxed_step(old_impulse, {step}, omega);")
    lines.append("float delta_impulse = 0.0f;")
    if ctx.friction:
        lines += ["int sib = -1;", "float sib_new = 0.0f, sib_delta = 0.0f, sib_bound = 0.0f;"]
        if laws.torsion:
            # The contact's spin row (``spin``, -1 for none) is the visit's (:func:`admit_pair`).
            lines += ["float spin_new = 0.0f, spin_delta = 0.0f, spin_bound = 0.0f;"]
    branches = []
    unilateral = " || ".join(f"{kind} == {k}" for k in ctx.contact_kinds)
    branches.append(
        (
            unilateral,
            "new_impulse = ProjectionLaw::unilateral(new_impulse);\ndelta_impulse = new_impulse - old_impulse;",
        )
    )
    if ctx.friction:
        pair = friction_pair(ctx, laws, own=ctx.pair_residual)
        if _sibling_in_pair(ctx):
            # Impulses that need no barrier: the pair stores, votes and applies its second tangent (and spin row) in
            # its branch, so the rows without a pair carry no sibling test.
            siblings = [("sib", "sib_new", "sib_delta", _sibling_change(ctx))]
            if laws.torsion:
                siblings.append(("spin", "spin_new", "spin_delta", _spin_change(ctx)))
            # A contact without a spin row stores nothing for it (spin_row).
            guard = {"spin": "if (spin >= 0) "}
            pair += "\n" + "\n".join(
                line
                for sibling, new, delta, change in siblings
                for line in (
                    guard.get(sibling, "") + ctx.store(sibling, new),
                    (guard.get(sibling, "") + ctx.record(sibling, delta)) if ctx.record is not None else "",
                    f"if ({delta} != 0.0f) {{",
                    change_vote(laws, (change,), "    "),
                    indent(op.axpy(((sibling, delta),), "", row=sibling).lstrip("\n"), "    "),
                    indent(idle_growth(ctx, ((sibling, delta),)), "    "),
                    "}",
                )
                if line
            )
        branches.append((f"{kind} == {ROW_FRICTION}", pair + "\ndelta_impulse = new_impulse - old_impulse;"))
    for index, (condition, body) in enumerate(branches):
        head = "if" if index == 0 else "} else if"
        lines.append(f"{head} ({condition}) {{")
        lines.append(indent(body, "    "))
    lines += ["} else {", "    delta_impulse = new_impulse - old_impulse;", "}"]
    lines += _row_tail(ctx, laws)
    return indent("\n".join(line for line in lines if line != ""), pad)


def _sibling_in_pair(ctx: RowContext) -> bool:
    """Whether a friction pair finishes its second tangent in its own branch (store, vote, apply): rows whose
    impulses need no barrier and whose operator applies the tangents one at a time."""
    return ctx.friction and not ctx.owned and not ctx.operator.fused_pair_apply


def _row_bound(ctx: RowContext, terms: str) -> str:
    """The visited row's bound (:func:`.solve_policy.bound`) from its residual's ``terms``, at its old impulse."""
    return ctx.diagonal.bound(ctx.rhs(ctx.row), terms, "old_impulse", ctx.row)


def _sibling_change(ctx: RowContext) -> Change:
    """The friction pair's second-tangent change as the exit law reads it (``sib_bound``: :func:`friction_pair`)."""
    return ctx.diagonal.change("sib_delta", "sib_bound", str(ROW_FRICTION), "sib")


def _spin_change(ctx: RowContext) -> Change:
    """The spin row's change as the exit law reads it (``spin_bound``: :func:`friction_pair` under torsion)."""
    return ctx.diagonal.change("spin_delta", "spin_bound", str(ROW_TORSION), "spin")


def _row_tail(ctx: RowContext, laws: RowLaws) -> list[str]:
    """Store the row's (and its sibling's) impulse, record and vote the changes, apply the sibling's then the row's.

    An operator that applies a pair in one pass (``fused_pair_apply``) votes both changes together and adds the
    sibling's and then the row's change to each of its entries, written back once.
    """
    op, row, kind = ctx.operator, ctx.row, ctx.kind
    lines = [ctx.store_barrier()]
    lines.append(ctx.store(row, "new_impulse"))
    if ctx.record is not None:
        lines.append(ctx.record(row, "delta_impulse"))
    if ctx.friction and not _sibling_in_pair(ctx):
        lines += [
            "if (sib >= 0) {",
            "    " + ctx.store("sib", "sib_new"),
            ("    " + ctx.record("sib", "sib_delta")) if ctx.record is not None else "",
            ("    if (spin >= 0) " + ctx.store("spin", "spin_new")) if laws.torsion else "",
            ("    if (spin >= 0) " + ctx.record("spin", "spin_delta"))
            if laws.torsion and ctx.record is not None
            else "",
            "}",
        ]
    if ctx.friction and laws.torsion and not _sibling_in_pair(ctx):
        # The spin row's change, ahead of the pair's (its own apply: the triple's rows apply one at a time).
        lines += [
            "if (spin_delta != 0.0f) {",
            change_vote(laws, (_spin_change(ctx),), "    "),
            indent(
                op.axpy(
                    (("spin", "spin_delta"),), "", row=None if op.pair_with_visit else "spin", kept=op.keeps_velocity
                ).lstrip("\n"),
                "    ",
            ),
            indent(idle_growth(ctx, (("spin", "spin_delta"),)), "    "),
            "}",
        ]
    row_change = ctx.diagonal.change("delta_impulse", "row_bound", kind, row)
    sib_change = _sibling_change(ctx)
    if ctx.friction and op.fused_pair_apply:
        # Both changes vote together, the sibling's only where the row has a pair (sib < 0: no sibling row to read).
        sib_change = dataclasses.replace(sib_change, exists="sib >= 0")
        lines += [
            "if (delta_impulse != 0.0f || sib_delta != 0.0f) {",
            change_vote(laws, (row_change, sib_change), "    "),
            indent(
                op.axpy((("sib", "sib_delta"), ("row", "delta_impulse")), "", kept=op.keeps_velocity).lstrip("\n"),
                "    ",
            ),
            indent(idle_growth(ctx, (("sib", "sib_delta"), ("row", "delta_impulse"))), "    "),
            "}",
        ]
    else:
        if ctx.friction and not _sibling_in_pair(ctx):
            lines += [
                "if (sib_delta != 0.0f) {",
                change_vote(laws, (sib_change,), "    "),
                indent(op.axpy((("sib", "sib_delta"),), "", row="sib").lstrip("\n"), "    "),
                indent(idle_growth(ctx, (("sib", "sib_delta"),)), "    "),
                "}",
            ]
        lines += [
            "if (delta_impulse != 0.0f) {",
            change_vote(laws, (row_change,), "    "),
            indent(op.axpy((("row", "delta_impulse"),), "", kept=op.keeps_velocity).lstrip("\n"), "    "),
            indent(idle_growth(ctx, (("row", "delta_impulse"),)), "    "),
            "}",
        ]
    if op.carries:
        lines.append(op.carry(row, ""))
    lines.append(ctx.sync() if ctx.synced else "")
    return lines


def _sibling_bound(ctx: RowContext) -> str:
    """The friction sibling's bound from its residual (``sibling_residual``), at its old impulse."""
    op, rhs = ctx.operator, ctx.rhs("sib")
    return ctx.diagonal.bound(rhs, op.terms("sibling_residual", rhs, whole=True), "sibling_impulse", "sib")


def _spin_bound(ctx: RowContext) -> str:
    """The spin row's bound from its residual (``spin_residual``), at its old impulse."""
    op, rhs = ctx.operator, ctx.rhs("spin")
    return ctx.diagonal.bound(rhs, op.terms("spin_residual", rhs, whole=True), "spin_impulse", "spin")


def _pair_terms(ctx: RowContext, *, own: bool) -> str:
    """Declare a friction pair's ``sibling_residual`` (``Z_s . u + rhs_s``) and ``cross`` (``Z_t . Z_s``), and with
    ``own`` the first tangent's ``residual`` (``Z_t . u + rhs_t``, a pair solved as one unit): one ladder of the
    operator's, or the sums the visit's residual reduced with its own (:attr:`.ResponseOperator.pair_with_visit`)."""
    op, rhs = ctx.operator, ctx.rhs
    sums = ((("residual", "row", None),) if own else ()) + (("sibling_residual", "sib", None),)
    sums += () if ctx.formed else (("cross", "row", "sib"),)
    added = {**({"residual": rhs(ctx.row)} if own else {}), "sibling_residual": rhs("sib")}
    reduced = {"sibling_residual": "sibling_jv", "cross": "pair_coupling"} if op.pair_with_visit else None
    return op.dot(sums, {"row": ctx.row, "sib": "sib"}, "    ", rhs=added, reduced=reduced)


def _spin_terms(ctx: RowContext) -> str:
    """Declare a friction triple's spin terms after :func:`_pair_terms`: ``spin_residual`` (``Z_p . u + rhs_p``),
    ``spin_cross`` and ``spin_cross_sibling`` (none when ``formed``), the visit's sums or a ladder of their own."""
    sums = (("spin_residual", "spin", None),)
    sums += () if ctx.formed else (("spin_cross", "row", "spin"), ("spin_cross_sibling", "sib", "spin"))
    rows = {"row": ctx.row, "sib": "sib", "spin": "spin"}
    reduced = None
    if ctx.operator.pair_with_visit:
        reduced = {
            "spin_residual": "spin_jv",
            "spin_cross": "spin_coupling",
            "spin_cross_sibling": "spin_coupling_sibling",
        }
    return ctx.operator.dot(
        sums, rows, "    ", kept=("row", "sib"), rhs={"spin_residual": ctx.rhs("spin")}, reduced=reduced
    )


def friction_pair(ctx: RowContext, laws: RowLaws, *, own: bool = False) -> str:
    """The friction pair at its first tangent: both tangents on the disk of ``radius`` (``sib_new``, ``sib_delta``).

    With ``own`` the first tangent's residual is reduced with the pair's terms (a pair solved as a unit). Where spin
    rows may appear (``laws.torsion``) a contact with a spin row (``spin``, after the pair: :func:`spin_row`) solves
    its pair and spin row as the friction triple on its elliptic cone of the pooled normal ``load``
    (:func:`.projection_laws.friction_triple`, the cone's one law every sweep calls): the spin row's coefficient is its
    ``mu`` field, its terms the operator's (:func:`_spin_terms`). A contact without one keeps the
    pair's own law and code, which the triple of a zero spin coefficient equals.
    """
    op = ctx.operator
    head = [
        f"sib = {ctx.parent} + 2;",
        f"const float sibling_impulse = {ctx.load('sib')};",
    ]
    pair = [
        "wp::vec2 pair(0.0f);",
        "// Zero load gives a zero disk; avoid unused tangent reductions.",
        "if (radius > 0.0f) {",
        _pair_terms(ctx, own=own),
        f"    row_bound = {_row_bound(ctx, op.terms('residual', ctx.rhs(ctx.row), whole=True))};" if own else "",
        f"    sib_bound = {_sibling_bound(ctx)};",
        f"    pair = {ctx.pair_law}{ctx.diagonal.value(ctx.row)}, {'0.0f' if ctx.formed else 'cross'}, "
        f"{ctx.diagonal.value('sib')},",
        "        wp::vec2(residual, sibling_residual), wp::vec2(old_impulse, sibling_impulse), radius, omega);",
        "}",
        "pair = ProjectionLaw::disk(pair, radius);",
        "new_impulse = pair[0];",
        "sib_new = pair[1];",
        "sib_delta = sib_new - sibling_impulse;",
    ]
    pair = "\n".join(line for line in pair if line != "")
    if laws.torsion:
        triple = _friction_triple(ctx, own=own)
        pair = f"if (spin < 0) {{\n{indent(pair, '    ')}\n}} else {{\n{indent(triple, '    ')}\n}}"
    return "\n".join(line for line in (*head, pair) if line != "")


def _friction_triple(ctx: RowContext, *, own: bool) -> str:
    """:func:`friction_pair` of a contact with a spin row (``spin``): the pair and the spin row on their elliptic
    cone (its law on the record formed for the launch with ``formed``, which takes no block)."""
    op, diag = ctx.operator, ctx.diagonal
    mu, spin_mu = ctx.mu(ctx.row), "spin_mu"
    block = (
        f"wp::mat33({diag.value(ctx.row)}, cross, spin_cross, cross, {diag.value('sib')}, spin_cross_sibling,\n"
        f"              spin_cross, spin_cross_sibling, {diag.value('spin')})"
    )
    lines = [
        f"const float spin_impulse = {ctx.load('spin')};",
        f"const float spin_mu = {ctx.mu('spin')};",
        "" if ctx.formed else "wp::mat33 triple_block(0.0f);",
        "wp::vec3 triple_residual(0.0f);",
        "// Zero load gives a zero cone; avoid unused reductions.",
        "if (load > 0.0f) {",
        _pair_terms(ctx, own=own),
        _spin_terms(ctx),
        f"    row_bound = {_row_bound(ctx, op.terms('residual', ctx.rhs(ctx.row), whole=True))};" if own else "",
        f"    sib_bound = {_sibling_bound(ctx)};",
        f"    spin_bound = {_spin_bound(ctx)};",
        "" if ctx.formed else f"    triple_block = {block};",
        "    triple_residual = wp::vec3(residual, sibling_residual, spin_residual);",
        "}",
        f"const wp::vec3 triple = {ctx.triple_law}{'' if ctx.formed else 'triple_block, '}triple_residual,",
        f"    wp::vec3(old_impulse, sibling_impulse, spin_impulse), {mu}, {spin_mu}, load, omega);",
        "new_impulse = triple[0];",
        "sib_new = triple[1];",
        "sib_delta = sib_new - sibling_impulse;",
        "spin_new = triple[2];",
        "spin_delta = spin_new - spin_impulse;",
    ]
    return "\n".join(line for line in lines if line != "")


# ---------------------------------------------------------------------------------------------------------------------
# The row visit: a row loop's admission of row ``i`` before the row law
# ---------------------------------------------------------------------------------------------------------------------


def admit_pair(
    kind: str, parent: str, pad: str, *, disk: str = "", torsion: bool = False, spin: str | None = None
) -> str:
    """Friction rows of the row loop over ``i``: visit the first tangent only.

    Declares ``parent`` (the contact's normal row ``parent`` for a friction row, -1 for other kinds) and ``radius``
    (with ``torsion`` also the pooled normal ``load`` and the contact's spin row ``spin``, the expression ``spin`` of
    ``parent``: :func:`spin_row`), which :func:`friction_radius` sets, or ``disk`` (:func:`pair_radius`'s statements,
    indented one level) in the same block.
    """
    if torsion and spin is None:
        raise ValueError("a sweep with spin rows reads each contact's rows (spin_row)")
    lines = [
        "int parent = -1;",
        "int spin = -1;" if torsion else "",
        "float radius = 0.0f, load = 0.0f;" if torsion else "float radius = 0.0f;",
        f"if ({kind} == {ROW_FRICTION}) {{",
        f"    parent = {parent};",
        "    if (i != parent + 1) continue;",
        f"    spin = {spin};" if torsion else "",
        disk,
        "}",
    ]
    return indent("\n".join(line for line in lines if line), pad)


def pair_radius(
    ring_load: str,
    mu: str,
    load_row: str,
    load_next: str,
    pad: str,
    *,
    keep_next: str | None = None,
    load_spin: str | None = None,
) -> str:
    """Set ``radius``: ``mu`` times the pooled normal load of the contact's patch ring, and skip a zero pair.

    A zero disk with no carried tangent impulse (``load_row``, ``load_next``) cannot change the velocity, so the
    pair is skipped before its residuals are reduced. ``keep_next`` names a declared register that keeps the second
    tangent's impulse for the pair's update. With the spin row's impulse ``load_spin`` (torsion) the pooled ``load``
    is set too, and a zero cone with no carried impulse is skipped: the spin's capacity holds with a zero ``mu``.
    """
    lines = [f"const float lambda_n = {ring_load};", f"radius = fmaxf({mu} * lambda_n, 0.0f);"]
    if load_spin is not None:
        lines.append("load = fmaxf(lambda_n, 0.0f);")
    if keep_next is not None:
        lines.append(f"{keep_next} = {load_next};")
        load_next = keep_next
    if load_spin is not None:
        lines.append(f"if (load == 0.0f && {load_row} == 0.0f && {load_next} == 0.0f && {load_spin} == 0.0f) continue;")
    else:
        lines.append(f"if (radius == 0.0f && {load_row} == 0.0f && {load_next} == 0.0f) continue;")
    return indent("\n".join(lines), pad)


def friction_radius(
    kind: str,
    ring_load: str,
    mu: str,
    load_row: str,
    load_next: str,
    pad: str,
    *,
    keep_next: str | None = None,
    load_spin: str | None = None,
) -> str:
    """:func:`pair_radius` for a friction row of the row loop (one of kind ``kind``)."""
    radius = pair_radius(ring_load, mu, load_row, load_next, pad + "    ", keep_next=keep_next, load_spin=load_spin)
    return f"{pad}if ({kind} == {ROW_FRICTION}) {{\n{radius}\n{pad}}}"


def row_sums(
    op,
    out: str,
    pad: str,
    *,
    row: str = "i",
    sibling: str | None = None,
    paired: str = "false",
    spin: bool = False,
    formed: bool = False,
) -> str:
    """``float out = Z_row . u``, the visited row's velocity term (every lane holds it), by the operator's ``dot``.

    With ``sibling`` a ``paired`` row (a first tangent) also reduces its pair's terms in the same ladder,
    ``sibling_jv = Z_sibling . u`` and ``pair_coupling = Z_row . Z_sibling``, on the support's one load (rows in
    memory: :attr:`.ResponseOperator.pair_with_visit`), the sibling's entries kept for the pair's apply; ``spin`` adds
    the spin row's (``spin_jv``, ``spin_coupling``, ``spin_coupling_sibling``), reduced only by a triple; ``formed``
    (the laws on the contact's record) reduces the velocity terms alone.
    """
    keep = {"keep_velocity": True} if op.keeps_velocity else {}
    if sibling is None:
        return op.dot(((out, "row", None),), {"row": row}, pad, **keep)
    sums = ((out, "row", None), ("sibling_jv", "sib", None)) + (() if formed else (("pair_coupling", "row", "sib"),))
    rows, exists, apart = {"row": row, "sib": sibling}, {"sib": paired}, None
    if spin:
        spun = ("spin_jv",) if formed else ("spin_jv", "spin_coupling", "spin_coupling_sibling")
        sums += ((spun[0], "spin", None),) + (() if formed else ((spun[1], "row", "spin"), (spun[2], "sib", "spin")))
        rows, exists = {**rows, "spin": "spin"}, {**exists, "spin": f"{paired} && spin >= 0"}
        apart = None if formed else ("spin >= 0", spun)
    return op.dot(sums, rows, pad, exists=exists, apart=apart, **keep)


FORMED_RECORD = ("friction_m0", "friction_m1", "friction_m2", "friction_m3")
"""The registers a friction visit loads its contact's record into (:func:`formed_friction_laws`)."""


def friction_laws(metric: str | None, formed: Callable[[str], str] | None) -> dict:
    """A row context's friction laws: the triple's metric cached for the launch at ``metric``
    (:func:`friction_metric_law`), or both laws on the contact's record at ``formed`` (:func:`formed_friction_laws`)."""
    if formed is not None:
        records = ", ".join(FORMED_RECORD)
        return {
            "triple_law": f"{metric}({records}, ",
            "pair_law": f"{metric}_PAIR({FORMED_RECORD[1]}, ",
            "formed": formed,
        }
    return {"triple_law": f"{metric}(parent, "} if metric is not None else {}


def _record_loads(ctx: RowContext, kind: str, pad: str, *, torsion: bool) -> str:
    """A first tangent's loads of its contact's record into :data:`FORMED_RECORD`, with its rows, off the chain (the
    spin half where it solves a triple, ``torsion``)."""
    m0, m1, m2, m3 = FORMED_RECORD
    spin = [
        "    if (spin >= 0) {",
        f"        {m2} = friction_record[2];",
        f"        {m3} = friction_record[3];",
        "    }",
    ]
    loads = [
        f"    const float4* const friction_record = reinterpret_cast<const float4*>({ctx.formed('parent')});",
        f"    {m0} = friction_record[0];",
        f"    {m1} = friction_record[1];",
        *(spin if torsion else ()),
    ]
    lines = [f"float4 {m0}, {m1}, {m2}, {m3};", f"if ({kind} == {ROW_FRICTION}) {{", *loads, "}"]
    return indent("\n".join(lines), pad)


def row_visit(
    ctx: RowContext,
    laws: RowLaws,
    *,
    parent: str,
    check: str | None,
    declare: str = "",
    hold: str = "",
    keep_next: str | None = None,
    pad: str = "            ",
) -> str:
    """Visit row ``i`` (``ctx.row``) of a row loop, its kind ``ctx.kind`` declared: admission, residual and row law.

    A pair is visited at its first tangent (``parent``: the row's parent, :func:`admit_pair`) and skipped while its disk and
    impulses are zero (:func:`friction_radius`), before its residual is reduced. Every other row needs a positive
    diagonal ``check`` (its value or stored inverse, declared by ``declare``), unless the schedule admitted the rows
    on it already (``None``). ``hold`` declares, after the check, registers the disk and the law read (``keep_next``
    keeps the second tangent's impulse in one); the disk joins the admission's block when nothing comes between
    them. The residual's velocity term ``jv`` is the operator's (:func:`row_sums`); where the rows have friction pairs
    and the operator's rows are in memory (:attr:`.ResponseOperator.pair_with_visit`), a first tangent's ladder also
    reduces its pair's terms, on the support's one load. Rows without friction pairs (``ctx.friction`` false) have no
    admission or disk. A skipped row continues the loop.
    """
    row, kind, op = ctx.row, ctx.kind, ctx.operator
    pairs = ctx.friction
    between = [indent(declare, pad) if declare else ""]
    if check is not None:
        exempt = f" && {kind} != {ROW_FRICTION}" if pairs else ""
        between.append(f"{pad}if ({check} <= 0.0f{exempt}) continue;")
    between.append(indent(hold, pad) if hold else "")
    lines = []
    disk = (ctx.ring_load("parent"), ctx.mu(row), ctx.load(row), ctx.load(f"{row} + 1"))
    # Under torsion the contact's spin row, if any, follows the pair (:func:`spin_row`).
    spin = {"load_spin": f"(spin >= 0 ? {ctx.load('spin')} : 0.0f)"} if laws.torsion else {}
    admit = {"torsion": True, "spin": ctx.spin_row("parent")} if laws.torsion else {}
    if pairs and not any(between):
        disk_lines = pair_radius(*disk, "    ", keep_next=keep_next, **spin)
        lines.append(admit_pair(kind, parent, pad, disk=disk_lines, **admit))
    else:
        lines += [
            admit_pair(kind, parent, pad, **admit) if pairs else "",
            *between,
            friction_radius(kind, *disk, pad, keep_next=keep_next, **spin) if pairs else "",
        ]
    if pairs and ctx.formed is not None:
        lines.append(_record_loads(ctx, kind, pad, torsion=laws.torsion))
    pair = {"sibling": "parent + 2", "paired": f"{kind} == {ROW_FRICTION}"} if pairs and op.pair_with_visit else {}
    if pair:
        pair.update(spin=laws.torsion, formed=ctx.formed is not None)
    lines += [row_sums(op, "jv", pad, **pair), row_update(ctx, laws, residual="jv", pad=pad)]
    return "\n".join(line for line in lines if line)


# ---------------------------------------------------------------------------------------------------------------------
# The contact unit: a contact normal and its friction pair on the unit's Gram block
# ---------------------------------------------------------------------------------------------------------------------


# The unit's rows by their names in the visit: the visited row (the normal, then the first tangent), its friction
# sibling and its spin row. A row's velocity term is its reduced term moved by the normal's change.
_UNIT_MOVED = {
    "row": "r == 0 ? unit_jv0 : unit_jv1 + gram_n1 * unit_dn",
    "sib": "(unit_jv2 + gram_n2 * unit_dn)",
    "spin": "(unit_jv3 + gram_n3 * unit_dn)",
}
_UNIT_GRAM = {("row", "sib"): "unit_cross", ("row", "spin"): "unit_cross13", ("sib", "spin"): "unit_cross23"}
_UNIT_CHANGE = {
    "row": "if (r == 0) unit_dn += {d}; else unit_dt1 += {d};",
    "sib": "unit_dt2 += {d};",
    "spin": "unit_ds += {d};",
}


@dataclasses.dataclass(frozen=True)
class UnitZ(ResponseOperator):
    """A contact unit's rows (:func:`contact_unit`) on the unit's Gram block ``G = Z^T Z``: every placement's operator.

    A unit is a contact normal (row ``r == 0``) and its friction pair (``r == 1``, the first tangent; the second its
    sibling), visited by the row law (:func:`row_visit`) in turn. The placement reduces the velocity terms once
    (``unit_jv0..2``) and gives the pair's couplings with the normal (``gram_n1``, ``gram_n2``: a record formed once
    a launch, or the same reduction); the rows read the pair's terms moved by the normal's change, ``Z_t^T u + G_tn
    dn``, and defer their applies into ``unit_dn``, ``unit_dt1``, ``unit_dt2``: in exact arithmetic the row-by-row
    sweep. The friction rows' couplings are the reduction's (``unit_cross``, ``unit_cross13``, ``unit_cross23``), or
    none where the law reads a cached metric (``cached``). A row's vote reads its terms' magnitude through a lower bound
    (:meth:`terms`): the reduced term's own, or with ``magnitudes`` (``unit_jv{k}_terms``, ``C_t = sum_k |Z_tk Z_nk|``
    in ``gram_n{t}_terms``) a moved tangent's ``max(|Z_t^T u'|, S_t - |dn| C_t)``. ``fused_pair_apply`` is the
    placement's tail (:func:`_row_tail`).
    """

    cached: bool = False
    magnitudes: bool = False
    fused_pair_apply: bool = False

    def terms(self, out: str, rhs: str, *, whole: bool) -> str:
        if not self.magnitudes:
            return super().terms(out, rhs, whole=whole)
        moved = terms_bound(out, rhs) if whole else f"fabsf({out})"
        if out == "sibling_residual":
            return f"fmaxf({moved}, unit_jv2_terms - fabsf(unit_dn) * gram_n2_terms)"
        if out == "spin_residual":
            return f"fmaxf({moved}, unit_jv3_terms - fabsf(unit_dn) * gram_n3_terms)"
        return f"(r == 0 ? unit_jv0_terms : fmaxf({moved}, unit_jv1_terms - fabsf(unit_dn) * gram_n1_terms))"

    def dot(self, sums, rows: dict[str, str], indent: str, *, rhs: dict[str, str] | None = None, **_) -> str:
        """``float out = Z_row . other`` for each ``(out, row, other)`` of ``sums`` on the unit's block: a velocity
        term the placement reduced, moved by the normal's change (``Z_t^T (u + Z_n dn)``), its right-hand side
        ``rhs`` added in the same expression; a Gram entry the placement's reduction gave, or, where the friction law
        reads a metric cached for the unit (``cached``), zero, the Gram entries of one call declared together. The
        operator's ladder and entries are the placement's, so the velocity form's other options read nothing here."""
        rhs = rhs or {}
        lines, grams = [], []
        for out, row, other in sums:
            if other is not None:
                grams.append((out, _UNIT_GRAM[(row, other)]))
                continue
            if row == "row" and out in rhs:
                raise ValueError("a contact unit's first tangent reads its moved residual through the row visit")
            added = f" + {rhs[out]}" if out in rhs else ""
            lines.append(f"{indent}float {out} = {_UNIT_MOVED[row]}{added};")
        if grams and self.cached:
            replaced = "the coupling" if len(grams) == 1 else "them"
            zeros = ", ".join(f"{out} = 0.0f" for out, _ in grams)
            lines.append(f"{indent}const float {zeros};  // the cached metric replaces {replaced}")
        else:
            lines += [f"{indent}const float {out} = {value};" for out, value in grams]
        return "\n".join(lines)

    def axpy(self, changes: tuple[tuple[str, str], ...], indent: str, *, row: str | None = None, **_) -> str:
        """``u += Z_k d_k`` of each ``(name, d)`` of ``changes``, deferred into the unit's changes (``unit_dn``,
        ``unit_dt1``, ``unit_dt2``, ``unit_ds``), which the placement applies once after the unit; ``row`` names the
        visit's row of one change."""
        return "".join(f"\n{indent}" + _UNIT_CHANGE[row or name].format(d=delta) for name, delta in changes)


def cached_pair_law(name: str, low: str, high: str, axis: tuple[str, str], pad: str) -> str:
    """Declare ``name``, the friction pair's law (:attr:`RowContext.pair_law`'s arguments after one leading ``int``)
    from a metric cached for the unit: the two eigenvalues ``low`` and ``high`` and the larger's ``axis``
    (:func:`.projection_laws.friction_pair_from_metric`); the visit's diagonals and coupling go unread."""
    lines = [
        f"const auto {name} = [&](int, float, float, float, wp::vec2 residual, wp::vec2 old,",
        f"{' ' * (len(name) + 18)}float radius, float relaxation) -> wp::vec2 {{",
        f"    return ProjectionLaw::friction_pair_from_metric({low}, {high},",
        f"        wp::vec2({axis[0]}, {axis[1]}), residual, old, radius, relaxation);",
        "};",
    ]
    return "\n".join(pad + line for line in lines)


def cached_triple_law(name: str, pad: str, *, record: str) -> str:
    """Declare ``name``, the friction triple's law (:attr:`RowContext.triple_law`'s arguments after one leading
    ``int``, the contact's normal ``row``) from its metric cached at ``record`` (an address of ``row``): its three
    eigenvalues, an unused value and its eigenbasis (:func:`.projection_laws.friction_triple_from_metric`), marked
    unformed before the sweeps (:func:`friction_metric_stage`): the first loaded visit forms it from its block, and a
    zero spin coefficient takes the pair's law, so the law is the visit's own (:func:`.projection_laws.friction_triple`)."""
    lines = [
        f"const auto {name} = [&](int row, const wp::mat33& block, wp::vec3 residual, wp::vec3 old, float mu, float mu_t,",
        f"{' ' * (len(name) + 18)}float load, float relaxation) -> wp::vec3 {{",
        # Without a spin coefficient the triple is its pair, by the pair's law (projection_laws.friction_ball).
        "    if (mu_t <= 0.0f) {",
        "        wp::vec3 pair(0.0f);",
        "        if (load > 0.0f) {",
        "            const wp::vec2 tangents = ProjectionLaw::friction_pair(block.data[0][0], block.data[0][1],",
        "                block.data[1][1], wp::vec2(residual[0], residual[1]), wp::vec2(old[0], old[1]), mu * load,",
        "                relaxation);",
        "            pair = wp::vec3(tangents[0], tangents[1], 0.0f);",
        "        }",
        "        return ConeLaw::ball(pair, mu, mu_t, load);",
        "    }",
        f"    float4* const record = reinterpret_cast<float4*>({record});",
        "    float4 metric = record[0];",
        "    wp::mat33 vectors;",
        "    if (metric.x < 0.0f && load > 0.0f) {",
        "        // The launch's first loaded visit forms the metric; every lane stores the same values.",
        "        const auto formed = ProjectionLaw::friction_ball_metric(block, mu, mu_t);",
        "        vectors = formed.v1;",
        "        float* const stored = reinterpret_cast<float*>(record);",
        "        for (int f = 0; f < 3; ++f) stored[f] = formed.v0[f];",
        "        for (int f = 0; f < 9; ++f) stored[4 + f] = vectors.data[f / 3][f % 3];",
        "        metric = record[0];",
        "    } else {",
        "        const float4 b0 = record[1], b1 = record[2], b2 = record[3];",
        "        vectors = wp::mat33(b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w, b2.x);",
        "    }",
        "    return ConeLaw::friction_triple_from_metric(wp::vec3(metric.x, metric.y, metric.z),",
        "        vectors, residual, old, mu, mu_t, load, relaxation);",
        "};",
    ]
    return "\n".join(pad + line for line in lines)


UNIT_HELD = ("unit_lam", "unit_rhs", "unit_diag")
"""The registers in which a contact unit's placement holds its rows' staged values (:func:`contact_unit`), numbered by
the unit's row (0 the normal, 1 and 2 its pair, 3 its spin row under contact torsion): the impulses, right-hand sides
and diagonals."""


def unit_held_loads(
    ctx: RowContext, name: str, head: str, pad: str, *, torsion: bool = False, rows: str | None = None
) -> str:
    """Declare the held registers ``name`` (one of :data:`UNIT_HELD`) of the contact unit headed by row ``head``, read
    from the row store of ``ctx``: a placement's loads with the unit's rows, ahead of its reduction; under ``torsion``
    the spin row's fourth, read where the unit's ``rows`` hold one (:func:`spin_row`) and 0 otherwise."""
    read = dict(zip(UNIT_HELD, (ctx.load, ctx.rhs, ctx.diagonal.diagonal), strict=True))[name]
    values = [read(row) for row in (head, f"{head} + 1", f"{head} + 2")]
    if torsion:
        if rows is None:
            raise ValueError("a unit with spin rows holds its fourth row where its rows hold one")
        values.append(f"({rows}) > 3 ? {read(f'{head} + 3')} : 0.0f")
    return f"{pad}const float " + ", ".join(f"{name}{k} = {value}" for k, value in enumerate(values)) + ";"


def contact_unit(
    ctx: RowContext,
    laws: RowLaws,
    *,
    rows: str,
    declare: str,
    parent: str,
    check: str | None,
    held: bool = False,
    pad: str,
) -> str:
    """The rows of a contact unit by the row law (BACKBONE §1 step 5), after the placement's one reduction of the
    unit's terms and before its one apply of the unit's changes (both the placement's).

    Row ``r`` of the unit (the normal, then its pair at the first tangent; ``rows`` is the unit's row count, one for a
    normal without a pair, else three) declares its index ``i``, kind and response (``declare``, which ``check`` reads:
    the row law runs when it is positive; ``None`` where the placement admitted the unit's normal) and runs
    :func:`row_visit` with the unit's operator (:class:`UnitZ`), the pair at the normal ``parent``. A visit that
    skips its row leaves it (a one-pass loop), not the unit.

    The rows defer their applies: the placement synchronizes once, after the unit's apply. Where the first lane owns
    the stores, the placement holds the unit's staged values in registers (``held``: :data:`UNIT_HELD`, loaded with its
    rows ahead of its reduction, :func:`unit_held_loads`) and the pair pools its ring from the normal's new impulse
    (``unit_normal``): the rows read no store of the unit, so only its first stores wait for every lane's reads, and no
    staged value loads after a barrier, on the unit's chain. Rows that every lane stores alike, or one thread's, pass
    no barrier and read their own stores.

    Where the laws allow spin rows (``laws.torsion``) a unit of four ``rows`` has its spin row after the pair, which
    the pair's visit solves with it (the friction triple, :func:`friction_pair`); a unit of three solves its pair as
    the triple of a zero spin coefficient (:func:`spin_row`). ``held`` holds the spin row's staged values fourth, its
    change defers into ``unit_ds``, and the placement reduces its terms (``unit_jv3``, ``gram_n3``, ``unit_cross13``,
    ``unit_cross23``: :func:`_spin_terms`, zero for a unit of three) and applies it with the unit's.
    """
    if (held and not ctx.owned) or (ctx.lanes.parallel and ctx.owned and not held):
        raise ValueError(
            "a contact unit holds its staged values in registers exactly where its first lane owns the stores (one "
            "thread may hold them: it reads them as its stores)"
        )
    unit = dataclasses.replace(ctx, synced=False, first_store="r == 0" if check is None else None)
    if laws.torsion:
        # The unit's rows are the data's: a fourth row is the pair's spin row (:func:`spin_row`).
        unit = dataclasses.replace(unit, spin_row=lambda contact: f"(({rows}) > 3 ? ({contact}) + 3 : -1)")
    spin = ", unit_ds = 0.0f" if laws.torsion else ""
    declarations = [f"{pad}float unit_dn = 0.0f, unit_dt1 = 0.0f, unit_dt2 = 0.0f{spin};"]
    if held:
        if ctx.diagonal.diagonal is None:
            raise ValueError("a held contact unit reads its rows' diagonals")
        impulse, rhs, diagonal = UNIT_HELD

        def held_row(name: str, row: str) -> str | None:
            # The visited row (the normal, then the first tangent), the row after it and the pair's second tangent;
            # under torsion the row two after the visited one and the spin row.
            index = {ctx.row: (0, 1), f"{ctx.row} + 1": (1, 2), "sib": (2, 2)}
            if laws.torsion:
                index.update({f"{ctx.row} + 2": (2, 3), "spin": (3, 3)})
            if row not in index:
                return None
            normal, pair = index[row]
            return f"{name}{pair}" if normal == pair else f"(r == 0 ? {name}{normal} : {name}{pair})"

        def store(row: str, value: str) -> str:
            stored = ctx.store(row, value)
            return f"{stored}\nif (r == 0) unit_normal = {value};" if row == ctx.row else stored

        unit = dataclasses.replace(
            unit,
            diagonal=dataclasses.replace(
                ctx.diagonal, diagonal=lambda row: held_row(diagonal, row) or ctx.diagonal.diagonal(row)
            ),
            load=lambda row: held_row(impulse, row) or ctx.load(row),
            rhs=lambda row: held_row(rhs, row) or ctx.rhs(row),
            store=store,
            ring_load=lambda row: ctx.ring_load(row, "unit_normal"),
        )
        declarations.append(f"{pad}float unit_normal = {impulse}0;")
    visit = row_visit(unit, laws, parent=parent, check=check, pad=pad + "    ")
    lines = [
        *declarations,
        "#pragma unroll",
        f"{pad}for (int r = 0; r < 2; ++r) {{",
        f"{pad}    if (r >= {rows}) break;",
        f"{pad}    // One pass of the row law; its `continue` leaves the row.",
        f"{pad}    for (int once = 0; once < 1; ++once) {{",
        indent(declare, pad + "        "),
        visit,
        f"{pad}    }}",
        f"{pad}}}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------------
# The patch ring: a contact patch's normals and its friction rows in one visit
# ---------------------------------------------------------------------------------------------------------------------

RING_NORMALS = 5
"""The most normals of a patch ring that one visit holds (:func:`ring_visit`), its terms in registers: a ring's
couplings fit its rows' free record words up to six (:meth:`WorldRows.ring_word`)."""


def ring_slot(a: str, b: str) -> str:
    """The slot of a patch ring's words holding the coupling ``Z_a . Z_b`` of its normals at ring places ``a > b`` (from
    its first normal): slot 0 holds the ring's size, then each later normal's couplings with the earlier ones."""
    return f"(({a}) * (({a}) - 1) / 2 + ({b}) + 1)"


RING_FRICTION = ("ring_z0", "ring_z1", "ring_z2")
"""The registers in which a patch ring's visit holds its friction rows' entries (the first tangent, the second and the
spin row), loaded with its normals': the friction step that follows it reads them there (:func:`ring_step`)."""


def ring_step(rows: WorldRows, op, ctx: RowContext) -> RowContext:
    """The context of a first tangent's step that may follow its patch ring's visit (``ring_flow``,
    :func:`ring_visit`): the ring's pooled load and the friction rows' entries from the registers the ring's visit
    holds them in, else the step's own walk and loads. One copy of the friction law serves both."""
    held = dict(zip(("i", "(parent + 2)", "spin"), RING_FRICTION, strict=True))

    def factor(row: str, entry: str) -> str:
        loaded = op.factor(row, entry)
        return f"(ring_flow ? {held[row]}[q] : {loaded})" if row in held else loaded

    return dataclasses.replace(
        ctx,
        operator=dataclasses.replace(op, factor=factor),
        ring_load=lambda parent, load=None: f"(ring_flow ? ring_load : {rows.ring_load(parent, load)})",
    )


def ring_visit(rows: WorldRows, op, laws: RowLaws, *, end: str, pad: str) -> str:
    """Visit row ``i``'s patch ring where the records stage named it the ring's first normal
    (:func:`friction_record_stage`: its size in its record's ring word, ``k`` normals in place up to
    :data:`RING_NORMALS`, the anchor last, then its friction rows): its normals' and its friction rows' entries in one
    load under the support's test, the normals' velocity terms in one reduction, then each normal in row order by the
    contact row's law, its change moving the velocity the lane holds and each later normal's term through their
    coupling ``Z_a . Z_b`` (formed ahead): in exact arithmetic the row-by-row sweep, the same steps in the same order.
    The velocity is stored once; then the loop flows into its first tangent's step (``ring_flow``) with the ring's
    pooled load, in the patch ring's walk's terms (the anchor, then the ring from its first normal), and its entries
    as loaded here (:func:`ring_step`).

    The run reads the visit's support at its top (:meth:`.response_operator.SparseFactor.visit_support`); every row of
    a ring is a row of one contact patch, of one support, whose entries follow row by row at the rows' width. A row
    whose ring word is zero takes its own visit."""
    if not (rows.split and rows.window and op.carries) or op.magnitudes:
        raise ValueError(
            "a patch ring's visit reads its words from a windowed run's split records and carries its support"
        )
    count, width, lane = op.entries, op.width, rows.lanes.lane
    normals = [f"d{k}" for k in range(RING_NORMALS)]
    friction = [f"rz{k}" for k in range(len(RING_FRICTION))]
    lanes = [("", "") if q == 0 else (f"_{q}", f" + {q * rows.lanes.width}") for q in range(count)]
    # The normal's law on the stored diagonal and right-hand side the visit reads first (the row store's).
    diagonal = Diagonal(lambda _: "rdenom")
    step = diagonal.step("residual", "row")
    regularized = []
    if laws.regularize:
        weight = soft_weight(rows.rhs_of("row"), laws)
        if laws.material:
            weight = row_weight(weight, rows.eps("row"), "rdenom", rows.weight("row"))
        rest = diagonal.step(f"(residual - {soft_rest(rows.rhs_of('row'), 'old_impulse', laws)})", "row")
        regularized = [f"const float delta = ProjectionLaw::regularized_delta({rest}, {weight}, old_impulse);"]
        step = "delta"
    change = diagonal.change("c", "row_bound", str(ROW_CONTACT), "row")
    lines = [
        "bool ring_flow = false;",
        "float ring_load = 0.0f;",
        f"float {', '.join(f'{name}[{count}]' for name in RING_FRICTION)};",
        *(f"{' = '.join(f'{name}[{q}]' for name in RING_FRICTION)} = 0.0f;" for q in range(count)),
        f"if ({rows.ring_word('i', '0')} > 0) {{",
        f"    const int rk = {rows.ring_word('i', '0')};",
    ]
    for q, (s, at) in enumerate(lanes):
        lines += [
            f"    const int index{s} = support_i[{q}];",
            f"    const float velocity{s} = support_v[{q}];",
            f"    const float* const zb{s} = &{op.element('i', lane + at)};",
        ]
    lines += [
        f"    const bool rspin = i + rk + 2 < {end} && {rows.kind('i + rk + 2')} == {ROW_TORSION};",
        f"    float {', '.join(f'{name} = 0.0f' for name in normals)};",
    ]
    for q, (s, _) in enumerate(lanes):
        put = "=" if q == 0 else "+="
        lines += [
            f"    float {', '.join(f'{name}{s} = 0.0f' for name in friction)};",
            f"    if (index{s} >= 0) {{",
            f"        d0 {put} zb{s}[0] * velocity{s};",
            *(f"        if (rk > {k}) d{k} {put} zb{s}[{k * width}] * velocity{s};" for k in range(1, RING_NORMALS)),
            f"        rz0{s} = zb{s}[rk * {width}]; rz1{s} = zb{s}[(rk + 1) * {width}]; "
            f"if (rspin) rz2{s} = zb{s}[(rk + 2) * {width}];",
            "    }",
        ]
    lines += [
        f"    if (rk <= 2) {{ {rows.lanes.reduce(*normals[:2])} }} else if (rk == 3) {{ {rows.lanes.reduce(*normals[:3])} }}"
        f" else {{ {rows.lanes.reduce(*normals)} }}",
        f"    float {', '.join(f'vnew{s} = velocity{s}' for s, _ in lanes)}, anchor_lam = 0.0f, rest_lam = 0.0f;",
        "    for (int b = 0; b < rk; ++b) {",
        "        const int row = i + b;",
        f"        const float old_impulse = {rows.load('row')};",
        f"        const float rdenom = {rows.diag('row')};",
        f"        const float rhs = {rows.rhs_of('row')};",
        "        float c = 0.0f, now = old_impulse;",
        f"        {rows.lanes.sync()}",
        "        if (!(rdenom <= 0.0f)) {",
        "            const float jv = d0;",
        "            const float residual = jv + rhs;",
        f"            const float row_bound = {diagonal.bound('rhs', 'fabsf(jv)', 'old_impulse', 'row')};",
        *(f"            {line}" for line in regularized),
        f"            float new_impulse = ProjectionLaw::relaxed_step(old_impulse, {step}, omega);",
        "            new_impulse = ProjectionLaw::unilateral(new_impulse);",
        "            c = new_impulse - old_impulse; now = new_impulse;",
        f"            {rows.store('row', 'new_impulse')}",
        f"            if (c != 0.0f) {{\n{change_vote(laws, (change,), '                ')}\n            }}",
        "        }",
        "        if (b == rk - 1) anchor_lam = now; else rest_lam = (b == 0) ? now : rest_lam + now;",
        "        if (c != 0.0f) {",
        *(f"            if (index{s} >= 0) vnew{s} += zb{s}[b * {width}] * c;" for s, _ in lanes),
        *(
            f"            if (b + {j} < rk) {{ const int cp = {ring_slot(f'b + {j}', 'b')}; "
            f"d{j} += __int_as_float({rows.ring_word('i', 'cp')}) * c; }}"
            for j in range(1, RING_NORMALS)
        ),
        "        }",
        f"        {' '.join(f'{normals[k]} = {normals[k + 1]};' for k in range(RING_NORMALS - 1))} {normals[-1]} = 0.0f;",
        "    }",
        "    ring_load = rk > 1 ? anchor_lam + rest_lam : anchor_lam;",
    ]
    for q, (s, _) in enumerate(lanes):
        lines += [
            f"    if (vnew{s} != velocity{s} && index{s} >= 0) {op.velocity.at(f'index{s}')} = vnew{s};",
            f"    support_v[{q}] = vnew{s};",
            "    " + " ".join(f"{held}[{q}] = {name}{s};" for held, name in zip(RING_FRICTION, friction, strict=True)),
        ]
    lines += [
        f"    {rows.lanes.sync()}",
        "    // The ring's first tangent, whose step follows with the ring's load and entries.",
        "    i += rk;",
        indent(rows.load_record(rows.registers, "i", ""), "    "),
        "    visit_next = i + 1;",
        "    ring_flow = true;",
        "}",
    ]
    return indent("\n".join(lines), pad)


# ---------------------------------------------------------------------------------------------------------------------
# The exit: the end of every sweep
# ---------------------------------------------------------------------------------------------------------------------

_UNIT_GRAM_SUMS = (
    ("gram_n1", "normal", "tangent"),
    ("gram_n2", "normal", "sibling"),
    ("unit_cross", "tangent", "sibling"),
)


def unit_visit(
    rows: RowStore,
    op,
    laws: RowLaws,
    ctx: RowContext,
    *,
    count: str,
    active: bool,
    mu: str,
    guard: tuple[str, str],
    record: tuple[str, str] = ("", ""),
    taken: bool = False,
    pad: str,
) -> str:
    """A contact unit's visit of row ``i`` of a row loop over ``count`` rows (:func:`contact_unit`): a contact normal
    and its two tangents (``active``: the first tangent selected too) past the placement's ``guard`` (its loads, its
    condition), one load group and one reduction of their terms, their staged values held, one apply; it consumes the
    pair (``consumed_tangent``); with ``taken`` it tells its schedule the row after the pair once it is admitted
    (``UNIT_TAKEN``, :func:`rows_block`: a loop that loads its next row ahead loads that one, any other ignores it)
    and reads its rows' impulses as the schedule holds them (``UNIT_IMPULSE(k)``: loaded ahead, or loaded here).
    The Gram couplings and pair metric are a ``record``'s (its loads, then its couplings after the reduction), else the
    same reduction's (``gram_n1``, ``gram_n2``, ``unit_cross``).
    """
    unit_rows = {"normal": "i", "tangent": "tangent", "sibling": "sibling"}
    loads, after = record
    sums = (("unit_jv0", "normal", None), ("unit_jv1", "tangent", None), ("unit_jv2", "sibling", None))
    if not (loads or after):
        sums += _UNIT_GRAM_SUMS
    outs = [out for out, _, _ in sums]
    gather = op.dot(sums, unit_rows, "        ", keep_velocity=True, reduce=False)
    changes = (("normal", "unit_dn"), ("tangent", "unit_dt1"), ("sibling", "unit_dt2"))
    apply = op.axpy(changes, "            ", kept=True, block=True)
    declare = f"""const int i = head + r;
const int row_type = r == 0 ? {ROW_CONTACT} : {ROW_FRICTION};"""
    # The guards admitted the normal (a positive diagonal); the rows read the unit's staged values as it loaded them.
    rows_text = contact_unit(
        ctx,
        dataclasses.replace(laws, torsion=False),
        rows="3",
        declare=declare,
        parent="head",
        check=None,
        held=True,
        pad="        ",
    )
    held = "\n".join(unit_held_loads(ctx, name, "head", "        ") for name in UNIT_HELD)
    carry = f"\n{op.carry('i', '        ')}" if op.carries else ""
    units = f"""{loads}        const float mu = {mu};
        float {", ".join(f"{out} = 0.0f" for out in outs)};
{gather}
        // The unit's staged values load with its rows, off the reduction's chain; the rows' law reads them.
{held}
        SUM({", ".join(outs)});{after}
{rows_text}
        if (unit_dn != 0.0f || unit_dt1 != 0.0f || unit_dt2 != 0.0f) {{
{apply}
        }}{carry}"""
    entry_guard = "select_active && " if active else ""
    selected = "\n        & (((s_selected_words[(i + 1) / 32] >> ((i + 1) & 31)) & 1u) != 0u)" if active else ""
    loaded, condition = guard
    kind, diag = rows.kind, rows.diag
    update = f"""if (i == consumed_tangent) continue;
// The staged metadata first, read together: a contact normal with its two tangents.
if ({entry_guard}i + 2 < {count}
    && (({kind("i")} == {ROW_CONTACT}) & ({kind("i + 1")} == {ROW_FRICTION}) & ({kind("i + 2")} == {ROW_FRICTION})
        & (isfinite({diag("i")}) != 0) & ({diag("i")} > 0.0f){selected})) {{
    const int head = i, tangent = i + 1, sibling = i + 2;{loaded}
    if ({condition}) {{{chr(10) + "        UNIT_TAKEN(sibling + 1);" if taken else ""}
{units}
        consumed_tangent = tangent;
        SYNC();
        continue;
    }}
}}"""
    return indent(update, pad)


QUIET = "BALLOT(iteration_changed != 0) == 0u"
"""No lane of the sweep's group voted a loud change."""

BLOCK_QUIET = "!ANY(iteration_changed != 0)"
"""No lane of a block group of several warps voted a loud change: the block's vote, a barrier."""


def end_sweep(
    policy: SolvePolicy,
    *,
    iteration: str,
    violation: tuple[str, str, str, str] | None = None,
    block: bool = False,
    iterations: str = "iterations",
    argmax: str | None = "ARGMAX",
) -> str:
    """The end of a sweep under the exit law (:func:`.solve_policy.sweep_exit`): stop once no update was loud.

    ``violation`` bounds
    the rows a sweep of selected rows leaves unvisited. A ``block`` group spans several warps: its quiet test is the
    block's vote (:data:`BLOCK_QUIET`) and ``argmax`` its trace reduction (:func:`.solve_policy.block_argmax`).
    ``iterations`` is the sweep budget.
    """
    quiet = BLOCK_QUIET if block else QUIET
    return sweep_exit(
        policy,
        quiet=quiet,
        violation=violation,
        iteration=iteration,
        iterations=iterations,
        argmax=argmax,
    )


# ---------------------------------------------------------------------------------------------------------------------
# Schedules: how a phase enumerates its units, and the sweeps' iteration frame
# ---------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SlotOrder:
    """A phase's rows ``[begin, end)`` in slot order, row ``i`` at a time (the matrix-free sweep's dense rows, the
    sparse sweep without its active subword, the sparse-diagonal sweep's coupled rows)."""

    end: str
    begin: str = "0"

    def inner(self, pad: str) -> str:
        """The visit's indentation inside the loop at ``pad``."""
        return pad + "    "

    def wrap(self, visit: str, pad: str) -> str:
        return f"{pad}for (int i = {self.begin}; i < {self.end}; ++i) {{\n{visit}\n{pad}}}"


def record_head(word: Callable[[str], str], parent_of: Callable[[str], str]) -> tuple[str, str, str, str]:
    """A row's kind, diagonal, parent and right-hand side from its record's words (``word(field)``, pack_row_record):
    the kind word holds its kind and its parent."""
    kind = word("kind")
    return f"{kind} & 0xFFFF", f"__int_as_float({word('diagonal')})", parent_of(kind), f"__int_as_float({word('rhs')})"


@dataclasses.dataclass(frozen=True)
class LiveOrder:
    """A dense row loop's rows ``[0, end)`` in slot order, each step taken to the next row whose visit can act: the
    lane group holds a window of rows, a row a lane, and the loop visits the window's rows that can act in order,
    each read at its row (``rec_a``, ``rec_b`` where the records stream).

    A window's rows are tested once a sweep, from their records and the staged impulses: a row whose visit passes it
    without a look at the velocity never acts (a spin row, solved with its pair; a second tangent, solved with its
    first; a row other than a friction row whose diagonal is not positive). A contact normal
    or joint limit at a zero impulse is idle while the loop's bound of the velocity's norm ``reach`` stays at most its
    key ``rhs / sqrt(A_ii)``: ``A_ii = |Z|^2 + cfm`` bounds the row's norm, so ``|Z . u| <= sqrt(A_ii) |u|`` and the
    residual ``Z . u + rhs`` is not negative, its computed sum included (the bound's margin covers its rounding and the
    key's, formed below its value): the step ``-r / A_ii`` is not positive, the regularized and relaxed steps keep
    its sign (weights in ``(0, 1]``, a relaxation the bound requires positive) and the projection returns the zero
    the row holds. A first tangent whose rows (pair and spin row) and patch ring's normals hold no impulse is a zero
    disk while the bound stays at most its ring's least key: a ring normal changes only at a visit, which the bound
    passing its key allows, and the bound only grows. Every other row acts. After each visit (whose applies grew the
    bound, :func:`idle_growth`) the window's later rows are tested again against the bound by one comparison and the
    lanes' vote; a row that acts is visited by the row step's text, its own skips included, so the loop visits the
    rows slot order would change, in that order, with the same values: a move.

    A warp's lane groups step to their next acting rows together: a step is a visit for each, where slot order held
    each group at its mate's rows."""

    end: str
    rows: WorldRows
    reach: str
    torsion: bool

    def inner(self, pad: str) -> str:
        return pad + "        "

    def key(self, row: str, rhs: str, diagonal: str) -> str:
        """The bound up to which a unilateral row at a zero impulse stays idle (:func:`.projection_laws.idle_key`):
        a streamed record's (:meth:`WorldRows.idle_key`), else of the staged ``rhs`` and ``diagonal``."""
        if self.rows.record:
            return self.rows.idle_key(row)
        return f"IdleLaw::idle_key({rhs}, {diagonal})"

    def test(self) -> str:
        """Row ``t``'s test data, ``live_always`` (it acts whatever the bound) and ``live_key`` (it acts once the bound
        passes it; infinite: never)."""
        rows = self.rows
        head = []
        if rows.record:
            # The record's first two quads (pack_row_record): its kind word in the first, its diagonal, right-hand side
            # and idle key in the moving one.
            head = [rows.load_record(("const int4 ta", "const int4 tb"), "t", "")]

            def quad(field: str) -> str:
                word = rows.field(field)
                return f"t{'ab'[word // 4]}.{'xyzw'[word % 4]}"

            kind, diagonal, parent, rhs = record_head(quad, rows.parent_of)
            t_key = f"__int_as_float({quad('key')})"
            if rows.split:
                parent = rows.parent("t")
        else:
            kind, diagonal, parent, rhs = rows.live_head("t")
            t_key = self.key("t", rhs, "t_diagonal")
        never = (ROW_TORSION,) if self.torsion else ()
        kinds = " && ".join(f"t_kind != {k}" for k in never) or "true"
        unilateral = f"t_kind == {ROW_CONTACT} || t_kind == {ROW_JOINT_LIMIT}"
        ring_kinds = " && ".join(f"r_kind != {k}" for k in never) or "true"
        spin = rows.spin_of("t_parent", self.end) if self.torsion else "-1"
        # The patch ring's normals from the pair's own, as the visit's pooled load walks them (RING_LOAD). A streamed
        # ring row's record holds its key as the test takes it (:func:`.response_builds_rows.row_idle_key`: minus
        # infinity for a row that acts whatever the bound, infinity for one the test passes).
        if rows.record:
            ring = [
                f"            if ({rows.peek('r')} != 0.0f) live_always = true;",
                f"            else live_key = fminf(live_key, {rows.idle_key('r')});",
            ]
        else:
            ring = [
                f"            const int r_kind = {rows.kind('r')};",
                f"            const float r_diagonal = {rows.diag('r')};",
                f"            if ({rows.peek('r')} != 0.0f) live_always = true;",
                f"            else if (!(r_diagonal <= 0.0f) && {ring_kinds}) {{",
                f"                if (r_kind == {ROW_CONTACT} || r_kind == {ROW_JOINT_LIMIT})",
                f"                    live_key = fminf(live_key, {self.key('r', rows.rhs_of('r'), 'r_diagonal')});",
                "                else live_always = true;",
                "            }",
            ]
        lines = [
            *head,
            f"const int t_kind = {kind};",
            f"const float t_diagonal = {diagonal};",
            f"if (t_kind == {ROW_FRICTION}) {{",
            f"    const int t_parent = {parent};",
            "    if (t == t_parent + 1) {",
            f"        const int t_spin = {spin};",
            f"        live_always = {rows.peek('t')} != 0.0f || {rows.peek('t + 1')} != 0.0f"
            f" || (t_spin >= 0 && {rows.peek('t_spin')} != 0.0f);",
            "        int r = t_parent;",
            f"        for (int hop = 0; !live_always && r >= 0 && hop <= {rows.capacity}; ++hop) {{",
            *ring,
            f"            r = {rows.parent('r', enclosed=True)};",
            "            if (r == t_parent) break;",
            "        }",
            "    }",
            f"}} else if ({kinds} && !(t_diagonal <= 0.0f)) {{",
            f"    if (({unilateral}) && __float_as_int({rows.peek('t')}) == 0)",
            f"        live_key = {t_key};",
            "    else live_always = true;",
            "}",
        ]
        return "\n".join(lines)

    def wrap(self, visit: str, pad: str) -> str:
        rows, lanes = self.rows, self.rows.lanes
        lane = lanes.lane if lanes.parallel else "0"
        # A lane past the loop's end holds no row: it never votes, whatever the bound (a NaN bound, which a
        # relaxation that is not positive gives, passes every key).
        acts = f"live_row && (live_always || !({self.reach} <= live_key))"
        test = indent(self.test(), pad + "            ")
        record = indent(rows.visit("i"), pad + "        ") + "\n" if rows.record else ""
        return f"""{pad}for (int live_first = 0; live_first < {self.end}; live_first += {lanes.width}) {{
{pad}    const bool live_row = live_first + {lane} < {self.end};
{pad}    bool live_always = false;
{pad}    float live_key = __int_as_float(0x7f800000);
{pad}    {{
{pad}        const int t = live_first + {lane};
{pad}        if (live_row) {{
{test}
{pad}        }}
{pad}    }}
{pad}    unsigned live_votes = BALLOT({acts});
{pad}    while (live_votes != 0u) {{
{pad}        const int live_at = FIRST(live_votes);
{pad}        const int i = live_first + live_at;
{record}{pad}        do {{
{visit}
{pad}        }} while (false);
{pad}        live_votes = BALLOT({lane} > live_at && ({acts}));
{pad}    }}
{pad}}}"""


@dataclasses.dataclass(frozen=True)
class SelectedRows:
    """The rows a scan at the sweep's entry selected into the bitset ``words`` (the active enumeration,
    :func:`active_scan`), popped in slot order, row ``i`` at a time."""

    count: str
    words: str = "s_selected_words"

    def inner(self, pad: str) -> str:
        return pad + "        "

    def wrap(self, visit: str, pad: str) -> str:
        return (
            f"{pad}for (int word = 0; word < ({self.count} + 31) / 32; ++word) {{\n"
            f"{pad}    unsigned pending = {self.words}[word];\n"
            f"{pad}    while (pending != 0u) {{\n"
            f"{pad}        const int i = word * 32 + FIRST(pending);\n"
            f"{pad}        pending &= pending - 1u;\n"
            f"{visit}\n"
            f"{pad}    }}\n"
            f"{pad}}}"
        )


ACTIVE_WORDS = ("s_normal_words", "s_selected_words")


def active_words(capacity: int) -> tuple[Buffer, ...]:
    """The active enumeration's bitsets of a world of ``capacity`` rows, a bit a row."""
    return tuple(Buffer(name, "unsigned", (int(capacity) + 31) // 32) for name in ACTIVE_WORDS)


def active_selection(rows: RowStore, *, count: str, linked: bool, pad: str) -> str:
    """Whether the sweep selects rows at entry (``select_active``): a valid relaxation and, for point contacts, no
    linked normal (a world with patch rings keeps every row); ``linked`` selects a patch pair through its ring."""
    finite = "isfinite(omega) && omega >= 0.0f"
    if linked:
        return f"{pad}const bool select_active = {finite};"
    lines = [
        "bool linked = false;",
        f"for (int row = lane; row < {count}; row += {rows.lanes.width})",
        f"    if ({rows.kind('row')} == {ROW_CONTACT} && {rows.parent('row')} >= 0) linked = true;",
        f"const bool select_active = BALLOT(linked) == 0u && {finite};",
    ]
    return indent("\n".join(lines), pad)


def active_scan(
    rows: RowStore,
    op,
    *,
    count: str,
    seeded: bool,
    linked: bool,
    torsion: bool,
    spin: Callable[[str], str] | None = None,
    parallel: bool = True,
    pad: str,
) -> str:
    """The active enumeration's scan at a sweep's entry into the bitsets :data:`ACTIVE_WORDS`, one lane per row: a
    contact normal or joint limit holding impulse or violated (or not finite), every other non-friction row; a first
    tangent while its normal is selected or its pair (``spin``: its spin row too) holds impulse, a patch pair
    (``linked``) while any normal of its ring is. A row a sweep's earlier updates violate waits for the next sweep; spin
    rows (``torsion``) never. The velocity is zero at the first sweep unless ``seeded``.
    """
    held = f"{rows.peek('parent + 2')} != 0.0f"
    spun = ""
    if spin is not None:
        spun = f"const int spin = {spin('parent')};\n"
        held += f" || (spin >= 0 && {rows.peek('spin')} != 0.0f)"
    serial = dataclasses.replace(op, lanes=Lanes(1, "0"))
    # The velocity is zero at the first sweep unless a seed gave it the impulses' response.
    dot = serial.dot((("dot", "row", None),), {"row": "row"}, "", reduce=False)
    if not seeded:
        dot = "if (iter != 0) {\n" + indent(dot, "    ") + "\n}"
    if linked:
        tangent = (
            "const auto normal_selected = [&](int r) { return ((s_normal_words[r / 32] >> (r & 31)) & 1u) != 0u; };\n"
            f"{spun}selected = row == parent + 1 && ({rows.peek('row')} != 0.0f || {held}\n"
            "    || (parent >= 0 && (normal_selected(parent)\n"
            f"        || {rows.ring_any('parent', 'normal_selected')})));"
        )
    else:
        tangent = (
            f"{spun}selected = row == parent + 1 && (\n"
            "    ((s_normal_words[parent / 32] >> (parent & 31)) & 1u) != 0u\n"
            f"    || {rows.peek('row')} != 0.0f || {held});"
        )
    lane_zero, L = op.lanes.first, op.lanes.width
    # A word holds 32 rows' bits; a group of fewer lanes fills it L bits at a time, from its first lane.
    if L == 32:
        bit, fill = "lane", lambda words: f"{words}[first / 32] = mask;"
    else:
        bit = "((first & 31) + lane)"

        def fill(words: str) -> str:
            kept = f"((first & 31) != 0 ? {words}[first / 32] : 0u)"
            return f"{words}[first / 32] = {kept} | (mask << (first & 31));"

    select = f"!select_active || (kind != {ROW_CONTACT} && kind != {ROW_JOINT_LIMIT}) || {rows.peek('row')} != 0.0f"
    # Spin rows are their pair's (or a triple phase's): never selected.
    rowed = f"kind != {ROW_FRICTION} && kind != {ROW_TORSION}" if torsion else f"kind != {ROW_FRICTION}"
    tests = ""
    if parallel:
        # A tested row's residual reduced over the row's lanes, one tested row at a time, as a visit reduces its own.
        first_sweep = "" if seeded else "iter != 0 && "
        pdot = op.dot((("dot", "row", None),), {"row": "tested_row"}, "        ")
        own = "selected = residual < 0.0f || !isfinite(residual);"
        tests = f"""
    for (unsigned pending = BALLOT({first_sweep}tested); pending != 0u; pending &= pending - 1u) {{
        const int tested_row = first + FIRST(pending);
{pdot}
        const float residual = dot + {rows.rhs_of("tested_row")};
        if (row == tested_row) {own}
    }}"""
        dot = f"tested = {'true' if seeded else 'iter != 0'};\nconst float residual = {rows.rhs_of('row')};\n{own}"
    text = f"""for (int first = 0; first < {count}; first += {L}) {{
    const int row = first + lane;
    bool selected = false{", tested = false" if parallel else ""};
    if (row < {count}) {{
        const int kind = {rows.kind("row")};
        if ({rowed}) {{
            selected = {select};
            if (!selected && {rows.diag("row")} > 0.0f) {{
{"" if parallel else "                float dot = 0.0f;"}
{indent(dot, "                ")}
{"" if parallel else "                const float residual = dot + " + rows.rhs_of("row") + ";"}
{"" if parallel else "                selected = residual < 0.0f || !isfinite(residual);"}
            }}
        }}
    }}{tests}
    const unsigned mask = BALLOT(selected);
    {lane_zero(fill("s_normal_words"))}
}}
SYNC();
for (int first = 0; first < {count}; first += {L}) {{
    const int row = first + lane;
    bool selected = false;
    if (row < {count}) {{
        selected = !select_active || ((s_normal_words[first / 32] >> {bit}) & 1u) != 0u;
        if (select_active && {rows.kind("row")} == {ROW_FRICTION}) {{
            const int parent = {rows.parent("row")};
{indent(tangent, "            ")}
        }}
    }}
    const unsigned mask = BALLOT(selected);
    {lane_zero(fill("s_selected_words"))}
}}
SYNC();"""
    return indent(text, pad)


def active_violation(rows: RowStore, op, *, count: str, parallel: bool = True) -> tuple[str, str, str, str]:
    """The exit law on the rows an active sweep leaves unvisited (:func:`.solve_policy.sweep_exit`): whether a visit
    of some zero-impulse unilateral row would make a loud change (its violation times ``omega``, as the row's own
    update would), and the largest such change with its row's kind."""
    serial = dataclasses.replace(op, lanes=Lanes(1, "0"))
    # A visit would change the row's own velocity by its excess, at a zero impulse: velocity units on both sides.
    visit = Change("excess", bound(rows.rhs_of("row"), "fabsf(dot)", "0.0f", diagonal="1.0f"), "kind", "1.0f")
    if parallel:
        # A tested row's residual reduced over the row's lanes, one tested row at a time, as the scan's.
        pdot = op.dot((("dot", "row", None),), {"row": "tested_row"}, "        ")
        tested = visit.loud.replace(rows.rhs_of("row"), rows.rhs_of("tested_row"))
        code = f"""float sweep_violation = 0.0f;
int sweep_violation_kind = -1;
int sweep_violation_loud = 0;
for (int first = 0; first < {count}; first += {op.lanes.width}) {{
    const int row = first + lane;
    const int kind = row < {count} ? static_cast<int>({rows.kind("row")}) : -1;
    const bool tested = (kind == {ROW_CONTACT} || kind == {ROW_JOINT_LIMIT}) && {rows.peek("row")} == 0.0f && {rows.diag("row")} > 0.0f;
    for (unsigned pending = BALLOT(tested); pending != 0u; pending &= pending - 1u) {{
        const int tested_row = first + FIRST(pending);
{pdot}
        const float residual = dot + {rows.rhs_of("tested_row")};
        const float excess = isfinite(residual) ? omega * fmaxf(-residual, 0.0f) : __int_as_float(0x7f800000);
        if (row == tested_row) {{
            if (excess != 0.0f && ({tested})) sweep_violation_loud = 1;
            if (excess > sweep_violation) {{
                sweep_violation = excess;
                sweep_violation_kind = kind;
            }}
        }}
    }}
}}
ARGMAX(sweep_violation, sweep_violation_kind);
const bool sweep_violation_any = BALLOT(sweep_violation_loud != 0) != 0u;"""
        return code, "sweep_violation_any", "sweep_violation", "sweep_violation_kind"
    code = f"""float sweep_violation = 0.0f;
int sweep_violation_kind = -1;
int sweep_violation_loud = 0;
for (int first = 0; first < {count}; first += {op.lanes.width}) {{
    const int row = first + lane;
    const int kind = row < {count} ? static_cast<int>({rows.kind("row")}) : -1;
    if ((kind == {ROW_CONTACT} || kind == {ROW_JOINT_LIMIT}) && {rows.peek("row")} == 0.0f && {rows.diag("row")} > 0.0f) {{
        float dot = 0.0f;
{serial.dot((("dot", "row", None),), {"row": "row"}, "        ", reduce=False)}
        const float residual = dot + {rows.rhs_of("row")};
        const float excess = isfinite(residual) ? omega * fmaxf(-residual, 0.0f) : __int_as_float(0x7f800000);
        if (excess != 0.0f && ({visit.loud})) sweep_violation_loud = 1;
        if (excess > sweep_violation) {{
            sweep_violation = excess;
            sweep_violation_kind = kind;
        }}
    }}
}}
ARGMAX(sweep_violation, sweep_violation_kind);
const bool sweep_violation_any = BALLOT(sweep_violation_loud != 0) != 0u;"""
    return code, "sweep_violation_any", "sweep_violation", "sweep_violation_kind"


@dataclasses.dataclass(frozen=True)
class Pipelined:
    """A phase's rows ``[0, end)`` in slot order with what a row's visit reads first loaded a row ahead: ``prologue``
    loads row 0's before the loop, ``consume(row, indent)`` takes row ``row``'s and loads the next's (the free
    bodies' header words and ``Z`` entries, :func:`rows_block`)."""

    end: str
    prologue: Callable[[str], str]
    consume: Callable[[str, str], str]
    begin: str = "0"
    step: str = "++i"
    """The loop's step: the next slot, or the next row the visits read (``i = pipe_next``, :func:`_visit_pipeline`)."""

    def inner(self, pad: str) -> str:
        return pad + "    "

    def wrap(self, visit: str, pad: str, ready: str = "") -> str:
        """The loop of ``visit``; ``ready`` (native lines at ``pad``) after the first row's loads, before its visit."""
        return (
            f"{self.prologue(pad)}\n{ready}{pad}for (int i = {self.begin}; i < {self.end}; {self.step}) {{\n"
            f"{self.consume('i', pad + '    ')}\n{visit}\n{pad}}}"
        )


@dataclasses.dataclass(frozen=True)
class Levels:
    """A phase's units by level (the exact law, :class:`LevelLaw`): a level at a time, its units at once, a lane a unit
    (``place``), synchronized after each level. ``count`` is the world's levels, ``offsets(level)`` a level's first
    place (level ``count``'s: the end), ``unit`` what a visit declares of its unit. A warp strides by ``stride``."""

    count: str
    offsets: Callable[[str], str]
    unit: str = ""
    stride: int = 32

    def wrap(self, visit: str, pad: str) -> str:
        first, end = self.offsets("level"), self.offsets("level + 1")
        unit = "\n" + indent(self.unit, "        ") if self.unit else ""
        text = f"""const int levels = {self.count};
for (int level = 0; level < levels; ++level) {{
    const int level_end = {end};
    for (int place = {first} + lane; place < level_end; place += {self.stride}) {{{unit}"""
        return indent(text, pad) + f"\n{visit}\n{pad}    }}\n{pad}    SYNC();\n{pad}}}"


SEQUENTIAL, EXACT, SPLIT = "sequential", "exact", "split"


@dataclasses.dataclass(frozen=True)
class LevelLaw:
    """How a sweep steps a level's rows (rows on disjoint supports commute): ``SEQUENTIAL`` in order; ``EXACT`` at
    once, its units sharing no coordinate, each by its row law (:class:`Levels`: the colored units, K2's scalar
    contacts); ``SPLIT`` at once where they all couple (a hub), each scaled by its share of the coupling (Gershgorin,
    :func:`jacobi_scale`), with momentum and restart, at most ``budget`` sweeps (:func:`jacobi_sweeps`: the tiers)."""

    law: str = SEQUENTIAL
    budget: int = 0

    def __post_init__(self):
        if self.law not in (SEQUENTIAL, EXACT, SPLIT) or int(self.budget) < 0 or (self.budget and self.law != SPLIT):
            raise ValueError(f"a level law is {SEQUENTIAL}, {EXACT} or {SPLIT} (budgeted), got {self!r}")

    @classmethod
    def split(cls, budget: int) -> LevelLaw:
        return cls(SPLIT, int(budget))


ITERATION = "iter"
"""The sweep counter of :func:`level_loop`, as the exit law reads it (:func:`end_sweep`'s ``iteration``)."""


def level_loop(
    phases: Sequence[str],
    *,
    exit: str,
    iteration: str = ITERATION,
    budget: str = "iterations",
    resume: bool = False,
    pad: str = "    ",
) -> str:
    """The iteration frame of every sweep: per sweep, no change voted yet (``iteration_changed``), the schedule's
    phases in order, then the exit law (``exit``: :func:`end_sweep` at ``iteration``), which ends the loop once a sweep is quiet, or the ``budget``
    of sweeps. With ``resume`` the counter is the caller's and the loop takes it up where it stopped: a Jacobi law's
    epochs, each a run of sweeps of one metric (:func:`jacobi_sweeps`)."""
    body = "\n".join(text.rstrip("\n") for text in phases if text.strip())
    start = "" if resume else f"int {iteration} = 0"
    return (
        f"{pad}for ({start}; {iteration} < {budget}; ++{iteration}) {{\n"
        f"{pad}    int iteration_changed = 0;\n"
        f"{body}\n{exit.rstrip(chr(10))}\n{pad}}}"
    )


# ---------------------------------------------------------------------------------------------------------------------
# Row blocks: a row store, an operator and the row law, over a range of rows in slot order
# ---------------------------------------------------------------------------------------------------------------------


FRICTION_METRIC_FLOATS = 16
"""A friction contact's record, formed once a launch (:func:`friction_record_stage`, :func:`friction_metric_stage`,
:func:`.walk_rows.contact_record`): a triple's block's three eigenvalues and an unused value, then its eigenbasis's
nine entries row by row (:func:`.projection_laws.friction_ball_metric`), three floats of padding: four ``float4``.
Every sweep that caches the metric reads this layout, so the cached law is the visit's own arithmetic."""


def friction_metric(row: str, first: str = "", *, rows: int = 4) -> str:
    """The address of the friction metric of the contact whose normal is row ``row`` of the world's line (from
    ``first``, the class's first row in the line): ``friction_metric``'s slot ``row / rows`` of line ``line``. A
    triple holds four rows and a contact at least three (``rows``), so two never share a slot."""
    at = f"({first} + ({row}))" if first else f"({row})"
    return (
        f"(friction_metric.data + (static_cast<size_t>(line) * ({line_size('friction_metric')} / {FRICTION_METRIC_FLOATS})"
        f" + {at} / {rows})"
        f" * {FRICTION_METRIC_FLOATS})"
    )


def friction_metric_stage(
    kind: Callable[[str], str],
    parent: Callable[[str], str],
    spin: Callable[[str], str],
    *,
    end: str,
    record: Callable[[str], str],
    pad: str,
) -> str:
    """Before the sweeps, mark the metric of every friction triple (a contact with a spin row ``spin(normal)``) of a
    class's rows ``[0, end)`` unformed at ``record(parent)``, a lane a row, its rows' ``kind`` and ``parent`` the
    store's: the triple's first loaded visit forms it (:func:`cached_triple_law`). The sparse diagonal's;
    the general sweep forms its contacts' records whole (:func:`friction_record_stage`)."""
    lines = [
        "const int row = first + LANE;",
        f"if (row < {end} && {kind('row')} == {ROW_FRICTION}) {{",
        f"    const int parent = {parent('row')};",
        f"    if (row == parent + 1 && {spin('parent')} >= 0) {record('parent')}[0] = -1.0f;",
        "}",
    ]
    text = f"for (int first = 0; first < {end}; first += STRIDE) " + _block(lines, "")
    return indent(text + "\nSYNC();", pad)


def friction_record_stage(
    rows: RowStore,
    op,
    *,
    end: str,
    record: Callable[[str], str],
    declare: str = "",
    units: tuple[str, str, str] | None = None,
    block: bool = False,
    spread: bool = False,
    rings: bool = False,
    form: bool = True,
    pad: str,
) -> str:
    """Before the sweeps, form the record of every friction contact of a class's rows ``[0, end)`` at
    ``record(normal)``, a lane a contact (as K1's writer forms its records, a lane a unit): its Gram couplings summed
    over its support in entry order, then the pair metric (with ``W_nt1, W_nt2, W_t1t2``), or a triple's ball metric,
    eigenvalues then eigenbasis (:mod:`.projection_laws`); the visits reduce velocity terms alone
    (:func:`formed_friction_laws`). ``declare`` declares what the operator's coordinates read. The colored mapping's
    ``units`` (their count, the ``int4`` of the unit at place ``{}``: its normal row and rows first, and the stride of
    a record's floats) form theirs a thread a unit at ``record(place)``, slot-major, a triple's whenever it has a spin
    row, with ``W_nt1, W_nt2, W_ns`` last: a unit moves its rows' terms by its normal's change (:class:`UnitZ`).
    A ``block``'s threads (a world a block) form a contact each, else the world's lanes; with ``spread`` (a ``block``'s,
    or the ``units``') the world's group of blocks (:func:`.sweep_routes.worlds`' ranks, ``rank`` of ``group``) form
    them, each block a share, a contact a thread. With ``rings`` (a grouped world's split records) a contact also
    writes its patch ring's words where its ring takes one visit (:func:`ring_words`); without ``form`` (the one writer
    formed the records, :func:`.walk_rows.store_contact_record`) only those."""
    if rings and units:
        raise ValueError("a patch ring's words are the dense rows' records'")
    kind, parent = rows.scan()
    serial = dataclasses.replace(op, lanes=Lanes(1, "0"))
    sums = (
        ("gram_n1", "normal", "tangent"),
        ("gram_n2", "normal", "sibling"),
        ("unit_cross", "tangent", "sibling"),
        ("spin_cross", "tangent", "spin"),
        ("spin_cross_sibling", "sibling", "spin"),
        *((("gram_n3", "normal", "spin"),) if units else ()),
    )
    names = {name: name for name in ("normal", "tangent", "sibling", "spin")}
    diag = rows.diagonal("").value
    at = (lambda k: f"stored[({k}) * {units[2]}]") if units else (lambda k: f"stored[{k}]")
    if not form and (units or not rings):
        raise ValueError("a record stage that forms no record keeps the patch rings' words")
    formation = [
        # A contact without a spin row reads its tangent in its place: every operand a row of the contact.
        "const int spin = spun >= 0 ? spun : tangent;",
        declare,
        serial.dot(sums, names, "", exists={"spin": "spun >= 0"}),
        f"float* const stored = {record('place' if units else 'normal')};",
        f"const float mu = {rows.mu('tangent')}, mu_t = spun >= 0 ? {rows.mu('spin')} : 0.0f;",
        # A unit's triple law reads a ball metric whenever its contact has a spin row (the cone law takes a zero spin
        # coefficient); the visits' formed law takes the pair's metric there.
        f"const bool ball = {'spun >= 0' if units else 'mu_t > 0.0f'};",
        "const auto formed = RecordLaw::friction_record(wp::vec3(gram_n1, gram_n2, unit_cross),",
        f"    wp::vec3(spin_cross, spin_cross_sibling, 0.0f), wp::vec3({diag('tangent')}, {diag('sibling')}, {diag('spin')}),",
        "    mu, mu_t, ball);",
        # The floats the readers read: a pair's couplings and metric, a triple's values and basis.
        f"for (int f = 0; f < 3; ++f) {at('f')} = formed.v0[f];",
        f"for (int f = 0; f < 4; ++f) {at('4 + f')} = formed.v1[f];",
        "if (ball) {",
        f"    for (int f = 0; f < 4; ++f) {at('8 + f')} = formed.v2[f];",
        f"    {at(12)} = formed.v3[0];",
        "}",
        f"{at(13)} = gram_n1; {at(14)} = gram_n2; {at(15)} = gram_n3;" if units else "",
    ]
    lines = [
        f"const int tangent = head, normal = head - 1, sibling = head + 1, spun = {rows.spin_of('normal', end)};",
        *(formation if form else ()),
        ring_words(rows, serial) if rings else "",
    ]
    contact = indent("\n".join(line for line in lines if line), "    ")
    if units:
        count, unit, _ = units
        head = [
            "const int place = first + (int)threadIdx.x;",
            f"const int4 unit = place < {count} ? {unit.format('place')} : make_int4(0, 0, 0, 0);",
            "if ((unit.y & 7) >= 3) {",
            "    const int head = unit.x + 1;",
            contact,
            "}",
        ]
        start, step = ("rank * (int)blockDim.x", "group * (int)blockDim.x") if spread else ("0", "(int)blockDim.x")
        text = f"for (int first = {start}; first < {count}; first += {step}) " + _block(head, "")
        return indent(f"{text}\n__syncthreads();", pad)
    if spread and not block:
        raise ValueError("a world's group of blocks forms its records a thread a contact: a block's form")
    thread, stride, sync = (
        ("(int)threadIdx.x", "(int)blockDim.x", "__syncthreads();") if block else ("LANE", "STRIDE", "SYNC();")
    )
    start = "rank * (int)blockDim.x" if spread else "0"
    if spread:
        stride = "group * (int)blockDim.x"
    head = [
        f"const int head = first + {thread};",
        *(["bool ring_here = false;", "int ring_first_here = 0, ring_k_here = 0;"] if rings else []),
        f"if (head < {end} && {kind('head')} == {ROW_FRICTION} && ({parent('head')}) + 1 == head) {{",
        contact,
        "}",
        *([ring_couplings(rows, serial)] if rings else []),
    ]
    text = f"for (int first = {start}; first < {end}; first += {stride}) " + _block(head, "")
    return indent(f"{text}\n{sync}", pad)


def ring_words(rows: WorldRows, op) -> str:
    """A friction contact's patch ring (:meth:`WorldRows.ring_word`), at the records stage's contact (its rows
    ``normal``, ``tangent`` and ``spun``, :func:`friction_record_stage`): where the ring's normals sit right before its
    first tangent, the anchor (the contact's normal) last, each normal's parent the next and the anchor's the first, of
    one support, at most :data:`RING_NORMALS` of them, and it is no contact unit (one normal without a spin row), its
    size on its first normal, and the lane's ring for :func:`ring_couplings` (``ring_here``), once a collision pass:
    the writer zeroes the words at the pass's first step that writes the world's rows and keeps them at its later
    steps (:func:`.response_builds_rows.record_writers`), whose rows keep their slots and their rings, so a ring whose
    first normal holds its size holds its pass's words. The couplings only correct later normals' terms inside one
    visit, which starts from fresh terms: the iteration's fixed point is the fresh couplings'. Its visit:
    :func:`ring_visit`."""
    same = " && ".join(f"{a} == {b}" for a, b in zip(op.key("row"), op.key("normal"), strict=True))
    lines = [
        "{",
        f"    const int ring_next = {rows.parent('normal')};",
        "    const bool ring_lone = ring_next < 0 || ring_next == normal;",
        "    const int ring_first = ring_lone ? normal : ring_next, ring_k = normal - ring_first + 1;",
        f"    bool ring = ring_lone ? spun >= 0 : ring_first < normal && ring_k <= {RING_NORMALS};",
        # A ring whose first normal holds its size holds its words from its collision pass's first step that wrote it.
        f"    if (ring && {rows.ring_word('ring_first', '0')} == ring_k) ring = false;",
        f"    for (int row = ring_first; ring && row < normal; ++row) ring = {rows.parent('row')} == row + 1 && {same};",
        "    if (ring) {",
        f"        {rows.ring_word('ring_first', '0')} = ring_k;",
        "        ring_here = ring_k > 1; ring_first_here = ring_first; ring_k_here = ring_k;",
        "    }",
        "}",
    ]
    return "\n".join(lines)


def ring_couplings(rows: WorldRows, op) -> str:
    """The couplings ``Z_a . Z_b`` of every patch ring the warp's lanes found (:func:`ring_words`), a ring at a time,
    its lanes over its pairs: pair ``p = a(a-1)/2 + b`` on lane ``p`` (at most ten), its dot summed over the ring's
    support in entry order (``op``'s, one thread), as the record's Gram sums are, at slot :func:`ring_slot`. A warp
    waits for one pair's dot a ring, not for its slowest lane's ten."""
    coupling = op.dot((("ring_coupling", "ring_a", "ring_b"),), {"ring_a": "ring_a", "ring_b": "ring_b"}, " " * 12)
    lines = [
        "{",
        "    unsigned ring_found = __ballot_sync(0xffffffffu, ring_here);",
        "    const int ring_lane = (int)(threadIdx.x & 31);",
        "    while (ring_found) {",
        "        const int ring_src = __ffs(ring_found) - 1;",
        "        ring_found &= ring_found - 1;",
        "        const int ring_first = __shfl_sync(0xffffffffu, ring_first_here, ring_src);",
        "        const int ring_k = __shfl_sync(0xffffffffu, ring_k_here, ring_src);",
        "        if (ring_lane < ring_k * (ring_k - 1) / 2) {",
        "            int a = 1;",
        "            while ((a + 1) * a / 2 <= ring_lane) ++a;",
        "            const int b = ring_lane - a * (a - 1) / 2;",
        "            const int ring_a = ring_first + a, ring_b = ring_first + b;",
        coupling,
        f"            {rows.ring_word('ring_first', ring_slot('a', 'b'))} = __float_as_int(ring_coupling);",
        "        }",
        "    }",
        "}",
    ]
    return "\n".join(lines)


def formed_friction_laws(name: str, pad: str) -> str:
    """Declare ``name``, the friction triple's law, and ``{name}_PAIR``, the pair's, on the contact's record as the
    visit loaded it (:data:`FORMED_RECORD`): the pair metric's law for a pair or a zero spin coefficient, the ball
    metric's for a triple, each the visit's own arithmetic (:func:`.projection_laws.friction_ball`)."""
    pair = "ProjectionLaw::friction_pair_from_metric(metric.x, metric.y, wp::vec2(metric.z, metric.w),"
    lines = [
        f"const auto {name}_PAIR = [&](const float4& metric, float, float, float, wp::vec2 residual, wp::vec2 old,",
        f"{' ' * (len(name) + 23)}float radius, float relaxation) -> wp::vec2 {{",
        f"    return {pair} residual, old, radius, relaxation);",
        "};",
        f"const auto {name} = [&](const float4& values, const float4& metric, const float4& b1, const float4& b2,",
        f"{' ' * (len(name) + 18)}wp::vec3 residual, wp::vec3 old, float mu, float mu_t, float load,",
        f"{' ' * (len(name) + 18)}float relaxation) -> wp::vec3 {{",
        "    if (mu_t <= 0.0f) {",
        "        wp::vec3 pair(0.0f);",
        "        if (load > 0.0f) {",
        f"            const wp::vec2 tangents = {pair}",
        "                wp::vec2(residual[0], residual[1]), wp::vec2(old[0], old[1]), mu * load, relaxation);",
        "            pair = wp::vec3(tangents[0], tangents[1], 0.0f);",
        "        }",
        "        return ConeLaw::ball(pair, mu, mu_t, load);",
        "    }",
        "    return ConeLaw::friction_triple_from_metric(wp::vec3(values.x, values.y, values.z),",
        "        wp::mat33(metric.x, metric.y, metric.z, metric.w, b1.x, b1.y, b1.z, b1.w, b2.x), residual, old, mu,",
        "        mu_t, load, relaxation);",
        "};",
    ]
    return "\n".join(pad + line for line in lines)


def _block(lines: list[str], pad: str) -> str:
    """``lines`` as a braced block whose closing brace sits at ``pad``."""
    return "{\n" + indent("\n".join(lines), pad + "    ") + f"\n{pad}}}"


def _record_load(rows: WorldRows, op, row: str, indent: str) -> str:
    """Load row ``row``'s record into the row loop's pipeline registers (``pre_a``, ``pre_b``), and where the operator
    keeps the visited row's entries in registers, this lane's entry of its ``Z`` (``pre_z``)."""
    text = rows.load_record(tuple(f"pre_{name[-1]}" for name in rows.registers), row, indent)
    if op.registers:
        text += f"\n{indent}if ({op.lanes.lane} < {op.width}) pre_z = {op.element(row, op.lanes.lane)};"
    return text


def _record_consume(rows: WorldRows, op, row: str, end: str, indent: str) -> str:
    """Take row ``row``'s record (``rec_a``, ``rec_b``) and entry (``cur_z``) from the pipeline and load row
    ``row + 1``'s (before ``end``); a free row's header word decodes into its sides' coordinates and its fields
    (:func:`.row_metadata.unpack_mf_header`)."""
    lines = [f"{indent}const int4 {name} = pre_{name[-1]};" for name in rows.registers]
    if op.registers:
        lines.append(f"{indent}float cur_z = pre_z;")
    lines += [
        f"{indent}if ({row} + 1 < {end}) {{",
        _record_load(rows, op, f"{row} + 1", indent + "    "),
        f"{indent}}}",
    ]
    if rows.free:
        lines.append(rows.unpack_header(indent))
    return "\n".join(lines)


def _record_pipeline(rows: WorldRows, op, end: str, begin: str = "0") -> Pipelined:
    """A record store's rows ``[begin, end)`` in slot order, each row's record loaded a row ahead."""
    z = "float pre_z = 0.0f;\n{pad}" if op.registers else ""
    return Pipelined(
        end,
        lambda pad: (
            f"{pad}int4 {', '.join(f'pre_{name[-1]}' for name in rows.registers)};\n{pad}{z.format(pad=pad)}"
            f"if ({end} > {begin}) {{\n{_record_load(rows, op, begin, pad + '    ')}\n{pad}}}"
        ),
        lambda row, pad: _record_consume(rows, op, row, end, pad),
        begin,
    )


HELD = ("held_parent", "held_row", "held_sib", "held_spin")
"""The impulses a dense row's visit reads, loaded while the row before it is visited (:func:`_visit_pipeline`): those
of rows ``i - 1`` (a first tangent's normal, its patch ring's first), ``i``, ``i + 1`` and ``i + 2`` (a first tangent's
second tangent, for its zero pair's test, and spin row)."""


def _visit_load(rows: WorldRows, row: str, begin: str, end: str, torsion: bool, indent: str) -> str:
    """Load what row ``row``'s visit reads first into the pipeline's registers: its record (``pre_a``, ``pre_b``), the
    impulses of :data:`HELD` that lie in ``[begin, end)`` (``pre_held_*``), and under ``torsion`` the kind word of row
    ``row + 2``, a first tangent's spin row if it has one (``pre_probe``)."""
    lines = [rows.load_record(tuple(f"pre_{name[-1]}" for name in rows.registers), row, indent)]
    rows_held = (
        (f"({row}) - 1", f"({row}) > ({begin})"),
        (row, ""),
        (f"({row}) + 1", f"({row}) + 1 < ({end})"),
        (f"({row}) + 2", f"({row}) + 2 < ({end})"),
    )
    for name, (at, inside) in zip(HELD, rows_held, strict=True):
        value = rows.peek(at)
        lines.append(f"{indent}pre_{name} = {f'{inside} ? {value} : 0.0f' if inside else value};")
    if torsion:
        lines.append(f"{indent}pre_probe = ({row}) + 2 < ({end}) ? {rows.word(f'({row}) + 2', 3)} : 0;")
    return "\n".join(lines)


def _visit_pipeline(rows: WorldRows, end: str, begin: str, torsion: bool) -> Pipelined:
    """A dense class's rows ``[begin, end)`` in slot order, stepping from row to row the visits read (a first
    tangent's second tangent and spin row are its visit's), each row's record and the impulses its visit reads
    (:func:`_visit_load`) loaded while the row before it is visited.

    A row's visit stores only its own impulses (its pair's and spin row's with a first tangent), all before the next
    row, so the loaded impulses are those a load at the next row's visit reads, but one: the next row's normal
    ``i - 1`` (its patch ring's first) when it is the row just visited, which the visit's store sets
    (:func:`row_step`). The visits read the same values in the same order: a move."""

    def consume(row: str, indent: str) -> str:
        lines = [f"{indent}const int4 {name} = pre_{name[-1]};" for name in rows.registers]
        lines += [f"{indent}const float {name} = pre_{name};" for name in HELD]
        spin = ""
        if torsion:
            lines.append(f"{indent}const int held_probe = pre_probe;")
            spin = f" + ({row} + 2 < ({end}) && (held_probe & 0xFFFF) == {ROW_TORSION} ? 1 : 0)"
        kind, parent = rows.kind(row), rows.parent(row, enclosed=True)
        # A contact unit at the row reads its three rows' impulses where the loop holds them (unit_visit).
        held = "k == 0 ? held_row : (k == 1 ? held_sib : held_spin)"
        lines.append(f"{indent}const auto UNIT_IMPULSE = [&](const int k) {{ return {held}; }};")
        lines += [
            f"{indent}pipe_next = {kind} == {ROW_FRICTION} && {row} == {parent} + 1 ? {row} + 2{spin} : {row} + 1;",
            f"{indent}if (pipe_next < {end}) {{",
            _visit_load(rows, "pipe_next", begin, end, torsion, indent + "    "),
            f"{indent}}}",
        ]
        return "\n".join(lines)

    def prologue(pad: str) -> str:
        held = ", ".join(f"pre_{name} = 0.0f" for name in HELD)
        probe = f"{pad}int pre_probe = 0;\n" if torsion else ""
        # A contact unit consumes its pair (unit_visit): the loop steps past it, the row after it loaded instead.
        taken = (
            f"{pad}const auto UNIT_TAKEN = [&](const int next) {{\n{pad}    pipe_next = next;\n"
            f"{pad}    if (next < {end}) {{\n{_visit_load(rows, 'next', begin, end, torsion, pad + '        ')}\n"
            f"{pad}    }}\n{pad}}};\n"
        )
        return (
            f"{pad}int4 {', '.join(f'pre_{name[-1]}' for name in rows.registers)};\n{pad}float {held};\n{probe}"
            f"{pad}int pipe_next = {begin};\n{taken}"
            f"{pad}if ({end} > {begin}) {{\n{_visit_load(rows, begin, begin, end, torsion, pad + '    ')}\n{pad}}}"
        )

    return Pipelined(end, prologue, consume, begin, step="i = pipe_next")


def row_step(
    rows: RowStore,
    op,
    laws: RowLaws,
    *,
    end: str,
    kind: int | None = None,
    parent: str | None = None,
    admission: str = "",
    held: bool = False,
    triple_phase: bool = False,
    metric: str | None = None,
    formed: Callable[[str], str] | None = None,
    reach: str | None = None,
    pipelined: bool = False,
    block: bool = False,
    ring: bool = False,
    pad: str = "            ",
) -> str:
    """Row ``i``'s step in a row loop over a store's rows ``[0, end)``: its kind read from the store, the schedule's
    skips, then the shared visit (:func:`row_visit`): admission, residual and row law, in the store's context
    (:meth:`RowContext.of`: who owns a row's stores is the store's). Every row loop of the sparse, matrix-free
    and sparse-diagonal sweeps runs this text; its data choices are all that differ:

    - ``held``: the row's and its pair's impulses are read at admission into registers (``row_impulse``,
      ``pair_impulse``) and the law reads them there (the sparse sweep's rows);
    - the store's reciprocal: a store that keeps the diagonals' reciprocals steps by multiplying, otherwise by
      dividing (:meth:`RowStore.diagonal`): a rounding difference kept as data;
    - ``triple_phase``: a friction triple's rows are solved in a phase of their own after the loop
      (:func:`triple_phase`; the store restaged its pair as spin rows, :attr:`StagedRows.triples`, or ``admission``
      skips it), and the loop's visit carries none of the triple's code; otherwise a spin row is solved with its
      friction pair in the loop (the store's :meth:`RowStore.spin_of`), its laws ``metric``'s and ``formed``'s
      (:func:`friction_laws`);
    - a row known where the step is emitted (``kind``, and a friction row's ``parent``) replaces its metadata, so the
      step compiles to that kind's law: a known kind is no spin row, and one other than friction admits no pair (the
      sparse-diagonal sweep's chains);
    - ``pipelined``: the loop loaded the row's impulses, its patch ring's first and its spin row's kind while the row
      before it was visited (:func:`_visit_pipeline`, :data:`HELD`); a store of the row before the next one's (its
      normal) sets that row's loaded impulse;
    - ``block``: a first tangent's visit (``kind`` friction) reads its block's impulses, its row's, its pair's second
      tangent's and its spin row's, at its admission, ahead of its ring's walk, where its zero pair's test and law
      read them as the pipelined visit's (``held_row``, ``held_sib``, ``held_spin``), and steps its run past the block
      (``visit_next``: the plain run, :func:`_plain_run`);
    - ``ring``: a first tangent's step may follow its patch ring's visit (:func:`ring_visit`), whose pooled load and
      entries it then reads (:func:`ring_step`).

    A spin row is skipped first (solved with its pair, here or in the triple phase), then ``admission``, the
    schedule's own skips; with ``reach`` (the live order's bound of the
    velocity, :class:`LiveOrder`) every apply grows the bound (:func:`idle_growth`).
    """
    ctx = RowContext.of(
        rows,
        op,
        end=end,
        metric=metric,
        formed=formed,
        friction=kind in (None, ROW_FRICTION),
        reach=reach,
        **({"root": rows.idle_root} if reach is not None and rows.record else {}),
    )
    if pipelined:
        # The pair's second tangent is read where its law reads it: held from the row before, the compiler contracts
        # the law's products otherwise (a rounding change), while the zero pair's test reads the held one.
        loaded = {"i": "held_row", "i + 1": "held_sib", "spin": "held_spin"}

        def store(row: str, value: str) -> str:
            return f"{{ {rows.store(row, value)} if (({row}) == pipe_next - 1) pre_held_parent = {value}; }}"

        # A visited first tangent's normal is row i - 1, and its spin row, if any, row i + 2.
        ctx = dataclasses.replace(
            ctx,
            load=lambda row: loaded.get(row) or rows.load(row),
            store=store,
            ring_load=lambda parent, load=None: rows.ring_load(parent, load or "held_parent"),
            spin_row=lambda parent: f"(i + 2 < ({end}) && (held_probe & 0xFFFF) == {ROW_TORSION} ? i + 2 : -1)",
        )
    hold = {}
    if block:
        if kind != ROW_FRICTION or pipelined or held:
            raise ValueError("a first tangent's visit of a plain run holds its block's impulses")
        loaded = {"i": "held_row", "i + 1": "held_sib", "spin": "held_spin"}
        ctx = dataclasses.replace(ctx, load=lambda row: loaded.get(row) or rows.load(row))
        spin = f"spin >= 0 ? {rows.load('spin')} : 0.0f" if laws.torsion else "0.0f"
        after = "(spin >= 0 ? spin : parent + 2) + 1" if laws.torsion else "parent + 3"
        hold = {
            "hold": f"visit_next = {after};\n"
            f"const float held_row = {rows.load('i')}, held_sib = {rows.load('i + 1')}, held_spin = {spin};"
        }
    if ring:
        if not block:
            raise ValueError("a patch ring's visit flows into its first tangent's step in a plain run")
        ctx = ring_step(rows, op, ctx)
    if held:
        registers = {"i": "row_impulse", "sib": "pair_impulse"}
        ctx = dataclasses.replace(ctx, load=lambda row: registers.get(row) or rows.load(row))
        hold = {"hold": "const float row_impulse = " + rows.load("i") + ";\nfloat pair_impulse = 0.0f;"}
    head = [
        f"int row_type = {rows.kind('i') if kind is None else kind};",
        # A spin row is solved with its friction pair (torsion).
        f"if (row_type == {ROW_TORSION}) continue;" if laws.torsion and kind is None else "",
        admission,
    ]
    visit = row_visit(
        ctx,
        dataclasses.replace(laws, torsion=False) if triple_phase else laws,
        parent=rows.parent("i") if parent is None else parent,
        check="denom",
        declare=f"float denom = {rows.diag('i')};",
        keep_next="pair_impulse" if held else None,
        pad=pad,
        **hold,
    )
    return indent("\n".join(line for line in head if line), pad) + "\n" + visit


def _unit_hooks(rows: WorldRows) -> str:
    """A row loop's hooks for its contact units (:func:`unit_visit`) where it loads nothing ahead: the row after a
    consumed pair is the loop's own next, and a unit's impulses load at the unit."""
    impulse = rows.load("i + k")
    return f"const auto UNIT_TAKEN = [](int) {{}}; const auto UNIT_IMPULSE = [&](const int k) {{ return {impulse}; }};"


def rows_block(
    rows: WorldRows,
    op,
    laws: RowLaws,
    *,
    admission: str = "",
    end: str | None = None,
    metric: str | None = None,
    formed: Callable[[str], str] | None = None,
    selected: bool = False,
    unit: str = "",
    triple_phase: bool = False,
    live: tuple[Velocity, str] | None = None,
    begin: str = "0",
    ready: str = "",
    kinds: tuple[int, ...] = (),
    pad: str = "        ",
) -> str:
    """The Gauss-Seidel loop over a world's rows of one class ``[begin, end)`` in slot order (:class:`WorldRows`): the
    dense rows on packed rows (:class:`.response_operator.SparseFactor`, to ``m_dense``), each by the row step
    (:func:`row_step`), the free bodies' on their ``Z`` (:func:`.sweep_routes.free_body_rows`, to
    ``mf_contact_end``). Where the rows' records stream, the loop is software-pipelined (:attr:`WorldRows.pipelined`):
    each row's record (and, for the free bodies' operator, this lane's entry of its ``Z``) loads a row ahead
    (``pre_a``, ``pre_b``, ``pre_z``), and the visit takes them as ``rec_a``, ``rec_b`` and ``cur_z``.

    ``admission`` holds the block's own skips, run after the row's kind is read. A dense friction pair's second
    tangent shares its first tangent's entries: the first tangent's residual reduces the pair's terms with its own
    (:func:`row_sums`). A free row's impulses need no barrier around their stores: every lane stores
    the value it computed (or, streamed, the first lane stores and every read takes the first lane's value), so a lane
    only ever reads its own stores.

    ``metric`` and ``formed`` are the friction laws' (:func:`friction_laws`). ``selected``: the active enumeration's rows
    (:class:`SelectedRows`), each record loaded at its visit; ``unit``: a contact unit's visit (:func:`unit_visit`);
    ``triple_phase``: the dense rows' friction triples are a phase's (:func:`row_step`). ``live`` (the velocity the
    rows read, its coordinates' count and the kinds ``admission`` passes): the dense rows step to the rows that can act
    (:class:`LiveOrder`), on a
    bound of the velocity formed at the loop's start (:func:`idle_reach`) and grown at each of its applies, which are
    the only ones inside it. ``ready``: what a run of dense rows whose records stream waits for before its first visit,
    once a pipelined run's first row's operands are loading (native lines at the loop's indent; a grouped run's trees,
    :func:`.sweep_routes.group_rows`). ``kinds``: the row kinds the rows hold, where the data bounds them (a grouped
    world's groups hold its contact rows), each visited by its own kind's step (:func:`_plain_run`); empty: any kind.
    """
    inner = pad + "    "
    laws = laws.visiting(rows.free)
    if end is None:
        end = "mf_contact_end" if rows.free else "m_dense"
    if (selected or unit) and rows.free:
        raise ValueError("the active enumeration and the contact unit visit the dense rows")
    step = {"end": end, "admission": admission, "metric": metric, "formed": formed, "triple_phase": triple_phase}
    if live is not None and (selected or unit or rows.free or not rows.owned):
        raise ValueError("the live order bounds a dense loop whose own row applies are the only ones inside it")
    if begin != "0" and (live is not None or selected or rows.free):
        raise ValueError("a run of rows from a row past the first is a dense loop in slot order")
    if ready and (live is not None or selected or rows.free or not rows.record):
        raise ValueError("a run waits before its first visit: a run of dense rows whose records stream")
    if live is not None:
        order = LiveOrder(end, rows, "idle_reach", laws.torsion)
        visit = row_step(rows, op, laws, **step, reach="idle_reach", pad=order.inner(pad + "    "))
        bound = idle_reach("idle_reach", live[0], live[1], rows.lanes, pad + "    ")
        return f"{pad}{{\n{bound}\n{order.wrap(visit, pad + '    ')}\n{pad}}}"
    if selected:
        order = SelectedRows(end)
        inner = order.inner(pad)
        visit = row_step(rows, op, laws, **step, pad=inner)
        visit = f"{indent(unit, inner)}\n{visit}" if unit else visit
        visit = f"{inner}{_unit_hooks(rows)}\n{visit}" if unit else visit
        return order.wrap(indent(rows.visit("i"), inner) + "\n" + visit if rows.record else visit, pad)
    if not rows.free and not rows.pipelined:
        return _plain_run(rows, op, laws, step, unit=unit, kinds=kinds, begin=begin, ready=ready, pad=pad)
    if kinds:
        raise ValueError("a loop visits its rows by their kinds in plain slot order (WorldRows.pipelined)")
    if not rows.free:
        visit = row_step(rows, op, laws, **step, pipelined=rows.record, pad=inner)
        visit = f"{indent(unit, inner)}\n{visit}" if unit else visit
        if rows.record:
            pipeline = _visit_pipeline(rows, end, begin, laws.torsion)
            return f"{pad}{{\n{pipeline.wrap(visit, pad, indent(ready, pad))}\n{pad}}}"
        visit = f"{inner}{_unit_hooks(rows)}\n{visit}" if unit else visit
        return SlotOrder(end, begin).wrap(visit, pad)
    ctx = RowContext(
        row="i",
        kind="mf_rt",
        operator=op,
        diagonal=rows.diagonal("mf_diag"),
        load=rows.load,
        store=rows.store,
        rhs=rows.rhs_of,
        mu=rows.mu,
        weight=rows.weight,
        parent="parent",
        ring_load=rows.ring_load,
        lanes=rows.lanes,
        eps=rows.eps,
        spin_row=lambda contact: rows.spin_of(contact, end),
        contact_kinds=(ROW_CONTACT,),
        owned=False,
        **friction_laws(metric, formed),
    )
    body = [
        # A spin row is solved with its friction pair (torsion).
        f"{inner}if (mf_rt == {ROW_TORSION}) continue;" if laws.torsion else "",
        indent(admission, inner) if admission else "",
        row_visit(ctx, laws, parent=rows.visited_parent(), check="mf_diag", declare="", pad=inner),
    ]
    return f"{pad}{{\n{_record_pipeline(rows, op, end).wrap(chr(10).join(line for line in body if line), pad)}\n{pad}}}"


def _plain_run(
    rows: WorldRows,
    op,
    laws: RowLaws,
    step: dict,
    *,
    unit: str,
    kinds: tuple[int, ...],
    begin: str,
    ready: str,
    pad: str,
) -> str:
    """A run of a class's dense rows ``[begin, end)`` in plain slot order (:attr:`WorldRows.pipelined` false), its rows
    of the ``kinds`` the data bounds them to: each visit loads its own record and is its row's kind's step
    (:func:`row_step` of a known kind: a contact normal's or a topology row's law, a friction pair's or triple's at its
    first tangent, whose block's impulses it reads first; a spin row is its pair's), and the run steps past the rows a
    visit takes (a contact unit's pair, ``UNIT_TAKEN``; a first tangent's block, :func:`row_step`'s ``block``). A run
    that carries its velocity (:attr:`.response_operator.Velocity.carried`) reads each visit's support once at its top
    (:meth:`.response_operator.SparseFactor.visit_support`), its carried velocity empty at the start. ``ready`` is
    waited for before the first visit. Each visit reads and writes what the row-by-row step does, in the same order: a
    move."""
    if not kinds:
        raise ValueError("a plain run visits its rows by their kinds")
    inner = pad + "    "
    top = [rows.visit("i").rstrip("\n")] if rows.record else []
    top.append("visit_next = i + 1;")
    if op.carries:
        top.append(op.visit_support("i", ""))
    if unit:
        impulse = rows.load("i + k")
        top.append(
            "const auto UNIT_TAKEN = [&](const int row) { visit_next = row; }; "
            f"const auto UNIT_IMPULSE = [&](const int k) {{ return {impulse}; }};"
        )
    # A windowed run of split records visits a patch ring at once where the records stage named it (ring_visit).
    ring = rows.window and rows.split and op.carries and ROW_CONTACT in kinds and ROW_FRICTION in kinds
    first_tangent = {"parent": rows.parent("i"), "block": True, "ring": ring}
    steps = {
        k: row_step(rows, op, laws, **step, kind=k, **(first_tangent if k == ROW_FRICTION else {}), pad=inner + "    ")
        for k in kinds
        if k != ROW_TORSION
    }
    branches = " else ".join(f"if (row_kind == {k}) {{\n{text}\n{inner}}}" for k, text in steps.items())
    visit = f"{inner}const int row_kind = {rows.kind('i')};\n{inner}{branches}"
    if unit and ring:
        # A patch ring's visit flows straight into its first tangent's step, past the unit's tests.
        unit = f"if (!ring_flow) {{\n{indent(unit, '    ')}\n}}"
    visit = f"{indent(unit, inner)}\n{visit}" if unit else visit
    visit = f"{ring_visit(rows, op, laws, end=step['end'], pad=inner)}\n{visit}" if ring else visit
    body = indent("\n".join(top), inner) + "\n" + visit
    carry = f"{op.carry_state(pad)}\n" if op.carries else ""
    end = step["end"]
    loop = f"{pad}for (int i = {begin}, visit_next = {begin}; i < {end}; i = visit_next) {{\n{body}\n{pad}}}"
    return f"{pad}{{\n{carry}{indent(ready, pad)}{loop}\n{pad}}}"


def triple_phase(
    rows: RowStore,
    op,
    laws: RowLaws,
    *,
    count: str,
    record: str,
    law: str,
    heads: Callable[[str], str],
    pool: str = "",
    guard: str = "",
    pad: str,
) -> str:
    """The friction triples after a sweep's rows (contact torsion, the row loop skipping a triple's rows): each
    contact's pair and spin row on their elliptic cone (:func:`.projection_laws.friction_triple`), which sees its patch
    ring's normals of this sweep. The lanes find the triples' normals together, a lane a row of ``[0, count)``
    (``heads(row)``, as the store marks a triple's normal), and visit them in row order; ``guard`` skips the phase
    where the world holds none.

    ``record`` loads what the law reads, first and off the chain; ``pool`` turns the normal's impulse ``pooled`` into
    its patch ring's (by default the ring's walk), and a zero cone with no carried impulse is skipped before one
    reduction of the three rows' velocity terms on their shared support. ``law`` is the triple's law up to its
    residual argument (:func:`.projection_laws.friction_triple_from_metric`). The first lane stores, the three changes
    vote together and one block apply adds their sum, in the rows' order, to each coordinate once.
    """
    ctx = RowContext(
        row="tangent",
        kind=str(ROW_FRICTION),
        operator=op,
        diagonal=rows.diagonal(""),
        load=rows.load,
        store=rows.store,
        rhs=rows.rhs_of,
        mu=rows.mu,
        lanes=rows.lanes,
        owned=rows.owned,
    )
    diag = ctx.diagonal
    names = (("tangent", "first"), ("sibling", "second"), ("spin", "spin"))
    rhs = {name: ctx.rhs(row) for row, name in names}
    changes = tuple(
        diag.change(f"{name}_delta", f"{name}_bound", str(ROW_TORSION if name == "spin" else ROW_FRICTION), row)
        for row, name in names
    )
    lines = [
        "const int tangent = head + 1, sibling = head + 2, spin = head + 3;",
        record,
        f"float pooled = {rows.load('head')};",
        pool or f"pooled = {rows.ring_load('head', 'pooled')};",
        "const float load = fmaxf(pooled, 0.0f);",
        *(f"const float {name}_old = {ctx.load(row)};" for row, name in names),
        "// Zero load gives a zero cone: a triple without impulse moves nothing.",
        "if (load == 0.0f && first_old == 0.0f && second_old == 0.0f && spin_old == 0.0f) continue;",
        op.dot(
            tuple((f"{name}_jv", name, None) for _, name in names),
            {name: row for row, name in names},
            "",
            keep_velocity=True,
        ),
        *(f"const float {name}_residual = {name}_jv + {rhs[name]};" for _, name in names),
        *(
            f"const float {name}_bound = {diag.bound(rhs[name], op.terms(f'{name}_jv', rhs[name], whole=False), f'{name}_old', row)};"
            for row, name in names
        ),
        f"const wp::vec3 triple = {law}wp::vec3(first_residual, second_residual, spin_residual),",
        f"    wp::vec3(first_old, second_old, spin_old), {ctx.mu('tangent')}, {ctx.mu('spin')}, load, omega);",
        *(f"const float {name}_delta = triple[{k}] - {name}_old;" for k, (_, name) in enumerate(names)),
        ctx.store_barrier(),
        *(ctx.store(row, f"triple[{k}]") for k, (row, _) in enumerate(names)),
        "if (first_delta != 0.0f || second_delta != 0.0f || spin_delta != 0.0f) {",
        change_vote(laws, changes, "    "),
        op.axpy(
            (("first", "first_delta"), ("second", "second_delta"), ("spin", "spin_delta")),
            "    ",
            kept=True,
            block=True,
        ),
        "}",
        ctx.sync(),
    ]
    visit = indent("\n".join(line for line in lines if line), pad + "        ")
    lanes = rows.lanes
    return (
        f"{pad}{f'if ({guard}) ' if guard else ''}for (int first = 0; first < {count}; first += {lanes.width}) {{\n"
        f"{pad}    const int row = first + {lanes.lane};\n"
        f"{pad}    unsigned heads = BALLOT({heads('row')});\n"
        f"{pad}    while (heads != 0u) {{\n"
        f"{pad}        const int head = first + FIRST(heads);\n"
        f"{pad}        heads &= heads - 1u;\n"
        f"{visit}\n"
        f"{pad}    }}\n"
        f"{pad}}}"
    )


def friction_metric_law(name: str, record: Callable[[str], str], pad: str) -> str:
    """Declare ``name``, the friction triple's law of a class's rows, its metric cached for the launch at
    ``record(row)`` (``row``: the contact's normal; :func:`friction_metric_stage`)."""
    return cached_triple_law(name, pad, record=record("row"))


def impulse_seed(
    count: str,
    impulse: str,
    apply: str,
    sync: str,
    *,
    declare: tuple[str, ...] = (),
    begin: str = "0",
    pad: str = "    ",
) -> str:
    """Give the velocity change the response of the impulses a sweep starts from, ``du = sum_i Z_i lambda_i``, row by
    row in order, before the first sweep: the warm start's and the closed loop's. A row's lanes' updates never collide;
    ``sync`` serializes the rows.

    Args:
        count: The rows' end.
        impulse: Row ``i``'s impulse.
        apply: ``du += Z_i seed`` (the operator's ``axpy`` of row ``i``, indented for this block).
        sync: The lanes' barrier after a row.
        declare: Statements row ``i``'s ``apply`` needs.
        begin: The rows' first.
        pad: Indentation of the emitted statements.
    """
    lines = [
        f"for (int i = {begin}; i < {count}; ++i) {{",
        *(f"    {line}" for line in declare),
        f"    const float seed = {impulse};",
        "    if (seed != 0.0f) {",
        apply,
        "    }",
        f"    {sync}",
        "}",
    ]
    return indent("\n".join(lines), pad)


# ---------------------------------------------------------------------------------------------------------------------
# The dense-row tiers' worlds: a block per world without free-body rows, its dense rows within the tier's bounds
# ---------------------------------------------------------------------------------------------------------------------


def dense_tier_world(
    dofs: int,
    max_constraints: int,
    *,
    rows: str,
    support: int,
    pad: str = "    ",
) -> str:
    """Enter a world of a dense-row tier: one of its bucket of the claims' worlds (:func:`.sweep_levels.claim_worlds`),
    so one without free-body rows and with the tier's count of dense rows.

    Declares ``m_dense``, ``rows`` (the rows the tier holds, ``m_dense``), ``dof_map_base``, ``off_dense`` (the world's
    line of the row store, at the store's line length), and the world's first packed row entry ``packed_base`` (the
    line's rows of ``support`` entries: :mod:`.packed_rows`).
    """
    base = f"const size_t packed_base = (size_t)line * {line_size('packed_Z')};"
    return f"""{pad}int m_dense = world_constraint_count.data[world];
{pad}const int {rows} = m_dense;
{pad}const int dof_map_base = world * {dofs};
{pad}const int line = dense_first.data[world];
{pad}__builtin_assume(line >= 0);
{pad}const int off_dense = line * {line_size("world_impulses")};
{pad}{base}"""


# ---------------------------------------------------------------------------------------------------------------------
# The Jacobi law: every row of a world at once, from the extrapolated impulses, with momentum
# ---------------------------------------------------------------------------------------------------------------------

JACOBI_UNILATERAL, JACOBI_FRICTION, JACOBI_BILATERAL, JACOBI_IDLE, JACOBI_FROZEN = 0, 1, 2, 3, -1
"""The kinds of a Jacobi row (``s_kind``): its projection, decoded from its type once at staging. A unilateral row
(contact normals, position limits) clamps at zero, a friction row's pair projects on its disk and a bilateral row
takes its step; a frozen row keeps its warm start. An idle row is a unilateral row at zero impulse whose residual
keeps it there: it cannot move, so it is out of the steps' bound until its residual turns negative and it joins
(:meth:`JacobiRows.idle`, :func:`jacobi_sweeps`)."""


@dataclasses.dataclass(frozen=True)
class JacobiRows:
    """A world's dense rows ``[0, rows)`` under the Jacobi law, a lane each (row ``i`` on lane ``i``, at most
    ``capacity`` rows, in whole warps): the split law's row store, read by the frame's accessors (:class:`RowStore`).

    Staged per row: its impulse ``s_x``; the extrapolated impulse the next step reads, ``s_y``; its right-hand side
    ``s_rhs`` (once the operator has staged, the residual at zero impulse); its scaled step ``s_step``; its friction
    coefficient and parent; and its kind ``s_kind`` (:data:`JACOBI_UNILATERAL` and the others). ``s_x`` and ``s_y``
    are float4-aligned and padded with zeros to a multiple of four rows. Every row is admitted
    provisionally: the operator forms its diagonal from the staged rows (walked in the kernel or read from the store),
    and a row whose formed diagonal is not positive is frozen once every lane has read the staged kinds (its lane's
    ``frozen``). The lane keeps its row's diagonal in a register (``row_diag``), which the exit law scales the row's
    impulse by; with ``types`` each row's constraint type is staged (``s_type``), which the trace names its change by.
    The lane also keeps whether its row steps by a weight (``row_contact``): a soft contact, its verdict decoded from
    its staged rhs word (:func:`.row_metadata.rhs_soft`; a rebound the tier fires clears it), or with ``material`` a
    material contact; the Jacobi law reads its weight (:func:`jacobi_sweeps`). Under ``torsion`` a contact's friction block is its pair and its spin
    row after it (contact torsion), else its pair.
    """

    capacity: int
    rows: str = "n_rows"
    types: bool = False
    material: bool = False
    torsion: bool = False
    group: VirtualLanes = BLOCK_THREADS
    """The block's lanes: CUDA's threads, or the CPU's virtual lanes (:meth:`registers`)."""

    lanes: ClassVar[Lanes] = Lanes(1)
    owned: ClassVar[bool] = True

    @property
    def threads(self) -> int:
        return 32 * ((self.capacity + 31) // 32)

    def load(self, row: str) -> str:
        return f"s_x[{row}]"

    def store(self, row: str, value: str) -> str:
        return f"s_x[{row}] = {value};"

    def rhs_of(self, row: str) -> str:
        return f"s_rhs[{row}]"

    def mu(self, row: str) -> str:
        return f"s_mu[{row}]"

    def parent(self, row: str, *, enclosed: bool = False) -> str:
        return f"s_parent[{row}]"

    def weight(self, row: str) -> str:
        return f"world_row_w.data[off_dense + {row}]"

    def eps(self, row: str) -> str:
        return f"world_row_eps.data[off_dense + {row}]"

    def spin_of(self, parent: str, end: str) -> str:
        """The spin row of the contact whose normal is row ``parent`` (:func:`spin_row`): a spin row takes its pair's
        kind here, so it is a friction-kind row of the same normal after the pair."""
        return spin_row(
            parent,
            end,
            lambda row: f"(s_kind[{row}] == {JACOBI_FRICTION} && {self.parent(row)} == {parent} ? 1 : 0)",
            spin="1",
        )

    def registers(self) -> tuple[tuple[str, str], ...]:
        """Each lane's registers of its row: its diagonal, frozen flag, weight and soft rest (:func:`soft_rest`), its
        residual at zero impulse and step, and a sweep's update (:func:`jacobi_sweeps`)."""
        floats = (
            "row_diag",
            "row_rhs",
            "row_step",
            "row_inv_step",
            "row_share",
            "x_new",
            "x_old",
            "x_from",
            "row_bound",
        )
        return (
            *(("float", name) for name in floats),
            ("int", "frozen"),
            ("int", "row_joins"),
            ("int", "row_contact"),
            ("float", "row_w"),
            ("float", "row_rest"),
        )

    @property
    def warp(self) -> bool:
        """Whether the rows' lanes are one warp's threads, which exchange values by shuffle."""
        return self.threads == 32 and not self.group.serial

    def buffers(self) -> tuple[Buffer, ...]:
        """The rows' state and metadata."""
        AM = self.capacity
        state = (Buffer("s_x", "float", AM, align=16), Buffer("s_y", "float", AM, align=16))
        floats = (Buffer(name, "float", AM) for name in ("s_rhs", "s_step", "s_mu"))
        ints = ("s_parent", "s_kind", *(("s_type",) if self.types else ()))
        # Whether a row left idleness this sweep (:func:`jacobi_sweeps` sets the steps again after the sweep's vote).
        joined = Buffer("s_joined", "int", 1)
        return (*state, *floats, *(Buffer(name, "int", AM) for name in ints), joined)

    def loads(
        self,
        *,
        rhs: str,
        row_type: str,
        parent: str,
        mu: str,
        unilateral: tuple[int, ...],
        pad: str = "    ",
    ) -> str:
        """Stage each row, lane-strided: its impulses at their warm start, its metadata (native expressions at row
        ``i``) and its kind, its diagonal formed later (:func:`jacobi_scale`). ``unilateral`` lists the row types that
        clamp at zero; under torsion a contact's spin row is of its friction pair's kind (stepped and projected with
        it)."""
        material = " || world_row_eps.data[off_dense + i] != 0.0f" if self.material else ""
        friction = (
            f"row_type == {ROW_FRICTION} || row_type == {ROW_TORSION}"
            if self.torsion
            else f"row_type == {ROW_FRICTION}"
        )
        decode = [
            f"if ({' || '.join(f'row_type == {kind}' for kind in unilateral)}) kind = {JACOBI_UNILATERAL};",
            f"else if ({friction}) kind = {JACOBI_FRICTION};",
        ]
        lines = [
            f"for (int i = lane; i < {self.rows}; i += {self.threads}) {{",
            "    const float l0 = world_impulses.data[off_dense + i];",
            "    s_x[i] = l0; s_y[i] = l0;",
            f"    s_rhs[i] = {rhs};",
            f"    const int row_type = {row_type};",
            f"    s_parent[i] = {parent};",
            f"    s_mu[i] = {mu};",
            f"    int kind = {JACOBI_BILATERAL};",
            *("    " + line for line in decode),
            "    s_kind[i] = kind;",
            "    s_step[i] = 1.0f;",
            "    s_type[i] = row_type;" if self.types else "",
            f"    row_contact = row_type == {ROW_CONTACT} && ({soft_bit('s_rhs[i]')}{material});",
            "}",
        ]
        group = self.group
        lines.insert(0, group.declare("int", ("frozen", "0")))
        lines.insert(0, group.declare("int", ("row_contact", "0")))
        # The lane's own row's diagonal (a row each: the loop runs at most once per lane).
        lines.insert(0, group.declare("float", ("row_diag", "0.0f")))
        return indent("\n".join(line for line in lines if line), pad)

    def freeze(self, pad: str = "    ") -> str:
        """Freeze the rows whose formed diagonal is not positive, after the staging's barrier; synchronized."""
        return self.group.phase(f"{pad}if (frozen) s_kind[lane] = {JACOBI_FROZEN};") + "\n" + self.group.barrier(pad)

    def idle(self, pad: str = "") -> str:
        """Mark each unilateral row at zero impulse with a non-negative residual at zero impulse idle, once the staging
        has formed ``s_rhs`` (each lane its own rows: no barrier). Its update clamps it at zero, so it moves nothing
        until its residual turns negative (:func:`jacobi_sweeps`)."""
        test = f"s_kind[i] == {JACOBI_UNILATERAL} && {self.load('i')} == 0.0f && {self.rhs_of('i')} >= 0.0f"
        return indent(
            f"for (int i = lane; i < {self.rows}; i += {self.threads})\n    if ({test}) s_kind[i] = {JACOBI_IDLE};\n"
            "if (lane == 0) s_joined[0] = 0;",
            pad,
        )

    @staticmethod
    def counted(row: str) -> str:
        """Whether row ``row`` counts in the steps' bound: admitted and not idle."""
        return f"(s_kind[{row}] >= 0 && s_kind[{row}] != {JACOBI_IDLE})"

    @staticmethod
    def clamps(row: str) -> str:
        """Whether row ``row`` clamps at zero: unilateral or idle."""
        return f"(s_kind[{row}] == {JACOBI_UNILATERAL} || s_kind[{row}] == {JACOBI_IDLE})"

    def padding(self) -> str:
        """Zero the impulses past the rows, up to a multiple of four rows (the float4 reads of ``s_y``)."""
        rows = self.rows
        return (
            f"for (int j = {rows} + lane; j < (({rows} + 3) & ~3); j += {self.threads}) "
            "{ s_y[j] = 0.0f; s_x[j] = 0.0f; }"
        )

    def ring_load(self, parent: str, load: str | None = None) -> str:
        """The pooled normal load of the patch ring of normal row ``parent``; a parent past the rows ends the ring."""
        rows = self.rows
        return (
            f"RING_LOAD({load or self.load(parent)}, {parent}, {rows},\n"
            f"    [&](int r) {{ const int next = {self.parent('r')}; return next < {rows} ? next : -1; }},\n"
            f"    [&](int r) {{ return {self.load('r')}; }})"
        )

    def stores(self, pad: str = "    ") -> str:
        """Write the rows' impulses back."""
        return (
            f"{pad}for (int i = lane; i < {self.rows}; i += {self.threads}) {{\n"
            f"{pad}    world_impulses.data[off_dense + i] = {self.load('i')};\n{pad}}}"
        )


def jacobi_scale(aii: str, bound: str, pad: str) -> str:
    """Set admitted row ``i``'s Jacobi step: ``omega w_i / (A_ii + cfm)`` (the rows' law's ``cfm``) with ``w_i = min(A_ii / bound, 1)`` (zero
    for a zero bound), ``bound`` a bound of the row's absolute sum ``sum_j |A_ij|`` over the rows that can move.

    ``w_i`` is the row's share of the response of the rows it couples to (generalized mass splitting), which keeps
    the simultaneous steps from diverging where many rows couple through one body: with ``S = diag(step)``,
    ``S^-1 - A`` is diagonally dominant on the moving rows, so ``S^-1 >= A`` there. An idle row moves nothing and is
    out of the sum (:meth:`JacobiRows.counted`); counted, the joint limits' rows of a tree, far from their limits,
    took most of its contacts' steps. The diagonal ``A_ii + cfm`` (the
    row's compliance) is formed here and a row without a positive one is marked for freezing (``frozen``,
    :meth:`JacobiRows.freeze`: the other lanes are still reading the kinds), but for a friction row: a tangent that
    moves nothing takes its block's step (:func:`isotropic_friction_step`) and still spends its share of the disk on
    its residual, as the sweeps' pair law does. The formed diagonal is the lane's ``row_diag``, which the exit law
    reads.
    """
    return indent(
        "\n".join(
            [
                f"const float w = ({bound} > 0.0f) ? fminf({aii} / {bound}, 1.0f) : 0.0f;",
                f"const float diag_i = {aii} + cfm;",
                "row_diag = diag_i;",
                "if (diag_i > 0.0f) s_step[i] = w * omega / diag_i;",
                f"else {{ s_step[i] = 0.0f; frozen = s_kind[i] != {JACOBI_FRICTION}; }}",
            ]
        ),
        pad,
    )


def isotropic_friction_step(rows: JacobiRows, pad: str = "    ") -> str:
    """Give every row of a friction block one step in the block's scaled coordinates, then synchronize.

    A block is a contact's friction pair, and under torsion its spin row after it. Its friction law's set is the disk
    ``|t| <= mu lambda_n``, or the ball ``|(t / mu, s / mu_t)| <= lambda_n``: round in the coordinates
    ``(t, s mu / mu_t)``, where the radial projection (:func:`_jacobi_projection`) is the nearest point. Stepped
    isotropically there, by the smallest of the block's rows' steps in those coordinates, a block's fixed point
    ``x = P(x - S r)`` makes its friction oppose its slip in the law's metric: maximal dissipation, the sweeps' friction
    law. A row's step in its own coordinate is the block's step times its coordinate's scale squared: a tangent's 1, the
    spin row's ``(mu_t / mu)^2``. A row without a step of its own (a tangent that moves nothing) takes the block's; a
    block with none keeps its zero steps. Without a tangent coefficient (``mu = 0``) the projection pins the tangents
    and the spin row keeps its own step. The block's first tangent's lane handles it.
    """
    F = JACOBI_FRICTION
    lines = [
        f"for (int i = lane; i < {rows.rows}; i += {rows.threads}) {{",
        f"    if (s_kind[i] == {F} && i == {rows.parent('i')} + 1) {{",
        "        const int j = i + 1;",
        f"        if (j < {rows.rows} && s_kind[j] == {F} && {rows.parent('j')} == {rows.parent('i')}) {{",
        "            const float step_a = s_step[i];",
        "            const float step_b = s_step[j];",
        # The block's step: the smallest positive one.
        "            float step_block = step_a > 0.0f ? step_a : step_b;",
        "            if (step_b > 0.0f) step_block = fminf(step_block, step_b);",
    ]
    if rows.torsion:
        lines += [
            "            const int k = i + 2;",
            f"            const float mu = {rows.mu('i')};",
            f"            if (k < {rows.rows} && s_kind[k] == {F} && {rows.parent('k')} == {rows.parent('i')} && mu > 0.0f) {{",
            # The spin coordinate's scale squared, (mu_t / mu)^2: zero pins the spin, whose step then stays.
            f"                const float ratio = {rows.mu('k')} / mu;",
            "                const float spin_scale = ratio * ratio;",
            "                const float step_spin = s_step[k];",
            "                if (spin_scale > 0.0f && step_spin > 0.0f) {",
            "                    const float spin_block = step_spin / spin_scale;",
            "                    step_block = step_block > 0.0f ? fminf(step_block, spin_block) : spin_block;",
            "                }",
            "                if (step_block > 0.0f && spin_scale > 0.0f) s_step[k] = step_block * spin_scale;",
            "            }",
        ]
    lines += [
        "            if (step_block > 0.0f) {",
        "                s_step[i] = step_block;",
        "                s_step[j] = step_block;",
        "            }",
        "        }",
        "    }",
        "}",
    ]
    return rows.group.phase(indent("\n".join(lines), pad)) + "\n" + rows.group.barrier(pad)


def _jacobi_join(rows: JacobiRows, op, pad: str) -> str:
    """Rows that left idleness join the steps' bound, between two epochs of sweeps: an idle row whose residual turned
    negative kept its zero impulse in its sweep, voted loud and raised ``s_joined`` (:func:`_jacobi_step`), which ended
    the epoch after that sweep's vote; every admitted row's step is set again on the rows that can now move
    (:meth:`~.TransposedResponse.jacobi_steps`, then the friction blocks' isotropy), the extrapolation is dropped and the
    momentum restarts in the new metric, so the row moves from the next sweep under a bound that counts it: no row ever
    moves outside the bound. Out of the sweep loop, the join costs the sweeps nothing until it runs."""
    group = rows.group
    restep = [
        f"row_step = lane < {rows.rows} ? s_step[lane] : 0.0f;",
        "row_inv_step = row_step > 0.0f ? 1.0f / row_step : 0.0f;",
        "row_share = row_diag * row_step;",
        f"if (lane < {rows.rows}) s_y[lane] = {rows.load('lane')};",
    ]
    lines = [
        group.barrier(""),
        op.jacobi_steps(jacobi_scale, "", counted=rows.counted, first="if (lane == 0) s_joined[0] = 0;"),
        isotropic_friction_step(rows, ""),
        group.phase("\n".join(restep)),
        "t_k = 1.0f;",
        group.barrier(""),
    ]
    return indent("\n".join(lines), pad)


def _jacobi_step(rows: JacobiRows, op, laws: RowLaws, pad: str) -> str:
    """Row ``i``'s update ``x_new`` from the extrapolated impulses (``x_old``: its impulse), on its lane.

    Weighted laws step a row by its regularized step (:func:`.projection_laws.regularized_delta`) relaxed by its
    share ``s = omega w_i`` of a Gauss-Seidel step: ``y + s ((-r / d) w - (1 - w) y)``, with the delta and the impulse
    both scaled by ``s`` (the law is linear in them), a soft row's residual read less ``g cfm y`` (:func:`soft_rest`).
    For a material row of weight ``d / (d + eps)`` that is
    ``y - s (r + eps y) / (d + eps)``, whose fixed point is the row's ``r + eps lambda = 0`` whatever ``s``.
    """
    step = "value = s_y[i] - s_step[i] * r;"
    if laws.regularize:
        step = "value = s_y[i] + ProjectionLaw::regularized_delta(-row_step * (r - row_rest * s_y[i]), row_w, row_share * s_y[i]);"
    update = [
        step,
        f"if {rows.clamps('i')} value = ProjectionLaw::unilateral(value);",
        # An idle row whose residual turned negative joins the bound after the sweep (_jacobi_join) and moves from the
        # next: it keeps its zero impulse now, its lane loud so that the world cannot stop before it has moved.
        f"if (s_kind[i] == {JACOBI_IDLE} && r < 0.0f) {{",
        f"    value = xi; row_joins = 1; s_kind[i] = {JACOBI_UNILATERAL}; s_joined[0] = 1;",
        "}",
    ]
    group = rows.group
    lines = [
        group.declare("float", *((name, "0.0f") for name in ("x_new", "x_old", "x_from", "row_bound"))),
        group.declare("int", ("row_joins", "0")),
        "{",
        "    const int i = lane;",
        f"    if (i < {rows.rows}) {{",
        f"        const float xi = {rows.load('i')};",
        "        x_old = xi;",
        "        x_from = xi;",
        "        float value = xi;",
        "        if (s_kind[i] >= 0) {",
        op.jacobi_residual("r", "            "),
        f"            row_bound = {bound('row_rhs', op.terms('r', 'row_rhs', whole=True), 'row_share * xi', step='row_step')};",
        "            x_from = s_y[i];",
        *("            " + line for line in update),
        "        }",
        "        x_new = value;",
        "    }",
        "}",
    ]
    return group.phase(indent("\n".join(lines), pad))


def _jacobi_projection(rows: JacobiRows, *, pooled: bool, pad: str) -> str:
    """Project each friction block's update radially onto its set, each row keeping its own component on its lane:
    the triple ``(p + 1, p + 2, p + 3)`` of normal ``p`` onto its elliptic cone in the scaled impulse
    (:func:`.projection_laws.ball`), a contact without a spin row (:func:`spin_row`, and every contact without
    torsion) its pair as the triple of a zero spin coefficient, the pair's disk of radius ``mu`` times the normal load.

    The load is the pair's normal's fresh impulse (``pooled``: the sum over its patch ring of normals, in ring order
    from its own). One warp exchanges the fresh updates by shuffle (a pooled load reads the ring's staged ones, and
    the warp synchronizes before the impulses are stored again); several warps stage them in ``s_x``. Every lane of a
    block projects the same triple, in its order.
    """
    F, n = JACOBI_FRICTION, rows.rows
    spun = rows.spin_of("p", n) + " >= 0"
    project = ["        const float radius_load = fmaxf({load}, 0.0f);"]
    if rows.torsion:
        project += [
            f"        const wp::vec3 triple = ConeLaw::ball(wp::vec3({{t1}}, {{t2}}, spun ? {{s}} : 0.0f), {rows.mu('p + 1')},",
            f"                                              spun ? {rows.mu('p + 3')} : 0.0f, radius_load);",
            "        x_new = triple[i - p - 1];",
        ]
    else:
        project += [
            f"        const wp::vec2 pair = ProjectionLaw::disk(wp::vec2({{t1}}, {{t2}}), {rows.mu('p + 1')} * radius_load);",
            "        x_new = i == p + 1 ? pair[0] : pair[1];",
        ]
    if rows.warp:
        lines = [
            "{",
            "    const int i = lane;",
            f"    const bool fr = (i < {n}) && (s_kind[i] == {F});",
            f"    const int p = fr ? {rows.parent('i')} : i;",
        ]
        if rows.torsion:
            lines += [
                f"    const bool spun = fr && {spun};",
                "    const float x1 = READ(x_new, (fr ? p + 1 : i) & 31);",
                "    const float x2 = READ(x_new, (fr ? p + 2 : i) & 31);",
                "    const float x3 = READ(x_new, (spun ? p + 3 : i) & 31);",
            ]
        else:
            # The pair's two lanes exchange their tangents (a shuffle each) and order them as the triple does.
            lines += [
                "    const float xs = READ(x_new, (fr ? ((i == p + 1) ? p + 2 : p + 1) : i) & 31);",
                "    const float x1 = (i == p + 1) ? x_new : xs;",
                "    const float x2 = (i == p + 1) ? xs : x_new;",
            ]
        load = "xp"
        if pooled:
            lines += [f"    if (i < {n}) {rows.store('i', 'x_new')}", "    WARP_SYNC();", "    if (fr) {"]
            lines.append(indent(f"const float load = {rows.ring_load('p')};", "        "))
            load = "load"
        else:
            lines += ["    const float xp = READ(x_new, p & 31);", "    if (fr) {"]
        lines += [line.format(load=load, t1="x1", t2="x2", s="x3") for line in project]
        lines += ["    }", "    WARP_SYNC();" if pooled else "", "}"]
        return indent("\n".join(line for line in lines if line), pad)
    ring = [indent(f"const float load = {rows.ring_load('p')};", "        ")] if pooled else []
    lines = [
        "{",
        "    const int i = lane;",
        f"    if (i < {n} && s_kind[i] == {F}) {{",
        f"        const int p = {rows.parent('i')};",
        f"        const bool spun = {spun};" if rows.torsion else "",
        *ring,
        *(
            line.format(
                load="load" if pooled else rows.load("p"),
                t1=rows.load("p + 1"),
                t2=rows.load("p + 2"),
                s=rows.load("p + 3"),
            )
            for line in project
        ),
        "    }",
        "}",
    ]
    return _staged_projection(rows, [line for line in lines if line], pad)


def _staged_projection(rows: JacobiRows, project: list[str], pad: str) -> str:
    """Stage every row's fresh update in ``s_x``, then run each lane's ``project`` lines on the staged updates: the
    projection of a block of several warps, or of the CPU's virtual lanes."""
    group = rows.group
    lines = [
        group.barrier(""),
        group.phase(f"if (lane < {rows.rows}) {rows.store('lane', 'x_new')}"),
        group.barrier(""),
        group.phase("\n".join(project)),
        group.barrier(""),
    ]
    return indent("\n".join(lines), pad)


def _jacobi_momentum(rows: JacobiRows, *, pad: str) -> str:
    """Nesterov's extrapolation factor ``beta`` with adaptive restart: the momentum restarts (``t_k = 1``) when the
    last step points against it, ``(y - x_new) . (x_new - x_old) > 0`` summed over the rows (per warp, then over the
    warps in order).

    The sequence's next term and factor depend on ``t_k`` alone, so they are formed ahead of the reduction, off its
    chain, and the restart selects its own (``beta = 0`` and the term after ``t = 1``, which the compiler folds)."""
    lines = [
        "const float t_next = 0.5f * (1.0f + sqrtf(1.0f + 4.0f * t_k * t_k));",
        "const float beta_next = (t_k - 1.0f) / t_next;",
    ]
    term = "(s_y[lane] - x_new) * (x_new - x_old)"
    if rows.group.serial:
        lines.append(rows.group.sum("dot", f"lane < {rows.rows} ? {term} : 0.0f", ""))
    else:
        lines += [
            "float dot_local = 0.0f;",
            f"if (lane < {rows.rows}) dot_local = {term};",
            "float dot = dot_local;",
            "SUM(dot);",
        ]
    block = rows.threads > 32 and not rows.group.serial
    if block:
        lines += [
            "if ((lane & 31) == 0) s_dot[lane >> 5] = dot;",
            "SYNC();",
            "dot = 0.0f;",
            "#pragma unroll",
            f"for (int wv = 0; wv < {rows.threads // 32}; ++wv) dot += s_dot[wv];",
        ]
    lines += [
        "const bool restart = dot > 0.0f;",
        "const float beta = restart ? 0.0f : beta_next;",
        "t_k = restart ? 0.5f * (1.0f + sqrtf(5.0f)) : t_next;",
    ]
    if block:
        lines.append("SYNC();")
    return indent("\n".join(lines), pad)


def jacobi_sweeps(rows: JacobiRows, op, laws: RowLaws, *, sweeps: int, pooled: bool, pad: str = "    ") -> str:
    """The Jacobi sweeps of a world's rows over the response operator ``op`` (its Jacobi actions), at most ``sweeps``.

    The rows of each friction block first take one step, isotropic in the block's scaled coordinates
    (:func:`isotropic_friction_step`). Each sweep, every admitted row steps at once from the extrapolated impulses
    ``y``: its residual ``r = b' + (A y)_i`` (:meth:`~.TransposedResponse.jacobi_residual`, after the operator's
    :meth:`~.TransposedResponse.gather`); then ``y_i - s_step_i r`` clamped at zero for a unilateral or idle row (an idle
    row whose residual turned negative stays at zero, votes loud and joins the steps' bound after the sweep's vote,
    :func:`_jacobi_join`, the steps set again by :func:`jacobi_scale` as the staging set them). Each friction block is then
    projected radially onto its disk, or under torsion its ball (``pooled``: on its patch ring's pooled normal load), the
    impulses advance with Nesterov's
    momentum and adaptive restart, each row votes its change under the exit law (:func:`change_vote`:
    its step from the extrapolated impulse over its step size, which is the row's residual there for an unclamped row,
    against its floor; the trace names it by the row's staged type, :attr:`JacobiRows.types`), and the sweep ends
    under the policy (:func:`end_sweep`, the budget ``sweeps``; a block of several warps reduces the trace with
    ``BLOCK_ARGMAX``, :func:`.solve_policy.block_argmax`).
    """
    policy = laws.policy
    if policy.traces and not rows.types:
        raise ValueError("the trace names the Jacobi rows' changes by their staged types")
    if laws.torsion != rows.torsion:
        raise ValueError("the Jacobi rows' friction blocks follow the laws' torsion")
    group = rows.group
    weight = ""
    if laws.regularize:
        # The lane's row's weight, fixed through the sweeps: a soft contact's, or a material contact's from the
        # diagonal the tier formed or its stored one (row_weight); 1 for every other row.
        law = f"{contact_spring(laws.spring)[2]!r}f"
        if laws.material:
            law = row_weight(law, rows.eps("lane"), "row_diag", rows.weight("lane"))
        weight = f"{pad}{group.declare('const float', ('row_w', f'row_contact ? {law} : 1.0f'))}"
        # A soft row's residual is read less g cfm y (soft_rest): it rests at the law's -g d y on the tier's A_ii + cfm.
        rest = soft_rest("row_rhs", "1.0f", laws)
        weight += f"\n{pad}{group.declare('const float', ('row_rest', f'row_contact ? {rest} : 0.0f'))}"
    inner = pad + "    "
    hot = inner + "    "
    change = Change("x_new - x_from", "row_bound", "s_type[i]" if rows.types else "-1", "row_inv_step")
    # A block of several warps votes and reduces the trace through the block; the CPU's one thread holds them all.
    block = rows.threads > 32 and not group.serial
    budget = str(int(sweeps))
    # A sweep: every row's step from the extrapolated impulses, the blocks' projection and the momentum, then each
    # row's store and vote.
    vote = [
        f"{hot}{{",
        f"{hot}    const int i = lane;",
        f"{hot}    if (i < {rows.rows}) {{",
        f"{hot}        {rows.store('i', 'x_new')}",
        f"{hot}        s_y[i] = x_new + beta * (x_new - x_old);",
        f"{hot}        if (row_joins) iteration_changed = 1;",
        f"{hot}        if (x_new != x_from) {{",
        change_vote(laws, (change,), hot + "            "),
        f"{hot}        }}",
        f"{hot}    }}",
        f"{hot}}}",
    ]
    vote = [group.phase("\n".join(vote)), group.barrier(hot)]
    phases = (
        op.gather(hot),
        _jacobi_step(rows, op, laws, hot),
        _jacobi_projection(rows, pooled=pooled, pad=hot),
        _jacobi_momentum(rows, pad=hot),
        "\n".join(vote),
    )
    # The exit law; a row that joined the steps' bound ends its epoch after its sweep's vote (the flag it raised is
    # read alike by every lane), and the join sets the next epoch's steps.
    exit_ = (
        end_sweep(
            policy, iteration="sweep", block=block, iterations=budget, argmax="BLOCK_ARGMAX" if block else "ARGMAX"
        ).rstrip("\n")
        + f"\n{hot}if (s_joined[0]) {{ ++sweep; break; }}"
    )
    # The lane's row: its residual at zero impulse, fixed through the sweeps, and its step size, set again when a row
    # joins the steps' bound; the step's share of a Gauss-Seidel step (omega w_i): the bound's impulse term in the
    # step's units.
    rhs = rows.rhs_of("lane")
    row = [
        f"{pad}{group.declare('const float', ('row_rhs', f'lane < {rows.rows} ? {rhs} : 0.0f'))}",
        f"{pad}{group.declare('float', ('row_step', f'lane < {rows.rows} ? s_step[lane] : 0.0f'))}",
        f"{pad}{group.declare('float', ('row_inv_step', 'row_step > 0.0f ? 1.0f / row_step : 0.0f'))}",
        f"{pad}{group.declare('float', ('row_share', 'row_diag * row_step'))}",
        weight,
    ]
    lines = [
        rows.freeze(pad),
        isotropic_friction_step(rows, pad),
        group.phase("\n".join(line for line in row if line)),
        f"{pad}float t_k = 1.0f;",
        # The sweeps run in epochs of one metric (level_loop's resumed counter).
        f"{pad}int sweep = 0;",
        f"{pad}for (;;) {{",
        level_loop(phases, exit=exit_, iteration="sweep", budget=budget, resume=True, pad=inner),
        f"{inner}if (sweep >= {sweeps} || !s_joined[0]) break;",
        _jacobi_join(rows, op, inner),
        f"{pad}}}",
    ]
    return "\n".join(line for line in lines if line)


# ---------------------------------------------------------------------------------------------------------------------
# The configurations and the one factory
# ---------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, kw_only=True)
class SweepConfig:
    """A sweep kernel's configuration: the switches a class's sweep is built from, frozen, so equal configurations
    are one kernel (:func:`sweep_kernel`).

    Every configuration carries the row laws in force (:attr:`laws`: the solve policy, material contacts and spin
    rows, from the options and the model, never from a route); each class's configuration adds
    its own switches. A configuration declares what the factory reads of it: its native ABI (:attr:`ABI`, its
    first parameters the dispatch's), its native function's name (:attr:`NATIVE`), the kernel's name rendered from
    its fields (:attr:`name`), its body and working set (:meth:`source`), the wrapper's dispatch (:meth:`dispatch`),
    its operands beyond the ABI (:meth:`operands`) and its launch (:meth:`work`).

    Args:
        solve_policy: The solve policy: the readout beside the exit law.
        material: Material contacts step by their compliance's weights, authored ones by their stored weights.
        torsion: Spin rows may follow friction pairs.
        levels: The law of the configuration's leveled rows (:class:`LevelLaw`).
        active_rows: The enumeration: every row in slot order, or those selected at sweep entry (:func:`active_scan`).
        free_spring: The free-body contact rows' spring ``w`` (:attr:`RowLaws.free_spring`).
    """

    solve_policy: SolvePolicy = DEFAULT_POLICY
    material: bool = False
    torsion: bool = False
    levels: LevelLaw = LevelLaw()
    active_rows: bool = False
    free_spring: float = CONTACT_OMEGA_DT

    ABI: ClassVar[tuple]
    """The native ABI (:func:`.kernel_template.params`)."""
    NATIVE: ClassVar[str]
    """The native function's name."""
    LABEL: ClassVar[str]
    """What the working set's budget check calls the sweep."""

    @property
    def laws(self) -> RowLaws:
        """The row laws the configuration compiles."""
        return RowLaws(
            material=self.material, torsion=self.torsion, policy=self.solve_policy, free_spring=self.free_spring
        )

    @property
    def name(self) -> str:
        """The kernel's name, rendered from the configuration's fields."""
        raise NotImplementedError

    @property
    def label(self) -> str:
        """What the working set's budget check calls the sweep."""
        return self.LABEL

    def native(
        self,
        body: str,
        *,
        lanes: int,
        group: int | None = None,
        ring: bool = True,
        rows: tuple[DevicePrelude, ...] = (),
        walks: tuple[DevicePrelude, ...] = (),
        records: bool = False,
        laws: tuple = (),
    ) -> str:
        """The sweep's native function: ``body`` after the frame's preludes, composed for a world of ``lanes`` lanes
        (the CPU's one thread runs them in turn, :func:`.device_preludes.group_native`).

        The preludes, in order: the lane group of ``group`` lanes (by default ``lanes``), the shared stage's storage,
        the patch ring's walks (``ring``), the rows' own preludes (``rows``), the row laws (the projections, the
        cone's where spin rows may appear, the record's where the body forms records: ``records``, and the families
        ``laws`` the body calls beside them), the solve policy's,
        then the walks the sweep compiles (``walks``).
        """
        laws = law_preludes(
            PROJECTION_LAW, *((CONE_LAW,) if self.torsion else ()), *((RECORD_LAW,) if records else ()), *laws
        )
        preludes = (
            lane_group(lanes if group is None else group),
            SHARED_STORAGE,
            *((RING,) if ring else ()),
            *rows,
            *laws,
            *self.solve_policy.preludes,
            *walks,
        )
        return group_native(body, preludes=preludes, lanes=lanes)

    def law_operands(self) -> tuple[RowArgument, ...]:
        """The operands the row laws add beyond the ABI: the rows' stored weights where the laws have material contacts
        and the ABI holds none, material contacts' compliance, and the solve policy's readout."""
        holds_weights = any(name == "world_row_w" for name, _ in self.ABI)
        return (
            *weight_arguments(self.material and not holds_weights),
            *material_arguments(self.material),
            *self.solve_policy.arguments,
        )

    def source(self) -> tuple[str, Staging]:
        """The native body and its working set."""
        raise NotImplementedError

    def dispatch(self, staging: Staging) -> Dispatch:
        """How the kernel's threads reach their worlds (:func:`.kernel_template.items`)."""
        raise NotImplementedError

    def operands(self) -> tuple[RowArgument, ...]:
        """The operands beyond the ABI (:func:`.kernel_template.operands`)."""
        return ()

    def bound_bytes(self, staging) -> int:
        """The stage bytes the kernel's launch bound is shaped at (:func:`sweep_kernel`): its own stage's."""
        return staging.bytes

    def work(self, items: int = 0, shared: int = 0) -> Work:
        """What the kernel's launches over ``items`` worlds declare (:class:`~newton._src.core.execution.Work`), its
        block's working set ``shared``: its launch bound is the layer's shape of it at no items."""
        raise NotImplementedError


@functools.cache
def sweep_kernel(config: SweepConfig) -> wp.Kernel:
    """The one sweep factory: the kernel of ``config`` (:class:`SweepConfig`).

    The configuration's body and working set, the working set checked against the stage budget of the device it is
    built for (:func:`.memory.arch_budget`) and held in dynamic shared memory past the static limit
    (:meth:`.memory.Staging.dynamic_bytes`), the launch bound the layer's shape of its work there
    (:func:`~newton._src.core.execution.shape`), the kernel its native ABI under its dispatch.
    """
    snippet, staging = config.source()
    staging.check(config.label, arch_budget(config.device_arch))
    bounds = shape(config.work(0, config.bound_bytes(staging)), built_for(config.device_arch)).bounds
    return KernelTemplate.from_abi(
        config.name,
        config.ABI,
        snippet,
        config.dispatch(staging),
        extra=config.operands(),
        composed=True,
        native_name=config.NATIVE,
        launch_bounds=bounds,
        stage=staging.dynamic_bytes(config.device_arch),
    ).kernel()
