# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared packed dense and matrix-free row metadata contracts, and the row record the sweeps stream."""

import warp as wp

from .device_preludes import CPU_MATH, dual_native
from .row_laws import ROW_CONTACT, ROW_KINDS
from .row_records import line_size

_RECORD_MAX_ROWS = 65535  # Parent values 0..65534; 0xffff encodes no parent.


_RECORD_MAX_DOFS = 32767  # A side's first world coordinate in a signed 16-bit half.


def split_records(world_dofs: int, rows: int) -> bool:
    """Whether a line's records are split (:func:`pack_row_record`): each side's first world coordinate and the row's
    parent in a word of their own, where a world holds more than ``_RECORD_MAX_DOFS`` coordinates (``world_dofs``) or a
    class more than ``_RECORD_MAX_ROWS`` rows (``rows``), which the packed record's 16-bit halves cannot hold. The
    data sizes the record: a line that fits keeps the packed record."""
    return int(world_dofs) > _RECORD_MAX_DOFS or int(rows) > _RECORD_MAX_ROWS


def validate_record_rows(rows: int, split: bool = False) -> None:
    """Reject a line of ``rows`` rows whose parents a packed record's 16-bit half cannot hold (0xFFFF is none); a split
    record holds its parent in a word."""
    if not 0 <= rows <= (2**31 - 1 if split else _RECORD_MAX_ROWS):
        raise ValueError(f"mf_max_constraints or dense_max_constraints past a record's {_RECORD_MAX_ROWS} rows: {rows}")
    if ROW_KINDS > 65536:
        raise RuntimeError("a row's record does not have enough row-type bits")


def record_parent(word: str, rows: int) -> str:
    """A row's parent (-1 for none) from its record's kind and parent word ``word``, in a line of ``rows`` rows."""
    if rows <= 32768:
        return f"{word} >> 16"
    # Adding one modulo 2^16 maps the 0xffff sentinel to zero before signed
    # subtraction; valid high parent indices never undergo sign extension.
    return f"static_cast<int>(((static_cast<unsigned int>({word}) >> 16) + 1u) & 0xffffu) - 1"


def record_kind(kind: str, parent: str) -> str:
    """A record's kind and parent word: the row type in the low and the parent (0xFFFF for none) in the high half."""
    return f"static_cast<int>(static_cast<unsigned int>({kind}) | (static_cast<unsigned int>({parent}) << 16))"


def unpack_mf_header(word: str, indent: str, last: str | None = None) -> str:
    """Declare a free-body row's fields from its record's header ``word`` (:func:`pack_row_record`): ``dof_a``,
    ``dof_b``, ``mf_diag`` (the stored inverse diagonal), ``packed_tp`` and ``mf_rt`` (the row type); a split
    record's ``dof_b`` from its last quad ``last``."""
    sides = (
        f"{indent}int dof_a = {word}.x;\n{indent}int dof_b = {last}.x;\n"
        if last
        else (
            f"{indent}int packed_dofs = {word}.x;\n"
            f"{indent}int dof_a = packed_dofs >> 16;\n"
            f"{indent}int dof_b = (packed_dofs << 16) >> 16;\n"
        )
    )
    return (
        sides + f"{indent}float mf_diag = __int_as_float({word}.y);\n"
        f"{indent}int packed_tp = {word}.w;\n"
        f"{indent}int mf_rt = packed_tp & 0xFFFF;"
    )


RECORD_WORDS = 8
"""Words of a dense row's packed record (:data:`DENSE_FIELDS`): two quads, which a row loop loads a row ahead."""

HEADER_WORDS = 4
"""Words of a free row's packed record: its header alone (:data:`HEADER_FIELDS`), one ``int4``: its sides' widths are
its class's, its friction coefficient the line's (``row_mu``)."""

SPLIT_WORDS = 4
"""Words a split record (:func:`split_records`) adds after the packed one's: one ``int4``, its second side's first world
coordinate and its parent (:func:`pack_row_record`)."""

HEADER_FIELDS = ("sides", "diagonal", "rhs", "kind")
"""A free row's header's words (:func:`pack_row_record`): its sides' first world coordinates, its stored inverse
diagonal, its rhs at ``du = 0`` and its kind and parent word (:func:`record_kind`)."""

DENSE_FIELDS = ("sides", "widths", "mu", "kind", "diagonal", "rhs", "key", "root")
"""A dense row's packed record's words (:func:`pack_row_record`), a quad each four, by their two lifetimes. Its fixed
quad is what its collision pass's first substep stores: its sides' first world coordinates, its sides' widths, its
friction coefficient, and its kind and parent word (:func:`record_kind`); a split record's last quad is fixed too
(:func:`split_word`). Its moving quad (:data:`MOVING_QUAD`) is what every substep stores: its diagonal, its rhs at
``du = 0``, its idle key and its idle root (:func:`.projection_laws.idle_key`, ``idle_root``): every word that changes
with the row's diagonal."""

MOVING_QUAD = DENSE_FIELDS.index("diagonal") // 4
"""The quad of a dense row's record that moves inside its collision pass (:data:`DENSE_FIELDS`): it lies apart, in
:data:`MOVING`, so a substep that holds the pass's rows stores it whole and write-only (:func:`pack_moving_words`)."""

MOVING = "row_moving"
"""The dense rows' moving quads (:data:`MOVING_QUAD`): an array of their own beside the records
(:data:`.row_records.ROW_RECORDS`), four words a row slot, laid out by line as the records are and read from
``off_mov_dense`` (its line's first word). A dense row's fixed quads lie together in the records, row by row
(:func:`fixed_words` a row), so a sweep reads a row's record from two sectors and a held row stores one whole quad."""


def record_words(free: bool, split: bool = False) -> int:
    """Words of a row's record by its class: :data:`HEADER_WORDS` a free row, :data:`RECORD_WORDS` a dense one, and a
    split record's :data:`SPLIT_WORDS` more."""
    return (HEADER_WORDS if free else RECORD_WORDS) + (SPLIT_WORDS if split else 0)


def fixed_words(split: bool = False) -> int:
    """Words of a dense row's fixed quads in the records: its record's (:func:`record_words`) but its moving quad's."""
    return record_words(False, split) - 4


def fixed_quad(q: int) -> int:
    """The place of a dense record's quad ``q`` among its fixed quads (:data:`DENSE_FIELDS`, the split quad last)."""
    if q == MOVING_QUAD:
        raise ValueError("a dense record's moving quad lies apart (MOVING)")
    return q - (q > MOVING_QUAD)


def record_field(field: str, free: bool = False) -> int:
    """The word of a row's record that holds ``field``: of a free row's header (:data:`HEADER_FIELDS`) or of a dense
    row's record (:data:`DENSE_FIELDS`)."""
    return (HEADER_FIELDS if free else DENSE_FIELDS).index(field)


def split_word(words: int, word: int) -> int:
    """Word ``word`` of a split record's last quad (0: the second side's first coordinate, 1: the parent) in a record
    of ``words`` words."""
    return int(words) - SPLIT_WORDS + int(word)


def record_layout(first: int, base: int, pitch: int, split: bool = False) -> tuple[int, int]:
    """A line's records from its row ``first`` (the dense rows' first where their metadata streams, ``base`` where only
    the free rows' stream, ``pitch`` where none): the free rows' first word (the dense rows' fixed quads before them,
    :func:`fixed_words` each; their moving quads lie apart, :data:`MOVING`) and the line's words (then the free rows'
    records, :func:`record_words` each); ``split`` (:func:`split_records`)."""
    first, base, pitch = int(first), int(base), int(pitch)
    dense = max(min(base, pitch) - first, 0)
    free = max(pitch - max(first, base), 0)
    validate_record_rows(max(base if dense else 0, free), split)
    dense_words = dense * fixed_words(split)
    return dense_words, dense_words + free * record_words(True, split)


def record_views(records, moving, bases, dense_words: int, split: bool = False) -> tuple[list, list]:
    """A host array of lines' records (``[lines, words]``) as each line's dense rows' records and free rows' records
    (views, :func:`record_words` each), the free rows' from the line's body base ``bases[line]`` times its dense rows'
    fixed words ``dense_words`` (none where those do not stream: :func:`record_layout`). A dense row's record is whole
    (``[rows, words]`` in :data:`DENSE_FIELDS`' order: a copy) with its lines' moving quads ``moving``
    (:data:`MOVING`), or without (``None``) its fixed quads' view (``[rows, fixed words]``, :func:`fixed_quad`)."""
    import numpy as np  # noqa: PLC0415

    words, free_words = record_words(False, split), record_words(True, split)
    dense, free = [], []
    for line in range(records.shape[0]):
        rows = int(bases[line]) if dense_words else 0
        first = rows * int(dense_words)
        fixed = records[line, :first].reshape(rows, fixed_words(split))
        if moving is not None:
            quads = list(fixed.reshape(rows, fixed_words(split) // 4, 4).swapaxes(0, 1))
            quads.insert(MOVING_QUAD, moving[line, : 4 * rows].reshape(rows, 4))
            fixed = np.stack(quads, axis=1).reshape(rows, words)
        dense.append(fixed)
        tail = records[line, first:]
        free.append(tail[: tail.size // free_words * free_words].reshape(-1, free_words))
    return dense, free


def pack_row_record(
    record: str,
    *,
    moving: str = "",
    free: bool = False,
    split: bool = False,
    dof_a: str = "dof_a",
    dof_b: str = "dof_b",
    diagonal: str = "diagonal",
    rhs: str = "rhs",
    kind: str = "kind",
    parent: str = "parent",
    n_a: str = "n_a",
    n_b: str = "n_b",
    mu: str = "mu",
    key: str = "key",
    root: str = "root",
    ring: tuple[str, str] = ("0", "0"),
    indent: str = "    ",
) -> str:
    """Store a row's record a quad at a time, each whole (a partial store leaves partial 32-byte sectors, which the L2
    merges with memory): a ``free`` row's header (:data:`HEADER_FIELDS`) at the ``int`` pointer ``record``, a dense
    row's fixed quads there and its moving quad at the ``int`` pointer ``moving`` (:data:`DENSE_FIELDS`,
    :data:`MOVING`). Its fields: its sides' first world coordinates ``dof_a`` and ``dof_b`` (16-bit halves, -1 for
    none), the bits of its stored ``diagonal`` (a free row's inverse) and of its ``rhs`` at ``du = 0``, its kind and
    parent word (:func:`record_kind`), and a dense row's sides' widths ``n_a`` and ``n_b`` (two 16-bit halves), its
    friction coefficient ``mu``, its idle ``key`` and its idle ``root`` (:func:`.projection_laws.idle_key`,
    ``idle_root``: the bounds the live order passes idle rows by, formed once with the record). Each field is a native
    expression, by default the local of its name.

    A ``split`` record (:func:`split_records`, the line's) holds ``dof_a`` whole in its first word and no parent in its
    kind word, then a last quad of ``dof_b`` and ``parent`` (:func:`split_word`) and the two words ``ring``, which a
    grouped world's records stage fills with its patch rings' words (:meth:`.sweep.WorldRows.ring_word`): zero where a
    writer stores the whole record, kept where a step that holds the pass's rows stores its moving quad alone
    (:func:`pack_moving_words`)."""
    firsts, kind_parent = (dof_a, "-1") if split else (f"({dof_a} << 16) | ({dof_b} & 0xFFFF)", parent)
    value = {
        "sides": firsts,
        "widths": f"{n_a} | ({n_b} << 16)",
        "mu": f"__float_as_int({mu})",
        "kind": record_kind(kind, kind_parent),
        "diagonal": f"__float_as_int({diagonal})",
        "rhs": f"__float_as_int({rhs})",
        "key": f"__float_as_int({key})",
        "root": f"__float_as_int({root})",
    }
    fields = HEADER_FIELDS if free else DENSE_FIELDS
    quads = [tuple(value[f] for f in fields[q : q + 4]) for q in range(0, len(fields), 4)]
    if split:
        quads.append((dof_b, parent, ring[0], ring[1]))

    def at(q: int) -> str:
        if not free:
            if q == MOVING_QUAD:
                return moving
            q = fixed_quad(q)
        return f"{record}{f' + {4 * q}' if q else ''}"

    return "\n".join(
        f"{indent}*reinterpret_cast<int4*>({at(q)}) = make_int4({', '.join(quad)});" for q, quad in enumerate(quads)
    )


def pack_moving_words(moving: str) -> str:
    """Store a dense row's moving quad (:data:`MOVING_QUAD`) whole at the ``int`` pointer ``moving`` from the locals
    ``diagonal``, ``rhs``, ``key`` and ``root``: what a step that holds its collision pass's rows stores of a dense row,
    its fixed quads kept from the pass's first substep."""
    words = ", ".join(f"__float_as_int({field})" for field in DENSE_FIELDS[4 * MOVING_QUAD : 4 * MOVING_QUAD + 4])
    return f"    *reinterpret_cast<int4*>({moving}) = make_int4({words});"


def moving_pointer(array: str) -> str:
    """Native: the ``int`` pointer to the moving quad (:data:`MOVING`) of row ``slot`` of line ``line`` of ``array``."""
    return f"&{array}.data[(size_t)line * {line_size(array)} + slot * 4]"


# The soft verdict (:func:`.row_laws.contact_rhs`): a contact normal row's rhs word carries its row law's verdict in
# its lowest bit (1: soft, a closed gap that does not rebound; 0: rigid). Every writer rewrites the rhs every substep
# and every route reads it; the bit moves the value by at most one ulp, below its own rounding. Every store of a
# contact's rhs at ``du = 0`` (its law's rhs plus its incident ``J v_hat``) re-tags it from its law's word.


@wp.func_native(
    dual_native(
        "    const int b = __float_as_int(rhs);\n    return __int_as_float(soft ? (b | 1) : (b & ~1));\n",
        preludes=(CPU_MATH,),
    )
)
def rhs_tag(rhs: float, soft: bool) -> float:
    """A contact normal's rhs word ``rhs`` with its verdict ``soft`` in its lowest bit."""
    ...


@wp.func_native(dual_native("    return (__float_as_int(rhs) & 1) != 0;\n", preludes=(CPU_MATH,)))
def rhs_soft(rhs: float) -> bool:
    """The verdict a contact normal's rhs word carries: whether it is soft."""
    ...


def soft_bit(rhs: str) -> str:
    """The native verdict (``int``, 1: soft) a contact normal's rhs word ``rhs`` carries (:func:`rhs_soft`)."""
    return f"(__float_as_int({rhs}) & 1)"


def rigid_rhs(rhs: str) -> str:
    """A contact normal's native rhs value ``rhs`` tagged rigid (:func:`rhs_tag`): a rebound a sweep fires."""
    return f"__int_as_float(__float_as_int({rhs}) & ~1)"


def keep_verdict(value: str, law: str) -> str:
    """A native rhs ``value`` formed from a contact row's rhs word ``law``, re-tagged with that word's verdict."""
    return f"__int_as_float((__float_as_int({value}) & ~1) | {soft_bit(law)})"


def staged_rhs(law: str, incident: str, kind: str) -> str:
    """The native bits of a row's rhs at ``du = 0``, its law's rhs word ``law`` plus its ``incident``; a contact
    normal's (``kind``) re-tagged with its law word's verdict (:func:`rhs_tag`), every other row's as summed."""
    plain = f"__float_as_int({law} + {incident})"
    return f"({kind} == {ROW_CONTACT} ? (({plain} & ~1) | {soft_bit(law)}) : {plain})"


RECORDS = "row_record.data"
"""The line's records (``row_record``), where a row's record is read unless a run's window holds it."""


def record_ref(
    row: str,
    word: int,
    base: str = "",
    words: int = RECORD_WORDS,
    records: str = RECORDS,
    apart: bool = False,
    then: str = "",
) -> str:
    """Native: word ``word`` of row ``row``'s record (and ``then``, a native offset, words past it in its quad), the one
    map from a record's word to where it lies. The records of its class (``words`` each) lie in ``records`` from
    ``base`` (a native ``int`` offset; none where they start at the class's row 0), row by row whole: a free row's
    header, a window's records. A dense row's record in the line's arrays lies ``apart``: its fixed quads' words in
    ``records`` (:func:`fixed_words` a row), its moving quad's in :data:`MOVING` (from ``off_mov_dense``)."""
    if not 0 <= word < words:
        raise ValueError(f"a record of {words} words has no word {word}")
    at, past = (f"{base} + " if base else ""), (f" + {then}" if then else "")
    if not apart:
        return f"{records}[{at}({row}) * {words} + {word}{past}]"
    if word // 4 == MOVING_QUAD:
        return f"{MOVING}.data[off_mov_dense + ({row}) * 4 + {word % 4}{past}]"
    return f"{records}[{at}({row}) * {words - 4} + {4 * fixed_quad(word // 4) + word % 4}{past}]"


def load_row_record(
    names: tuple[str, ...],
    row: str,
    base: str,
    indent: str,
    words: int = RECORD_WORDS,
    records: str = RECORDS,
    apart: bool = False,
) -> str:
    """Load row ``row``'s record's first quads into the ``int4`` locals ``names``, a quad each (the class's records,
    ``words`` each, in ``records`` from ``base``, :func:`record_ref`): a packed free row's header into one, a packed
    dense record into two, a split one's into one more."""
    if not 0 < len(names) * 4 <= words:
        raise ValueError(f"a record of {words} words loads into at most {words // 4} quads, not {len(names)}")
    return "\n".join(
        f"{indent}{name} = *reinterpret_cast<const int4*>(&{record_ref(row, 4 * q, base, words, records, apart)});"
        for q, name in enumerate(names)
    )
