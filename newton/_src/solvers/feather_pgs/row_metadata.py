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
"""Words of a dense row's packed record (:func:`pack_row_record`): two ``int4``, which a row loop loads a row ahead."""

HEADER_WORDS = 4
"""Words of a free row's packed record: its header alone (:func:`pack_row_record`), one ``int4``: its sides' widths are
its class's, its friction coefficient the line's (``row_mu``)."""

SPLIT_WORDS = 4
"""Words a split record (:func:`split_records`) adds after the packed one's: one ``int4``, its second side's first world
coordinate and its parent (:func:`pack_row_record`)."""


def record_words(free: bool, split: bool = False) -> int:
    """Words of a row's record by its class: :data:`HEADER_WORDS` a free row, :data:`RECORD_WORDS` a dense one, and a
    split record's :data:`SPLIT_WORDS` more."""
    return (HEADER_WORDS if free else RECORD_WORDS) + (SPLIT_WORDS if split else 0)


def split_word(words: int, word: int) -> int:
    """Word ``word`` of a split record's last quad (0: the second side's first coordinate, 1: the parent) in a record
    of ``words`` words."""
    return int(words) - SPLIT_WORDS + int(word)


def record_layout(first: int, base: int, pitch: int, split: bool = False) -> tuple[int, int]:
    """A line's records from its row ``first`` (the dense rows' first where their metadata streams, ``base`` where only
    the free rows' stream, ``pitch`` where none): the free rows' first word (the dense rows' records before them,
    :func:`record_words` each) and the line's words (then the free rows' records); ``split`` (:func:`split_records`)."""
    first, base, pitch = int(first), int(base), int(pitch)
    dense = max(min(base, pitch) - first, 0)
    free = max(pitch - max(first, base), 0)
    validate_record_rows(max(base if dense else 0, free), split)
    dense_words = dense * record_words(False, split)
    return dense_words, dense_words + free * record_words(True, split)


def record_views(records, free_first, split: bool = False) -> tuple[list, list]:
    """A host array of lines' records (``[lines, words]``) as each line's dense rows' (``[rows, words]``) and free
    rows' records, the free rows' from the line's first free word ``free_first[line]`` (its body base times the dense
    rows' words where those stream: :func:`record_layout`; :func:`record_words` each). Views of ``records``."""
    dense_words, free_words = record_words(False, split), record_words(True, split)
    dense, free = [], []
    for line in range(records.shape[0]):
        first = int(free_first[line])
        tail = records[line, first:]
        dense.append(records[line, :first].reshape(-1, dense_words))
        free.append(tail[: tail.size // free_words * free_words].reshape(-1, free_words))
    return dense, free


def pack_row_record(
    record: str,
    words: int | str = "words",
    *,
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
    """Store a row's record of ``words`` words (:func:`record_words`) at the ``int`` pointer ``record``: its header, its
    sides' first world coordinates ``dof_a`` and ``dof_b`` (16-bit halves, -1 for none), the bits of its stored
    ``diagonal`` (a free row's inverse) and of its ``rhs`` at ``du = 0``, and its kind and parent word
    (:func:`record_kind`); a dense row's then its sides' widths ``n_a`` and ``n_b`` (two 16-bit halves), its friction
    coefficient ``mu``, its idle ``key`` and its idle ``root`` (:func:`.projection_laws.idle_key`, ``idle_root``: the
    bounds the live order passes idle rows by, formed once with the record). Each field is a native expression, by default the local of its name, and
    ``words`` a class's count or, a native expression, the row's.

    A ``split`` record (:func:`split_records`, the line's) holds ``dof_a`` whole in the header's first word and no
    parent in its kind word, then a last quad of ``dof_b`` and ``parent`` (:func:`split_word`) and the two words
    ``ring``, which a grouped world's records stage fills with its patch rings' words (:meth:`.sweep.WorldRows.ring_word`):
    zero where a writer stores the whole record, kept where a step that holds the pass's rows stores its moving words
    alone (:func:`pack_moving_words`). The quad is
    stored whole: a partial store leaves partial 32-byte sectors, which the L2 merges with memory."""
    if words not in (HEADER_WORDS, RECORD_WORDS) and not isinstance(words, str) and not split:
        raise ValueError(f"a record holds {HEADER_WORDS} or {RECORD_WORDS} words, not {words}")
    firsts, kind_parent = (dof_a, "-1") if split else (f"({dof_a} << 16) | ({dof_b} & 0xFFFF)", parent)
    text = (
        f"{indent}int4 record_a;\n"
        f"{indent}record_a.x = {firsts};\n"
        f"{indent}record_a.y = __float_as_int({diagonal});\n"
        f"{indent}record_a.z = __float_as_int({rhs});\n"
        f"{indent}record_a.w = {record_kind(kind, kind_parent)};"
    )
    text += f"\n{indent}*reinterpret_cast<int4*>({record}) = record_a;"
    tail = f"*reinterpret_cast<int4*>({record} + 4) = make_int4({n_a} | ({n_b} << 16), __float_as_int({mu}), __float_as_int({key}), __float_as_int({root}));"
    extra = SPLIT_WORDS if split else 0
    if isinstance(words, str):
        text += f"\n{indent}if ({words}{f' - {extra}' if extra else ''} > {HEADER_WORDS}) " + tail
    elif words - extra != HEADER_WORDS:
        text += f"\n{indent}" + tail
    if split:
        text += f"\n{indent}*reinterpret_cast<int4*>({record} + ({words}) - {SPLIT_WORDS}) = make_int4({dof_b}, {parent}, {ring[0]}, {ring[1]});"
    return text


MOVING_WORDS = (1, 2, 6, 7)
"""A dense row's record's words that move inside its collision pass (:func:`pack_row_record`): its diagonal, its rhs,
its idle key and its idle root, at their places in the packed and the split record alike. Its other words (its sides,
kind, parent, widths, friction coefficient and patch ring words) are fixed by the pass's first step."""


def pack_moving_words(record: str, values: tuple[str, ...] = ("diagonal", "rhs", "key", "root")) -> str:
    """Store a row's record's :data:`MOVING_WORDS` named in ``values`` at the ``int`` pointer ``record`` from the locals
    of their names (``diagonal``, ``rhs``, ``key``, ``root``): what a step that holds its collision pass's rows stores
    of a dense row, its other words kept from the pass's first step; a substep that holds a free row stores its ``rhs``
    alone (its header's word)."""
    return "\n".join(
        f"    {record}[{word}] = __float_as_int({value});"
        for word, value in zip(MOVING_WORDS, ("diagonal", "rhs", "key", "root"), strict=True)
        if value in values
    )


@wp.func_native(
    dual_native(
        f"    return __int_as_float(record.data[(size_t)line * {line_size('record')} + at + {MOVING_WORDS[0]}]);\n",
        preludes=(CPU_MATH,),
    )
)
def record_diagonal(record: wp.array2d[wp.int32], line: int, at: int) -> float:
    """The diagonal word of the dense row's record at word ``at`` of line ``line``'s records (:data:`MOVING_WORDS`)."""
    ...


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


def record_word(row: str, word: int, base: str, words: int = RECORD_WORDS, records: str = RECORDS) -> str:
    """Word ``word`` of row ``row``'s record, the records of its class (``words`` each) in ``records`` from ``base`` (a
    native ``int`` offset; none where ``records`` starts at the class's row 0)."""
    if not 0 <= word < words:
        raise ValueError(f"a record of {words} words has no word {word}")
    return f"{records}[{f'{base} + ' if base else ''}({row}) * {words} + {word}]"


def load_row_record(
    names: tuple[str, ...], row: str, base: str, indent: str, words: int = RECORD_WORDS, records: str = RECORDS
) -> str:
    """Load row ``row``'s record into the ``int4`` locals ``names``, a quad each (the class's records, ``words`` each,
    in ``records`` from ``base``, :func:`record_word`): a packed free row's header into one, a packed dense record into
    two, a split one's into one more."""
    if len(names) * 4 != words:
        raise ValueError(f"a record of {words} words loads into {words // 4} quads, not {len(names)}")
    at = f"&{records}[{f'{base} + ' if base else ''}({row}) * {words}]"
    loads = [
        f"{indent}{name} = *reinterpret_cast<const int4*>({at}{f' + {4 * q}' if q else ''});"
        for q, name in enumerate(names)
    ]
    return "\n".join(loads)
