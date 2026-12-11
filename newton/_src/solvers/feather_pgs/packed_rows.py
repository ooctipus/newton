# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Dense rows stored packed by support: the one store of whitened rows, which the matrix-free sweeps and native sparse
factors' sweep (case K1) read.

A dense row touches at most two articulations, its sides (:func:`.row_records.row_sides`), the first by index. The one
writer stores its whitened form ``Z = L^-1 P J^T`` (``packed_Z``), walked from its seeds (:mod:`.walk_rows`), with its
incident velocity ``J v_hat``. ``Z`` keeps ``J``'s support, the ancestors of the row's bodies; a row's diagonal is
``|Z|^2`` (the row law adds ``cfm``) and its velocity term ``J v_hat + Z^T du``, ``du`` the sweeps' velocity change,
which the step's one leave walks down (:func:`.factor.walk.walk_leave_kernel`).

An entry's world coordinate is not stored; it follows from the layout, chosen from the data:

- by side: the first side's coordinates, then the second's, ``S`` the most two articulations of a world hold
  (:func:`support_width`); ``dense`` where that is the widest world's, entry ``e`` at coordinate ``e`` (the form the
  routes that hold a world's coordinates on lanes read); :data:`WIDE` where bilateral elimination corrects a row past
  its sides (:mod:`.factor.closure`);
- by support class (:func:`row_classes`): each side its seeds' root paths, where a lane of the sweep that reads the
  rows holds fewer of a row's entries (:meth:`.placement.Placement.place_row_classes`).

Entries ascend with the world's coordinates in every layout; the rows are never cleared (a tier that walks its
worlds' rows reads their seeds).
"""

from __future__ import annotations

import dataclasses
from functools import cache

import numpy as np
import warp as wp

from . import field_group, host_index
from .device_preludes import DevicePrelude, substitute
from .field_group import Field, FieldGroup

__all__ = [
    "CLASS_SIDES",
    "PACKED_ROWS",
    "PACKED_SIDES",
    "PACKED_SIDES_BY_SIDE",
    "PACKED_SIDES_DENSE",
    "WIDE",
    "RowClasses",
    "SupportTable",
    "class_rank",
    "class_sides",
    "path_masks",
    "row_classes",
    "support_width",
]

WIDE = 2
"""The ``dense`` layout of rows that bilateral elimination corrected: every entry is a world coordinate's, sides or
not."""

PACKED_ROWS = FieldGroup(Field("packed_Z", wp.float32, ("line", "row", "support"), owner="placement"))
"""Each dense row's packed entries: its whitened value."""


_PACKED_SIDES = """    // A packed row's entries (packed_rows): SIDES_COORDINATE(off0, n0, off1, n1, e) is the world coordinate of entry
    // e of a row whose sides start at world coordinates off0 and off1 and hold n0 and n1 coordinates, -1 past them.
    // Dense: entry e is coordinate e, held inside a side's coordinates; else the first side's entries, then the second's.
    const auto SIDES_COORDINATE = [&](const int off0, const int n0, const int off1, const int n1, const int e) {
        if ($dense) return ((e >= off0 && e < off0 + n0) || (e >= off1 && e < off1 + n1)) ? e : -1;
        return e < n0 ? off0 + e : (e < n0 + n1 ? off1 + e - n0 : -1);
    };
    // PACKED_COORDINATE(sides, e): from the row's sides (-1 for none).
    const auto PACKED_COORDINATE = [&](const wp::vec2i sides, const int e) {
        const int a0 = sides[0], a1 = sides[1];
        const int n0 = a0 >= 0 ? response_dofs.data[a0] : 0, n1 = a1 >= 0 ? response_dofs.data[a1] : 0;
        const int off0 = a0 >= 0 ? articulation_world_dof_offset.data[a0] : 0;
        const int off1 = a1 >= 0 ? articulation_world_dof_offset.data[a1] : 0;
        return SIDES_COORDINATE(off0, n0, off1, n1, e);
    };
    // RECORD_COORDINATE(firsts, widths, e): from the words of a streamed row's record that hold its sides
    // (row_metadata.pack_row_record: their first world coordinates and widths, 16-bit halves).
    const auto RECORD_COORDINATE = [&](const int firsts, const int widths, const int e) {
        return SIDES_COORDINATE(firsts >> 16, widths & 0xFFFF, (firsts << 16) >> 16, (widths >> 16) & 0xFFFF, e);
    };
    // PACKED_FIRST(sides, art): the entry where articulation art's side of a row with these sides starts, -1 when it
    // is not one of them (dense_rows.jacobian_row).
    const auto PACKED_FIRST = [&](const wp::vec2i sides, const int art) {
        if (art < 0 || (art != sides[0] && art != sides[1])) return -1;
        if ($dense) return articulation_world_dof_offset.data[art];
        return art == sides[0] ? 0 : response_dofs.data[sides[0]];
    };"""


def _packed_sides(name: str, dense: str) -> DevicePrelude:
    text = substitute(_PACKED_SIDES, dense=dense)
    return DevicePrelude(name, text, text)


PACKED_SIDES = _packed_sides("packed_sides", "packed_dense != 0")
"""``PACKED_COORDINATE(sides, e)``, ``RECORD_COORDINATE(firsts, widths, e)`` and ``PACKED_FIRST(sides, art)`` for native
sources that take ``response_dofs``, ``articulation_world_dof_offset`` and ``packed_dense``: a packed row's coordinates
from its sides or from its record's words (no stored coordinates), and where a side starts."""
# The same, the rows' layout known where the kernel is built: at their coordinates (dense), or by side.
PACKED_SIDES_DENSE = _packed_sides("packed_sides_dense", "true")
PACKED_SIDES_BY_SIDE = _packed_sides("packed_sides_by_side", "false")


def support_width(response_dofs: np.ndarray, art_to_world: np.ndarray, world_count: int) -> int:
    """The most ``response_dofs`` (each articulation's coordinates, or any width a side takes) two articulations of one
    world hold (``art_to_world``, -1 for none), at least one: the packed rows' width by side or two contact paths'."""
    largest = np.zeros((max(int(world_count), 1), 2), dtype=np.int64)
    for size, world in zip(np.asarray(response_dofs).tolist(), np.asarray(art_to_world).tolist(), strict=True):
        if world < 0:
            continue
        if size > largest[world, 0]:
            largest[world, 1] = largest[world, 0]
            largest[world, 0] = size
        elif size > largest[world, 1]:
            largest[world, 1] = size
    return max(int(largest.sum(axis=1).max()), 1)


ROW_CLASSES = (
    Field("body_class", wp.int32, ("body",)),
    Field("limit_class", wp.int32, ("dof",)),
    Field("pair_class", wp.int32, ("endpoint", "endpoint")),
    Field("class_dof", wp.int32, ("class", "entry")),
    Field("class_count", wp.int32, ("class",)),
    Field("row_class", wp.int32, ("world", "row")),
)
"""The rows' support classes (:func:`row_classes`): each body's and coordinate's endpoint (its root path; a
coordinate's is its body's), two endpoints' union, each class's tree coordinates (ascending, -1 padded) and count, and
each row's word: its two classes (13 bits each, ``NO_CLASS`` none) and its first side's entries (6 bits)."""

RowClasses = field_group.struct("RowClasses", ROW_CLASSES, __name__)

NO_CLASS = 0x1FFF
"""A row's side without a class, and the bound of the classes' ids; a row's first side holds fewer than 64 entries."""

_CLASS_SIDES_AT = """    // A row by its support classes (packed_rows.row_classes): each side's entries its class's tree coordinates,
    // ascending, the first side's then the second's. CLASS_ENTRY(off0, off1, word, e): entry e's world coordinate (-1
    // past them) for sides at off0 and off1 and the row's word (its classes, 13 bits each, 0x1FFF none, and its
    // first side's entries above them): one load of the classes' table an entry.
    const auto CLASS_ENTRY = [&](const int off0, const int off1, const int word, const int e) {
        const int W = class_dof.shape[1], c0 = word & 0x1FFF, c1 = (word >> 13) & 0x1FFF, n0 = (word >> 26) & 0x3F;
        if (e < n0) return off0 + ${TABLE}[c0 * W + e];
        const int k = e - n0;
        if (c1 == 0x1FFF || k >= W) return -1;
        const int d = ${TABLE}[c1 * W + k];
        return d >= 0 ? off1 + d : -1;
    };
    // From the row's sides, or from its record's words (its sides' first world coordinates and its classes).
    const auto CLASS_COORDINATE = [&](const wp::vec2i sides, const int classes, const int e) {
        return CLASS_ENTRY(sides[0] >= 0 ? articulation_world_dof_offset.data[sides[0]] : 0,
                           sides[1] >= 0 ? articulation_world_dof_offset.data[sides[1]] : 0, classes, e);
    };
    const auto CLASS_RECORD_COORDINATE = [&](const int firsts, const int classes, const int e) {
        return CLASS_ENTRY(firsts >> 16, (firsts << 16) >> 16, classes, e);
    };"""


def class_sides(table: str = "class_dof.data") -> str:
    """The rows' support classes' accessors (``CLASS_ENTRY``, ``CLASS_COORDINATE``, ``CLASS_RECORD_COORDINATE``),
    reading the classes' table at ``table``: the kernel's (``class_dof``), or a block's copy of it in its stage."""
    return substitute(_CLASS_SIDES_AT, TABLE=table)


_CLASS_SIDES = class_sides()
CLASS_SIDES = DevicePrelude("class_sides", _CLASS_SIDES, _CLASS_SIDES)

_CLASS_RANK = """    // The writer's classes: CLASS_OF(classes, e0, e1) the class of a side whose seeds' endpoints are e0 and e1 (e0
    // twice for one seed); CLASS_RANK(classes, cls, c) tree coordinate c's entry in class cls, -1 off it;
    // CLASS_NEXT(classes, cls, at, c) the same for coordinates in the class, from the cursor at (-1 to start): one
    // step a coordinate for a walk's, which descend; CLASS_WORD(classes, c0, c1) a row's word (-1 none).
    const auto CLASS_OF = [](const auto& classes, const int e0, const int e1) -> int {
        return classes.pair_class.data[(size_t)e0 * classes.pair_class.shape[1] + e1];
    };
    const auto CLASS_RANK = [](const auto& classes, const int cls, const int c) -> int {
        const int* const dofs = classes.class_dof.data + (size_t)cls * classes.class_dof.shape[1];
        const int n = classes.class_count.data[cls];
        int lo = 0, hi = n;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (dofs[mid] < c)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo < n && dofs[lo] == c ? lo : -1;
    };
    const auto CLASS_NEXT = [](const auto& classes, const int cls, int& at, const int c) -> int {
        const int* const dofs = classes.class_dof.data + (size_t)cls * classes.class_dof.shape[1];
        if (at < 0 || dofs[at] < c) at = classes.class_count.data[cls] - 1;
        while (at > 0 && dofs[at] > c) --at;
        return at;
    };
    const auto CLASS_WORD = [](const auto& classes, const int c0, const int c1) -> int {
        const unsigned n0 = c0 >= 0 ? (unsigned)classes.class_count.data[c0] : 0u;
        return (int)((unsigned)(c0 & 0x1FFF) | ((unsigned)(c1 & 0x1FFF) << 13) | (n0 << 26));
    };"""


@cache
def class_rank() -> DevicePrelude:
    """The one writer's ``CLASS_OF``, ``CLASS_RANK``, ``CLASS_NEXT`` and ``CLASS_WORD``, beside its walk's preludes."""
    return DevicePrelude("class_rank", _CLASS_RANK, _CLASS_RANK)


@dataclasses.dataclass(frozen=True, eq=False)
class SupportTable:
    """:data:`ROW_CLASSES` on the host but the rows' classes, and the widest row's entries."""

    body_class: np.ndarray
    limit_class: np.ndarray
    pair_class: np.ndarray
    class_dof: np.ndarray
    class_count: np.ndarray
    width: int

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, f.name).nbytes for f in ROW_CLASSES[:-1])


def path_masks(parent, first) -> np.ndarray:
    """Each node's root path (its ancestors' coordinates and its own, node ``b``'s from ``first[b]`` to ``first[b + 1]``)
    as a mask, a bit a tree coordinate, of a walking class's tree of at most 64 coordinates (``parent``, ``first``:
    its path table, parents first): a row side's support, the same coordinates as its class's (:func:`row_classes`)."""
    if first[-1] > 64:
        raise ValueError("Path masks hold at most 64 coordinates")
    masks = np.zeros(len(parent), dtype=np.uint64)
    for b, up in enumerate(parent):
        own = sum(1 << c for c in range(first[b], first[b + 1]))
        masks[b] = np.uint64(own) | (masks[up] if up >= 0 else np.uint64(0))
    return masks


def row_classes(walks, art_class, art_world, world_count, joints, contact_body, mimic_dofs=None) -> SupportTable | None:
    """The rows' support classes (:data:`ROW_CLASSES`), ``None`` past 16-bit ids: a side lives on its seeds' root
    paths. A body's endpoint is its path in its walking class (``walks``' ``(parent, first)``, by ``art_class``); two
    seeds on one tree (``contact_body`` pairs, ``mimic_dofs``) take their union. The widest row: two trees' widest
    contact paths in a world, or one side's widest class. ``joints``: the articulations' first and end joints, each
    joint's child and first coordinate."""
    paths = []
    for parent, first in walks:
        held: list[tuple[int, ...]] = []
        for b, up in enumerate(parent):
            held.append((held[up] if up >= 0 else ()) + tuple(range(first[b], first[b + 1])))
        paths.append(held)
    base = host_index.offsets([len(p) for p in paths])
    endpoints = max(int(base[-1]), 1)
    classes: dict[tuple[int, tuple[int, ...]], int] = {}
    pair = np.full((endpoints, endpoints), -1, dtype=np.int32)
    for t, held in enumerate(paths):
        for b, path in enumerate(held):
            pair[base[t] + b, base[t] + b] = classes.setdefault((t, path), len(classes))

    def union(e0: int, e1: int) -> None:
        t = int(np.searchsorted(base, e0, side="right")) - 1
        path = tuple(sorted(set(paths[t][e0 - base[t]]) | set(paths[t][e1 - base[t]])))
        pair[e0, e1] = pair[e1, e0] = classes.setdefault((t, path), len(classes))

    start, end, child, qd_start = joints
    arts = np.flatnonzero(art_class >= 0)
    art, local = host_index.expand(end[arts] - start[arts])
    joint = start[arts][art] + local
    # A free body's welded bodies ride on its root (its class walks the root alone): their endpoint is the root's.
    cls = art_class[arts][art]
    endpoint = base[cls] + np.minimum(local, np.diff(base)[cls] - 1)
    body_class = np.full(max(contact_body.size, 1), -1, dtype=np.int32)
    held = child[joint] >= 0
    body_class[child[joint][held]] = endpoint[held]
    at, rank = host_index.expand(qd_start[joint + 1] - qd_start[joint])
    limit_class = np.full(max(int(qd_start[-1]), 1), -1, dtype=np.int32)
    limit_class[qd_start[joint][at] + rank] = endpoint[at]
    contacts = np.unique(body_class[: contact_body.size][contact_body & (body_class[: contact_body.size] >= 0)])
    owner = np.searchsorted(base, contacts, side="right") - 1
    widest = np.zeros(len(paths), dtype=np.int64)
    for t in range(len(paths)):
        mine = contacts[owner == t].tolist()
        widest[t] = max((len(paths[t][e - base[t]]) for e in mine), default=0)
        for i, e0 in enumerate(mine):
            for e1 in mine[i + 1 :]:
                union(e0, e1)
    if mimic_dofs is not None:
        for d0, d1 in zip(*(np.asarray(d).tolist() for d in mimic_dofs), strict=True):
            e0, e1 = int(limit_class[d0]), int(limit_class[d1])
            if e0 >= 0 and e1 >= 0 and pair[e0, e1] < 0:
                union(e0, e1)
    if len(classes) >= NO_CLASS:
        return None
    entries = max((len(path) for _, path in classes), default=1)
    class_dof = np.full((max(len(classes), 1), max(entries, 1)), -1, dtype=np.int32)
    class_count = np.zeros(max(len(classes), 1), dtype=np.int32)
    for (_, path), k in classes.items():
        class_dof[k, : len(path)] = path
        class_count[k] = len(path)
    art_widest = np.zeros(art_class.size, dtype=np.int64)
    art_widest[arts] = widest[art_class[arts]]
    two = support_width(art_widest, art_world, world_count)
    return SupportTable(body_class, limit_class, pair, class_dof, class_count, max(entries, two, 1))
