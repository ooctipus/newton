# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Typed world storage over Warp virtual memory: tables whose rows grow and shrink in place.

A :class:`Table` lays out typed fields over :class:`warp.experimental.virtual_memory.Reservation` ranges and
publishes how many rows are ready to a device scalar, so a captured graph keeps its pointers while rows are mapped,
published, withdrawn and reclaimed around it. Withdrawal is stream ordered and checked on the device against the
rows that must stay (:attr:`Table.protected`); reclamation polls an event and never blocks. :class:`TableTransfer`
copies whole rows between tables inside a graph, and :func:`validate_captured_memory` admits captured fills and
copies only within ready rows. Warp owns the address ranges and pages; this module owns the world population
protocol built on them. See ``docs/design/dynamic_worlds.md``.
"""

from __future__ import annotations

import builtins
import ctypes
import dataclasses
import math
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

import warp as wp
import warp.experimental.virtual_memory as vm

_INT32_LIMIT = 2**31


def _capturing(device) -> builtins.bool:
    return device.is_capturing


def _round_up(value: int, unit: int) -> int:
    return (value + unit - 1) // unit * unit


def _can_map(pool: vm.PagePool, nbytes: int) -> builtins.bool:
    """Whether ``nbytes`` more mapped bytes, rounded up to pages, fit the pool's budget, counting its spares."""
    if pool.budget_bytes is None:
        return True
    pages = -(-nbytes // pool.page_bytes)
    created = max(0, pages - pool.spare_bytes // pool.page_bytes)
    return pool.mapped_bytes + pool.spare_bytes + created * pool.page_bytes <= pool.budget_bytes


def _release(reservation: vm.Reservation) -> None:
    """Free a reservation whose readers the caller already joined."""
    reservation.unmap_prefix(0, after=())
    reservation.release()


@dataclasses.dataclass(frozen=True)
class TableField:
    """One named, typed field of every :class:`Table` row."""

    name: str
    """The field name, unique within a table."""
    dtype: Any
    """A Warp value type."""
    shape: tuple[int, ...] = ()
    """The shape of the field within one row, at most three dimensions; ``()`` is one value per row."""
    packed: builtins.bool = True
    """Whether the field shares the table's packed row. With ``False`` it gets a dense array of its own."""
    alignment: int | None = None
    """Byte alignment, a power of two from the dtype's scalar alignment through 16; ``None`` uses the former."""


def _value_dtype(dtype):
    dtype = {int: wp.int32, float: wp.float32, builtins.bool: wp.bool}.get(dtype, dtype)
    try:
        if not wp.types.type_is_value(dtype):
            raise TypeError
        width = wp.types.type_size_in_bytes(dtype)
        alignment = wp.types.type_size_in_bytes(getattr(dtype, "_wp_scalar_type_", dtype))
    except (TypeError, AttributeError) as error:
        raise ValueError(f"Table fields require a Warp value dtype, got {dtype!r}") from error
    return dtype, width, alignment


@wp.struct
class _TransferField:
    source_words: wp.array2d[wp.uint32]
    destination_words: wp.array2d[wp.uint32]
    source_bytes: wp.array2d[wp.uint8]
    destination_bytes: wp.array2d[wp.uint8]
    unit_count: int
    use_words: int


@wp.kernel(enable_backward=False)
def _withdraw_ready(
    protected: wp.array[wp.int32],
    ready: wp.array[wp.int32],
    target: int,
    prerequisite: wp.array[wp.int32],
    status: wp.array[wp.int32],
):
    status[0] = 0
    if prerequisite and prerequisite[0] != 0:
        status[0] = 1
    elif target < 0 or target > ready[0] or protected[0] < 0 or protected[0] > target:
        status[0] = 2
    else:
        ready[0] = target


@wp.kernel(enable_backward=False)
def _clear_transfer(
    count: wp.array[wp.int32],
    source_rows: wp.array[wp.int32],
    destination_rows: wp.array[wp.int32],
    source_seen: wp.array[wp.int32],
    destination_seen: wp.array[wp.int32],
    status: wp.array[wp.int32],
):
    index = wp.tid()
    if index == 0:
        status[0] = 0
        if count[0] < 0 or count[0] > source_rows.shape[0] or count[0] > destination_rows.shape[0]:
            status[0] = 1
    if index < source_seen.shape[0]:
        source_seen[index] = 0
    if index < destination_seen.shape[0]:
        destination_seen[index] = 0


@wp.kernel(enable_backward=False)
def _validate_transfer(
    count: wp.array[wp.int32],
    source_rows: wp.array[wp.int32],
    destination_rows: wp.array[wp.int32],
    source_ready: wp.array[wp.int32],
    destination_ready: wp.array[wp.int32],
    source_seen: wp.array[wp.int32],
    destination_seen: wp.array[wp.int32],
    status: wp.array[wp.int32],
    same_table: int,
    source_capacity: int,
    destination_capacity: int,
):
    index = wp.tid()
    if count[0] < 0 or count[0] > source_rows.shape[0] or count[0] > destination_rows.shape[0] or index >= count[0]:
        return
    source, destination = source_rows[index], destination_rows[index]
    if (
        source_ready[0] < 0
        or source_ready[0] > source_capacity
        or destination_ready[0] < 0
        or destination_ready[0] > destination_capacity
        or source < 0
        or source >= source_ready[0]
        or destination < 0
        or destination >= destination_ready[0]
    ):
        wp.atomic_max(status, 0, 2)
        return
    if wp.atomic_add(destination_seen, destination, 1) != 0:
        wp.atomic_max(status, 0, 3)
    if same_table != 0:
        wp.atomic_max(source_seen, source, 1)


@wp.kernel(enable_backward=False)
def _validate_transfer_overlap(
    source_seen: wp.array[wp.int32], destination_seen: wp.array[wp.int32], status: wp.array[wp.int32]
):
    index = wp.tid()
    if source_seen[index] != 0 and destination_seen[index] != 0:
        wp.atomic_max(status, 0, 4)


@wp.kernel(enable_backward=False)
def _transfer_fields(
    fields: wp.array[_TransferField],
    count: wp.array[wp.int32],
    source_rows: wp.array[wp.int32],
    destination_rows: wp.array[wp.int32],
    status: wp.array[wp.int32],
    workers: int,
):
    field_index, thread = wp.tid()
    if status[0] != 0:
        return
    field = fields[field_index]
    width = wp.int64(field.unit_count)
    index = wp.int64(thread)
    total = wp.int64(count[0]) * width
    if index >= total:
        return
    ordinal, column = index // width, index % width
    row_step, column_step = wp.int64(0), wp.int64(0)
    if total > wp.int64(workers):
        row_step, column_step = wp.int64(workers) // width, wp.int64(workers) % width
    while index < total:
        source, destination = source_rows[ordinal], destination_rows[ordinal]
        if field.use_words != 0:
            field.destination_words[destination, column] = field.source_words[source, column]
        else:
            field.destination_bytes[destination, column] = field.source_bytes[source, column]
        # Advance the flattened index without dividing for every copied unit.
        ordinal += row_step
        column += column_step
        if column >= width:
            column -= width
            ordinal += wp.int64(1)
        index += wp.int64(workers)


def _check_count_scalar(array, device, name):
    if (
        not isinstance(array, wp.array)
        or array.dtype != wp.int32
        or array.shape != (1,)
        or not array.is_contiguous
        or array.device != device
    ):
        raise ValueError(f"{name} must be one contiguous int32 element on {device}")


class TableRetirement:
    """The pending second step of a :meth:`Table.withdraw`: unmap the withdrawn rows once readers finish.

    The device validated the withdrawal and lowered the ready count in stream order; :attr:`status` holds the
    outcome: ``0`` accepted, ``1`` rejected by the prerequisite, ``2`` rejected because the target was below the
    protected count or above the ready count. :meth:`reclaim` and :meth:`cancel` poll the recorded event and
    never wait.
    """

    def __init__(self, table: Table):
        device = table.device
        self._table = table
        self.status = wp.zeros(1, dtype=wp.int32, device=device)
        """Device outcome of the latest withdrawal; read it only in stream order after the withdrawal."""
        self._receipt = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=True)
        self._event = wp.Event(device)
        self._pending = False
        self._rows = 0
        self._reclaim_started = False

    @property
    def table(self) -> Table:
        """The table whose rows are withdrawn."""
        return self._table

    @property
    def pending(self) -> builtins.bool:
        """Whether the withdrawal awaits :meth:`reclaim` or :meth:`cancel`."""
        return self._pending

    @property
    def rows(self) -> int:
        """The ready rows requested by the withdrawal."""
        return self._rows

    @property
    def event(self) -> wp.Event:
        """The event recorded after the withdrawal; complete once every earlier reader of the rows finished."""
        return self._event

    @property
    def reclaim_started(self) -> builtins.bool:
        """Whether :meth:`reclaim` started unmapping, which forbids :meth:`cancel`."""
        return self._reclaim_started

    def _completed(self) -> builtins.bool:
        table = self._table
        if _capturing(table.device):
            raise RuntimeError("Table retirement cannot be resolved during graph capture")
        if not self._event.is_complete:
            return False
        status = int(self._receipt.numpy()[0])
        if status != 0:
            self._pending = False
            raise RuntimeError(
                f"The device rejected the withdrawal (status {status}); readiness and mappings are unchanged"
            )
        table._ready_rows = self._rows
        return True

    def reclaim(self) -> builtins.bool:
        """Unmap the withdrawn rows' pages once every earlier reader has finished; return ``False`` while pending.

        Pages covering accepted rows stay mapped. The pages return to the pool. A driver failure keeps the
        retirement pending so a later call can retry; surviving-prefix work may continue meanwhile.

        Raises:
            RuntimeError: If the device rejected the withdrawal, a capture is active, or unmapping failed.
        """
        if not self._pending:
            return True
        if not self._completed():
            return False
        table = self._table
        self._reclaim_started = True
        for reservation, width in table._spans():
            reservation.unmap_prefix(table._rounded_bytes(reservation, width, self._rows))
        self._pending = False
        self._reclaim_started = False
        return True

    def cancel(self) -> builtins.bool:
        """Keep the mappings and the accepted lower readiness once readers finish; ``False`` while pending.

        Raises:
            RuntimeError: If reclamation already started, the device rejected the withdrawal, or a capture is
                active.
        """
        if not self._pending:
            return True
        if self._reclaim_started:
            raise RuntimeError("Cannot cancel a retirement after reclamation started")
        if not self._completed():
            return False
        self._pending = False
        return True

    def __repr__(self):
        return f"TableRetirement(rows={self._rows}, pending={self._pending})"


class Table:
    """Typed rows laid out over virtual memory, with the accessible row count published to the device.

    Packed fields share one row of :attr:`row_stride_bytes` bytes, so a layout of many small fields maps its
    pages once. Each field with ``packed=False`` gets a dense array of its own. With a :class:`vm.PagePool`, every
    array covers :attr:`capacity` rows at addresses that never move, and pages are mapped in step across all
    of them; without a pool the table is fully allocated and every row is ready.

    Four quantities stay distinct: ``capacity >= mapped rows >= ready rows >= protected rows``. Mapping makes
    rows accessible but neither initializes nor publishes them. :attr:`ready` is the device count consumers
    bound their work by, and :attr:`protected` is a caller-owned device count below which rows are never
    withdrawn, for example the rows that hold live data.

    Changing rows is host work outside graph capture, serialized by the caller:

    - :meth:`map` maps pages for more rows. New pages cannot race a reader, so it never waits.
    - :meth:`publish` raises :attr:`ready` in stream order on the current stream.
    - :meth:`withdraw` lowers :attr:`ready` in stream order after named reader streams, checked on the device
      against :attr:`protected`; the returned :class:`TableRetirement` unmaps once those readers finish.
    - :meth:`resize` synchronizes the reader streams, then maps or unmaps in one call.

    Args:
        capacity: Rows reserved for every field, at most ``2**31 - 1``.
        fields: The row layout.
        device: The device; defaults to the pool's device or the current device.
        pool: Supplies pages for a virtual table. ``None`` allocates every row up front.
        ready_rows: Rows mapped and published at construction (rounded up to whole pages). Defaults to
            ``capacity``; must be ``capacity`` without a pool.
        protected: A one-element int32 device array holding the protected row count. Defaults to a zero count
            owned by the table.

    Example:
        .. code-block:: python

            import warp.experimental.virtual_memory as vm

            pool = vm.PagePool("cuda:0", budget_bytes=256 << 20)
            table = Table(
                1 << 20,
                [TableField("x", wp.vec3, shape=(8,)), TableField("mass", wp.float32, packed=False)],
                pool=pool,
                ready_rows=0,
            )
            rows = table.map(4096)
            table.publish(rows)
            wp.launch(integrate, dim=table.capacity, inputs=[table.ready, table.arrays["x"]])
    """

    def __init__(
        self,
        capacity: int,
        fields: Sequence[TableField],
        *,
        device: wp.DeviceLike = None,
        pool: vm.PagePool | None = None,
        ready_rows: int | None = None,
        protected: wp.array | None = None,
    ):
        if pool is not None and not isinstance(pool, vm.PagePool):
            raise TypeError("pool must be a vm.PagePool or None")
        device = wp.get_device(device if device is not None else (pool.device if pool is not None else None))
        if pool is not None and pool.device != device:
            raise ValueError("The table device must match its page pool")
        if not device.is_cuda:
            raise RuntimeError("Tables require a CUDA device")
        if _capturing(device):
            raise RuntimeError("Tables are created outside graph capture")
        if type(capacity) is not int or not 1 <= capacity < _INT32_LIMIT:
            raise ValueError("Table capacity must be a positive int32 row count")
        ready_rows = capacity if ready_rows is None else ready_rows
        if type(ready_rows) is not int or not 0 <= ready_rows <= capacity:
            raise ValueError("ready_rows must lie within the table capacity")
        if pool is None and ready_rows != capacity:
            raise ValueError("Partially ready tables need a page pool")
        if protected is not None:
            _check_count_scalar(protected, device, "protected")

        specs: dict[str, TableField] = {}
        inner: dict[str, tuple[tuple[int, ...], tuple[int, ...], int]] = {}
        packed_widths, alignments = [], []
        for field in fields:
            if not isinstance(field, TableField) or not isinstance(field.name, str) or not field.name:
                raise ValueError("Table fields must be TableField records with nonempty names")
            if field.name in specs:
                raise ValueError(f"Duplicate table field: {field.name}")
            shape = tuple(field.shape)
            if len(shape) > 3 or any(type(n) is not int or not 0 <= n < _INT32_LIMIT for n in shape):
                raise ValueError(f"Field shapes have at most three nonnegative int32 dimensions: {field.name}")
            if type(field.packed) is not builtins.bool:
                raise ValueError(f"Field packing must be a bool: {field.name}")
            dtype, item_bytes, scalar_alignment = _value_dtype(field.dtype)
            alignment = scalar_alignment if field.alignment is None else field.alignment
            if (
                type(alignment) is not int
                or alignment < scalar_alignment
                or alignment > 16
                or alignment & (alignment - 1)
            ):
                raise ValueError(f"Field alignment must be a power of two from scalar alignment to 16: {field.name}")
            strides, stride = [], item_bytes
            for length in reversed(shape):
                strides.append(stride)
                stride *= length
            width = stride
            if width >= _INT32_LIMIT:
                raise ValueError(f"Field row width exceeds the int32 stride limit: {field.name}")
            specs[field.name] = TableField(field.name, dtype, shape, field.packed, alignment)
            inner[field.name] = (shape, tuple(reversed(strides)), width)
            packed_widths.append(width if field.packed else 0)
            alignments.append(alignment)
        cursor, offsets = 0, []
        for width, alignment in zip(packed_widths, alignments, strict=True):
            if width == 0:
                offsets.append(None)
                continue
            cursor = _round_up(cursor, alignment)
            offsets.append(cursor)
            cursor += width
        row_stride = _round_up(cursor, 16)
        if row_stride >= _INT32_LIMIT:
            raise ValueError("The packed row stride exceeds the int32 stride limit")
        dense = {name: inner[name][2] for name, spec in specs.items() if not spec.packed and inner[name][2] > 0}
        if pool is not None and not row_stride and not dense:
            raise ValueError("A virtual table needs a nonempty field")

        self._device = device
        self._pool = pool
        self._capacity = capacity
        self._fields = specs
        self._row_stride = row_stride
        self._offsets = {name: offset for name, offset in zip(specs, offsets, strict=True) if offset is not None}
        self._dense_widths = dense
        self.ready = wp.zeros(1, dtype=wp.int32, device=device)
        """Device count of the rows consumers may access; owned by the table."""
        self.protected = protected if protected is not None else wp.zeros(1, dtype=wp.int32, device=device)
        """Device count of the rows that may never be withdrawn; owned by the caller when supplied."""
        self.arrays: dict[str, wp.array] = {}
        """Typed arrays of shape ``(capacity, *field.shape)`` by field name, at addresses that never move."""
        self._packed: wp.array | None = None
        self._packed_reservation: vm.Reservation | None = None
        self._dense_reservations: dict[str, vm.Reservation] = {}
        self._ready_rows = 0
        self._retirement: TableRetirement | None = None
        self._graphs: weakref.WeakSet = weakref.WeakSet()
        self._transfers: weakref.WeakSet = weakref.WeakSet()
        self._placed: list[tuple[vm.Reservation, weakref.ref]] = []
        self._closed = False
        self._failed = False

        try:
            if pool is None:
                if row_stride:
                    self._packed = wp.empty((capacity, row_stride), dtype=wp.uint8, device=device)
            else:
                if row_stride:
                    self._packed_reservation = vm.Reservation(capacity * row_stride, pool=pool)
                    self._packed = self._place(self._packed_reservation, (capacity, row_stride), wp.uint8)
                for name, width in dense.items():
                    self._dense_reservations[name] = vm.Reservation(capacity * width, pool=pool)
            for name, spec in specs.items():
                shape, strides, width = inner[name]
                full_shape = (capacity, *shape)
                if name in self._offsets and self._packed_reservation is not None:
                    array = self._place(
                        self._packed_reservation,
                        full_shape,
                        spec.dtype,
                        offset_bytes=self._offsets[name],
                        strides=(row_stride, *strides),
                    )
                elif name in self._offsets:
                    array = wp.array(
                        ptr=self._packed.ptr + self._offsets[name],
                        shape=full_shape,
                        strides=(row_stride, *strides),
                        capacity=(capacity - 1) * row_stride + width,
                        dtype=spec.dtype,
                        device=device,
                    )
                    array._ref = self._packed
                elif name in self._dense_reservations:
                    array = self._place(self._dense_reservations[name], full_shape, spec.dtype)
                else:
                    array = wp.empty(full_shape, dtype=spec.dtype, device=device)
                self.arrays[name] = array
            if pool is None:
                self._ready_rows = capacity
            else:
                for reservation, width in self._spans():
                    reservation.map_prefix(self._rounded_bytes(reservation, width, ready_rows))
                self._ready_rows = self.mapped_rows
            self.ready.fill_(self._ready_rows)
        except BaseException:
            self.arrays.clear()
            self._packed = None
            for reservation in self._reservations():
                try:
                    _release(reservation)
                except Exception:
                    pass
            self._closed = True
            raise

    # Properties

    @property
    def device(self) -> wp.Device:
        """The table's device."""
        return self._device

    @property
    def pool(self) -> vm.PagePool | None:
        """The page pool of a virtual table, or ``None`` for a fully allocated table."""
        return self._pool

    @property
    def is_virtual(self) -> builtins.bool:
        """Whether pages are mapped as rows grow and shrink."""
        return self._pool is not None

    @property
    def capacity(self) -> int:
        """Rows reserved for every field."""
        return self._capacity

    @property
    def fields(self) -> Mapping[str, TableField]:
        """The row layout by field name, with resolved dtypes and alignments."""
        return dict(self._fields)

    @property
    def row_stride_bytes(self) -> int:
        """Bytes per packed row, a multiple of 16; zero without packed fields."""
        return self._row_stride

    @property
    def ready_rows(self) -> int:
        """The ready row count last published or confirmed on the host; a pending withdrawal is not included."""
        return self._ready_rows

    @property
    def mapped_rows(self) -> int:
        """Rows that every field has pages for; :attr:`capacity` for a fully allocated table."""
        if self._pool is None:
            return 0 if self._closed else self._capacity
        spans = self._spans()
        if not spans:
            return 0
        return min(self._capacity, *(reservation.mapped_bytes // width for reservation, width in spans))

    @property
    def retirement(self) -> TableRetirement | None:
        """The pending withdrawal, if any."""
        retirement = self._retirement
        return retirement if retirement is not None and retirement.pending else None

    @property
    def closed(self) -> builtins.bool:
        """Whether :meth:`close` retired the table."""
        return self._closed

    @property
    def failed(self) -> builtins.bool:
        """Whether a failed service left the table quarantined until it is closed."""
        return self._failed

    # Internal helpers

    def _reservations(self) -> list[vm.Reservation]:
        reservations = [] if self._packed_reservation is None else [self._packed_reservation]
        return reservations + list(self._dense_reservations.values())

    def _spans(self) -> list[tuple[vm.Reservation, int]]:
        spans = [] if self._packed_reservation is None else [(self._packed_reservation, self._row_stride)]
        spans.extend(
            (self._dense_reservations[name], width)
            for name, width in self._dense_widths.items()
            if name in self._dense_reservations
        )
        return spans

    @staticmethod
    def _rounded_bytes(reservation: vm.Reservation, width: int, rows: int) -> int:
        return min(reservation.size_bytes, _round_up(rows * width, reservation.page_bytes))

    def _check_service(self, *, virtual=True):
        if self._closed:
            raise RuntimeError("The table is closed")
        if self._failed:
            raise RuntimeError("A failed service quarantined this table; close it")
        if virtual and self._pool is None:
            raise RuntimeError("Only virtual tables change their mapped rows")
        if _capturing(self._device):
            raise RuntimeError("Table rows change outside graph capture")
        if self.retirement is not None:
            raise RuntimeError("Resolve the pending withdrawal (reclaim or cancel) first")

    def retain_graph(self, graph: wp.Graph) -> None:
        """Keep this table alive while ``graph`` is, and refuse to close it until then."""
        graph.retain(self)
        self._graphs.add(graph)

    def _place(self, reservation: vm.Reservation, *args, **kwargs) -> wp.array:
        """Place an array in one of this table's reservations and remember it, so closing waits for it."""
        array = reservation.view(*args, **kwargs)
        self._placed.append((reservation, weakref.ref(array)))
        return array

    def _busy(self, reservation: vm.Reservation) -> builtins.bool:
        return any(placed is reservation and ref() is not None for placed, ref in self._placed)

    def _reservation_of(self, name: str) -> vm.Reservation | None:
        """The reservation holding field ``name``, or ``None`` for a fully allocated table."""
        if name in self._dense_reservations:
            return self._dense_reservations[name]
        return self._packed_reservation if name in self._offsets else None

    def _publish(self, rows: int) -> None:
        try:
            self.ready.fill_(rows)
        except BaseException:
            self._failed = True
            raise
        self._ready_rows = rows

    # Service

    def map(self, rows: int) -> int:
        """Map pages so every field can hold ``rows`` rows; publish nothing.

        Existing readers stay within the published rows, so new pages cannot race them and the call never
        waits. Mapping rounds up to whole pages. Initialize the new rows before publishing them.

        Returns:
            :attr:`mapped_rows` after the call, which may exceed ``rows``.

        Raises:
            MemoryError: If the pool's budget refuses; nothing is mapped.
            RuntimeError: If mapping failed. Pages mapped before the failure stay mapped and unpublished.
        """
        self._check_service()
        if type(rows) is not int or not self._ready_rows <= rows <= self._capacity:
            raise ValueError("Mapped rows must keep the ready rows and fit the capacity")
        spans = [(reservation, self._rounded_bytes(reservation, width, rows)) for reservation, width in self._spans()]
        needed = sum(max(0, target - reservation.mapped_bytes) for reservation, target in spans)
        if not _can_map(self._pool, needed):
            raise MemoryError(
                f"Mapping {rows} rows needs {needed} more bytes than the page budget allows; nothing was mapped"
            )
        for reservation, target in spans:
            reservation.map_prefix(target)
        return self.mapped_rows

    def publish(self, rows: int) -> None:
        """Raise :attr:`ready` to ``rows`` on the current stream.

        Work queued later on this stream sees the new count; other streams must wait for this one before
        using the new rows. The call performs no synchronization.

        Raises:
            ValueError: If ``rows`` is below the ready rows or above the mapped rows.
        """
        self._check_service(virtual=False)
        if type(rows) is not int or not self._ready_rows <= rows <= self.mapped_rows:
            raise ValueError("Published rows must keep the ready rows and fit the mapped rows")
        if rows != self._ready_rows:
            self._publish(rows)

    def withdraw(
        self, rows: int, *, streams: Sequence[wp.Stream], prerequisite: wp.array | None = None
    ) -> TableRetirement:
        """Lower :attr:`ready` to ``rows`` in stream order, keeping the pages until readers finish.

        The current stream first waits for every stream in ``streams``, which must include every stream that
        may read the withdrawn rows. A one-thread kernel then accepts the withdrawal only if
        ``protected <= rows <= ready`` and ``prerequisite`` (when given) holds zero, lowers :attr:`ready`, and
        writes the outcome to :attr:`TableRetirement.status`. The named streams wait for that write, so their
        later work sees the lower count, and may keep running over the surviving rows. No host wait occurs.

        Args:
            rows: The target ready rows.
            streams: Every stream that may read the table, on the table's device.
            prerequisite: An optional int32 device scalar; a nonzero value rejects the withdrawal. Use it to
                chain a withdrawal after another device-side admission decision.

        Returns:
            The pending :class:`TableRetirement`; call :meth:`TableRetirement.reclaim` later.
        """
        self._check_service()
        if type(rows) is not int or not 0 <= rows <= self._ready_rows:
            raise ValueError("A withdrawal keeps a nonnegative prefix of the ready rows")
        streams = tuple(streams)
        if not streams or any(not isinstance(s, wp.Stream) or s.device != self._device for s in streams):
            raise ValueError("Withdrawal requires the reader streams of the table's device")
        if prerequisite is not None:
            _check_count_scalar(prerequisite, self._device, "prerequisite")
        retirement = self._retirement
        if retirement is None:
            retirement = self._retirement = TableRetirement(self)
        current = wp.get_stream(self._device)
        try:
            for stream in streams:
                if stream.cuda_stream != current.cuda_stream:
                    current.wait_stream(stream)
            wp.launch(
                _withdraw_ready,
                1,
                [self.protected, self.ready, rows, prerequisite, retirement.status],
                device=self._device,
                stream=current,
            )
            wp.copy(retirement._receipt, retirement.status, stream=current)
            current.record_event(retirement._event)
            for stream in streams:
                if stream.cuda_stream != current.cuda_stream:
                    stream.wait_event(retirement._event)
        except BaseException:
            self._failed = True
            raise
        retirement._rows = rows
        retirement._pending = True
        retirement._reclaim_started = False
        return retirement

    def resize(self, rows: int, *, streams: Sequence[wp.Stream] = (), protected_rows: int | None = None) -> None:
        """Synchronize ``streams``, then map or unmap so every field holds about ``rows`` rows and publish them.

        This is the joined path for cold service, such as trimming after compaction. Shrinking first lowers
        :attr:`ready`, then unmaps; growing maps, then raises :attr:`ready` to the rows the pages cover.

        Args:
            rows: The target rows.
            streams: Every stream that may read the table. Each is synchronized before any page is unmapped;
                pass none only when the caller already synchronized them.
            protected_rows: The protected row count, when the caller knows it. ``None`` reads
                :attr:`protected` back from the device.

        Raises:
            MemoryError: If growth exceeds the page budget; this call's growth is undone.
            RuntimeError: If ``rows`` is below the protected rows, or a driver call failed. A failure after
                readiness was lowered quarantines the table.
        """
        self._check_service()
        if type(rows) is not int or not 0 <= rows <= self._capacity:
            raise ValueError("Resized rows must fit the capacity")
        for stream in streams:
            if not isinstance(stream, wp.Stream) or stream.device != self._device:
                raise ValueError("Resize streams must be Warp streams on the table's device")
            wp.synchronize_stream(stream)
        protected = int(self.protected.numpy()[0]) if protected_rows is None else protected_rows
        if type(protected) is not int or not 0 <= protected <= self._ready_rows or rows < protected:
            raise RuntimeError("Cannot withdraw protected rows")
        spans = [
            (reservation, width, self._rounded_bytes(reservation, width, rows)) for reservation, width in self._spans()
        ]
        target = min(self._capacity, *(new // width for _, width, new in spans))
        grown = sum(max(0, new - reservation.mapped_bytes) for reservation, _, new in spans)
        freed = sum(max(0, reservation.mapped_bytes - new) for reservation, _, new in spans)
        if grown > freed and not _can_map(self._pool, grown - freed):
            raise MemoryError("Resizing would exceed the page budget; nothing changed")
        try:
            if target < self._ready_rows:
                self._publish(target)
                wp.synchronize_stream(wp.get_stream(self._device))
            for reservation, _, new in spans:
                if new < reservation.mapped_bytes:
                    reservation.unmap_prefix(new)
            for reservation, _, new in spans:
                reservation.map_prefix(new)
            ready = min(target, self.mapped_rows)
            if ready > self._ready_rows:
                self._publish(ready)
        except BaseException:
            self._failed = True
            try:
                self._publish(0)
            except BaseException:
                pass
            raise

    def memory_report(self) -> dict[str, Any]:
        """Report this table's reserved and mapped bytes, rows and status, excluding pool spares."""
        reserved = sum(r.size_bytes for r in self._reservations())
        mapped = sum(r.mapped_bytes for r in self._reservations())
        if self._pool is None:
            reserved = mapped = (
                0 if self._closed else self._capacity * (self._row_stride + sum(self._dense_widths.values()))
            )
        payload = sum(inner_width for name, inner_width in self._packed_widths())
        retirement = self.retirement
        return {
            "capacity": self._capacity,
            "ready_rows": self._ready_rows,
            "mapped_rows": self.mapped_rows,
            "row_stride_bytes": self._row_stride,
            "packed_payload_bytes_per_row": payload,
            "padding_bytes_per_row": self._row_stride - payload,
            "packed_fields": len(self._offsets),
            "dense_fields": len(self._dense_widths),
            "virtual": self._pool is not None,
            "reserved_bytes": reserved,
            "mapped_bytes": mapped,
            "retirement_pending": retirement is not None,
            "retirement_rows": retirement.rows if retirement is not None else None,
            "failed": self._failed,
            "closed": self._closed,
        }

    def _packed_widths(self):
        for name in self._offsets:
            spec = self._fields[name]
            yield name, wp.types.type_size_in_bytes(spec.dtype) * math.prod(spec.shape)

    def close(self, *, streams: Sequence[wp.Stream]) -> None:
        """Synchronize ``streams``, withdraw every row and release the table's memory.

        Refused while a graph retains the table or a :class:`TableTransfer` uses it. Arrays obtained from the
        table that are still alive keep their reservation mapped; drop them and call ``close`` again to
        finish releasing.
        """
        if _capturing(self._device):
            raise RuntimeError("Tables are closed outside graph capture")
        if self._closed and not self._reservations():
            return
        if self._graphs:
            raise RuntimeError("A graph still retains this table")
        if self._transfers:
            raise RuntimeError("A TableTransfer still uses this table")
        for stream in streams:
            wp.synchronize_stream(stream)
        retirement = self._retirement
        if retirement is not None and retirement.pending:
            wp.synchronize_event(retirement._event)
            retirement._pending = False
        if not self._closed:
            self.ready.fill_(0)
            wp.synchronize_stream(wp.get_stream(self._device))
            self._ready_rows = 0
            self._closed = True
        self.arrays.clear()
        self._packed = None
        busy = []
        for name, reservation in list(self._dense_reservations.items()):
            if self._busy(reservation):
                busy.append(name)
                continue
            _release(reservation)
            del self._dense_reservations[name]
        if self._packed_reservation is not None:
            if self._busy(self._packed_reservation):
                busy.append("packed rows")
            else:
                _release(self._packed_reservation)
                self._packed_reservation = None
        if busy:
            raise RuntimeError(
                f"Arrays from this table are still alive ({', '.join(busy)}); drop them and call close() again"
            )

    def __repr__(self):
        return (
            f"Table(capacity={self._capacity}, fields={list(self._fields)}, ready_rows={self._ready_rows}, "
            f"virtual={self._pool is not None}, device='{self._device}')"
        )


class TableTransfer:
    """A prepared, capturable copy of whole rows between two tables with the same fields.

    :meth:`copy` reads row index pairs and a count from device arrays, validates every pair on the device
    before writing anything, and copies the named fields. :attr:`status` reports the outcome: ``0`` copied,
    ``1`` the count exceeds the index arrays, ``2`` an index lies outside a table's ready rows, ``3`` two pairs
    write one destination row, ``4`` a row is both read and written within one table. Any nonzero status
    writes nothing.

    Args:
        source: The table rows are read from.
        destination: The table rows are written to; may be ``source``.
        fields: Names of fields present in both tables with equal dtypes and shapes.
    """

    def __init__(self, source: Table, destination: Table, fields: Sequence[str]):
        if not isinstance(source, Table) or not isinstance(destination, Table):
            raise TypeError("Transfers run between Table objects")
        for table in (source, destination):
            if table.closed:
                raise RuntimeError("Transfers require open tables")
        if source.device != destination.device or _capturing(source.device):
            raise ValueError("Transfers are prepared outside capture between tables on one device")
        if isinstance(fields, str):
            raise ValueError("fields must be a sequence of field names")
        fields = tuple(fields)
        if not fields or len(set(fields)) != len(fields) or any(not isinstance(name, str) for name in fields):
            raise ValueError("fields must be distinct field names")
        device = source.device
        active = []
        for name in fields:
            if name not in source.arrays or name not in destination.arrays:
                raise ValueError(f"Field is not in both tables: {name}")
            src, dst = source.arrays[name], destination.arrays[name]
            if src.dtype != dst.dtype or src.shape[1:] != dst.shape[1:]:
                raise ValueError(f"Field dtype or shape differs between the tables: {name}")
            if src.size:
                active.append((name, src, dst))
        if not active:
            raise ValueError("A transfer needs a nonempty field")
        self._source, self._destination = source, destination
        self._device = device
        self._fields = fields
        self._same_table = source is destination
        self._views: list[wp.array] = []
        empty_words = wp.empty((0, 0), dtype=wp.uint32, device=device)
        empty_bytes = wp.empty((0, 0), dtype=wp.uint8, device=device)
        self._views += [empty_words, empty_bytes]
        descriptors, unit_counts = [], []
        for name, src, dst in active:
            spec = source.fields[name]
            row_bytes = wp.types.type_size_in_bytes(spec.dtype) * math.prod(spec.shape)
            words = all(row_bytes % 4 == 0 and array.ptr % 4 == 0 and array.strides[0] % 4 == 0 for array in (src, dst))
            unit = 4 if words else 1
            unit_dtype = wp.uint32 if words else wp.uint8
            pair = []
            for table, array in ((source, src), (destination, dst)):
                shape, strides = (array.shape[0], row_bytes // unit), (array.strides[0], unit)
                reservation = table._reservation_of(name)
                if reservation is not None:
                    offset = array.ptr - reservation.ptr
                    view = table._place(reservation, shape, unit_dtype, offset_bytes=offset, strides=strides)
                else:
                    view = wp.array(
                        ptr=array.ptr,
                        shape=shape,
                        strides=strides,
                        capacity=(array.shape[0] - 1) * array.strides[0] + row_bytes,
                        dtype=unit_dtype,
                        device=device,
                    )
                    view._ref = array
                pair.append(view)
            self._views += pair
            descriptor = _TransferField()
            descriptor.use_words = int(words)
            if words:
                descriptor.source_words, descriptor.destination_words = pair
                descriptor.source_bytes = descriptor.destination_bytes = empty_bytes
            else:
                descriptor.source_bytes, descriptor.destination_bytes = pair
                descriptor.source_words = descriptor.destination_words = empty_words
            descriptor.unit_count = row_bytes // unit
            descriptors.append(descriptor)
            unit_counts.append(row_bytes // unit)
        self._descriptors = wp.array(descriptors, dtype=_TransferField, device=device)
        self._source_seen = wp.zeros(source.capacity if self._same_table else 0, dtype=wp.int32, device=device)
        self._destination_seen = wp.zeros(destination.capacity, dtype=wp.int32, device=device)
        self.status = wp.zeros(1, dtype=wp.int32, device=device)
        """Device outcome of the latest :meth:`copy`."""
        self._workers = min(8192, destination.capacity * max(unit_counts))
        self._graphs: weakref.WeakSet = weakref.WeakSet()
        source._transfers.add(self)
        destination._transfers.add(self)

    @property
    def source(self) -> Table:
        """The table rows are read from."""
        return self._source

    @property
    def destination(self) -> Table:
        """The table rows are written to."""
        return self._destination

    @property
    def fields(self) -> tuple[str, ...]:
        """The copied field names."""
        return self._fields

    def retain_graph(self, graph: wp.Graph) -> None:
        """Keep this transfer and its tables alive while ``graph`` is, and refuse to close any of them until then."""
        graph.retain(self)
        self._graphs.add(graph)
        self._source.retain_graph(graph)
        self._destination.retain_graph(graph)

    def copy(self, source_rows: wp.array, destination_rows: wp.array, count: wp.array) -> None:
        """Validate and copy ``count[0]`` row pairs on the current stream, without allocating.

        Args:
            source_rows: int32 row indices into the source table.
            destination_rows: int32 row indices into the destination table.
            count: A one-element int32 array with the number of pairs.
        """
        for table in (self._source, self._destination):
            if table.closed:
                raise RuntimeError("Transfers require open tables")
        for name, value in (("source_rows", source_rows), ("destination_rows", destination_rows), ("count", count)):
            if (
                not isinstance(value, wp.array)
                or value.dtype != wp.int32
                or value.ndim != 1
                or value.device != self._device
                or not value.is_contiguous
            ):
                raise ValueError(f"{name} must be a contiguous one-dimensional int32 array on {self._device}")
        if count.shape != (1,) or not source_rows.size or not destination_rows.size:
            raise ValueError("A transfer needs a one-element count and nonempty row arrays")
        device = self._device
        wp.launch(
            _clear_transfer,
            max(self._source_seen.size, self._destination_seen.size, 1),
            [count, source_rows, destination_rows, self._source_seen, self._destination_seen, self.status],
            device=device,
        )
        wp.launch(
            _validate_transfer,
            min(source_rows.size, destination_rows.size),
            [
                count,
                source_rows,
                destination_rows,
                self._source.ready,
                self._destination.ready,
                self._source_seen,
                self._destination_seen,
                self.status,
                int(self._same_table),
                self._source.capacity,
                self._destination.capacity,
            ],
            device=device,
        )
        if self._same_table:
            wp.launch(
                _validate_transfer_overlap,
                self._source.capacity,
                [self._source_seen, self._destination_seen, self.status],
                device=device,
            )
        wp.launch(
            _transfer_fields,
            (self._descriptors.size, self._workers),
            [self._descriptors, count, source_rows, destination_rows, self.status, self._workers],
            device=device,
        )

    def close(self) -> None:
        """Release the prepared descriptors; refused while a graph retains this transfer."""
        if self._graphs:
            raise RuntimeError("A graph still retains this transfer")
        self._source._transfers.discard(self)
        self._destination._transfers.discard(self)
        self._views.clear()
        self._descriptors = None


def validate_captured_memory(
    graph: wp.Graph,
    operations: Sequence[Any],
    *,
    tables: Sequence[Table] = (),
    count_sources: Sequence[tuple[wp.CountParameter, wp.array]] = (),
    fixed_arrays: Sequence[wp.array] = (),
) -> None:
    """Check that captured fills and copies stay within accessible table rows, and retain their owners.

    ``operations`` are records from :func:`warp.capture_get_memory_operations` of ``graph``, captured with
    ``record_memory_operations=True``. Each operand must be a field array of one of ``tables`` or one of
    ``fixed_arrays``. An operation over a virtual table must declare a :class:`warp.CountParameter` row extent
    whose source in ``count_sources`` is that table's :attr:`Table.ready` or :attr:`Table.protected` count,
    because pages mapped now may be unmapped before a later launch. Fixed extents are admitted for fully
    allocated tables and for ``fixed_arrays``, which the caller keeps accessible for the graph's lifetime.
    Nothing is read from the device.

    Raises:
        ValueError: If an operation is not covered. ``graph`` is invalidated and cannot be launched.
    """
    try:
        operations, tables = tuple(operations), tuple(tables)
        canonical = {id(item) for item in wp.capture_get_memory_operations(graph)}
        if any(id(operation) not in canonical for operation in operations):
            raise ValueError("Memory operations must be the original records of this capture")
        if len({id(operation) for operation in operations}) != len(operations):
            raise ValueError("Captured memory operation records must be distinct")
        sources: dict[int, wp.array] = {}
        for parameter, count in count_sources:
            if not isinstance(parameter, wp.CountParameter) or id(parameter) in sources:
                raise ValueError("Count parameters must be distinct CountParameter objects")
            _check_count_scalar(count, graph.device, "A count source")
            sources[id(parameter)] = count

        def descriptor(array):
            value = array.__ctype__()
            return array.dtype, ctypes.string_at(ctypes.addressof(value), ctypes.sizeof(value))

        operands: dict[tuple, tuple[Table | None, wp.array]] = {}
        for table in tables:
            if not isinstance(table, Table) or table.closed:
                raise ValueError("Tables must be open Table objects")
            if table.device != graph.device:
                raise ValueError("Tables and graph must share a device")
            for array in table.arrays.values():
                if not array.size:
                    continue
                key = descriptor(array)
                if key in operands:
                    raise ValueError("A captured memory operand must have exactly one declared owner")
                operands[key] = (table, array)
        for array in fixed_arrays:
            if not isinstance(array, wp.array) or array.device != graph.device:
                raise ValueError("Fixed arrays must be arrays on the graph device")
            key = descriptor(array)
            if key in operands:
                raise ValueError("A captured memory operand must have exactly one declared owner")
            operands[key] = (None, array)
        retained = {}
        for operation in operations:
            if isinstance(operation, wp.CapturedFill):
                if len(operation.value_bytes) != wp.types.type_size_in_bytes(operation.array_dtype):
                    raise ValueError("A captured fill must hold one complete typed value")
                keys = ((operation.array_dtype, operation.array_descriptor),)
            elif isinstance(operation, wp.CapturedCopy):
                keys = (
                    (operation.destination_dtype, operation.destination_descriptor),
                    (operation.source_dtype, operation.source_descriptor),
                )
            else:
                raise TypeError("Expected a captured Warp fill or copy")
            extent = operation.extent
            if not isinstance(extent, tuple) or not extent:
                raise ValueError("A captured memory operation needs its declared extent")
            parameter = extent[0] if isinstance(extent[0], wp.CountParameter) else None
            maximum = wp.upper_bound(extent[0])
            count = None if parameter is None else sources.get(id(parameter))
            if parameter is not None and count is None:
                raise ValueError("A captured extent's CountParameter has no declared count source")
            for key in keys:
                if key not in operands:
                    raise ValueError("A captured memory operand is neither a table field nor a declared fixed array")
                table, array = operands[key]
                if (
                    len(extent) != array.ndim
                    or any(type(value) is not int for value in extent[1:])
                    or extent[1:] != array.shape[1:]
                    or not 0 <= maximum <= array.shape[0]
                ):
                    raise ValueError("A declared extent exceeds or differs from its operand layout")
                if table is not None and parameter is not None:
                    if count is not table.ready and count is not table.protected:
                        raise ValueError("A captured table extent must use that table's ready or protected count")
                elif table is not None and table.is_virtual:
                    raise ValueError("A fixed extent over virtual table rows; pages mapped now may be unmapped later")
                retained[id(table if table is not None else array)] = table if table is not None else array
        for owner in retained.values():
            if isinstance(owner, Table):
                owner.retain_graph(graph)
            else:
                graph.retain(owner)
    except BaseException as error:
        wp.capture_invalidate(graph, f"Captured memory validation failed: {error}")
        raise
