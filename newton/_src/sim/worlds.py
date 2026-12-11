# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""World identities, generations, prototype placement and the lifecycle transaction.

A world is identified by a reusable world ID and a generation; together they form a lifetime handle. A
world's location is a prototype and a slot within that prototype's rows. The directory admits CREATE,
REPLACE and DESTROY requests in batches recorded into one CUDA graph, and plans compaction moves that keep
each prototype's live worlds in a dense prefix. It owns numeric relations only: the simulation that composes
it owns physical state, initializes admitted slots, copies compacted rows and acknowledges both before the
directory publishes them.
"""

from __future__ import annotations

import weakref
from enum import IntEnum

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})


class WorldOperation(IntEnum):
    """Experimental lifecycle commands accepted by :class:`WorldDirectory`."""

    NOOP = 0
    CREATE = 1
    REPLACE = 2
    DESTROY = 3


class WorldStatus(IntEnum):
    """Experimental request and batch outcomes; rejected replacement preserves the old lifetime."""

    OK = 0
    INVALID = 1
    STALE = 2
    NOT_ALIVE = 3
    BAD_PROTOTYPE = 4
    CONFLICT = 5
    NO_IDS = 6
    NO_SLOTS = 7
    GENERATION_EXHAUSTED = 8
    BAD_COUNT = 9
    STALE_BATCH = 10
    INITIALIZATION_MISSING = 11
    COMPACTION_INVALID = 12
    PHASE_INVALID = 13


class WorldPhase(IntEnum):
    """Experimental transaction phases used by caller-recorded validation and initialization."""

    IDLE = 0
    VALIDATED = 1
    ADMITTED = 2
    MOVING = 3
    COPIED = 4


@wp.struct
class WorldCommands:
    """Experimental caller-owned inputs for one positive, increasing batch sequence.

    ``sequence`` and ``count`` have length one; all other arrays have prepared
    command capacity. Only ``[0, count[0])`` is consumed. Keep these inputs stable
    from begin through publication and while a recorded replay is in flight.
    CREATE ignores the supplied handle. REPLACE and DESTROY require a live handle.
    Equal-sequence replays ignore input edits; retry with a higher sequence.
    """

    sequence: wp.array[wp.uint64]
    """Positive batch sequence, shape [1]."""
    count: wp.array[int]
    """Number of requests, shape [1]."""
    operation: wp.array[int]
    """WorldOperation values, indexed by request ordinal."""
    world_id: wp.array[int]
    """Logical identity to replace or destroy, indexed by request ordinal."""
    generation: wp.array[wp.uint64]
    """Expected lifetime generation, indexed by request ordinal."""
    prototype: wp.array[int]
    """Numeric destination prototype for CREATE or REPLACE, indexed by request ordinal."""


@wp.struct
class WorldResults:
    """Experimental caller-owned outputs, each of shape [command_capacity].

    Publication writes the consumed request prefix. Unconsumed entries retain
    their previous values. Inspect WorldBatchResult.consumed and WorldBatchResult.status
    before associating results with a batch; WorldBatchResult.advance_allowed separately gates
    dependent execution. Independent requests can succeed even when advancement is denied.
    Only a successful CREATE or REPLACE returns a newly usable lifetime handle.
    """

    status: wp.array[int]
    """Per-request WorldStatus; batch errors are reported in WorldBatchResult.status."""
    world_id: wp.array[int]
    """Result identity, indexed by request ordinal, never by instance ID."""
    generation: wp.array[wp.uint64]
    """Result generation on success; observed pre-batch generation on rejection."""


@wp.struct
class WorldBatchResult:
    """Experimental batch outcome; scalars have shape [1], rejection counts shape [P].

    The directory owns these values. A domain composition root may suppress
    consumed/advance_allowed and publish a batch error to quarantine its own failed
    physical storage; it must never grant consumption or advancement itself.
    Equal-sequence replays retain the previous advancement and status values.
    slot_rejection_count belongs to sequence: a new invalid-count sequence has
    zero rejected slots because admission did not run. Equal-sequence replays
    preserve the counts, including after the caller edits its request buffer.
    """

    sequence: wp.array[wp.uint64]
    """Last consumed sequence, including a sequence rejected for invalid count."""
    consumed: wp.array[int]
    """One when this begin accepted a new request prefix, otherwise zero."""
    advance_allowed: wp.array[int]
    """One only when the batch permits physical advancement; any request failure denies it."""
    status: wp.array[int]
    """Batch-level WorldStatus, independently of individual request failures."""
    slot_rejection_count: wp.array[int]
    """NO_SLOTS rejections per prototype for sequence, shape [P]; zero when count was invalid."""


@wp.struct
class WorldDirectoryData:
    """Experimental read-only numeric relations owned by WorldDirectory.

    Let I be identity capacity, P prototype count, and S the sum of slot limits.
    Values are coherent after publication, outside an open transaction or move.
    Callers must not write these arrays. Physical readiness and actor participation
    belong to the domain and task; these relations establish logical lifetimes.
    """

    prototype: wp.array[int]
    """Prototype of each identity, shape [I]; -1 means dead."""
    slot: wp.array[int]
    """Prototype-local row of each identity, shape [I]; -1 means dead."""
    generation: wp.array[wp.uint64]
    """Lifetime generation of each live or dead identity, shape [I]."""
    slot_starts: wp.array[int]
    """Prefix offsets of prepared slot partitions, shape [P + 1]."""
    slot_id: wp.array[int]
    """Inverse identity at slot_starts[p] + local_row, shape [S]; -1 means unoccupied."""
    live_slots: wp.array[int]
    """Live local rows at slot_starts[p]:slot_starts[p]+live_count[p], shape [S]; order unspecified."""
    live_count: wp.array[int]
    """Number of live rows per prototype, shape [P]."""
    free_slot_count: wp.array[int]
    """Number of free admissible rows per prototype, shape [P]; excludes live rows."""


@wp.struct
class WorldTransaction:
    """Experimental domain protocol for validation and complete initialization.

    Request arrays have command capacity; request_starts has prototype count + 1.
    The directory owns phase, destinations and grouping. During VALIDATED,
    validators may replace OK status with rejection. During ADMITTED, initializers
    acknowledge the current batch sequence only after the complete destination
    payload is written; failure leaves the acknowledgement unset. Never turn a rejection into OK.
    These arrays are transaction scratch, not current-replay activity indicators.
    """

    phase: wp.array[int]
    """WorldPhase, shape [1]; a quarantining composition root may reset it to IDLE."""
    status: wp.array[int]
    """Per-request validation/admission status; validators may reject during VALIDATED only."""
    initialized_sequence: wp.array[wp.uint64]
    """Per-request sequence acknowledged after complete destination initialization."""
    destination_world_id: wp.array[int]
    """Admitted destination identity by request; -1 when unavailable."""
    destination_slot: wp.array[int]
    """Admitted prototype-local destination row by request; -1 when unavailable."""
    admitted_requests: wp.array[int]
    """Admitted CREATE/REPLACE request ordinals, grouped by destination prototype."""
    request_starts: wp.array[int]
    """Prefix offsets into admitted_requests, shape [P + 1]; within-group order unspecified."""


@wp.struct
class WorldCompaction:
    """Experimental same-prototype disjoint move plan and domain acknowledgements.

    source_slots/destination_slots have total slot capacity. Prototype p uses the range
    slot_starts[p]:slot_starts[p]+count[p], whose entries are prototype-local rows.
    The directory owns the plan and count. During MOVING, the domain writes
    copied_count[p] only after all retained fields for those moves are complete.
    Plans and acknowledgements are valid only in their current lifecycle stage.
    """

    source_slots: wp.array[int]
    """Local source rows, segmented by prepared prototype offsets."""
    destination_slots: wp.array[int]
    """Local destination holes, segmented by prepared prototype offsets."""
    count: wp.array[int]
    """Planned moves per prototype, shape [P]."""
    copied_count: wp.array[int]
    """Completed domain copies per prototype, shape [P]; must equal count before publication."""


@wp.struct
class _WorldScratch:
    free_ids: wp.array[int]
    id_count: wp.array[int]
    conflicts: wp.array[int]
    slot_prototype: wp.array[int]
    slot_state: wp.array[int]
    available_slots: wp.array[int]
    """Unordered free-row cache used only when compaction_required; lifecycle publication rebuilds it."""
    claims: wp.array[int]
    compaction_required: wp.array[int]
    """Zero certifies dense live prefixes; only successful compaction clears a mutation's invalidation."""
    request_rank: wp.array[int]
    observed_generation: wp.array[wp.uint64]
    permit: wp.array[int]
    move_destinations: wp.array[int]


_NOOP, _CREATE, _REPLACE, _DESTROY = (int(value) for value in WorldOperation)
(
    _OK,
    _INVALID,
    _STALE,
    _NOT_ALIVE,
    _BAD_PROTOTYPE,
    _CONFLICT,
    _NO_IDS,
    _NO_SLOTS,
    _GENERATION_EXHAUSTED,
    _BAD_COUNT,
    _STALE_BATCH,
    _INITIALIZATION_MISSING,
    _COMPACTION_INVALID,
    _PHASE_INVALID,
) = (int(value) for value in WorldStatus)
_IDLE, _VALIDATED, _ADMITTED, _MOVING, _COPIED = (int(value) for value in WorldPhase)
_UNAVAILABLE, _AVAILABLE, _LIVE = 0, 1, 2


@wp.func
def world_location(data: WorldDirectoryData, world_id: int, generation: wp.uint64):
    """Resolve a live handle to (prototype, local row, valid), without reading physical state.

    Invalid handles return (-1, -1, False). Read outside directory mutation stages.
    This validates numeric lifetime and inverse membership, not actor participation
    or domain backing. All selectors are numeric IDs, never names or paths.
    """
    if world_id < 0 or world_id >= data.prototype.shape[0]:
        return int(-1), int(-1), False
    prototype = data.prototype[world_id]
    if prototype < 0 or prototype >= data.slot_starts.shape[0] - 1 or data.generation[world_id] != generation:
        return int(-1), int(-1), False
    row = data.slot[world_id]
    start = data.slot_starts[prototype]
    if row < 0 or row >= data.slot_starts[prototype + 1] - start:
        return int(-1), int(-1), False
    if data.slot_id[start + row] != world_id:
        return int(-1), int(-1), False
    return prototype, row, True


@wp.func
def world_handle_at(data: WorldDirectoryData, prototype_id: int, slot: int):
    """Resolve (prototype, local row) to (identity, generation, valid).

    Invalid or unoccupied locations return (-1, uint64(0), False). Read outside
    directory mutation stages. Compaction changes locations without changing
    handles; replacements change generations even when the prototype is unchanged.
    """
    if prototype_id < 0 or prototype_id >= data.slot_starts.shape[0] - 1:
        return int(-1), wp.uint64(0), False
    start = data.slot_starts[prototype_id]
    if slot < 0 or slot >= data.slot_starts[prototype_id + 1] - start:
        return int(-1), wp.uint64(0), False
    identity = data.slot_id[start + slot]
    if identity < 0 or identity >= data.prototype.shape[0]:
        return int(-1), wp.uint64(0), False
    if data.prototype[identity] != prototype_id or data.slot[identity] != slot:
        return int(-1), wp.uint64(0), False
    return identity, data.generation[identity], True


@wp.kernel
def _begin(
    t: WorldTransaction,
    c: WorldCommands,
    command_capacity: int,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    b.consumed[0] = 0
    if t.phase[0] != _IDLE:
        b.advance_allowed[0] = 0
        b.status[0] = _PHASE_INVALID
        t.phase[0] = _IDLE
        return
    if c.sequence[0] == wp.uint64(0) or c.sequence[0] < b.sequence[0]:
        b.advance_allowed[0] = 0
        b.status[0] = _STALE_BATCH
    elif c.sequence[0] > b.sequence[0]:
        b.sequence[0] = c.sequence[0]
        b.status[0] = 0
        if c.count[0] < 0 or c.count[0] > command_capacity:
            b.advance_allowed[0] = 0
            b.status[0] = _BAD_COUNT
        else:
            b.consumed[0] = 1
            b.advance_allowed[0] = 0
            s.permit[0] = 1
            t.phase[0] = _VALIDATED


@wp.kernel
def _clear_transaction(
    t: WorldTransaction,
    directory_capacity: int,
    command_capacity: int,
    p: int,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    i = wp.tid()
    if i < p and (b.consumed[0] != 0 or b.status[0] == _BAD_COUNT):
        b.slot_rejection_count[i] = 0
    if b.consumed[0] != 0:
        if i < directory_capacity:
            s.conflicts[i] = 0
        if i < command_capacity:
            t.status[i] = _OK
            t.initialized_sequence[i] = wp.uint64(0)
            t.destination_world_id[i] = -1
            t.destination_slot[i] = -1
            s.request_rank[i] = -1
        if i < p:
            s.claims[i] = 0
        if i == 0:
            s.claims[p] = 0


@wp.kernel
def _validate(
    d: WorldDirectoryData,
    c: WorldCommands,
    t: WorldTransaction,
    directory_capacity: int,
    prototypes: int,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    i = wp.tid()
    if b.consumed[0] == 0 or i >= c.count[0]:
        return
    op, identity, prototype = int(c.operation[i]), int(c.world_id[i]), int(c.prototype[i])
    status = int(_OK)
    s.observed_generation[i] = wp.uint64(0)
    if identity >= 0 and identity < directory_capacity:
        s.observed_generation[i] = d.generation[identity]
    if op < _NOOP or op > _DESTROY:
        status = _INVALID
    elif op == _REPLACE or op == _DESTROY:
        if identity < 0 or identity >= directory_capacity:
            status = _INVALID
        else:
            if d.prototype[identity] < 0:
                status = _NOT_ALIVE
            elif d.generation[identity] != c.generation[i]:
                status = _STALE
            elif op == _REPLACE and d.generation[identity] == wp.uint64(18446744073709551615):
                status = _GENERATION_EXHAUSTED
    if status == _OK and (op == _CREATE or op == _REPLACE):
        if prototype < 0 or prototype >= prototypes:
            status = _BAD_PROTOTYPE
    t.status[i] = status


@wp.kernel
def _count_conflicts(c: WorldCommands, t: WorldTransaction, b: WorldBatchResult, s: _WorldScratch):
    request = wp.tid()
    if b.consumed[0] != 0 and request < c.count[0] and t.status[request] == _OK:
        if c.operation[request] == _REPLACE or c.operation[request] == _DESTROY:
            wp.atomic_add(s.conflicts, c.world_id[request], 1)


@wp.kernel
def _admit(
    d: WorldDirectoryData,
    c: WorldCommands,
    t: WorldTransaction,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    i = wp.tid()
    if b.consumed[0] == 0 or i >= c.count[0]:
        return
    op, identity, prototype = int(c.operation[i]), int(c.world_id[i]), int(c.prototype[i])
    status = int(t.status[i])
    if status == _OK and (op == _REPLACE or op == _DESTROY):
        if s.conflicts[identity] > 1:
            status = _CONFLICT
    if status == _OK and (op == _CREATE or op == _REPLACE):
        if op == _CREATE:
            ticket = wp.atomic_add(s.claims, s.claims.shape[0] - 1, 1)
            available = s.id_count[0]
            if ticket >= available:
                status = _NO_IDS
            else:
                identity = int(s.free_ids[available - ticket - 1])
                t.destination_world_id[i] = identity
        else:
            t.destination_world_id[i] = identity
        if status == _OK:
            ticket = wp.atomic_add(s.claims, prototype, 1)
            available = d.free_slot_count[prototype]
            if ticket >= available:
                status = _NO_SLOTS
                wp.atomic_add(b.slot_rejection_count, prototype, 1)
            else:
                if s.compaction_required[0] == 0:
                    t.destination_slot[i] = d.live_count[prototype] + ticket
                else:
                    t.destination_slot[i] = s.available_slots[d.slot_starts[prototype] + available - ticket - 1]
                s.request_rank[i] = ticket
    t.status[i] = status
    if status != _OK:
        wp.atomic_min(s.permit, 0, 0)


@wp.kernel
def _group_starts(
    d: WorldDirectoryData,
    t: WorldTransaction,
    prototypes: int,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    if b.consumed[0] == 0:
        return
    # The tiny prototype prefix is O(P); never walk requests serially.
    total = int(0)
    t.request_starts[0] = 0
    for prototype in range(prototypes):
        total += wp.min(s.claims[prototype], d.free_slot_count[prototype])
        t.request_starts[prototype + 1] = total


@wp.kernel
def _group_requests(c: WorldCommands, t: WorldTransaction, b: WorldBatchResult, s: _WorldScratch):
    request = wp.tid()
    if b.consumed[0] != 0 and request < c.count[0]:
        rank = s.request_rank[request]
        if rank >= 0:
            t.admitted_requests[t.request_starts[c.prototype[request]] + rank] = request


@wp.kernel
def _publish(
    d: WorldDirectoryData,
    c: WorldCommands,
    t: WorldTransaction,
    r: WorldResults,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    i = wp.tid()
    if b.consumed[0] == 0 or i >= c.count[0]:
        return
    if t.phase[0] != _ADMITTED:
        return
    status, op, identity = int(t.status[i]), int(c.operation[i]), int(c.world_id[i])
    if status == _OK and (op == _CREATE or op == _REPLACE) and t.initialized_sequence[i] != b.sequence[0]:
        status = _INITIALIZATION_MISSING
        t.status[i] = status
        wp.atomic_min(s.permit, 0, 0)
    if status == _OK and op != _NOOP:
        wp.atomic_max(s.compaction_required, 0, 1)
        if op == _CREATE:
            identity = int(t.destination_world_id[i])
        if op == _REPLACE or op == _DESTROY:
            source = d.slot_starts[d.prototype[identity]] + d.slot[identity]
            s.slot_state[source] = _AVAILABLE
            d.slot_id[source] = -1
        # Terminal lifetimes can still be destroyed; their dead identity is never reused.
        if d.generation[identity] < wp.uint64(18446744073709551615):
            d.generation[identity] = d.generation[identity] + wp.uint64(1)
        if op == _DESTROY:
            d.prototype[identity] = -1
            d.slot[identity] = -1
        else:
            prototype, slot = c.prototype[i], t.destination_slot[i]
            d.prototype[identity] = prototype
            d.slot[identity] = slot
            destination = d.slot_starts[prototype] + slot
            s.slot_state[destination] = _LIVE
            d.slot_id[destination] = identity
    r.status[i] = status
    r.world_id[i] = identity
    if status == _OK and op != _NOOP:
        r.generation[i] = d.generation[identity]
    else:
        r.generation[i] = s.observed_generation[i]


@wp.kernel
def _clear_membership(
    d: WorldDirectoryData,
    prototypes: int,
    directory_capacity: int,
    conditional: int,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    i = wp.tid()
    if conditional == 0 or (b.consumed[0] != 0 and s.compaction_required[0] != 0):
        if i < prototypes:
            d.live_count[i] = 0
            d.free_slot_count[i] = 0
        if i == 0 and directory_capacity != 0:
            s.id_count[0] = 0


@wp.kernel
def _rebuild(
    d: WorldDirectoryData,
    directory_capacity: int,
    slot_capacity: int,
    conditional: int,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    i = wp.tid()
    if conditional != 0 and (b.consumed[0] == 0 or s.compaction_required[0] == 0):
        return
    if i < directory_capacity:
        if d.prototype[i] < 0 and d.generation[i] < wp.uint64(18446744073709551615):
            rank = wp.atomic_add(s.id_count, 0, 1)
            s.free_ids[rank] = i
    if i < slot_capacity:
        prototype = s.slot_prototype[i]
        local_slot = i - d.slot_starts[prototype]
        if s.slot_state[i] == _LIVE:
            rank = wp.atomic_add(d.live_count, prototype, 1)
            d.live_slots[d.slot_starts[prototype] + rank] = local_slot
        elif s.slot_state[i] == _AVAILABLE:
            rank = wp.atomic_add(d.free_slot_count, prototype, 1)
            s.available_slots[d.slot_starts[prototype] + rank] = local_slot


@wp.kernel
def _clear_compaction(moves: WorldCompaction, s: _WorldScratch):
    prototype = wp.tid()
    moves.count[prototype] = 0
    s.move_destinations[prototype] = 0
    moves.copied_count[prototype] = 0


@wp.kernel
def _plan_compaction(
    d: WorldDirectoryData,
    t: WorldTransaction,
    moves: WorldCompaction,
    s: _WorldScratch,
):
    index = wp.tid()
    if t.phase[0] != _MOVING or s.compaction_required[0] == 0:
        return
    prototype = s.slot_prototype[index]
    start = d.slot_starts[prototype]
    slot = index - start
    count = d.live_count[prototype]
    if slot < count and s.slot_state[index] == _AVAILABLE:
        rank = wp.atomic_add(s.move_destinations, prototype, 1)
        moves.destination_slots[start + rank] = slot
    elif slot >= count and s.slot_state[index] == _LIVE:
        rank = wp.atomic_add(moves.count, prototype, 1)
        moves.source_slots[start + rank] = slot


@wp.kernel
def _validate_compaction(
    t: WorldTransaction,
    moves: WorldCompaction,
    prototypes: int,
    require_copy: int,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    if t.phase[0] != _MOVING:
        if require_copy != 0:
            b.advance_allowed[0] = 0
            b.status[0] = _PHASE_INVALID
            s.permit[0] = 0
            t.phase[0] = _IDLE
        return
    complete = int(1)
    for prototype in range(prototypes):
        if moves.count[prototype] != s.move_destinations[prototype]:
            complete = 0
        if require_copy != 0 and moves.copied_count[prototype] != moves.count[prototype]:
            complete = 0
    if complete == 0:
        b.status[0] = _COMPACTION_INVALID
        s.permit[0] = 0
        t.phase[0] = _IDLE
    elif require_copy != 0:
        t.phase[0] = _COPIED


@wp.kernel
def _publish_compaction(
    d: WorldDirectoryData,
    t: WorldTransaction,
    moves: WorldCompaction,
    s: _WorldScratch,
):
    index = wp.tid()
    if t.phase[0] != _COPIED or s.compaction_required[0] == 0:
        return
    prototype = s.slot_prototype[index]
    start = d.slot_starts[prototype]
    rank = index - start
    if rank < d.live_count[prototype]:
        d.live_slots[start + rank] = rank
    if rank < moves.count[prototype]:
        source, destination = moves.source_slots[start + rank], moves.destination_slots[start + rank]
        identity = d.slot_id[start + source]
        s.slot_state[start + destination] = _LIVE
        d.slot_id[start + destination] = identity
        d.slot[identity] = destination
        s.slot_state[start + source] = _AVAILABLE
        d.slot_id[start + source] = -1


@wp.kernel
def _check_shrink(d: WorldDirectoryData, ends: wp.array[int], failure: wp.array[int], s: _WorldScratch):
    slot = wp.tid()
    prototype = s.slot_prototype[slot]
    if slot - d.slot_starts[prototype] >= ends[prototype] and (s.slot_state[slot] == _LIVE or d.slot_id[slot] >= 0):
        wp.atomic_max(failure, 0, _INVALID)


@wp.kernel
def _prepare_withdrawal(d: WorldDirectoryData, status: wp.array[int], b: WorldBatchResult, s: _WorldScratch):
    prototype = wp.tid()
    if status[0] == _OK:
        d.free_slot_count[prototype] = 0
    elif prototype == 0:
        b.status[0] = status[0]
        b.advance_allowed[0] = 0
        s.permit[0] = 0


@wp.kernel
def _check_capacity_phase(t: WorldTransaction, status: wp.array[int], b: WorldBatchResult, s: _WorldScratch):
    status[0] = _OK
    if t.phase[0] != _IDLE:
        status[0] = _PHASE_INVALID
        b.advance_allowed[0] = 0
        b.status[0] = _PHASE_INVALID
        s.permit[0] = 0


@wp.kernel
def _publish_capacity(d: WorldDirectoryData, ends: wp.array[int], status: wp.array[int], s: _WorldScratch):
    slot = wp.tid()
    if status[0] != _OK:
        return
    prototype = s.slot_prototype[slot]
    local = slot - d.slot_starts[prototype]
    if local < ends[prototype] and s.slot_state[slot] == _UNAVAILABLE:
        s.slot_state[slot] = _AVAILABLE
        rank = wp.atomic_add(d.free_slot_count, prototype, 1)
        s.available_slots[d.slot_starts[prototype] + rank] = local


@wp.kernel
def _transition(
    t: WorldTransaction,
    c: WorldCommands,
    expected: int,
    target: int,
    b: WorldBatchResult,
    s: _WorldScratch,
):
    if b.consumed[0] == 0:
        return
    if t.phase[0] != expected or c.sequence[0] != b.sequence[0]:
        b.advance_allowed[0] = 0
        b.status[0] = _PHASE_INVALID
        s.permit[0] = 0
        t.phase[0] = _IDLE
        b.consumed[0] = 0
    else:
        t.phase[0] = target


@wp.kernel
def _finish(t: WorldTransaction, b: WorldBatchResult, s: _WorldScratch):
    if b.consumed[0] != 0 and t.phase[0] == _ADMITTED:
        t.phase[0] = _IDLE
        b.advance_allowed[0] = s.permit[0]


@wp.kernel
def _begin_moves(t: WorldTransaction, b: WorldBatchResult, s: _WorldScratch):
    if t.phase[0] != _IDLE:
        b.status[0] = _PHASE_INVALID
        s.permit[0] = 0
        t.phase[0] = _IDLE
    else:
        s.permit[0] = b.advance_allowed[0]
        t.phase[0] = _MOVING
    b.advance_allowed[0] = 0


@wp.kernel
def _finish_moves(t: WorldTransaction, b: WorldBatchResult, s: _WorldScratch):
    if t.phase[0] == _COPIED:
        t.phase[0] = _IDLE
        b.advance_allowed[0] = s.permit[0]
        s.compaction_required[0] = 0


@wp.kernel
def _withdraw_admissible(d: WorldDirectoryData, ends: wp.array[int], status: wp.array[int], s: _WorldScratch):
    slot = wp.tid()
    if status[0] != _OK:
        return
    prototype = s.slot_prototype[slot]
    local = slot - d.slot_starts[prototype]
    if s.slot_state[slot] == _AVAILABLE:
        if local >= ends[prototype]:
            s.slot_state[slot] = _UNAVAILABLE
        else:
            rank = wp.atomic_add(d.free_slot_count, prototype, 1)
            s.available_slots[d.slot_starts[prototype] + rank] = local


@wp.kernel
def _set_capacity_end(ends: wp.array[int], prototype: int, end: int):
    ends[prototype] = end


def _validate_arrays(record, schema, capacity, device, scalars=()):
    for name, field in schema.vars.items():
        array = getattr(record, name)
        shape = (1,) if name in scalars else (capacity,)
        if (
            array is None
            or array.shape != shape
            or array.device != device
            or array.dtype != field.type.dtype
            or not array.is_contiguous
        ):
            raise ValueError(f"{schema.key}.{name} must be contiguous {field.type.dtype}, shape {shape}, on {device}")


def create_world_commands(capacity: int, *, device=None) -> WorldCommands:
    """Allocate caller-owned, capture-stable lifecycle inputs; sequence 0 is deliberately invalid.

    .. experimental::
        World lifecycle APIs may change without the normal deprecation period.
    """
    if type(capacity) is not int or not 1 <= capacity < 2**31:
        raise ValueError("Command capacity must be a positive int32 integer")
    c = WorldCommands()
    c.sequence = wp.zeros(1, dtype=wp.uint64, device=device)
    c.count = wp.zeros(1, dtype=int, device=device)
    for name in ("operation", "world_id", "prototype"):
        setattr(c, name, wp.zeros(capacity, dtype=int, device=device))
    c.generation = wp.zeros(capacity, dtype=wp.uint64, device=device)
    return c


def create_world_results(capacity: int, *, device=None) -> WorldResults:
    """Allocate caller-owned lifecycle results for a prepared request capacity.

    .. experimental::
        World lifecycle APIs may change without the normal deprecation period.
    """
    if type(capacity) is not int or not 1 <= capacity < 2**31:
        raise ValueError("Result capacity must be a positive int32 integer")
    r = WorldResults()
    r.status = wp.zeros(capacity, dtype=int, device=device)
    r.world_id = wp.full(capacity, -1, dtype=int, device=device)
    r.generation = wp.zeros(capacity, dtype=wp.uint64, device=device)
    return r


class WorldDirectory:
    """World identities, generations, placement and admission, without physical state.

    .. experimental::
        World lifecycle APIs may change without the normal deprecation period.

    Every operation enqueues kernels on the current stream and can be recorded into a CUDA graph; capture
    never allocates. Generations never wrap: REPLACE rejects a terminal generation, while DESTROY retires it
    without incrementing, and a dead terminal identity is never reused.

    The recorded lifecycle is ``begin`` → domain validation → ``admit`` → complete payload initialization →
    ``publish``, then ``plan_compaction`` → complete retained-payload copies → ``publish_compaction``. The
    composing simulation initializes admitted slots and copies compacted rows, acknowledging each only after
    success; slots become admissible only through :meth:`publish_admissible_slots`.

    Args:
        slot_limits: Slot capacity of each prototype; their sum fits int32.
        id_capacity: Maximum simultaneous world identities.
        command_capacity: Maximum requests in one batch.
        device: Device owning the directory records.
    """

    data: WorldDirectoryData
    """Borrowed numeric relations; only directory operations mutate them."""
    batch_result: WorldBatchResult
    """Outcome and dependent-execution permission of the current batch or replay."""
    transaction: WorldTransaction
    """Validation, admission and complete-initialization protocol."""
    compaction: WorldCompaction
    """Relocation plan and complete payload-copy acknowledgements."""

    def __init__(
        self, slot_limits: tuple[int, ...], *, id_capacity: int = 4096, command_capacity: int = 4096, device=None
    ):
        slot_limits = tuple(slot_limits)
        if not slot_limits or any(type(n) is not int or not 1 <= n < 2**31 for n in slot_limits):
            raise ValueError("One positive int32 slot limit is required per prototype")
        if sum(slot_limits) >= 2**31:
            raise ValueError("Combined prototype slots must fit int32 indices")
        if any(type(n) is not int or not 1 <= n < 2**31 for n in (id_capacity, command_capacity)):
            raise ValueError("Identity and command capacities must be positive int32 integers")
        device = wp.get_device(device)
        self.slot_limits = slot_limits
        self.id_capacity, self.command_capacity = id_capacity, command_capacity
        self.slot_capacity = slot_capacity = sum(slot_limits)
        self.device = device
        d, b = WorldDirectoryData(), WorldBatchResult()
        t, moves, s = WorldTransaction(), WorldCompaction(), _WorldScratch()
        prototypes = len(slot_limits)
        for name in ("prototype", "slot"):
            setattr(d, name, wp.full(id_capacity, -1, dtype=int, device=device))
        d.generation = wp.zeros(id_capacity, dtype=wp.uint64, device=device)
        slot_starts = np.concatenate(([0], np.cumsum(slot_limits))).astype(np.int32)
        d.slot_starts = wp.array(slot_starts, dtype=int, device=device)
        d.slot_id = wp.full(slot_capacity, -1, dtype=int, device=device)
        d.live_slots = wp.zeros(slot_capacity, dtype=int, device=device)
        for name in ("live_count", "free_slot_count"):
            setattr(d, name, wp.zeros(prototypes, dtype=int, device=device))
        b.slot_rejection_count = wp.zeros(prototypes, dtype=int, device=device)
        b.sequence = wp.zeros(1, dtype=wp.uint64, device=device)
        for name in ("consumed", "advance_allowed", "status"):
            setattr(b, name, wp.zeros(1, dtype=int, device=device))
        for name in ("status", "destination_world_id", "destination_slot", "admitted_requests"):
            setattr(t, name, wp.zeros(command_capacity, dtype=int, device=device))
        t.initialized_sequence = wp.zeros(command_capacity, dtype=wp.uint64, device=device)
        t.request_starts = wp.zeros(prototypes + 1, dtype=int, device=device)
        t.phase = wp.zeros(1, dtype=int, device=device)
        for name in ("source_slots", "destination_slots"):
            setattr(moves, name, wp.zeros(slot_capacity, dtype=int, device=device))
        for name in ("count", "copied_count"):
            setattr(moves, name, wp.zeros(prototypes, dtype=int, device=device))
        s.free_ids = wp.zeros(id_capacity, dtype=int, device=device)
        s.id_count = wp.zeros(1, dtype=int, device=device)
        s.conflicts = wp.zeros(id_capacity, dtype=int, device=device)
        s.slot_prototype = wp.array(
            np.repeat(np.arange(prototypes), slot_limits).astype(np.int32), dtype=int, device=device
        )
        s.slot_state = wp.full(slot_capacity, _UNAVAILABLE, dtype=int, device=device)
        s.available_slots = wp.zeros(slot_capacity, dtype=int, device=device)
        s.claims = wp.zeros(prototypes + 1, dtype=int, device=device)
        for name in ("compaction_required", "permit"):
            setattr(s, name, wp.zeros(1, dtype=int, device=device))
        s.request_rank = wp.zeros(command_capacity, dtype=int, device=device)
        s.observed_generation = wp.zeros(command_capacity, dtype=wp.uint64, device=device)
        s.move_destinations = wp.zeros(prototypes, dtype=int, device=device)
        self.data, self.batch_result, self.transaction, self.compaction, self._scratch = d, b, t, moves, s
        self._capacity_failure = wp.zeros(1, dtype=int, device=device)
        self._capacity_ends = wp.zeros(prototypes, dtype=int, device=device)
        self._graphs = weakref.WeakSet()
        self._closed = False
        self._rebuild(conditional=False, identities=True)

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` retired submission rights."""
        return self._closed

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("WorldDirectory is closed")

    def _rebuild(self, *, conditional, identities):
        """Refresh slot relations; rebuild free identities only after lifetime changes."""
        prototypes = len(self.slot_limits)
        directory_capacity = self.id_capacity if identities else 0
        wp.launch(
            _clear_membership,
            max(1, prototypes),
            [self.data, prototypes, directory_capacity, int(conditional), self.batch_result, self._scratch],
            device=self.device,
        )
        wp.launch(
            _rebuild,
            max(directory_capacity, self.slot_capacity),
            [self.data, directory_capacity, self.slot_capacity, int(conditional), self.batch_result, self._scratch],
            device=self.device,
        )

    def validate_buffers(self, commands: WorldCommands, results: WorldResults):
        """Validate descriptors before recording, without reading counts or launching work.

        Command and result arrays must match the prepared request capacity, dtype, device and contiguous
        layout. Request values are validated on the device by :meth:`begin`.
        """
        self._ensure_open()
        _validate_arrays(commands, WorldCommands, self.command_capacity, self.device, ("sequence", "count"))
        _validate_arrays(results, WorldResults, self.command_capacity, self.device)

    def begin(self, commands: WorldCommands):
        """Record numeric validation without changing published lifetime relations.

        A fresh positive sequence accepts at most ``command_capacity`` requests; equal sequences retain prior
        outcomes and stale sequences deny advancement. The transaction must be idle. During the resulting
        VALIDATED phase, domain validators may only change OK statuses to rejection. Work is O(I + C + P).
        """
        self._ensure_open()
        _validate_arrays(commands, WorldCommands, self.command_capacity, self.device, ("sequence", "count"))
        prototypes = len(self.slot_limits)
        t, b, s = self.transaction, self.batch_result, self._scratch
        wp.launch(_begin, 1, [t, commands, self.command_capacity, b, s], device=self.device)
        wp.launch(
            _clear_transaction,
            max(self.id_capacity, self.command_capacity, prototypes),
            [t, self.id_capacity, self.command_capacity, prototypes, b, s],
            device=self.device,
        )
        wp.launch(
            _validate,
            self.command_capacity,
            [self.data, commands, t, self.id_capacity, prototypes, b, s],
            device=self.device,
        )

    def admit(self, commands: WorldCommands):
        """Assign destinations from pre-batch free resources without altering live worlds.

        Requires the same command sequence after :meth:`begin` and domain validation. Independent requests may
        succeed; conflicts and unavailable capacity reject requests and deny advancement. Only requests still
        eligible after validation conflict. Dense populations receive the lowest free rows; the request-to-row
        ticket order is unspecified. During ADMITTED, initialize complete destination payloads before writing
        current-sequence acknowledgements. Work is O(C + P).
        """
        self._ensure_open()
        _validate_arrays(commands, WorldCommands, self.command_capacity, self.device, ("sequence", "count"))
        d, t, b, s = self.data, self.transaction, self.batch_result, self._scratch
        wp.launch(_transition, 1, [t, commands, _VALIDATED, _ADMITTED, b, s], device=self.device)
        wp.launch(_count_conflicts, self.command_capacity, [commands, t, b, s], device=self.device)
        wp.launch(_admit, self.command_capacity, [d, commands, t, b, s], device=self.device)
        wp.launch(_group_starts, 1, [d, t, len(self.slot_limits), b, s], device=self.device)
        wp.launch(_group_requests, self.command_capacity, [commands, t, b, s], device=self.device)

    def publish(self, commands: WorldCommands, results: WorldResults):
        """Publish acknowledged requests, rebuild inverse relations and gate advancement.

        Requires ADMITTED and stable command buffers. Failed replacements preserve the old lifetime; successful
        replacements increment the generation. Results write just the consumed prefix. The transaction returns
        to IDLE. Work is O(I + S + C + P).
        """
        self.validate_buffers(commands, results)
        d, t, b, s = self.data, self.transaction, self.batch_result, self._scratch
        wp.launch(_transition, 1, [t, commands, _ADMITTED, _ADMITTED, b, s], device=self.device)
        wp.launch(_publish, self.command_capacity, [d, commands, t, results, b, s], device=self.device)
        self._rebuild(conditional=True, identities=True)
        wp.launch(_finish, 1, [t, b, s], device=self.device)

    def plan_compaction(self):
        """Plan disjoint same-prototype moves into each live prefix in O(S + P) work.

        Requires IDLE and enters MOVING. The move count is minimal: exactly the live rows outside the final
        dense prefix, paired with its holes. The domain copies all retained payload fields before acknowledging
        each prototype's ``copied_count``. No relation changes yet.
        """
        self._ensure_open()
        d, t, moves, b, s = self.data, self.transaction, self.compaction, self.batch_result, self._scratch
        wp.launch(_begin_moves, 1, [t, b, s], device=self.device)
        wp.launch(_clear_compaction, len(self.slot_limits), [moves, s], device=self.device)
        wp.launch(_plan_compaction, self.slot_capacity, [d, t, moves, s], device=self.device)
        wp.launch(_validate_compaction, 1, [t, moves, len(self.slot_limits), 0, b, s], device=self.device)

    def publish_compaction(self):
        """Publish locations only after every planned copy is acknowledged, in O(S + P) work.

        Requires MOVING with ``copied_count`` equal to ``count`` for every prototype. Handles keep their
        identity and generation. Missing copies or wrong phases deny advancement; success restores the pre-move
        permission and returns the transaction to IDLE.
        """
        self._ensure_open()
        d, t, moves, b, s = self.data, self.transaction, self.compaction, self.batch_result, self._scratch
        wp.launch(_validate_compaction, 1, [t, moves, len(self.slot_limits), 1, b, s], device=self.device)
        wp.launch(_publish_compaction, self.slot_capacity, [d, t, moves, s], device=self.device)
        wp.launch(_finish_moves, 1, [t, b, s], device=self.device)

    def _prepare_admissible_prefix(self, ends):
        self._ensure_open()
        ends = tuple(ends)
        if len(ends) != len(self.slot_limits) or any(
            type(end) is not int or not 0 <= end <= capacity
            for end, capacity in zip(ends, self.slot_limits, strict=True)
        ):
            raise ValueError("Admissible prefix is outside the prepared slot limits")
        # Scalar kernel arguments avoid pageable host copies that may join the stream.
        for prototype, end in enumerate(ends):
            wp.launch(_set_capacity_end, 1, [self._capacity_ends, prototype, end], device=self.device)

    def withdraw_admissible_slots_async(self, prefix_ends: tuple[int, ...]) -> wp.array:
        """Enqueue whole-batch tail withdrawal on the caller's ordered current stream.

        Order after earlier directory readers and mutations, and before future consumers. The device requires
        IDLE and no occupied requested tail before changing any prototype's admission; failure preserves all
        admission and denies advancement. No host readback or reader join is implicit.

        Returns:
            The borrowed int32 service status: OK, INVALID for an occupied tail, or PHASE_INVALID. Latch or
            consume it before the next capacity operation overwrites it. Work is O(S + P).
        """
        self._prepare_admissible_prefix(prefix_ends)
        d, b, s = self.data, self.batch_result, self._scratch
        status, ends = self._capacity_failure, self._capacity_ends
        wp.launch(_check_capacity_phase, 1, [self.transaction, status, b, s], device=self.device)
        wp.launch(_check_shrink, self.slot_capacity, [d, ends, status, s], device=self.device)
        wp.launch(_prepare_withdrawal, len(self.slot_limits), [d, status, b, s], device=self.device)
        wp.launch(_withdraw_admissible, self.slot_capacity, [d, ends, status, s], device=self.device)
        return status

    def withdraw_admissible_slots(self, prefix_ends: tuple[int, ...]):
        """Withdraw requested tails after the caller joins consumers; raise on rejection.

        This reads the ordered operation's service status back. Rejection preserves all admission and denies
        advancement.
        """
        status = int(self.withdraw_admissible_slots_async(prefix_ends).numpy()[0])
        if status == _PHASE_INVALID:
            raise RuntimeError("Capacity service cannot interrupt an open transaction")
        if status != _OK:
            raise RuntimeError("Cannot withdraw a range containing live worlds; compact or destroy them first")

    def publish_admissible_slots(self, prefix_ends: tuple[int, ...]) -> wp.array:
        """Enable admissible prefixes without withdrawing any previously enabled tail.

        Order this call after the domain made the slots' storage accessible, on the caller's current stream.
        An open transaction rejects publication without changing admission and denies advancement. Work is
        O(S + P); no membership rebuild occurs.

        Returns:
            The borrowed int32 status scalar (OK or PHASE_INVALID), overwritten by the next capacity operation.
        """
        self._prepare_admissible_prefix(prefix_ends)
        status = self._capacity_failure
        wp.launch(
            _check_capacity_phase, 1, [self.transaction, status, self.batch_result, self._scratch], device=self.device
        )
        wp.launch(
            _publish_capacity,
            self.slot_capacity,
            [self.data, self._capacity_ends, status, self._scratch],
            device=self.device,
        )
        return status

    def retain_graph(self, graph: wp.Graph, *buffers) -> wp.Graph:
        """Keep this directory and explicit external buffers alive with ``graph``; :meth:`close` waits for it."""
        self._ensure_open()
        if graph.device != self.device:
            raise ValueError("Graph and directory must use the same device")
        graph.retain(self, *buffers)
        self._graphs.add(graph)
        return graph

    def close(self, *, streams: tuple[wp.Stream, ...]):
        """Retire submission rights after joining the supplied same-device streams.

        Destroy all retaining graphs first and exclude new submissions. CUDA directories require every consumer
        stream; CPU directories may pass an empty tuple. The records stay readable after closure.
        """
        if self._graphs:
            raise RuntimeError("Destroy retained graphs before closing their directory")
        streams = tuple(streams)
        if self.device.is_cuda and not streams:
            raise ValueError("CUDA directory closure requires explicit consumer streams")
        if any(not isinstance(stream, wp.Stream) or stream.device != self.device for stream in streams):
            raise ValueError("Directory closure requires same-device Warp Stream objects")
        for stream in streams:
            wp.synchronize_stream(stream)
        self._closed = True

    def memory_report(self) -> dict:
        """Report owned directory metadata, excluding every domain and graph allocation."""
        records = (self.data, self.batch_result, self.transaction, self.compaction, self._scratch)
        return {
            "directory_metadata_bytes": sum(
                getattr(record, name).capacity for record in records for name in record._cls.vars
            )
            + self._capacity_failure.capacity
            + self._capacity_ends.capacity
        }
