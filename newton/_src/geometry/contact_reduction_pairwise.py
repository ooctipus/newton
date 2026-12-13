# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shape-pair segmented reduction of buffered mesh contacts.

Applies the global reducer's rule (normal-binned spatial extremes and deepest contacts, voxel deepest contacts, and
roundoff-duplicate suppression) to each convex shape's buffered mesh contacts in one thread, after grouping the buffer
by shape. Without a hashtable there is nothing to clear, insert or scan, which suits scenes where each shape touches
one mesh with few contacts, such as robots on a terrain.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import warp as wp

from .contact_data import ContactData
from .contact_reduction import (
    NUM_NORMAL_BINS,
    NUM_SPATIAL_DIRECTIONS,
    NUM_VOXEL_DEPTH_SLOTS,
    compute_voxel_index,
    get_slot,
    get_spatial_direction_2d,
    project_point_to_plane,
)
from .contact_reduction_global import (
    BETA_THRESHOLD,
    GlobalContactReducerData,
    _contacts_are_numerically_equivalent,
    compute_effective_radius,
    make_contact_value,
    unpack_contact,
)
from .utils import WARP_DETERMINISM_OFF

_SLOTS = NUM_SPATIAL_DIRECTIONS + 1
_slot_ids = wp.types.vector(length=_SLOTS, dtype=wp.int32)
_slot_values = wp.types.vector(length=_SLOTS, dtype=wp.uint64)


@wp.kernel(enable_backward=False)
def reset_pairwise_reduction_kernel(reducer_data: GlobalContactReducerData, shape_counts: wp.array[int]):
    """Zero the contact buffer counters and the per-shape contact counts before buffering."""
    tid = wp.tid()
    if tid == 0:
        reducer_data.contact_count[0] = 0
        reducer_data.buffer_overflows[0] = 0
        reducer_data.ht_insert_failures[0] = 0
        if reducer_data.reclaimed_contact_count.shape[0] > 0:
            reducer_data.reclaimed_contact_count[0] = 0
    if tid < shape_counts.shape[0]:
        shape_counts[tid] = 0


@wp.kernel(enable_backward=False)
def count_contacts_per_shape_kernel(
    reducer_data: GlobalContactReducerData, shape_counts: wp.array[int], total_num_threads: int
):
    count = wp.min(reducer_data.contact_count[0], reducer_data.capacity)
    for i in range(wp.tid(), count, total_num_threads):
        wp.atomic_add(shape_counts, reducer_data.shape_pairs[i + 1][1], 1)


@wp.kernel(enable_backward=False)
def scatter_contacts_by_shape_kernel(
    reducer_data: GlobalContactReducerData,
    shape_offsets: wp.array[int],
    shape_fill: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_collision_aabb_lower: wp.array[wp.vec3],
    shape_collision_aabb_upper: wp.array[wp.vec3],
    shape_voxel_resolution: wp.array[wp.vec3i],
    total_num_threads: int,
    # outputs, indexed by grouped position
    order: wp.array[int],
    grouped_shape: wp.array[int],
    grouped_key: wp.array[wp.vec2i],
):
    """Group buffered contact ids by convex shape with their (normal bin, voxel) reduction keys."""
    count = wp.min(reducer_data.contact_count[0], reducer_data.capacity)
    for i in range(wp.tid(), count, total_num_threads):
        contact_id = i + 1
        pair = reducer_data.shape_pairs[contact_id]
        mesh, shape = pair[0], pair[1]
        dst = shape_offsets[shape] + wp.atomic_add(shape_fill, shape, 1)
        position, normal, depth = unpack_contact(contact_id, reducer_data.position_depth, reducer_data.normal)
        local = wp.transform_point(wp.transform_inverse(shape_transform[mesh]), position)
        voxel = compute_voxel_index(
            local, shape_collision_aabb_lower[mesh], shape_collision_aabb_upper[mesh], shape_voxel_resolution[mesh]
        )
        order[dst] = contact_id
        grouped_shape[dst] = shape
        grouped_key[dst] = wp.vec2i(get_slot(normal), wp.clamp(voxel, 0, wp.static(NUM_VOXEL_DEPTH_SLOTS - 1)))


@wp.func
def _slot_suppressed(slot: int, own: int, winners: _slot_ids, reducer_data: GlobalContactReducerData) -> bool:
    """Whether the hashtable export would drop ``slot`` (won by ``own``) as a roundoff duplicate of another slot."""
    fingerprints = reducer_data.contact_fingerprints
    for other in range(_SLOTS):
        contact = winners[other]
        if other == slot or contact == 0 or contact == own:
            continue
        if not _contacts_are_numerically_equivalent(own, contact, reducer_data.position_depth, reducer_data.normal):
            continue
        # Of slots a < b holding equivalent contacts, slot a is dropped if b's fingerprint is lower, else slot b.
        if slot < other:
            if fingerprints[contact] < fingerprints[own]:
                return True
        elif not (fingerprints[own] < fingerprints[contact]):
            return True
    return False


@lru_cache
def create_pairwise_reduce_export_kernel(writer_func: Any):
    """Create the kernel in which each grouped contact decides whether the reduction keeps it, and exports itself."""
    module = f"pairwise_reduce_export_{writer_func.__name__}"
    wp.set_module_options(WARP_DETERMINISM_OFF, module=module)

    @wp.kernel(enable_backward=False, module=module)
    def pairwise_reduce_export_kernel(
        reducer_data: GlobalContactReducerData,
        shape_offsets: wp.array[int],
        order: wp.array[int],
        grouped_shape: wp.array[int],
        grouped_key: wp.array[wp.vec2i],
        shape_collision_aabb_lower: wp.array[wp.vec3],
        shape_collision_aabb_upper: wp.array[wp.vec3],
        shape_types: wp.array[int],
        shape_data: wp.array[wp.vec4],
        shape_gap: wp.array[float],
        writer_data: Any,
        total_num_threads: int,
    ):
        count = wp.min(reducer_data.contact_count[0], reducer_data.capacity)
        for k in range(wp.tid(), count, total_num_threads):
            own = order[k]
            shape = grouped_shape[k]
            start = shape_offsets[shape]
            end = shape_offsets[shape + 1]
            key = grouped_key[k]
            mesh = reducer_data.shape_pairs[own][0]
            beta = wp.static(BETA_THRESHOLD) * wp.length(
                shape_collision_aabb_upper[mesh] - shape_collision_aabb_lower[mesh]
            )
            # Winners of this contact's normal-bin entry and voxel-group entry, as the hashtable would hold them.
            bin_best = _slot_values()
            bin_winners = _slot_ids()
            voxel_best = _slot_values()
            voxel_winners = _slot_ids()
            group = key[1] // _SLOTS
            for j in range(start, end):
                other = grouped_key[j]
                same_bin = other[0] == key[0]
                same_group = other[1] // _SLOTS == group
                if not same_bin and not same_group:
                    continue
                contact_id = order[j]
                pd = reducer_data.position_depth[contact_id]
                depth = pd[3]
                fingerprint = reducer_data.contact_fingerprints[contact_id]
                deepest = make_contact_value(-depth, fingerprint, contact_id, 0)
                if same_bin:
                    if depth < beta:
                        pos_2d = project_point_to_plane(key[0], wp.vec3(pd[0], pd[1], pd[2]))
                        for direction in range(wp.static(NUM_SPATIAL_DIRECTIONS)):
                            score = wp.dot(pos_2d, get_spatial_direction_2d(direction))
                            value = make_contact_value(score, fingerprint, contact_id, 0)
                            if value > bin_best[direction]:
                                bin_best[direction] = value
                                bin_winners[direction] = contact_id
                    if deepest > bin_best[wp.static(NUM_SPATIAL_DIRECTIONS)]:
                        bin_best[wp.static(NUM_SPATIAL_DIRECTIONS)] = deepest
                        bin_winners[wp.static(NUM_SPATIAL_DIRECTIONS)] = contact_id
                if same_group:
                    slot = other[1] % _SLOTS
                    if deepest > voxel_best[slot]:
                        voxel_best[slot] = deepest
                        voxel_winners[slot] = contact_id
            keep = int(0)
            for slot in range(_SLOTS):
                if bin_winners[slot] == own and not _slot_suppressed(slot, own, bin_winners, reducer_data):
                    keep = int(1)
                if voxel_winners[slot] == own and not _slot_suppressed(slot, own, voxel_winners, reducer_data):
                    keep = int(1)
            if keep == 0:
                continue
            position, contact_normal, depth = unpack_contact(own, reducer_data.position_depth, reducer_data.normal)
            pair = reducer_data.shape_pairs[own]
            shape_a = pair[0]
            shape_b = pair[1]
            contact_data = ContactData()
            contact_data.contact_point_center = position
            contact_data.contact_normal_a_to_b = contact_normal
            contact_data.contact_distance = depth
            contact_data.radius_eff_a = compute_effective_radius(shape_types[shape_a], shape_data[shape_a])
            contact_data.radius_eff_b = compute_effective_radius(shape_types[shape_b], shape_data[shape_b])
            contact_data.margin_a = shape_data[shape_a][3]
            contact_data.margin_b = shape_data[shape_b][3]
            contact_data.shape_a = shape_a
            contact_data.shape_b = shape_b
            contact_data.gap_sum = shape_gap[shape_a] + shape_gap[shape_b]
            contact_data.sort_sub_key = reducer_data.contact_fingerprints[own]
            writer_func(contact_data, writer_data, -1)

    return pairwise_reduce_export_kernel
