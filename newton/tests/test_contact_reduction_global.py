# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the global contact reduction module."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.contact_data import (
    ContactData,
    compute_contact_closing_speeds,
    contact_sort_shape_index_bits,
    make_contact_sort_key,
    make_contact_sort_key_with_bits,
)
from newton._src.geometry.contact_reduction import NUM_NORMAL_BINS, NUM_SPATIAL_DIRECTIONS, float_flip
from newton._src.geometry.contact_reduction_global import (
    CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD,
    EXPORT_REDUCED_CONTACTS_BLOCK_DIM,
    SLOT_FINGERPRINT_BITS,
    VALUES_PER_KEY,
    GlobalContactReducer,
    GlobalContactReducerData,
    contact_key,
    create_export_reduced_contacts_kernel,
    decode_oct,
    encode_oct,
    export_and_reduce_contact,
    export_and_reduce_contact_centered,
    export_and_reduce_contact_centered_two_spatial_depths,
    export_contact_to_buffer,
    make_contact_key,
    reduction_resolve_slot,
    reduction_slot_open,
    reduction_try_update_slot,
    reduction_update_slot,
    reduction_value_index_np,
    resolve_reduced_contacts_kernel,
    slot_contact_id,
    spatial_contact_key,
)
from newton._src.geometry.hashtable import hashtable_find_or_insert
from newton._src.geometry.narrow_phase import ContactWriterData
from newton.tests.unittest_utils import add_function_test, get_test_devices

# =============================================================================
# Test helper functions
# =============================================================================

_FINGERPRINT_MASK = (1 << SLOT_FINGERPRINT_BITS) - 1
_RESOLVE_THREADS = 64


def get_contact_count(reducer: GlobalContactReducer) -> int:
    """Get the current number of stored contacts (test helper)."""
    return int(reducer.contact_count.numpy()[0])


def get_active_slot_count(reducer: GlobalContactReducer) -> int:
    """Get the number of active hashtable slots (test helper)."""
    return int(reducer.hashtable.active_slots.numpy()[reducer.hashtable.capacity])


def resolve_slots(reducer: GlobalContactReducer, values: wp.array | None = None):
    """Name every slot's winner in ``values`` (default: the reducer's own slots) with the resolve pass (test helper)."""
    data = reducer.get_data_struct()
    if values is not None:
        data.ht_values = values
    wp.launch(
        resolve_reduced_contacts_kernel,
        dim=_RESOLVE_THREADS,
        inputs=[data, _RESOLVE_THREADS],
        device=reducer.device,
    )


def resolved_slots(reducer: GlobalContactReducer) -> np.ndarray:
    """The reducer's slots after a resolve pass on a copy, so the reduction can continue (test helper).

    Indexed by :func:`reduction_value_index_np`; a resolved slot holds its winner's contact ID, an empty slot zero, and
    a slot whose winner was never buffered keeps its key.
    """
    values = wp.clone(reducer.ht_values)
    resolve_slots(reducer, values)
    return values.numpy()


def slot_ids(values: np.ndarray) -> np.ndarray:
    """Host counterpart of :func:`slot_contact_id`: the contact ID of each resolved slot, else zero."""
    values = np.asarray(values, dtype=np.uint64)
    return np.where(values >> np.uint64(SLOT_FINGERPRINT_BITS) == 0, values, 0).astype(np.int64)


def active_winner_slots(reducer: GlobalContactReducer) -> dict[tuple[int, int], int]:
    """Each active (entry, slot)'s resolved value: a contact ID, or a key no buffered candidate resolved (test helper)."""
    values = resolved_slots(reducer)
    capacity = reducer.hashtable.capacity
    active_slots_np = reducer.hashtable.active_slots.numpy()
    winners = {}
    for entry_idx in active_slots_np[: active_slots_np[capacity]]:
        for slot in range(reducer.values_per_key):
            value = int(values[reduction_value_index_np(entry_idx, slot)])
            if value != 0:
                winners[(int(entry_idx), slot)] = value
    return winners


def get_winning_contacts(reducer: GlobalContactReducer) -> list[int]:
    """Extract the winning contact IDs from the hashtable after a resolve pass (test helper)."""
    ids = slot_ids(np.array(list(active_winner_slots(reducer).values()), dtype=np.uint64))
    return sorted({int(contact_id) for contact_id in ids if contact_id != 0})


def get_unresolved_slot_count(reducer: GlobalContactReducer) -> int:
    """Count active slots a resolve pass leaves holding a key: their winner was never buffered (test helper)."""
    values = np.array(list(active_winner_slots(reducer).values()), dtype=np.uint64)
    return int(np.count_nonzero(slot_ids(values) == 0))


# =============================================================================
# Test class
# =============================================================================


class TestGlobalContactReducer(unittest.TestCase):
    """Test cases for GlobalContactReducer."""

    pass


class TestKeyConstruction(unittest.TestCase):
    """Test the key construction function."""

    pass


# =============================================================================
# Test functions
# =============================================================================


def test_basic_contact_storage(test, device):
    """Test basic contact storage and retrieval."""
    reducer = GlobalContactReducer(capacity=100, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_contact_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        _ = export_and_reduce_contact(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(1.0, 2.0, 3.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_contact_kernel,
        dim=1,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 1)

    # Check stored data
    position_depth = reducer.position_depth.numpy()
    test.assertTrue(np.array_equal(position_depth[0], np.zeros(4)), "Contact ID zero must remain reserved")
    pd = position_depth[1]
    test.assertAlmostEqual(pd[0], 1.0)
    test.assertAlmostEqual(pd[1], 2.0)
    test.assertAlmostEqual(pd[2], 3.0)
    test.assertAlmostEqual(pd[3], -0.01, places=5)


def test_multiple_contacts_same_pair(test, device):
    """Test that multiple contacts for same shape pair get reduced."""
    reducer = GlobalContactReducer(capacity=100, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_multiple_contacts_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        tid = wp.tid()
        # All contacts have same shape pair and similar normal (pointing up)
        # But different positions - reduction should pick spatial extremes
        x = float(tid) - 5.0  # Range from -5 to +4
        export_and_reduce_contact(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(x, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=tid,  # unique within the pair, as the resolve pass requires
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_multiple_contacts_kernel,
        dim=10,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    # All 10 contacts should be stored in buffer
    test.assertEqual(get_contact_count(reducer), 10)

    # But only a few should win hashtable slots (spatial extremes)
    winners = get_winning_contacts(reducer)
    # Should have fewer winners than total contacts due to reduction
    test.assertLess(len(winners), 10)
    test.assertGreater(len(winners), 0)


def test_different_shape_pairs(test, device):
    """Test that different shape pairs are tracked separately."""
    reducer = GlobalContactReducer(capacity=100, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_different_pairs_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        tid = wp.tid()
        # Each thread represents a different shape pair
        export_and_reduce_contact(
            shape_a=tid,
            shape_b=tid + 100,
            position=wp.vec3(0.0, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_different_pairs_kernel,
        dim=5,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    # All 5 contacts stored
    test.assertEqual(get_contact_count(reducer), 5)

    # Each shape pair should have its own winners
    winners = get_winning_contacts(reducer)
    # All 5 should win (different pairs, no competition)
    test.assertEqual(len(winners), 5)


def test_clear(test, device):
    """Test that clear resets the reducer."""
    reducer = GlobalContactReducer(capacity=100, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_one_contact_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        export_and_reduce_contact(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(0.0, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_one_contact_kernel,
        dim=1,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 1)
    test.assertGreater(len(get_winning_contacts(reducer)), 0)

    reducer.clear()

    test.assertEqual(get_contact_count(reducer), 0)
    test.assertEqual(len(get_winning_contacts(reducer)), 0)


def test_stress_many_contacts(test, device):
    """Stress test with many contacts from many shape pairs."""
    reducer = GlobalContactReducer(capacity=10000, device=device)

    # Create dummy arrays for the required parameters
    num_shapes = 2000
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def stress_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        tid = wp.tid()
        # 100 shape pairs, 50 contacts each = 5000 total
        pair_id = tid // 50
        contact_in_pair = tid % 50

        shape_a = pair_id
        shape_b = pair_id + 1000

        # Vary positions within each pair
        x = float(contact_in_pair) - 25.0
        y = float(contact_in_pair % 10) - 5.0

        # Vary normals slightly
        nx = 0.1 * float(contact_in_pair % 3)
        ny = 1.0
        nz = 0.1 * float(contact_in_pair % 5)
        n_len = wp.sqrt(nx * nx + ny * ny + nz * nz)

        export_and_reduce_contact(
            shape_a=shape_a,
            shape_b=shape_b,
            position=wp.vec3(x, y, 0.0),
            normal=wp.vec3(nx / n_len, ny / n_len, nz / n_len),
            depth=-0.01,
            fingerprint=contact_in_pair,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        stress_kernel,
        dim=5000,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 5000)

    winners = get_winning_contacts(reducer)
    # Should have significant reduction
    test.assertLess(len(winners), 5000)
    # But at least some winners per pair (100 pairs * some contacts)
    test.assertGreater(len(winners), 100)


def test_clear_active(test, device):
    """Verify clear_active resets active entries and permits reuse."""
    reducer = GlobalContactReducer(
        capacity=100,
        device=device,
        store_hydroelastic_data=True,
        store_moment_data=True,
    )

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    @wp.kernel(module="unique")
    def store_contact_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        export_and_reduce_contact(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(1.0, 2.0, 3.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    # Store one contact
    wp.launch(
        store_contact_kernel,
        dim=1,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 1)
    active_slots = reducer.hashtable.active_slots.numpy()
    active_count = int(active_slots[reducer.hashtable.capacity])
    test.assertGreater(active_count, 0)
    active_entries = active_slots[:active_count]

    reducer.agg_force.fill_(wp.vec3(1.0))
    reducer.agg_depth_volume.fill_(wp.vec3(1.0))
    reducer.weighted_pos_sum.fill_(wp.vec3(1.0))
    reducer.weight_sum.fill_(1.0)
    reducer.total_depth_reduced.fill_(1.0)
    reducer.total_normal_reduced.fill_(wp.vec3(1.0))
    reducer.agg_moment_unreduced.fill_(1.0)
    reducer.agg_moment_reduced.fill_(1.0)
    reducer.agg_moment2_reduced.fill_(1.0)

    # Clear active and verify
    reducer.clear_active()
    test.assertEqual(get_contact_count(reducer), 0)
    test.assertEqual(get_active_slot_count(reducer), 0)
    for values in (
        reducer.agg_force,
        reducer.agg_depth_volume,
        reducer.weighted_pos_sum,
        reducer.weight_sum,
        reducer.total_depth_reduced,
        reducer.total_normal_reduced,
        reducer.agg_moment_unreduced,
        reducer.agg_moment_reduced,
        reducer.agg_moment2_reduced,
    ):
        np.testing.assert_array_equal(values.numpy()[active_entries], 0.0)

    # Store again should work
    wp.launch(
        store_contact_kernel,
        dim=1,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 1)


def test_clear_active_coalesced(test, device):
    """Verify active clearing across scheduling and launch-size boundaries."""
    active_counts = (
        CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD - 1,
        CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD,
        CLEAR_ACTIVE_ENTRY_PARALLEL_THRESHOLD + 1,
        65537,
    )
    max_active_count = max(active_counts)
    reducer = GlobalContactReducer(
        capacity=max_active_count,
        device=device,
        store_hydroelastic_data=True,
        store_moment_data=True,
        hashtable_size_factor=1.0,
        enable_contact_reclamation=True,
    )
    ht_capacity = reducer.hashtable.capacity
    test.assertGreaterEqual(ht_capacity, max_active_count)

    vector_entry_arrays = (
        reducer.agg_force,
        reducer.agg_depth_volume,
        reducer.weighted_pos_sum,
        reducer.total_normal_reduced,
    )
    scalar_entry_arrays = (
        reducer.weight_sum,
        reducer.total_depth_reduced,
        reducer.agg_moment_unreduced,
        reducer.agg_moment_reduced,
        reducer.agg_moment2_reduced,
    )
    entry_arrays = vector_entry_arrays + scalar_entry_arrays

    for active_count in active_counts:
        with test.subTest(active_count=active_count):
            active_entries = np.arange(active_count, dtype=np.int32)
            keys = np.full(ht_capacity, np.iinfo(np.uint64).max, dtype=np.uint64)
            keys[active_entries] = np.arange(1, active_count + 1, dtype=np.uint64)
            active_slots = np.zeros(ht_capacity + 1, dtype=np.int32)
            active_slots[:active_count] = active_entries
            active_slots[ht_capacity] = active_count
            reducer.hashtable.keys.assign(keys)
            reducer.hashtable.active_slots.assign(active_slots)
            reducer.ht_values.fill_(wp.uint64(1))
            reducer.contact_count.fill_(7)
            reducer.reclaimed_contact_bits.fill_(wp.uint32(0xFFFFFFFF))
            reducer.reclaimed_contact_count.fill_(5)
            reducer.ht_insert_failures.fill_(3)
            for values in vector_entry_arrays:
                values.fill_(wp.vec3(1.0))
            for values in scalar_entry_arrays:
                values.fill_(1.0)

            reducer.clear_active()

            test.assertEqual(get_contact_count(reducer), 0)
            test.assertEqual(int(reducer.ht_insert_failures.numpy()[0]), 0)
            test.assertEqual(get_active_slot_count(reducer), 0)
            np.testing.assert_array_equal(reducer.reclaimed_contact_bits.numpy(), 0)
            test.assertEqual(int(reducer.reclaimed_contact_count.numpy()[0]), 0)
            np.testing.assert_array_equal(
                reducer.hashtable.keys.numpy()[active_entries],
                np.full(active_count, np.iinfo(np.uint64).max, dtype=np.uint64),
            )
            # Clearing retires each active entry's whole entry-major row.
            rows = reduction_value_index_np(active_entries[:, None], np.arange(reducer.values_stride))
            np.testing.assert_array_equal(reducer.ht_values.numpy()[rows], 0)
            for values in entry_arrays:
                np.testing.assert_array_equal(values.numpy()[active_entries], 0.0)


def test_export_reduced_contacts_kernel(test, device):
    """Reset reused home entries while storing reduced contacts."""
    reducer = GlobalContactReducer(capacity=100, device=device)
    reducer.contact_slots.fill_(wp.vec2i(5, 5))

    # Create dummy arrays for the required parameters
    num_shapes = 200
    shape_transform = wp.zeros(num_shapes, dtype=wp.transform, device=device)
    shape_collision_aabb_lower = wp.zeros(num_shapes, dtype=wp.vec3, device=device)
    shape_collision_aabb_upper = wp.ones(num_shapes, dtype=wp.vec3, device=device)
    shape_voxel_resolution = wp.full(num_shapes, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)

    # Define a simple writer function
    @wp.func
    def test_writer(contact_data: ContactData, writer_data: ContactWriterData, output_index: int):
        idx = wp.atomic_add(writer_data.contact_count, 0, 1)
        if idx < writer_data.contact_max:
            writer_data.contact_pair[idx] = wp.vec2i(contact_data.shape_a, contact_data.shape_b)
            writer_data.contact_position[idx] = contact_data.contact_point_center
            writer_data.contact_normal[idx] = contact_data.contact_normal_a_to_b
            writer_data.contact_penetration[idx] = contact_data.contact_distance

    # Create the export kernel
    export_kernel = create_export_reduced_contacts_kernel(test_writer)

    # Store some contacts
    @wp.kernel(module="unique")
    def store_contacts_kernel(
        reducer_data: GlobalContactReducerData,
        xform: wp.array[wp.transform],
        aabb_lower: wp.array[wp.vec3],
        aabb_upper: wp.array[wp.vec3],
        voxel_res: wp.array[wp.vec3i],
    ):
        tid = wp.tid()
        # Different shape pairs so all contacts win
        export_and_reduce_contact(
            shape_a=tid,
            shape_b=tid + 100,
            position=wp.vec3(float(tid), 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            reducer_data=reducer_data,
            beta=0.001,
            shape_transform=xform,
            shape_collision_aabb_lower=aabb_lower,
            shape_collision_aabb_upper=aabb_upper,
            shape_voxel_resolution=voxel_res,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(
        store_contacts_kernel,
        dim=5,
        inputs=[
            reducer_data,
            shape_transform,
            shape_collision_aabb_lower,
            shape_collision_aabb_upper,
            shape_voxel_resolution,
        ],
        device=device,
    )

    @wp.kernel(module="unique")
    def store_roundoff_duplicate_winners_kernel(reducer_data: GlobalContactReducerData):
        contact_a = export_contact_to_buffer(
            shape_a=10,
            shape_b=110,
            position=wp.vec3(0.01, 0.02, 0.03),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=30,
            reducer_data=reducer_data,
        )
        contact_b = export_contact_to_buffer(
            shape_a=10,
            shape_b=110,
            position=wp.vec3(0.010000000707805157, 0.02, 0.03),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=20,
            reducer_data=reducer_data,
        )
        contact_c = export_contact_to_buffer(
            shape_a=10,
            shape_b=110,
            position=wp.vec3(0.010000004433095455, 0.02, 0.03),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=10,
            reducer_data=reducer_data,
        )
        entry_idx = hashtable_find_or_insert(
            make_contact_key(10, 110, 0), reducer_data.ht_keys, reducer_data.ht_active_slots
        )
        reduction_update_slot(entry_idx, 0, contact_key(1.0, 30), reducer_data.ht_values)

        # A slot whose winner was never buffered: no candidate resolves it, so it exports nothing.
        sentinel_entry_idx = hashtable_find_or_insert(
            make_contact_key(11, 111, 0), reducer_data.ht_keys, reducer_data.ht_active_slots
        )
        reduction_update_slot(sentinel_entry_idx, 0, contact_key(2.0, 0), reducer_data.ht_values)
        reduction_update_slot(entry_idx, 1, contact_key(1.0, 20), reducer_data.ht_values)
        reduction_update_slot(entry_idx, 2, contact_key(1.0, 10), reducer_data.ht_values)
        reduction_update_slot(entry_idx, 3, contact_key(1.0, 30), reducer_data.ht_values)
        # The entries each candidate competed in, which the resolve pass visits.
        reducer_data.contact_slots[contact_a] = wp.vec2i(entry_idx, -1)
        reducer_data.contact_slots[contact_b] = wp.vec2i(entry_idx, -1)
        reducer_data.contact_slots[contact_c] = wp.vec2i(entry_idx, -1)

        distinct_entry_idx = hashtable_find_or_insert(
            make_contact_key(12, 112, 0), reducer_data.ht_keys, reducer_data.ht_active_slots
        )
        for slot in range(wp.static(VALUES_PER_KEY)):
            contact_id = export_contact_to_buffer(
                shape_a=12,
                shape_b=112,
                position=wp.vec3(20.0 + float(slot), 0.0, 0.0),
                normal=wp.vec3(0.0, 1.0, 0.0),
                depth=-0.01,
                fingerprint=100 + slot,
                reducer_data=reducer_data,
            )
            reduction_update_slot(distinct_entry_idx, slot, contact_key(1.0, 100 + slot), reducer_data.ht_values)
            reducer_data.contact_slots[contact_id] = wp.vec2i(distinct_entry_idx, -1)

    wp.launch(store_roundoff_duplicate_winners_kernel, dim=1, inputs=[reducer_data], device=device)
    # The export reads contact IDs: name every slot's winner first, as the narrow phase does.
    resolve_slots(reducer)
    test.assertEqual(get_unresolved_slot_count(reducer), 1, "only the sentinel's unbuffered winner stays a key")

    # Prepare output buffers
    max_output = 100
    contact_pair_out = wp.zeros(max_output, dtype=wp.vec2i, device=device)
    contact_position_out = wp.zeros(max_output, dtype=wp.vec3, device=device)
    contact_normal_out = wp.zeros(max_output, dtype=wp.vec3, device=device)
    contact_penetration_out = wp.zeros(max_output, dtype=float, device=device)
    contact_count_out = wp.zeros(1, dtype=int, device=device)
    contact_tangent_out = wp.zeros(0, dtype=wp.vec3, device=device)

    # Create dummy shape_data for thickness lookup
    num_shapes = 200
    shape_types = wp.zeros(num_shapes, dtype=int, device=device)  # Shape types (0 = PLANE, doesn't affect test)
    shape_data = wp.zeros(num_shapes, dtype=wp.vec4, device=device)
    shape_data_np = shape_data.numpy()
    for i in range(num_shapes):
        shape_data_np[i] = [1.0, 1.0, 1.0, 0.01]  # scale xyz, thickness
    shape_data = wp.array(shape_data_np, dtype=wp.vec4, device=device)

    # Create per-shape contact margins
    shape_gap = wp.full(num_shapes, 0.01, dtype=wp.float32, device=device)

    writer_data = ContactWriterData()
    writer_data.contact_max = max_output
    writer_data.contact_count = contact_count_out
    writer_data.contact_pair = contact_pair_out
    writer_data.contact_position = contact_position_out
    writer_data.contact_normal = contact_normal_out
    writer_data.contact_penetration = contact_penetration_out
    writer_data.contact_tangent = contact_tangent_out

    # One block must reuse its shared duplicate-bit tile for every active entry.
    total_blocks = 1

    def launch_and_verify():
        wp.launch_tiled(
            export_kernel,
            dim=total_blocks,
            inputs=[
                reducer.hashtable.keys,
                reducer.ht_values,  # Values are now managed by GlobalContactReducer
                reducer.hashtable.active_slots,
                reducer.position_depth,
                reducer.normal,
                reducer.shape_pairs,
                reducer.contact_fingerprints,
                reducer.contact_surfaces,
                reducer.contact_slots,
                shape_types,
                shape_data,
                shape_gap,
                writer_data,
                total_blocks,
                int(not device.is_cpu),
            ],
            device=device,
            block_dim=EXPORT_REDUCED_CONTACTS_BLOCK_DIM,
        )

        # The unresolved sentinel is skipped, leaving five distinct pairs plus one representative
        # from the numerically equivalent winner pair and all seven geometrically
        # distinct contacts from one hashtable entry.
        num_exported = int(contact_count_out.numpy()[0])
        test.assertEqual(num_exported, 13)
        pairs = contact_pair_out.numpy()[:num_exported]
        positions = contact_position_out.numpy()[:num_exported]
        duplicate_pair = np.nonzero((pairs[:, 0] == 10) & (pairs[:, 1] == 110))[0]
        test.assertEqual(len(duplicate_pair), 1)
        test.assertEqual(positions[duplicate_pair[0], 0], np.float32(0.010000004433095455))

        distinct_pair = np.nonzero((pairs[:, 0] == 12) & (pairs[:, 1] == 112))[0]
        test.assertEqual(len(distinct_pair), VALUES_PER_KEY)
        np.testing.assert_array_equal(np.sort(positions[distinct_pair, 0]), np.arange(20.0, 27.0, dtype=np.float32))

    launch_and_verify()
    for _ in range(10):
        contact_count_out.zero_()
        launch_and_verify()


def test_key_uniqueness(test, device):
    """Test that different inputs produce different keys."""

    @wp.kernel(module="unique")
    def compute_keys_kernel(
        keys_out: wp.array[wp.uint64],
    ):
        # Test various combinations
        keys_out[0] = make_contact_key(0, 1, 0)
        keys_out[1] = make_contact_key(1, 0, 0)  # Swapped shapes
        keys_out[2] = make_contact_key(0, 1, 1)  # Different bin
        keys_out[3] = make_contact_key(100, 200, 10)  # Larger values
        keys_out[4] = make_contact_key(0, 1, 0)  # Duplicate

    keys = wp.zeros(5, dtype=wp.uint64, device=device)
    wp.launch(compute_keys_kernel, dim=1, inputs=[keys], device=device)

    keys_np = keys.numpy()
    # First 4 keys should be unique
    test.assertEqual(len(set(keys_np[:4])), 4)
    # 5th key is duplicate of 1st
    test.assertEqual(keys_np[0], keys_np[4])


def test_oct_encode_decode_roundtrip(test, device):
    """Validate octahedral normal encode/decode round-trip accuracy.

    Args:
        test: Unittest-style assertion helper.
        device: Warp device under test.
    """

    @wp.kernel(module="unique")
    def roundtrip_error_kernel(normals: wp.array[wp.vec3], errors: wp.array[wp.float32]):
        tid = wp.tid()
        n = wp.normalize(normals[tid])
        decoded = decode_oct(encode_oct(n))
        errors[tid] = wp.length(decoded - n)

    normals_np = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 0.5],
            [0.2, -0.7, -0.68],
            [-0.35, -0.12, -0.93],
            [0.0001, 1.0, -0.0002],
            [-0.9, 0.3, -0.3],
        ],
        dtype=np.float32,
    )

    normals = wp.array(normals_np, dtype=wp.vec3, device=device)
    errors = wp.empty(normals.shape[0], dtype=wp.float32, device=device)
    wp.launch(roundtrip_error_kernel, dim=normals.shape[0], inputs=[normals, errors], device=device)

    max_error = float(np.max(errors.numpy()))
    test.assertLess(max_error, 1.0e-5, f"Expected oct encode/decode max error < 1e-5, got {max_error:.3e}")


def test_centered_basic_storage_and_reduction(test, device):
    """Test that export_and_reduce_contact_centered stores and reduces contacts correctly."""
    reducer = GlobalContactReducer(capacity=200, device=device)

    @wp.kernel(module="unique")
    def store_centered_contacts_kernel(reducer_data: GlobalContactReducerData):
        tid = wp.tid()
        x = float(tid) - 10.0
        position = wp.vec3(x, 0.0, 0.0)
        normal = wp.vec3(0.0, 1.0, 0.0)
        depth = -0.01

        centered_position = position
        X_ws_shape = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        aabb_lower = wp.vec3(-15.0, -5.0, -5.0)
        aabb_upper = wp.vec3(15.0, 5.0, 5.0)
        voxel_res = wp.vec3i(4, 4, 4)

        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=position,
            normal=normal,
            depth=depth,
            fingerprint=tid,
            centered_position=centered_position,
            X_ws_voxel_shape=X_ws_shape,
            aabb_lower_voxel=aabb_lower,
            aabb_upper_voxel=aabb_upper,
            voxel_res=voxel_res,
            reducer_data=reducer_data,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(store_centered_contacts_kernel, dim=20, inputs=[reducer_data], device=device)

    contact_count = get_contact_count(reducer)
    test.assertGreater(contact_count, 0, "At least one contact should be stored")

    winners = get_winning_contacts(reducer)
    test.assertGreater(len(winners), 0, "At least one contact should win a slot")
    test.assertLess(len(winners), 20, "Reduction should produce fewer winners than inputs")


def test_centered_two_spatial_depths_prefers_inner_then_outer(test, device):
    """Test that directional lanes prefer inner contacts and keep outer fallbacks."""

    @wp.kernel(module="unique")
    def store_two_depth_contact_kernel(
        reducer_data: GlobalContactReducerData,
        x: float,
        depth: float,
        fingerprint: int,
    ):
        position = wp.vec3(x, 0.0, 0.0)
        normal = wp.vec3(0.0, 1.0, 0.0)

        export_and_reduce_contact_centered_two_spatial_depths(
            shape_a=0,
            shape_b=1,
            position=position,
            normal=normal,
            depth=depth,
            step_end_depth=depth,
            fingerprint=fingerprint,
            centered_position=position,
            inner_spatial_depth=0.0,
            outer_spatial_depth=0.1,
            position_local=position,
            aabb_lower_voxel=wp.vec3(-1.0, -1.0, -1.0),
            aabb_upper_voxel=wp.vec3(1.0, 1.0, 1.0),
            voxel_res=wp.vec3i(1, 1, 1),
            reducer_data=reducer_data,
        )

    reducer = GlobalContactReducer(capacity=200, device=device)
    reducer_data = reducer.get_data_struct()

    wp.launch(
        store_two_depth_contact_kernel,
        dim=1,
        inputs=[reducer_data, 0.0, -0.01, 1],
        device=device,
    )
    test.assertEqual(get_contact_count(reducer), 1)

    wp.launch(
        store_two_depth_contact_kernel,
        dim=1,
        inputs=[reducer_data, 0.1, 0.05, 2],
        device=device,
    )

    test.assertEqual(get_contact_count(reducer), 1)
    winners = get_winning_contacts(reducer)
    fingerprints = {int(reducer.contact_fingerprints.numpy()[cid]) for cid in winners}
    test.assertIn(1, fingerprints, "Inner contact should win over an outer directional contact")
    test.assertNotIn(2, fingerprints, "Outer directional contact should be a fallback only")
    test.assertEqual(get_active_slot_count(reducer), 2, "Only normal and voxel entries should be active")

    outer_reducer = GlobalContactReducer(capacity=200, device=device)
    outer_reducer_data = outer_reducer.get_data_struct()
    wp.launch(
        store_two_depth_contact_kernel,
        dim=1,
        inputs=[outer_reducer_data, 0.1, 0.05, 2],
        device=device,
    )

    test.assertEqual(get_contact_count(outer_reducer), 1)
    outer_winners = get_winning_contacts(outer_reducer)
    outer_fingerprints = {int(outer_reducer.contact_fingerprints.numpy()[cid]) for cid in outer_winners}
    test.assertIn(2, outer_fingerprints, "Outer contact should win when no inner contact exists")


def test_centered_two_spatial_depths_voxel_only_claim(test, device):
    """A contact that raises only a new voxel entry's slot is buffered; a later tie raises nothing and is not."""

    @wp.kernel(module="unique")
    def reduce_kernel(
        reducer_data: GlobalContactReducerData,
        position_local: wp.vec3,
        fingerprint: int,
        result: wp.array[wp.int32],
    ):
        # Identical normal-bin scores for every call, so the fingerprint decides the
        # normal slots: callers are offered in descending fingerprint order, so the
        # first wins them and later callers tie and lose them. ``position_local`` selects
        # the voxel group (resolution 8 along x: cells 0-6 share group 0, cell 7 is group 1).
        result[0] = export_and_reduce_contact_centered_two_spatial_depths(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            step_end_depth=-0.01,
            fingerprint=fingerprint,
            centered_position=wp.vec3(0.0),
            inner_spatial_depth=0.0,
            outer_spatial_depth=0.1,
            position_local=position_local,
            aabb_lower_voxel=wp.vec3(-1.0),
            aabb_upper_voxel=wp.vec3(1.0),
            voxel_res=wp.vec3i(8, 1, 1),
            reducer_data=reducer_data,
        )

    reducer = GlobalContactReducer(capacity=8, device=device, enable_contact_reclamation=True)
    result = wp.zeros(1, dtype=wp.int32, device=device)

    def run(position_local, fingerprint):
        wp.launch(
            reduce_kernel,
            dim=1,
            inputs=[reducer.get_data_struct(), position_local, fingerprint],
            outputs=[result],
            device=device,
        )
        return int(result.numpy()[0])

    # First contact wins every normal slot and publishes voxel group 0.
    test.assertEqual(run(wp.vec3(-0.99, 0.0, 0.0), 3), 1)
    test.assertEqual(get_contact_count(reducer), 1)
    test.assertEqual(get_active_slot_count(reducer), 2)

    # Same scores and a lower fingerprint, so no normal-slot win, but voxel group 1
    # is new: the contact raises that voxel slot, so it is buffered.
    test.assertEqual(run(wp.vec3(0.99, 0.0, 0.0), 2), 2)
    test.assertEqual(get_contact_count(reducer), 2)
    test.assertEqual(get_active_slot_count(reducer), 3)
    test.assertEqual(get_winning_contacts(reducer), [1, 2])

    # Once the voxel entry exists, a tying contact of a lower fingerprint raises
    # no slot and must not allocate an ID.
    test.assertEqual(run(wp.vec3(0.99, 0.0, 0.0), 1), -1)
    test.assertEqual(get_contact_count(reducer), 2)
    test.assertEqual(get_active_slot_count(reducer), 3)
    test.assertEqual(get_winning_contacts(reducer), [1, 2])
    test.assertEqual(int(reducer.reclaimed_contact_bits.numpy().sum()), 0)


def test_centered_two_spatial_depths_full_buffer_exports_nothing(test, device):
    """A candidate that raises its slots but finds no buffer row leaves them unresolved: they export nothing.

    The candidate raises its slots before it is buffered (it is buffered only if it raised one), so its normal and
    voxel entries are both inserted; with the buffer full no record names their winner, and no other contact may.
    """

    @wp.kernel(module="unique")
    def exhaust_then_reduce_kernel(reducer_data: GlobalContactReducerData, result: wp.array[wp.int32]):
        export_contact_to_buffer(
            shape_a=10,
            shape_b=11,
            position=wp.vec3(0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=1,
            reducer_data=reducer_data,
        )
        result[0] = export_and_reduce_contact_centered_two_spatial_depths(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            step_end_depth=-0.01,
            fingerprint=2,
            centered_position=wp.vec3(0.0),
            inner_spatial_depth=0.0,
            outer_spatial_depth=0.1,
            position_local=wp.vec3(0.0),
            aabb_lower_voxel=wp.vec3(-1.0),
            aabb_upper_voxel=wp.vec3(1.0),
            voxel_res=wp.vec3i(1),
            reducer_data=reducer_data,
        )

    reducer = GlobalContactReducer(capacity=1, device=device)
    result = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(exhaust_then_reduce_kernel, dim=1, inputs=[reducer.get_data_struct()], outputs=[result], device=device)

    test.assertEqual(int(result.numpy()[0]), -1)
    test.assertEqual(get_contact_count(reducer), 1)
    test.assertEqual(int(reducer.buffer_overflows.numpy()[0]), 1)
    test.assertEqual(get_active_slot_count(reducer), 2)
    test.assertEqual(int(reducer.ht_insert_failures.numpy()[0]), 0)
    test.assertEqual(get_winning_contacts(reducer), [])
    # Every slot it raised (its NUM_SPATIAL_DIRECTIONS + 1 normal-bin slots and its voxel slot) keeps its key.
    test.assertEqual(get_unresolved_slot_count(reducer), NUM_SPATIAL_DIRECTIONS + 2)


def test_centered_two_spatial_depths_closing_far_side_keeps_its_extremes(test, device):
    """A separated candidate that closes within the step competes as touching for the directional slots."""

    @wp.kernel
    def store_step_end_contact_kernel(
        reducer_data: GlobalContactReducerData,
        x: float,
        depth: float,
        step_end_depth: float,
        fingerprint: int,
    ):
        position = wp.vec3(x, 0.0, 0.0)
        export_and_reduce_contact_centered_two_spatial_depths(
            shape_a=0,
            shape_b=1,
            position=position,
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=depth,
            step_end_depth=step_end_depth,
            fingerprint=fingerprint,
            centered_position=position,
            inner_spatial_depth=0.0,
            outer_spatial_depth=0.1,
            position_local=position,
            aabb_lower_voxel=wp.vec3(-1.0, -1.0, -1.0),
            aabb_upper_voxel=wp.vec3(1.0, 1.0, 1.0),
            voxel_res=wp.vec3i(1, 1, 1),
            reducer_data=reducer_data,
        )

    # A body touching at x = 0 and rocking onto its far side at x = 0.1, 1 mm away and closing faster than 1 mm a
    # step: the far side must keep a row, or it lands a substep's travel deep. Without closing it stays separated
    # and the touching side holds every extreme.
    for closing, expected in ((True, {1, 2}), (False, {1})):
        reducer = GlobalContactReducer(capacity=200, device=device)
        reducer_data = reducer.get_data_struct()
        wp.launch(store_step_end_contact_kernel, dim=1, inputs=[reducer_data, 0.0, -0.01, -0.01, 1], device=device)
        step_end = -0.0005 if closing else 0.001
        wp.launch(store_step_end_contact_kernel, dim=1, inputs=[reducer_data, 0.1, 0.001, step_end, 2], device=device)
        winners = get_winning_contacts(reducer)
        fingerprints = {int(reducer.contact_fingerprints.numpy()[cid]) for cid in winners}
        test.assertEqual(fingerprints, expected, f"closing far side: {closing}")


def test_centered_different_pairs_independent(test, device):
    """Test that different shape pairs are tracked independently in centered reduction."""
    reducer = GlobalContactReducer(capacity=200, device=device)

    @wp.kernel(module="unique")
    def store_different_pairs_centered_kernel(reducer_data: GlobalContactReducerData):
        tid = wp.tid()
        X_ws_shape = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        aabb_lower = wp.vec3(-5.0, -5.0, -5.0)
        aabb_upper = wp.vec3(5.0, 5.0, 5.0)
        voxel_res = wp.vec3i(4, 4, 4)

        export_and_reduce_contact_centered(
            shape_a=tid,
            shape_b=tid + 100,
            position=wp.vec3(0.0, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.01,
            fingerprint=0,
            centered_position=wp.vec3(0.0, 0.0, 0.0),
            X_ws_voxel_shape=X_ws_shape,
            aabb_lower_voxel=aabb_lower,
            aabb_upper_voxel=aabb_upper,
            voxel_res=voxel_res,
            reducer_data=reducer_data,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(store_different_pairs_centered_kernel, dim=5, inputs=[reducer_data], device=device)

    test.assertEqual(get_contact_count(reducer), 5)
    winners = get_winning_contacts(reducer)
    test.assertEqual(len(winners), 5, "Each unique shape pair should have its own winner")


def test_centered_deepest_wins_max_depth_slot(test, device):
    """Test that the deepest contact always wins the max-depth slot."""
    reducer = GlobalContactReducer(capacity=200, device=device)

    @wp.kernel(module="unique")
    def store_varying_depth_kernel(reducer_data: GlobalContactReducerData):
        tid = wp.tid()
        depth = -0.001 * float(tid + 1)
        X_ws_shape = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        aabb_lower = wp.vec3(-5.0, -5.0, -5.0)
        aabb_upper = wp.vec3(5.0, 5.0, 5.0)

        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(0.0, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=depth,
            fingerprint=tid,
            centered_position=wp.vec3(0.0, 0.0, 0.0),
            X_ws_voxel_shape=X_ws_shape,
            aabb_lower_voxel=aabb_lower,
            aabb_upper_voxel=aabb_upper,
            voxel_res=wp.vec3i(4, 4, 4),
            reducer_data=reducer_data,
        )

    reducer_data = reducer.get_data_struct()
    wp.launch(store_varying_depth_kernel, dim=10, inputs=[reducer_data], device=device)

    deepest_depth = -0.01  # tid=9 → depth = -0.001 * 10 = -0.01

    winners = get_winning_contacts(reducer)
    test.assertGreater(len(winners), 0)

    best_depth = 0.0
    for cid in winners:
        pd = reducer.position_depth.numpy()[cid]
        if pd[3] < best_depth:
            best_depth = pd[3]
    test.assertAlmostEqual(best_depth, deepest_depth, places=5, msg="Deepest contact should be among winners")


def test_centered_pre_pruning_reduces_buffer_usage(test, device):
    """Verify pre-pruning skips dominated contacts, reducing buffer allocations.

    First stores strong contacts at spatial extremes, then stores many weak
    dominated contacts in small sequential batches (with synchronize between
    them so earlier writes are visible to later pre-prune reads).
    """
    reducer = GlobalContactReducer(capacity=1000, device=device)
    reducer_data = reducer.get_data_struct()

    @wp.kernel(module="unique")
    def store_extreme_contacts_kernel(reducer_data: GlobalContactReducerData):
        tid = wp.tid()
        positions = wp.vec3(0.0, 0.0, 0.0)
        if tid == 0:
            positions = wp.vec3(-10.0, 0.0, 0.0)
        elif tid == 1:
            positions = wp.vec3(10.0, 0.0, 0.0)
        elif tid == 2:
            positions = wp.vec3(0.0, 0.0, -10.0)
        else:
            positions = wp.vec3(0.0, 0.0, 10.0)

        X_ws = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=positions,
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.5,
            fingerprint=tid,
            centered_position=positions,
            X_ws_voxel_shape=X_ws,
            aabb_lower_voxel=wp.vec3(-15.0, -5.0, -15.0),
            aabb_upper_voxel=wp.vec3(15.0, 5.0, 15.0),
            voxel_res=wp.vec3i(4, 4, 4),
            reducer_data=reducer_data,
        )

    wp.launch(store_extreme_contacts_kernel, dim=4, inputs=[reducer_data], device=device)
    count_after_extremes = get_contact_count(reducer)
    test.assertEqual(count_after_extremes, 4)

    @wp.kernel(module="unique")
    def store_one_dominated_contact_kernel(
        reducer_data: GlobalContactReducerData,
        x_offset: float,
        fingerprint: int,
    ):
        X_ws = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
        export_and_reduce_contact_centered(
            shape_a=0,
            shape_b=1,
            position=wp.vec3(x_offset, 0.0, 0.0),
            normal=wp.vec3(0.0, 1.0, 0.0),
            depth=-0.001,
            fingerprint=fingerprint,
            centered_position=wp.vec3(x_offset, 0.0, 0.0),
            X_ws_voxel_shape=X_ws,
            aabb_lower_voxel=wp.vec3(-15.0, -5.0, -15.0),
            aabb_upper_voxel=wp.vec3(15.0, 5.0, 15.0),
            voxel_res=wp.vec3i(4, 4, 4),
            reducer_data=reducer_data,
        )

    # Launch dominated contacts one at a time with synchronize so pre-prune
    # reads see prior writes (avoids GPU warp-level race conditions).
    total_dominated = 20
    for i in range(total_dominated):
        x = float(i) * 0.1 - 1.0
        wp.launch(
            store_one_dominated_contact_kernel,
            dim=1,
            # Later arrivals carry lower fingerprints, so a tie with an earlier one in a voxel goes to the earlier.
            inputs=[reducer_data, x, 100 - i],
            device=device,
        )
        wp.synchronize()

    count_after_dominated = get_contact_count(reducer)
    new_allocations = count_after_dominated - count_after_extremes

    # Sequential dominated contacts should mostly be pruned: shallower depth
    # (-0.001 vs -0.5) and interior positions ([-1, 1] vs ±10).
    test.assertLess(
        new_allocations,
        total_dominated,
        f"Pre-pruning should skip some dominated contacts, but {new_allocations}/{total_dominated} were allocated",
    )


@wp.kernel(enable_backward=False)
def _store_probed_contact_kernel(reducer_data: GlobalContactReducerData, two_tier: int, depth: float):
    """Offer one contact to a centered writer, which probes its rows before allocating."""
    position = wp.vec3(0.3, 0.0, 0.2)
    normal = wp.vec3(0.0, 1.0, 0.0)
    aabb_lower = wp.vec3(-1.0, -1.0, -1.0)
    aabb_upper = wp.vec3(1.0, 1.0, 1.0)
    if two_tier != 0:
        export_and_reduce_contact_centered_two_spatial_depths(
            shape_a=3,
            shape_b=7,
            position=position,
            normal=normal,
            depth=depth,
            step_end_depth=depth,
            fingerprint=5,
            centered_position=position,
            inner_spatial_depth=0.0,
            outer_spatial_depth=0.1,
            position_local=position,
            aabb_lower_voxel=aabb_lower,
            aabb_upper_voxel=aabb_upper,
            voxel_res=wp.vec3i(4, 4, 4),
            reducer_data=reducer_data,
        )
    else:
        export_and_reduce_contact_centered(
            shape_a=3,
            shape_b=7,
            position=position,
            normal=normal,
            depth=depth,
            fingerprint=5,
            centered_position=position,
            X_ws_voxel_shape=wp.transform_identity(),
            aabb_lower_voxel=aabb_lower,
            aabb_upper_voxel=aabb_upper,
            voxel_res=wp.vec3i(4, 4, 4),
            reducer_data=reducer_data,
        )


def test_centered_pre_prune_probes_read_their_own_rows(test, device):
    """Admit a contact whose own slots are weak while every other value is a strong winner.

    The single-tier centered writer probes, and the two-tier writer raises, the
    contact's own normal-bin or voxel row before allocating a buffer slot. One
    that read any other value would see a strong winner and turn it away.
    """
    # A strong winner holds every slot with the highest key.
    strong = np.iinfo(np.uint64).max
    # (two_tier, depth, probed slots): depth -0.01 is inside both writers' inner
    # tier, 0.05 only inside the two-tier writer's outer, directional tier.
    cases = (
        (0, -0.01, "max_depth"),
        (0, -0.01, "spatial"),
        (0, -0.01, "voxel"),
        (1, -0.01, "max_depth"),
        (1, -0.01, "spatial"),
        (1, 0.05, "spatial"),
        (1, -0.01, "voxel"),
    )
    for two_tier, depth, probe in cases:
        with test.subTest(two_tier=two_tier, depth=depth, probe=probe):
            reducer = GlobalContactReducer(capacity=64, device=device)
            inputs = [reducer.get_data_struct(), two_tier, depth]
            # An empty table admits the contact and inserts its keys.
            wp.launch(_store_probed_contact_kernel, dim=1, inputs=inputs, device=device)
            test.assertEqual(get_contact_count(reducer), 1)
            active = reducer.hashtable.active_slots.numpy()
            entries = active[: active[reducer.hashtable.capacity]]
            bins = (reducer.hashtable.keys.numpy()[entries] >> np.uint64(55)) & np.uint64(0xFF)
            normal_entries = entries[bins < NUM_NORMAL_BINS]
            voxel_entries = entries[bins >= NUM_NORMAL_BINS]
            test.assertEqual(len(normal_entries), 1)
            if probe == "max_depth":
                weak = reduction_value_index_np(normal_entries, NUM_SPATIAL_DIRECTIONS)
            elif probe == "spatial":
                weak = reduction_value_index_np(normal_entries[:, None], np.arange(NUM_SPATIAL_DIRECTIONS))
            else:
                test.assertEqual(len(voxel_entries), 1)
                weak = reduction_value_index_np(voxel_entries[:, None], np.arange(VALUES_PER_KEY))
            for admitted in (False, True):
                slots = np.full(reducer.ht_values.shape[0], strong, dtype=np.uint64)
                if admitted:
                    slots[weak] = 0
                reducer.ht_values.assign(slots)
                reducer.contact_count.zero_()
                wp.launch(_store_probed_contact_kernel, dim=1, inputs=inputs, device=device)
                test.assertEqual(get_contact_count(reducer), int(admitted))


# =============================================================================
# Float-flip precision tests
# =============================================================================


@wp.func_native("""
uint32_t mask = ((u >> 31) - 1) | 0x80000000;
uint32_t i = u ^ mask;
return reinterpret_cast<float&>(i);
""")
def ifloat_flip(u: wp.uint32) -> float: ...


@wp.kernel(enable_backward=False)
def float_flip_roundtrip_kernel(
    values_in: wp.array[float],
    values_out: wp.array[float],
):
    """Apply float_flip, then ifloat_flip."""
    tid = wp.tid()
    values_out[tid] = ifloat_flip(float_flip(values_in[tid]))


class TestFloatFlipPrecision(unittest.TestCase):
    """Test float_flip and the slot keys built on it."""

    pass


@wp.kernel(enable_backward=False)
def _contact_key_kernel(
    scores: wp.array[float],
    fingerprint: int,
    keys_out: wp.array[wp.uint64],
    outer_out: wp.array[wp.uint64],
    inner_out: wp.array[wp.uint64],
    reconstructed_out: wp.array[float],
):
    tid = wp.tid()
    key = contact_key(scores[tid], fingerprint)
    keys_out[tid] = key
    outer_out[tid] = spatial_contact_key(scores[tid], False, fingerprint)
    inner_out[tid] = spatial_contact_key(scores[tid], True, fingerprint)
    reconstructed_out[tid] = ifloat_flip(wp.uint32(key >> wp.uint64(31)))


def test_contact_key_keeps_full_precision(test, device):
    """A slot ranks a candidate by its full float score, then its fingerprint: every distinct score has its own key.

    The key keeps all 32 bits of ``float_flip(score)`` above the 31-bit fingerprint, so neighboring floats stay apart,
    ``ifloat_flip`` recovers the score exactly, and no fingerprint lifts a lower score over a higher one; a prioritized
    directional slot ranks every inner candidate above every outer one.
    """
    # Depth scores: -depth in [0.0001, 0.1]
    depth_scores = np.linspace(0.0001, 0.1, 200, dtype=np.float32)
    # Spatial scores: dot(pos_2d, dir_2d) in [-10, +10]
    spatial_scores = np.linspace(-10.0, 10.0, 600, dtype=np.float32)
    # Adjacent floats: the smallest score differences a key must keep apart
    neighbors = np.concatenate(
        [
            [x, np.nextafter(x, np.float32(np.inf)), np.nextafter(x, np.float32(-np.inf))]
            for x in np.array([1.0, -1.0, 1.0e-4, -1.0e-4, 10.0], dtype=np.float32)
        ]
    ).astype(np.float32)
    edge_cases = np.array([0.0, 1e-6, -1e-6, 100.0, -100.0, 1e6, -1e6], dtype=np.float32)

    scores = np.unique(np.concatenate([depth_scores, spatial_scores, neighbors, edge_cases]))
    n = len(scores)
    by_fingerprint = {}
    for fingerprint in (0, 5, _FINGERPRINT_MASK):
        keys = wp.zeros(n, dtype=wp.uint64, device=device)
        outer = wp.zeros(n, dtype=wp.uint64, device=device)
        inner = wp.zeros(n, dtype=wp.uint64, device=device)
        reconstructed = wp.zeros(n, dtype=float, device=device)
        wp.launch(
            _contact_key_kernel,
            dim=n,
            inputs=[wp.array(scores, dtype=float, device=device), fingerprint],
            outputs=[keys, outer, inner, reconstructed],
            device=device,
        )
        keys_np = keys.numpy()
        by_fingerprint[fingerprint] = keys_np

        # Sorted distinct scores map to strictly increasing keys: no two scores share one.
        test.assertTrue(np.all(keys_np[:-1] < keys_np[1:]), "contact_key must order every distinct score strictly")
        test.assertTrue(np.all(keys_np >> np.uint64(63) == 0), "an unprioritized key has no priority bit")
        np.testing.assert_array_equal(keys_np & np.uint64(_FINGERPRINT_MASK), fingerprint)
        np.testing.assert_array_equal(reconstructed.numpy(), scores)

        # The outer (unprioritized) spatial key is the plain key; every inner key beats every outer one.
        np.testing.assert_array_equal(outer.numpy(), keys_np)
        inner_np = inner.numpy()
        test.assertTrue(np.all(inner_np[:-1] < inner_np[1:]))
        test.assertLess(int(outer.numpy().max()), int(inner_np.min()))

    # At one score the higher fingerprint wins; across scores the score decides, whatever the fingerprints.
    test.assertTrue(np.all(by_fingerprint[0] < by_fingerprint[5]))
    test.assertTrue(np.all(by_fingerprint[_FINGERPRINT_MASK][:-1] < by_fingerprint[0][1:]))


def test_float_flip_exact_inverse(test, device):
    """Verify ifloat_flip(float_flip(f)) == f exactly."""
    values = np.array(
        [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 3.14159, -2.71828, 1e-6, -1e-6, 1e6, -1e6, 42.0],
        dtype=np.float32,
    )
    n = len(values)
    values_in = wp.array(values, dtype=float, device=device)
    values_out = wp.zeros(n, dtype=float, device=device)

    wp.launch(float_flip_roundtrip_kernel, dim=n, inputs=[values_in, values_out], device=device)

    orig = values
    recon = values_out.numpy()
    for i in range(n):
        test.assertEqual(
            orig[i],
            recon[i],
            f"Exact roundtrip failed for {orig[i]}: got {recon[i]}",
        )


# =============================================================================
# make_contact_sort_key tests
# =============================================================================


class TestMakeContactSortKey(unittest.TestCase):
    """Test make_contact_sort_key bit layout and ordering."""

    pass


def test_sort_key_shape_index_bits(test, device):
    """Use only the shape-index bits required by the model, up to what the sub-key leaves free."""
    del device
    for shape_count, sub_key_bits, expected in (
        (0, 23, 1),
        (2, 23, 1),
        (3, 23, 2),
        (256, 23, 8),
        (32768, 23, 15),
        (1 << 20, 23, 20),
        ((1 << 20) + 1, 3, 21),
        (1 << 30, 3, 30),
    ):
        test.assertEqual(contact_sort_shape_index_bits(shape_count, sub_key_bits), expected)
    for shape_count, sub_key_bits in (((1 << 20) + 1, 23), ((1 << 30) + 1, 3)):
        with test.assertRaises(ValueError):
            contact_sort_shape_index_bits(shape_count, sub_key_bits)


@wp.kernel(enable_backward=False)
def _sort_key_kernel(
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    sub_key: wp.array[int],
    keys_out: wp.array[wp.int64],
    shape_index_bits: int,
):
    tid = wp.tid()
    keys_out[tid] = make_contact_sort_key(shape_a[tid], shape_b[tid], sub_key[tid], shape_index_bits)


@wp.kernel(enable_backward=False)
def _compact_sort_key_kernel(
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    sub_key: wp.array[int],
    keys_out: wp.array[wp.int64],
    shape_index_bits: int,
    sub_key_bits: int,
):
    tid = wp.tid()
    keys_out[tid] = make_contact_sort_key_with_bits(
        shape_a[tid], shape_b[tid], sub_key[tid], shape_index_bits, sub_key_bits
    )


def test_sort_key_bit_layout(test, device):
    """Verify that make_contact_sort_key produces correct lexicographic ordering."""
    # Pairs ordered lexicographically: (shape_a, shape_b, sub_key)
    # Each successive entry should produce a strictly larger key.
    sa = wp.array([0, 0, 0, 1, 1], dtype=int, device=device)
    sb = wp.array([0, 0, 1, 0, 0], dtype=int, device=device)
    sk = wp.array([0, 1, 0, 0, 1], dtype=int, device=device)
    keys = wp.zeros(5, dtype=wp.int64, device=device)
    for shape_index_bits in (1, 4, 15, 20):
        wp.launch(_sort_key_kernel, dim=5, inputs=[sa, sb, sk, keys, shape_index_bits], device=device)

        keys_np = keys.numpy()
        for i in range(len(keys_np) - 1):
            test.assertLess(
                keys_np[i],
                keys_np[i + 1],
                f"Key[{i}]={keys_np[i]} should be < Key[{i + 1}]={keys_np[i + 1]}",
            )


def test_sort_key_overflow_masking(test, device):
    """Verify that values exceeding bit widths are masked (not corrupting other fields)."""
    # shape_a with 21 bits set (exceeds 20-bit field) — high bit should be masked
    large_a = (1 << 21) | 5  # bit 20 set + low bits
    sa = wp.array([large_a, 5], dtype=int, device=device)
    sb = wp.array([0, 0], dtype=int, device=device)
    sk = wp.array([0, 0], dtype=int, device=device)
    keys = wp.zeros(2, dtype=wp.int64, device=device)
    wp.launch(_sort_key_kernel, dim=2, inputs=[sa, sb, sk, keys, 20], device=device)

    keys_np = keys.numpy()
    # After masking to 20 bits, large_a & 0xFFFFF == 5, so both keys should be equal
    test.assertEqual(keys_np[0], keys_np[1], "Overflow bits should be masked away")


def test_compact_sort_key_bit_layout(test, device):
    """Verify that the 3-bit convex layout preserves lexicographic ordering."""
    sa = wp.array([0, 0, 0, 1, 1], dtype=int, device=device)
    sb = wp.array([0, 0, 1, 0, 0], dtype=int, device=device)
    sk = wp.array([0, 4, 0, 0, 4], dtype=int, device=device)
    keys = wp.zeros(5, dtype=wp.int64, device=device)
    wp.launch(_compact_sort_key_kernel, dim=5, inputs=[sa, sb, sk, keys, 4, 3], device=device)

    keys_np = keys.numpy()
    test.assertTrue(np.all(keys_np[:-1] < keys_np[1:]))


# =============================================================================
# Reduction slot rule tests
# =============================================================================


class TestReductionSlots(unittest.TestCase):
    """Test the rule that decides a reduction slot's holder: score, then fingerprint, never arrival order."""

    pass


@wp.kernel(enable_backward=False)
def _offer_candidates_kernel(
    scores: wp.array[float],
    fingerprints: wp.array[int],
    contact_ids: wp.array[int],
    order: wp.array[int],
    values: wp.array[wp.uint64],
    won_out: wp.array[wp.int32],
    key_out: wp.array[wp.uint64],
):
    """Offer candidates to slot 0 one after another, in ``order``, recording whether each raised it; then resolve.

    Every candidate visits the slot in the resolve pass (in ``order`` too); the slot's key names its winner.
    """
    for k in range(order.shape[0]):
        c = order[k]
        raised = reduction_try_update_slot(0, 0, contact_key(scores[c], fingerprints[c]), values)
        won_out[k] = wp.where(raised, 1, 0)
    key_out[0] = values[0]
    for k in range(order.shape[0]):
        c = order[k]
        reduction_resolve_slot(0, fingerprints[c], contact_ids[c], values)


def _offer_candidates(device, scores, fingerprints, contact_ids, order):
    """Offer candidates to an empty slot in ``order``; return the holder's (fingerprint, contact ID), key and raises."""
    values = wp.zeros(1, dtype=wp.uint64, device=device)
    won = wp.zeros(len(order), dtype=wp.int32, device=device)
    key = wp.zeros(1, dtype=wp.uint64, device=device)
    wp.launch(
        _offer_candidates_kernel,
        dim=1,
        inputs=[
            wp.array(scores, dtype=float, device=device),
            wp.array(fingerprints, dtype=int, device=device),
            wp.array(contact_ids, dtype=int, device=device),
            wp.array(order, dtype=int, device=device),
            values,
        ],
        outputs=[won, key],
        device=device,
    )
    held_key = int(key.numpy()[0])
    resolved = int(values.numpy()[0])
    return (held_key & _FINGERPRINT_MASK, int(slot_ids(resolved))), held_key, won.numpy().tolist()


def test_slot_higher_score_wins(test, device):
    """The highest score holds the slot, whatever its fingerprint, contact ID or arrival."""
    scores = [0.1, 0.5, 0.3]
    fingerprints = [9, 1, 5]
    contact_ids = [3, 1, 2]
    for order in ([0, 1, 2], [2, 1, 0], [1, 0, 2]):
        holder, _, _ = _offer_candidates(device, scores, fingerprints, contact_ids, order)
        test.assertEqual(holder, (1, 1), f"order {order}")


def test_slot_fingerprint_breaks_tie(test, device):
    """At an equal score the highest fingerprint holds the slot, whatever its contact ID or arrival."""
    scores = [0.5, 0.5, 0.5]
    fingerprints = [10, 30, 20]
    # The winner carries the lowest contact ID, so neither the ID nor the arrival can decide it.
    contact_ids = [3, 1, 2]
    for order in ([0, 1, 2], [2, 1, 0], [1, 0, 2], [0, 2, 1]):
        holder, _, won = _offer_candidates(device, scores, fingerprints, contact_ids, order)
        test.assertEqual(holder, (30, 1), f"order {order}")
        # Once the highest fingerprint holds the slot, no later tie raises it.
        test.assertEqual(won[order.index(1) + 1 :], [0] * (len(order) - order.index(1) - 1), f"order {order}")


def test_slot_resolve_names_the_winner(test, device):
    """The resolve gives a slot the contact ID of the candidate whose fingerprint its key holds, and only that.

    A loser's resolve leaves the key, a resolved slot keeps its contact whoever visits it after, and a slot whose
    winner is never buffered (never visits it) keeps its key, which names no contact.
    """
    scores = [0.5, 0.25, 0.75]
    fingerprints = [4, 8, 2]
    contact_ids = [7, 9, 5]
    # Every candidate visits, the losers before and after the winner: the winner's ID only.
    holder, key, won = _offer_candidates(device, scores, fingerprints, contact_ids, [0, 1, 2])
    test.assertEqual(holder, (2, 5))
    test.assertEqual(won, [1, 0, 1])
    test.assertNotEqual(key >> SLOT_FINGERPRINT_BITS, 0, "a key's score field is never zero")
    # The same candidate offering its key again raises nothing: it would be buffered twice.
    _, _, won = _offer_candidates(device, [0.5, 0.5], [4, 4], [7, 7], [0, 1])
    test.assertEqual(won, [1, 0])

    @wp.kernel(enable_backward=False, module="unique")
    def resolve_unbuffered_winner(values: wp.array[wp.uint64], ids_out: wp.array[wp.int32]):
        # The winner (fingerprint 3) raises the slot but finds no buffer row; the buffered loser cannot claim it.
        reduction_update_slot(0, 0, contact_key(0.5, 3), values)
        reduction_update_slot(0, 0, contact_key(0.25, 6), values)
        reduction_resolve_slot(0, 6, 11, values)
        ids_out[0] = slot_contact_id(values[0])
        # An empty slot stays empty.
        reduction_resolve_slot(1, 6, 11, values)
        ids_out[1] = wp.int32(values[1])

    values = wp.zeros(2, dtype=wp.uint64, device=device)
    ids = wp.full(2, -1, dtype=wp.int32, device=device)
    wp.launch(resolve_unbuffered_winner, dim=1, inputs=[values], outputs=[ids], device=device)
    test.assertEqual(ids.numpy().tolist(), [0, 0])
    test.assertEqual(int(values.numpy()[0]) & _FINGERPRINT_MASK, 3)


@wp.kernel(enable_backward=False)
def _slot_open_kernel(
    held: int,
    held_score: float,
    held_fingerprint: int,
    score: float,
    fingerprint: int,
    values: wp.array[wp.uint64],
    open_out: wp.array[wp.int32],
):
    held_key = wp.uint64(0)
    if held != 0:
        held_key = contact_key(held_score, held_fingerprint)
        reduction_update_slot(0, 0, held_key, values)
    is_open = reduction_slot_open(0, 0, contact_key(score, fingerprint), values)
    open_out[0] = wp.where(is_open, 1, 0)
    # The probe leaves the slot as it was.
    open_out[1] = wp.where(values[0] == held_key, 1, 0)


def test_slot_open_probe(test, device):
    """reduction_slot_open admits a candidate exactly where its offer would raise the slot above the holder."""
    # (holder score, fingerprint, or None for an empty slot), candidate (score, fingerprint), open
    cases = (
        (None, (0.5, 3), True),
        ((0.4, 9), (0.5, 3), True),
        ((0.6, 1), (0.5, 3), False),
        ((0.5, 4), (0.5, 3), False),
        ((0.5, 2), (0.5, 3), True),
        # The same candidate already holding the slot: probing it again must not admit a second copy.
        ((0.5, 3), (0.5, 3), False),
    )
    for holder, (score, fingerprint), expected in cases:
        with test.subTest(held=holder, candidate=(score, fingerprint)):
            held_score, held_fingerprint = holder if holder is not None else (0.0, 0)
            values = wp.zeros(1, dtype=wp.uint64, device=device)
            result = wp.zeros(2, dtype=wp.int32, device=device)
            wp.launch(
                _slot_open_kernel,
                dim=1,
                inputs=[int(holder is not None), held_score, held_fingerprint, score, fingerprint, values],
                outputs=[result],
                device=device,
            )
            test.assertEqual(result.numpy().tolist(), [int(expected), 1])


@wp.kernel(enable_backward=False, module="unique")
def _reduce_tied_candidates_kernel(
    reducer_data: GlobalContactReducerData,
    fingerprints: wp.array[int],
    shape_transform: wp.array[wp.transform],
    aabb_lower: wp.array[wp.vec3],
    aabb_upper: wp.array[wp.vec3],
    voxel_res: wp.array[wp.vec3i],
):
    """Reduce candidates that differ only by their fingerprint, so they tie in every slot they reach."""
    tid = wp.tid()
    export_and_reduce_contact(
        shape_a=0,
        shape_b=1,
        position=wp.vec3(0.2, 0.0, -0.1),
        normal=wp.vec3(0.0, 1.0, 0.0),
        depth=-0.01,
        fingerprint=fingerprints[tid],
        reducer_data=reducer_data,
        beta=0.001,
        shape_transform=shape_transform,
        shape_collision_aabb_lower=aabb_lower,
        shape_collision_aabb_upper=aabb_upper,
        shape_voxel_resolution=voxel_res,
    )


def test_tied_candidates_order_independent(test, device):
    """Tied candidates offered in two different orders leave the same winner, the highest fingerprint, in every slot.

    Contact IDs follow the arrival order, so a slot decided by the ID (as a packed ``score | contact_id`` with an
    atomic max did) would keep the last arrival, a different candidate in each order; the key holds the fingerprint
    instead, and the resolve names the contact that carries it.
    """
    shape_transform = wp.array([wp.transform_identity()] * 2, dtype=wp.transform, device=device)
    aabb_lower = wp.full(2, wp.vec3(-1.0), dtype=wp.vec3, device=device)
    aabb_upper = wp.full(2, wp.vec3(1.0), dtype=wp.vec3, device=device)
    voxel_res = wp.full(2, wp.vec3i(4, 4, 4), dtype=wp.vec3i, device=device)
    orders = ([40, 10, 30, 20], [20, 30, 10, 40])

    winners_by_order = []
    for fingerprints in orders:
        reducer = GlobalContactReducer(capacity=16, device=device)
        wp.launch(
            _reduce_tied_candidates_kernel,
            dim=len(fingerprints),
            inputs=[
                reducer.get_data_struct(),
                wp.array(fingerprints, dtype=int, device=device),
                shape_transform,
                aabb_lower,
                aabb_upper,
                voxel_res,
            ],
            device=device,
        )
        test.assertEqual(get_contact_count(reducer), len(fingerprints))
        # Before the resolve every raised slot holds the highest fingerprint's key.
        keys = reducer.ht_values.numpy()
        active = reducer.hashtable.active_slots.numpy()
        entries = active[: active[reducer.hashtable.capacity]]
        held = {
            (int(reducer.hashtable.keys.numpy()[entry]), slot): int(keys[reduction_value_index_np(entry, slot)])
            for entry in entries
            for slot in range(VALUES_PER_KEY)
            if keys[reduction_value_index_np(entry, slot)] != 0
        }
        test.assertTrue(held)
        test.assertEqual({key & _FINGERPRINT_MASK for key in held.values()}, {max(fingerprints)})
        # The resolve names that candidate in every one of them.
        fingerprint_of = reducer.contact_fingerprints.numpy()
        winners = {}
        for (entry, slot), value in active_winner_slots(reducer).items():
            contact_id = int(slot_ids(value))
            test.assertNotEqual(contact_id, 0, "every slot's winner is buffered and resolves it")
            winners[(int(reducer.hashtable.keys.numpy()[entry]), slot)] = int(fingerprint_of[contact_id])
        test.assertEqual(set(winners), set(held))
        test.assertTrue(winners)
        test.assertEqual(set(winners.values()), {max(fingerprints)}, f"arrival order {fingerprints}")
        winners_by_order.append(winners)

    test.assertEqual(winners_by_order[0], winners_by_order[1])


# =============================================================================
# End-to-end deterministic test
# =============================================================================


class TestDeterministicEndToEnd(unittest.TestCase):
    """End-to-end test that reduction produces identical contacts across runs."""

    pass


def test_deterministic_identical_across_runs(test, device):
    """Reduce the same scene N times, assert identical winners.

    Compares winning contacts by their geometric content (position, depth,
    fingerprint) rather than buffer contact IDs, since IDs are assigned by
    atomic_add and vary between runs.
    """
    num_runs = 5
    all_contact_sets = []
    reducer = GlobalContactReducer(capacity=500, device=device)
    reducer_data = reducer.get_data_struct()

    for _ in range(num_runs):
        reducer.clear_active()

        @wp.kernel(enable_backward=False, module="unique")
        def store_contacts_det_kernel(reducer_data: GlobalContactReducerData):
            tid = wp.tid()
            x = float(tid % 10) - 5.0
            z = float(tid // 10) - 5.0
            depth = -0.001 * float((tid * 7 + 3) % 20 + 1)
            fingerprint = tid * 3 + 1

            X_ws = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity())
            export_and_reduce_contact_centered(
                shape_a=0,
                shape_b=1,
                position=wp.vec3(x, 0.0, z),
                normal=wp.vec3(0.0, 1.0, 0.0),
                depth=depth,
                fingerprint=fingerprint,
                centered_position=wp.vec3(x, 0.0, z),
                X_ws_voxel_shape=X_ws,
                aabb_lower_voxel=wp.vec3(-10.0, -5.0, -10.0),
                aabb_upper_voxel=wp.vec3(10.0, 5.0, 10.0),
                voxel_res=wp.vec3i(4, 4, 4),
                reducer_data=reducer_data,
            )

        wp.launch(store_contacts_det_kernel, dim=100, inputs=[reducer_data], device=device)

        # Extract winning contacts by geometric content (not by contact ID)
        test.assertEqual(get_unresolved_slot_count(reducer), 0, "every slot's winner is buffered")
        pd_np = reducer.position_depth.numpy()
        fp_np = reducer.contact_fingerprints.numpy()

        contact_set = set()
        for contact_id in get_winning_contacts(reducer):
            pd = pd_np[contact_id]
            fp = int(fp_np[contact_id])
            # Round to avoid floating-point noise from storage
            key = (
                round(float(pd[0]), 5),
                round(float(pd[1]), 5),
                round(float(pd[2]), 5),
                round(float(pd[3]), 5),
                fp,
            )
            contact_set.add(key)

        all_contact_sets.append(contact_set)

    # All runs should produce identical geometric contact sets
    for run_idx in range(1, num_runs):
        test.assertEqual(
            all_contact_sets[0],
            all_contact_sets[run_idx],
            f"Run 0 and run {run_idx} produced different winning contacts",
        )


@wp.kernel
def _closing_speeds_kernel(
    point_a: wp.vec3,
    point_b: wp.vec3,
    normal: wp.vec3,
    shape_transform: wp.array[wp.transform],
    shape_linear_velocity: wp.array[wp.vec3],
    shape_angular_velocity: wp.array[wp.vec3],
    out: wp.array[wp.vec2],
):
    out[0] = compute_contact_closing_speeds(
        0, 1, point_a, point_b, normal, shape_transform, shape_linear_velocity, shape_angular_velocity
    )


def test_closing_speeds_reach_and_own_rate(test, device):
    """The reach sums each point's approach; the gap's own rate is the points' relative velocity along the normal.

    Two boxes falling together close no gap (own rate zero) but either may be stopped mid-window (reach the leading
    one's speed); a box falling onto a static plane closes its gap at its speed by both; receding points close nothing.
    """
    transforms = wp.array([wp.transform_identity(), wp.transform_identity()], dtype=wp.transform, device=device)
    normal = wp.vec3(0.0, 0.0, 1.0)  # from shape 0 (below) to shape 1 (above)
    point = wp.vec3(0.0, 0.0, 0.0)
    cases = (
        ("falling together", (0.0, 0.0, -2.0), (0.0, 0.0, -2.0), (2.0, 0.0)),
        ("falling onto a static plane", (0.0, 0.0, 0.0), (0.0, 0.0, -2.0), (2.0, 2.0)),
        ("lifting off", (0.0, 0.0, 0.0), (0.0, 0.0, 2.0), (0.0, 0.0)),
        ("both closing", (0.0, 0.0, 1.0), (0.0, 0.0, -2.0), (3.0, 3.0)),
    )
    for label, v_a, v_b, expected in cases:
        linear = wp.array([wp.vec3(*v_a), wp.vec3(*v_b)], dtype=wp.vec3, device=device)
        angular = wp.zeros(2, dtype=wp.vec3, device=device)
        out = wp.zeros(1, dtype=wp.vec2, device=device)
        wp.launch(
            _closing_speeds_kernel,
            dim=1,
            inputs=[point, point, normal, transforms, linear, angular],
            outputs=[out],
            device=device,
        )
        np.testing.assert_allclose(out.numpy()[0], expected, atol=1.0e-6, err_msg=label)


def test_shared_rigid_motion_keeps_the_rest_contacts(test, device):
    """A pair moving as one rigid body closes no gap, so its predicted pass keeps the contacts it keeps at rest.

    Two mesh boxes share one twist: they pivot together about the edge where the upper one dips 0.5 mm into the lower,
    so its far edge, lifted about 3 mm, descends at 4 m/s. That edge is admitted by its reach (either box may be stopped
    mid-window), but its gap does not close: it must not outrank the touching edge's contacts or add any of its own.
    The touching edge lies flat along its length, so where several of its points tie, either pass may keep one more
    of them beside the corners: the moving pass keeps every contact of the rest pass, and adds none away from the
    touching edge.
    """

    def contact_points(moving):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        cfg = builder.ShapeConfig(margin=0.001, gap=0.002)
        box = newton.Mesh.create_box(0.1, 0.1, 0.02, duplicate_vertices=False)
        tilt = 0.0175
        lower = builder.add_body(xform=wp.transform_identity())
        builder.add_shape_mesh(lower, xform=wp.transform((0.0, 0.0, -0.02), wp.quat_identity()), mesh=box, cfg=cfg)
        upper = builder.add_body(xform=wp.transform_identity())
        centre = wp.vec3(0.0, 0.0, 0.02 - 0.0005 + 0.1 * float(np.sin(tilt)))
        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -tilt)
        builder.add_shape_mesh(upper, xform=wp.transform(centre, rotation), mesh=box, cfg=cfg)
        for body in (lower, upper):
            # Both bodies' origins and centres of mass at the world origin: one twist is one rigid motion.
            builder.body_com[body] = wp.vec3(0.0, 0.0, 0.0)
            if moving:
                builder.body_qd[body] = (0.0, 0.0, -2.0, 0.0, 20.0, 0.0)  # about y through (-0.1, 0, 0)
        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(
            model, broad_phase="nxn", reduce_contacts=True, speculative_contact_gap_max=0.25, max_triangle_pairs=16384
        )
        contacts = pipeline.contacts()
        pipeline.collide(model.state(), contacts, dt=0.02)
        count = int(contacts.rigid_contact_count.numpy()[0])
        return sorted(map(tuple, np.round(contacts.rigid_contact_point0.numpy()[:count] * 1.0e4).astype(int).tolist()))

    rest = contact_points(False)
    test.assertGreaterEqual(len(rest), 3, "the touching edge keeps no footprint; the probe is vacuous")
    moving = contact_points(True)
    test.assertLessEqual(set(rest), set(moving), "the far edge outranked a contact of the touching edge")
    test.assertEqual([p for p in moving if p[0] > -990], [p for p in rest if p[0] > -990], "the far edge added contacts")


# =============================================================================
# Test registration
# =============================================================================

devices = get_test_devices()

# Register tests for all devices (CPU and CUDA)
add_function_test(TestGlobalContactReducer, "test_basic_contact_storage", test_basic_contact_storage, devices=devices)
add_function_test(
    TestGlobalContactReducer,
    "test_closing_speeds_reach_and_own_rate",
    test_closing_speeds_reach_and_own_rate,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_shared_rigid_motion_keeps_the_rest_contacts",
    test_shared_rigid_motion_keeps_the_rest_contacts,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer, "test_multiple_contacts_same_pair", test_multiple_contacts_same_pair, devices=devices
)
add_function_test(TestGlobalContactReducer, "test_different_shape_pairs", test_different_shape_pairs, devices=devices)
add_function_test(TestGlobalContactReducer, "test_clear", test_clear, devices=devices)
add_function_test(TestGlobalContactReducer, "test_stress_many_contacts", test_stress_many_contacts, devices=devices)
add_function_test(TestGlobalContactReducer, "test_clear_active", test_clear_active, devices=devices)
add_function_test(TestGlobalContactReducer, "test_clear_active_coalesced", test_clear_active_coalesced, devices=devices)
add_function_test(
    TestGlobalContactReducer,
    "test_export_reduced_contacts_kernel",
    test_export_reduced_contacts_kernel,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_basic_storage_and_reduction",
    test_centered_basic_storage_and_reduction,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_two_spatial_depths_prefers_inner_then_outer",
    test_centered_two_spatial_depths_prefers_inner_then_outer,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_two_spatial_depths_full_buffer_exports_nothing",
    test_centered_two_spatial_depths_full_buffer_exports_nothing,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_two_spatial_depths_voxel_only_claim",
    test_centered_two_spatial_depths_voxel_only_claim,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_two_spatial_depths_closing_far_side_keeps_its_extremes",
    test_centered_two_spatial_depths_closing_far_side_keeps_its_extremes,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_different_pairs_independent",
    test_centered_different_pairs_independent,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_deepest_wins_max_depth_slot",
    test_centered_deepest_wins_max_depth_slot,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_pre_pruning_reduces_buffer_usage",
    test_centered_pre_pruning_reduces_buffer_usage,
    devices=devices,
)
add_function_test(
    TestGlobalContactReducer,
    "test_centered_pre_prune_probes_read_their_own_rows",
    test_centered_pre_prune_probes_read_their_own_rows,
    devices=devices,
)
add_function_test(TestKeyConstruction, "test_key_uniqueness", test_key_uniqueness, devices=devices)
add_function_test(
    TestKeyConstruction,
    "test_oct_encode_decode_roundtrip",
    test_oct_encode_decode_roundtrip,
    devices=devices,
)
add_function_test(
    TestFloatFlipPrecision,
    "test_contact_key_keeps_full_precision",
    test_contact_key_keeps_full_precision,
    devices=devices,
)
add_function_test(
    TestFloatFlipPrecision,
    "test_float_flip_exact_inverse",
    test_float_flip_exact_inverse,
    devices=devices,
)

# make_contact_sort_key tests
add_function_test(
    TestMakeContactSortKey,
    "test_sort_key_shape_index_bits",
    test_sort_key_shape_index_bits,
    devices=devices,
)
add_function_test(TestMakeContactSortKey, "test_sort_key_bit_layout", test_sort_key_bit_layout, devices=devices)
add_function_test(
    TestMakeContactSortKey,
    "test_compact_sort_key_bit_layout",
    test_compact_sort_key_bit_layout,
    devices=devices,
)
add_function_test(
    TestMakeContactSortKey, "test_sort_key_overflow_masking", test_sort_key_overflow_masking, devices=devices
)

# Reduction slot rule tests
add_function_test(TestReductionSlots, "test_slot_higher_score_wins", test_slot_higher_score_wins, devices=devices)
add_function_test(
    TestReductionSlots, "test_slot_fingerprint_breaks_tie", test_slot_fingerprint_breaks_tie, devices=devices
)
add_function_test(
    TestReductionSlots,
    "test_slot_resolve_names_the_winner",
    test_slot_resolve_names_the_winner,
    devices=devices,
)
add_function_test(TestReductionSlots, "test_slot_open_probe", test_slot_open_probe, devices=devices)
add_function_test(
    TestReductionSlots,
    "test_tied_candidates_order_independent",
    test_tied_candidates_order_independent,
    devices=devices,
)

# End-to-end deterministic test
add_function_test(
    TestDeterministicEndToEnd,
    "test_deterministic_identical_across_runs",
    test_deterministic_identical_across_runs,
    devices=devices,
)


if __name__ == "__main__":
    wp.init()
    unittest.main(verbosity=2)
