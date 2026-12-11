# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""World storage tables over Warp virtual memory: layout, readiness, withdrawal, resize, transfers and graphs."""

import gc
import unittest

import numpy as np
import warp as wp
import warp.experimental.virtual_memory as vm

from newton._src.sim.world_storage import Table, TableField, TableTransfer, validate_captured_memory
from newton.tests.unittest_utils import add_function_test, get_selected_cuda_test_devices


@wp.kernel
def advance(ready: wp.array[wp.int32], position: wp.array2d[wp.vec3], mass: wp.array[float]):
    row, point = wp.tid()
    if row < ready[0]:
        position[row, point] = position[row, point] + wp.vec3(mass[row], 0.0, 0.0)


def make_table(device, pool, ready_rows, capacity=1 << 18, protected=None):
    layout = [
        TableField("position", wp.vec3, shape=(4,)),
        TableField("flag", wp.int8),
        TableField("mass", wp.float32, packed=False),
    ]
    return Table(capacity, layout, device=device, pool=pool, ready_rows=ready_rows, protected=protected)


def test_layout(test, device):
    """Packed fields share 16-byte aligned rows, dense fields get their own arrays, fixed tables are fully ready."""
    table = make_table(device, vm.PagePool(device), ready_rows=0)
    position, flag, mass = (table.arrays[name] for name in ("position", "flag", "mass"))
    test.assertEqual(table.row_stride_bytes % 16, 0)
    test.assertEqual(position.strides[0], table.row_stride_bytes)
    test.assertEqual(flag.ptr - position.ptr, 48)
    test.assertEqual(mass.strides, (4,))
    test.assertEqual(position.shape, (table.capacity, 4))
    test.assertEqual(table.ready_rows, 0)
    test.assertEqual(int(table.ready.numpy()[0]), 0)
    fixed = make_table(device, None, ready_rows=None, capacity=8)
    test.assertFalse(fixed.is_virtual)
    test.assertEqual(fixed.ready_rows, 8)
    fixed.arrays["position"].fill_(wp.vec3(1.0))
    np.testing.assert_allclose(fixed.arrays["position"].numpy(), 1.0)


def test_map_publish_withdraw_reclaim(test, device):
    """Readiness rises in stream order, falls after named readers, and reclaimed pages return to the pool."""
    pool = vm.PagePool(device)
    table = make_table(device, pool, ready_rows=0)
    mapped = table.map(100000)
    test.assertGreaterEqual(mapped, 100000)
    test.assertEqual(table.ready_rows, 0)
    with test.assertRaises(ValueError):
        table.publish(mapped + 1)
    table.publish(100000)
    test.assertEqual(int(table.ready.numpy()[0]), 100000)
    with test.assertRaises(ValueError):
        table.publish(5)

    reader = wp.Stream(device)
    retirement = table.withdraw(100, streams=[reader, wp.get_stream(device)])
    test.assertIs(table.retirement, retirement)
    with test.assertRaises(RuntimeError):
        table.map(200000)
    wp.synchronize_device(device)
    spares = pool.spare_bytes
    test.assertTrue(retirement.reclaim())
    test.assertIsNone(table.retirement)
    test.assertEqual(int(retirement.status.numpy()[0]), 0)
    test.assertEqual(table.ready_rows, 100)
    test.assertEqual(int(table.ready.numpy()[0]), 100)
    test.assertGreater(pool.spare_bytes, spares)
    test.assertLess(table.mapped_rows, mapped)

    # Addresses unmapped by a reclaimed withdrawal can be mapped again without waiting for readers.
    test.assertGreaterEqual(table.map(100000), 100000)
    table.publish(100000)
    test.assertEqual(table.ready_rows, 100000)


def test_withdraw_checked_on_device(test, device):
    """The device rejects withdrawals below the protected count or behind a failed prerequisite."""
    protected = wp.array([50], dtype=wp.int32, device=device)
    table = make_table(device, vm.PagePool(device), ready_rows=1000, protected=protected)
    ready = table.ready_rows
    retirement = table.withdraw(10, streams=[wp.get_stream(device)])
    wp.synchronize_device(device)
    test.assertEqual(int(retirement.status.numpy()[0]), 2)
    with test.assertRaises(RuntimeError):
        retirement.reclaim()
    test.assertEqual(table.ready_rows, ready)
    test.assertEqual(int(table.ready.numpy()[0]), ready)

    rejected = wp.ones(1, dtype=wp.int32, device=device)
    retirement = table.withdraw(60, streams=[wp.get_stream(device)], prerequisite=rejected)
    wp.synchronize_device(device)
    test.assertEqual(int(retirement.status.numpy()[0]), 1)
    with test.assertRaises(RuntimeError):
        retirement.cancel()
    test.assertEqual(int(table.ready.numpy()[0]), ready)


def test_cancel_keeps_pages(test, device):
    """Cancelling keeps the lower readiness and every mapping."""
    table = make_table(device, vm.PagePool(device), ready_rows=5000)
    mapped = table.mapped_rows
    retirement = table.withdraw(10, streams=[wp.get_stream(device)])
    wp.synchronize_device(device)
    test.assertTrue(retirement.cancel())
    test.assertEqual(table.ready_rows, 10)
    test.assertEqual(table.mapped_rows, mapped)
    table.publish(mapped)


def test_resize(test, device):
    """A joined resize shrinks and grows in one call and never withdraws protected rows."""
    protected = wp.array([7], dtype=wp.int32, device=device)
    pool = vm.PagePool(device)
    table = make_table(device, pool, ready_rows=200000, protected=protected)
    stream = wp.get_stream(device)
    table.resize(100, streams=[stream])
    test.assertGreaterEqual(table.ready_rows, 100)
    test.assertLess(table.ready_rows, 200000)
    with test.assertRaises(RuntimeError):
        table.resize(3, streams=[stream])
    table.resize(250000, streams=[stream], protected_rows=7)
    test.assertGreaterEqual(table.ready_rows, 250000)
    test.assertEqual(int(table.ready.numpy()[0]), table.ready_rows)


def test_graph_replays_across_resizes(test, device):
    """One graph bounded by the ready count keeps replaying while rows grow, shrink and regrow."""
    table = make_table(device, vm.PagePool(device), ready_rows=0)
    position, mass = table.arrays["position"], table.arrays["mass"]
    addresses = (position.ptr, mass.ptr)
    rows = table.map(1000)
    position[:rows].fill_(wp.vec3(0.0))
    mass[:rows].fill_(1.0)
    table.publish(rows)
    wp.load_module(device=device)
    with wp.ScopedCapture(device) as capture:
        wp.launch(advance, dim=(table.capacity, 4), inputs=[table.ready, position, mass], device=device)
    graph = capture.graph.retain(table)

    wp.capture_launch(graph)
    grown = table.map(3 * rows)
    position[rows:grown].fill_(wp.vec3(0.0))
    mass[rows:grown].fill_(2.0)
    table.publish(grown)
    wp.capture_launch(graph)
    result = position[:grown].numpy()[:, 0, 0]
    np.testing.assert_allclose(result[:rows], 2.0)
    np.testing.assert_allclose(result[rows:], 2.0)

    retirement = table.withdraw(rows, streams=[wp.get_stream(device)])
    wp.capture_launch(graph)
    wp.synchronize_device(device)
    test.assertTrue(retirement.reclaim())
    wp.capture_launch(graph)
    np.testing.assert_allclose(position[:rows].numpy()[:, 0, 0], 4.0)
    test.assertEqual((position.ptr, mass.ptr), addresses)

    with test.assertRaises(RuntimeError):
        table.close(streams=[wp.get_stream(device)])
    del graph, capture
    gc.collect()
    # Live arrays keep their pages mapped: close withdraws readiness, then releases once they are dropped.
    with test.assertRaises(RuntimeError):
        table.close(streams=[wp.get_stream(device)])
    test.assertTrue(table.closed)
    del position, mass
    gc.collect()
    table.close(streams=[wp.get_stream(device)])
    test.assertEqual(table.memory_report()["reserved_bytes"], 0)


def test_transfer_statuses(test, device):
    """Row transfers validate every pair on the device before writing anything."""
    pool = vm.PagePool(device)
    source = make_table(device, None, ready_rows=None, capacity=4)
    destination = make_table(device, pool, ready_rows=8)
    source.arrays["mass"].assign(np.arange(4, dtype=np.float32) + 1.0)
    source.arrays["position"].fill_(wp.vec3(3.0))
    transfer = TableTransfer(source, destination, ["position", "mass"])
    within = TableTransfer(destination, destination, ["mass"])
    destination.arrays["mass"][:8].zero_()

    def run(plan, src, dst, count):
        plan.copy(
            wp.array(src, dtype=wp.int32, device=device),
            wp.array(dst, dtype=wp.int32, device=device),
            wp.array([count], dtype=wp.int32, device=device),
        )
        return int(plan.status.numpy()[0])

    test.assertEqual(run(transfer, [0, 3], [5, 1], 2), 0)
    mass = destination.arrays["mass"][:8].numpy()
    test.assertEqual((mass[5], mass[1]), (1.0, 4.0))
    np.testing.assert_allclose(destination.arrays["position"][5].numpy(), 3.0)
    test.assertEqual(run(transfer, [0], [2], 2), 1)
    test.assertEqual(run(transfer, [0, 9], [2, 3], 2), 2)
    test.assertEqual(run(transfer, [0, 1], [2, 2], 2), 3)
    test.assertEqual(run(within, [1, 2], [2, 3], 2), 4)
    np.testing.assert_allclose(destination.arrays["mass"][:8].numpy(), mass)
    transfer.close()
    within.close()


def test_validate_captured_memory(test, device):
    """Captured fills over virtual rows need a count bound to the table; fixed extents invalidate the graph."""
    table = make_table(device, vm.PagePool(device), ready_rows=100)
    mass = table.arrays["mass"]
    rows = wp.CountParameter(table.capacity)
    with wp.ScopedCapture(device, record_launches=True, record_memory_operations=True) as capture:
        wp.capture_update_counts((rows,), (table.ready,))
        mass.fill_(1.0, extent=(rows,))
    graph = capture.graph
    validate_captured_memory(
        graph, wp.capture_get_memory_operations(graph), tables=[table], count_sources=[(rows, table.ready)]
    )
    wp.capture_launch(graph)
    np.testing.assert_allclose(mass[:100].numpy(), 1.0)

    with wp.ScopedCapture(device, record_launches=True, record_memory_operations=True) as capture:
        mass.fill_(2.0, extent=(50,))
    graph = capture.graph
    with test.assertRaises(ValueError):
        validate_captured_memory(graph, wp.capture_get_memory_operations(graph), tables=[table])
    with test.assertRaises(RuntimeError):
        wp.capture_launch(graph)


class TestWorldStorage(unittest.TestCase):
    pass


devices = [d for d in get_selected_cuda_test_devices() if wp.get_device(d).is_virtual_memory_supported]

for name, function in (
    ("test_layout", test_layout),
    ("test_map_publish_withdraw_reclaim", test_map_publish_withdraw_reclaim),
    ("test_withdraw_checked_on_device", test_withdraw_checked_on_device),
    ("test_cancel_keeps_pages", test_cancel_keeps_pages),
    ("test_resize", test_resize),
    ("test_graph_replays_across_resizes", test_graph_replays_across_resizes),
    ("test_transfer_statuses", test_transfer_statuses),
    ("test_validate_captured_memory", test_validate_captured_memory),
):
    add_function_test(TestWorldStorage, name, function, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
