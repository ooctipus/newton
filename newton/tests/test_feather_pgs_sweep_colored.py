# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The colored mapping of FeatherPGS's matrix-free sweep (:mod:`.sweep_units`, ``GeneralSweep(levels=LevelLaw(EXACT))``).

A world's contacts become units (a normal row and its friction pair) and each unit's color is its level in row
order (one past the latest color of an earlier unit on its bodies), so no two units of a color share a body and
units that share one keep their row order. The unit builder gives the colored mapping the worlds its rule picks
(``sweep_units.COLORED_RULE``); the tests relax the rule to one unit so every world with contacts takes it. They
check

- the unit builder against a host reference of the same rules (units, row-order levels, the slot records), that a
  color never shares a body or a patch, that the colors keep the row order, that a world past its slot's share keeps
  its units in the pool, and that a world past the pool's end keeps the one-warp mapping and sets the capacity status;
- that a world's result repeats bitwise and that the warp's worlds and the colored worlds split the batch;
- the physics: the colored mapping is the reference's row-order Gauss-Seidel sweep, so it meets the conformance
  gate's laws and its distance to the converged reference on a tray carrying a grid of boxes (a hub body) and on
  the gate's box stack.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import unittest
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.core.memory import Place, Staging
from newton._src.solvers.feather_pgs import kernel_template, sweep_plan, sweep_routes, sweep_units
from newton._src.solvers.feather_pgs.device_preludes import SHARED_STORAGE, cuda_native, lane_group
from newton._src.solvers.feather_pgs.row_laws import ROW_CONTACT, ROW_FRICTION, ROW_TORSION
from newton._src.solvers.feather_pgs.row_metadata import (
    HEADER_WORDS,
    fixed_words,
    record_layout,
    record_views,
)
from newton._src.solvers.feather_pgs.row_records import line_size
from newton._src.solvers.feather_pgs.rows import RowLaws
from newton.solvers import SolverFeatherPGS
from newton.tests import feather_pgs_scenes as scenes
from newton.tests import test_feather_pgs_conformance as conf
from newton.tests.feather_pgs_law_harness import row_lines
from newton.tests.test_feather_pgs_sweep_levels import levels


def tray(*, mu: float = 0.6, grid: int = 3, layers: int = 2) -> scenes.Scene:
    """A 2 kg tray on the ground under ``grid x grid`` columns of 0.1 m, 0.2 kg boxes, ``layers`` high.

    The tray carries every column, so its units outnumber any box's several times over: it takes a color per unit.
    """

    def build(device):
        builder = scenes._builder()
        builder.add_ground_plane(cfg=scenes._cfg(mu=mu))
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0255), wp.quat_identity()),
            mass=2.0,
            inertia=scenes._box_inertia(2.0, 0.25, 0.25, 0.025),
        )
        builder.add_shape_box(body, hx=0.25, hy=0.25, hz=0.025, cfg=scenes._cfg(mu=mu, density=0.0))
        for layer in range(layers):
            for i in range(grid):
                for j in range(grid):
                    position = ((i - 1) * 0.15, (j - 1) * 0.15, 0.1015 + 0.101 * layer)
                    scenes._free_box(builder, position, half=0.05, mass=0.2, mu=mu)
        return scenes._finalize(builder, device)

    return scenes.Scene("tray", build, dt=1.0 / 240.0, steps=60, params={"mu": [mu]}, passive=True)


@contextlib.contextmanager
def colored(units: int = 1, solvers: list | None = None, parallelism: float = 0.0):
    """Every solver built inside gives the colored mapping the worlds of at least ``units`` contact units and
    ``parallelism`` units per color."""
    original = SolverFeatherPGS.__init__

    @functools.wraps(original)  # the solver checks its options against its constructor's signature
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if solvers is not None:
            solvers.append(self)

    rule = sweep_units.ColoredRule(min_units=units, parallelism=parallelism)
    with mock.patch.object(sweep_units, "COLORED_RULE", rule), mock.patch.object(SolverFeatherPGS, "__init__", init):
        yield


_ROUTE = conf.REFERENCE_CUDA.but("mf_colored")
"""The gate's reference route (the plain matrix-free sweep owns every world), its free-body rows then colored."""


def _signed(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def reference_units(meta, count: int, end: int) -> dict:
    """The unit builder's rules on the host for one world: units, row-order levels and the slot records by color."""
    m = min(count, meta.shape[0])
    end = min(end, m)
    packed = [int(word) for word in meta[:, 3]]
    kind = [word & 0xFFFF for word in packed]
    parent = [_signed(word >> 16, 16) for word in packed]
    units = []
    for row in range(end):
        if kind[row] != ROW_CONTACT:
            continue
        rows = 1
        # Its friction pair, then its spin row where it has one.
        while row + rows < end and rows < 4:
            r = row + rows
            want = ROW_FRICTION if rows < 3 else ROW_TORSION
            if kind[r] != want or parent[r] != row:
                break
            rows += 1
        word = int(meta[row, 0])
        units.append((row, rows, _signed(word >> 16, 16), _signed(word, 16)))
    # A unit's color is its level over its bodies (the level builder's rule).
    colors = levels([tuple(dof for dof in {a, b} if dof >= 0) for _, _, a, b in units])
    count = int(colors.max(initial=-1)) + 1
    sizes = np.bincount(np.asarray(colors, dtype=np.int64), minlength=count)
    order = sorted(range(len(units)), key=lambda unit: (colors[unit], unit))
    # Each unit's turn: the colors of the latest earlier unit on its first and its second body (-1 for none).
    last, after = {}, []
    for (_, _, a, b), color in zip(units, colors, strict=True):
        after.append((last.get(a, -1) if a >= 0 else -1, last.get(b, -1) if b >= 0 and b != a else -1))
        for dof in (dof for dof in {a, b} if dof >= 0):
            last[dof] = int(color)
    return {
        "unit_count": len(units),
        "unit_color": np.asarray(colors, dtype=np.int64),
        "color_count": count,
        "color_offset": np.concatenate([[0], np.cumsum(sizes)]),
        "color_slot": np.asarray([units[unit] for unit in order], dtype=np.int64).reshape(-1, 4),
        "color_after": np.asarray([after[unit] for unit in order], dtype=np.int64).reshape(-1, 2),
    }


def _cuda():
    return wp.get_device("cuda:0") if wp.is_cuda_available() else None


class TestCapableWorlds(unittest.TestCase):
    """The worlds that hold colored storage, from the model at construction."""

    def test_a_world_needs_the_rule_s_free_bodies_and_rows(self):
        """Give storage to the worlds of at least the rule's units per color in free bodies, in world order."""
        rule = sweep_units.ColoredRule(min_units=64, parallelism=4.0)
        free = np.array([1, 4, 0, 520, 3])
        np.testing.assert_array_equal(sweep_units.capable_worlds(free, 512, rule), [1, 3])
        self.assertEqual(sweep_units.capable_worlds(free, 63, rule).size, 0)
        self.assertEqual(sweep_units.capable_worlds(np.ones(16384), 512, rule).size, 0)
        # A world of one free body runs one unit a color whatever the rule: it never takes the colored mapping.
        anything = sweep_units.ColoredRule(min_units=1, parallelism=0.0)
        np.testing.assert_array_equal(sweep_units.capable_worlds(free, 512, anything), [1, 3, 4])

    def test_waves_of_worlds_scale_the_units_per_color(self):
        """Colored worlds past the device's blocks at once run in waves: each wave multiplies the units per color a
        world needs, in the builder's condition and in the free bodies a capable world needs."""
        rule = sweep_units.ColoredRule(min_units=32, parallelism=1.75)
        self.assertEqual(rule.at_scale(64, 188), rule)
        self.assertEqual(rule.at_scale(188, 188).waves, 1)
        self.assertEqual(rule.at_scale(189, 188).units_per_color, 3.5)
        scaled = rule.at_scale(1024, 188)
        self.assertEqual((scaled.waves, scaled.units_per_color), (6, 10.5))
        self.assertIn("10.5f * (float)(c)", scaled.condition("(u)", "(c)"))
        self.assertNotEqual(scaled.name, rule.name)
        # A 10-box pyramid holds no storage at that scale; a 36-box one still does.
        np.testing.assert_array_equal(sweep_units.capable_worlds(np.array([10, 36]), 512, scaled), [1])


class TestStageSlots(unittest.TestCase):
    """The slot staging (:func:`.sweep_units.stage_slots`) reads only what its units' rows hold, on every device."""

    WORLDS, ROWS = 2, 8

    @staticmethod
    def units(torsion: bool) -> tuple:
        """Each world's units as (first row, rows): contacts with their friction pair (and spin row under contact
        ``torsion``) and contacts without one."""
        full = 4 if torsion else 3
        return (((0, full), (full, 1)), ((0, 1), (1, full), (1 + full, 1)))

    def _stage(self, device, weights, weighted: bool, torsion: bool, keep: int = 0) -> tuple:
        """Stage :meth:`units` with the row weights ``weights``, into empty slots that keep (``keep``) nothing (0),
        their collision pass's fixed words (1), or those and their rows' entries on a substep that holds its rows (2):
        the staged units, their slot fields in the layout, and the rows' coefficients."""
        rng = np.random.default_rng(7)
        layout, units = sweep_units.slot_layout(torsion), self.units(torsion)
        # The free rows' records (row_metadata.pack_row_header): their kind and parent words.
        meta = np.zeros((self.WORLDS, self.ROWS, HEADER_WORDS), dtype=np.int64)
        records = np.zeros((self.WORLDS, max(len(world) for world in units), 4), dtype=np.int32)
        for world, world_units in enumerate(units):
            for p, (row, rows) in enumerate(world_units):
                records[world, p] = (row, rows, 2 * p, 2 * p + 1)
                # A normal row links no patch ring (0xFFFF); its friction pair's (and spin row's) parent is the normal.
                meta[world, row, 3] = ROW_CONTACT | (0xFFFF << 16)
                for r in range(row + 1, row + rows):
                    kind = ROW_TORSION if r == row + 3 else ROW_FRICTION
                    meta[world, r, 3] = kind | (row << 16)
        meta = meta.astype(np.uint32).view(np.int32).reshape(self.WORLDS, HEADER_WORDS * self.ROWS)
        mu = rng.uniform(0.1, 1.0, (self.WORLDS, self.ROWS)).astype(np.float32)
        # The pool: each world's entries (its units and one more) from its slot's first entry, a world's place after
        # the other's; its block holds its fields field-major over its entries; the launch's one thread a world
        # strides its units.
        need = np.array([len(world) + 1 for world in units])
        firsts = np.concatenate([[0], np.cumsum(need)[:-1]])
        pool = int(need.sum())
        slot_data = wp.zeros(layout.fields * pool, dtype=float, device=device)
        slot_words = wp.zeros(layout.words * pool, dtype=wp.int32, device=device)
        color_slots = np.zeros((pool, 4), dtype=np.int32)
        for world, first in enumerate(firsts):
            color_slots[first : first + len(units[world])] = records[world, : len(units[world])]
        wp.launch(
            sweep_units.stage_slots(weighted),
            dim=(self.WORLDS, 1),
            inputs=[
                row_lines(device),
                # Every world in the colored bucket, each in the slot of its index.
                wp.array([self.WORLDS], dtype=int, device=device),
                wp.array(np.arange(self.WORLDS), dtype=int, device=device),
                wp.array(np.arange(self.WORLDS), dtype=wp.int32, device=device),
                wp.array(firsts, dtype=wp.int32, device=device),
                wp.array(need, dtype=wp.int32, device=device),
                wp.array([len(world) for world in units], dtype=wp.int32, device=device),
                wp.array(color_slots, dtype=wp.int32, device=device),
                wp.array(meta, dtype=wp.int32, device=device),
                0,
                wp.array(rng.standard_normal((self.WORLDS, self.ROWS, 12)), dtype=float, device=device),
                wp.array(mu, dtype=float, device=device),
                weights,
                wp.zeros(self.WORLDS, dtype=wp.int32, device=device),
                layout.rows,
                layout.fields,
                layout.words,
                1,
                int(keep == 2),
                wp.ones(self.WORLDS, dtype=int, device=device),
            ],
            outputs=[
                # Whether each slot was staged at an earlier step of its collision pass, at the last step, at this one.
                wp.array(
                    np.outer((int(keep > 0), int(keep == 2), 0), np.ones(self.WORLDS)).astype(np.int32),
                    dtype=wp.int32,
                    device=device,
                ),
                slot_data,
                slot_words,
            ],
            device=device,
        )
        staged = [
            (world, p, row, rows)
            for world, world_units in enumerate(units)
            for p, (row, rows) in enumerate(world_units)
        ]
        # By world, field and unit, as the assertions read them.
        flat, width = slot_data.numpy(), records.shape[1]
        data = np.zeros((self.WORLDS, layout.fields, width), dtype=np.float32)
        for world, first in enumerate(firsts):
            block = flat[layout.fields * first : layout.fields * (first + need[world])].reshape(
                layout.fields, need[world]
            )
            data[world, :, : len(units[world])] = block[:, : len(units[world])]
        return staged, data, layout, mu

    def test_unweighted_rows_never_index_the_weights(self):
        """An unweighted row law binds a one-element stand-in for the row weights, as the solver does. It sits at the
        start of a buffer whose every other element is NaN, so a read of any other row's weight stages NaN; every
        unit stages the weight 1, its friction pair's coefficient and its spin row's, a unit without them 0. A weighted
        law stages each normal row's weight."""
        for device in ("cpu", *(("cuda:0",) if wp.is_cuda_available() else ())):
            for torsion in (False, True):
                with self.subTest(device=device, torsion=torsion):
                    guard = np.full((self.WORLDS, self.ROWS), np.nan, dtype=np.float32)
                    guard[0, 0] = 1.0
                    stand_in = wp.array(guard, dtype=float, device=device)[:1, :1]
                    staged, data, layout, row_mu = self._stage(device, stand_in, False, torsion)
                    for world, p, row, rows in staged:
                        self.assertEqual(
                            data[world, layout.weight, p], 1.0, f"world {world} unit {p}: stand-in indexed"
                        )
                        self.assertEqual(data[world, layout.mu, p], row_mu[world, row + 1] if rows >= 3 else 0.0)
                        if torsion:
                            self.assertEqual(
                                data[world, layout.spin_mu, p], row_mu[world, row + 3] if rows > 3 else 0.0
                            )
                    weights = np.random.default_rng(3).uniform(0.2, 0.9, (self.WORLDS, self.ROWS)).astype(np.float32)
                    staged, data, layout, _ = self._stage(
                        device, wp.array(weights, dtype=float, device=device), True, torsion
                    )
                    for world, p, row, _ in staged:
                        self.assertEqual(data[world, layout.weight, p], weights[world, row])

    def test_kept_slots_take_moving_words_alone(self):
        """A slot staged at an earlier step of its collision pass keeps the pass's fixed words and takes each row's
        moving words alone: into empty slots, its rows' entries as a full stage's and its weight where weighted, its
        coefficients and its unweighted weight not written. On a substep that holds its rows (a row life past 1)
        a slot staged at the last step keeps its rows' entries too."""
        for device in ("cpu", *(("cuda:0",) if wp.is_cuda_available() else ())):
            for torsion, weighted in ((False, False), (True, False), (False, True)):
                with self.subTest(device=device, torsion=torsion, weighted=weighted):
                    weights = np.random.default_rng(3).uniform(0.2, 0.9, (self.WORLDS, self.ROWS)).astype(np.float32)
                    weights = wp.array(weights, dtype=float, device=device)
                    staged, full, layout, _ = self._stage(device, weights, weighted, torsion)
                    _, kept, _, _ = self._stage(device, weights, weighted, torsion, keep=1)
                    _, held, _, _ = self._stage(device, weights, weighted, torsion, keep=2)
                    for world, p, _row, rows in staged:
                        for r in range(rows):
                            for k in range(12):
                                self.assertEqual(kept[world, r * 12 + k, p], full[world, r * 12 + k, p])
                                self.assertEqual(held[world, r * 12 + k, p], 0.0)
                        self.assertEqual(kept[world, layout.mu, p], 0.0)
                        self.assertEqual(held[world, layout.mu, p], 0.0)
                        self.assertEqual(
                            held[world, layout.weight, p], full[world, layout.weight, p] if weighted else 0.0
                        )
                        self.assertEqual(
                            kept[world, layout.weight, p], full[world, layout.weight, p] if weighted else 0.0
                        )


@functools.cache
def _latest_kernel(arch: int, threads: int = sweep_units.GROUP_WARPS * 32):
    """One block running the predecessor step (:func:`.sweep_units.latest`) over ``count`` items' sides, each item's
    latest earlier items on its two sides in ``prevs`` (-1 for none), from a zeroed table by side ``row``."""
    text, buffers = sweep_units.latest(threads)
    staging = Staging(buffers, threads=threads)
    body = f"""{staging.declarations()}
    const int tid = (int)threadIdx.x;
{text}
    LATEST(0, count, [&](const int k) {{ const wp::vec2i two = sides.data[k]; return make_int2(two[0], two[1]); }},
           row.data, -1, [&](const int k, const int2, const int prev_a, const int prev_b) {{
               prevs.data[k] = wp::vec2i(prev_a, prev_b);
           }});
#endif
"""
    return kernel_template.KernelTemplate(
        f"latest_step_{arch}_{threads}",
        (("sides", wp.array[wp.vec2i]), ("count", int), ("row", wp.array[int]), ("prevs", wp.array[wp.vec2i])),
        cuda_native(body, preludes=(lane_group(threads), SHARED_STORAGE)),
        kernel_template.items("block"),
        composed=True,
        stage=staging.dynamic_bytes(arch),
    ).kernel()


def latest_prevs(sides: np.ndarray, device) -> np.ndarray:
    """Each item's latest earlier items on its two sides (``sides``: an int pair an item, -1 for none) by the device's
    predecessor step (:func:`.sweep_units.latest`), one block over every item."""
    device = wp.get_device(device)
    threads = sweep_units.GROUP_WARPS * 32
    sides = np.ascontiguousarray(sides, dtype=np.int32).reshape(-1, 2)
    row = wp.zeros(int(sides.max(initial=0)) + 1, dtype=int, device=device)
    prevs = wp.full(len(sides), wp.vec2i(-7, -7), dtype=wp.vec2i, device=device)
    wp.launch_tiled(
        _latest_kernel(device.arch, threads),
        dim=[1],
        inputs=[wp.array(sides, dtype=wp.vec2i, device=device), len(sides), row, prevs],
        block_dim=threads,
        device=device,
    )
    return prevs.numpy()


def host_latest(sides: np.ndarray) -> np.ndarray:
    """The definition: each item's latest earlier item holding each of its sides (-1 for none, or for no side)."""
    latest, prevs = {}, []
    for a, b in np.asarray(sides).reshape(-1, 2).tolist():
        prevs.append([latest.get(a, -1) if a >= 0 else -1, latest.get(b, -1) if b >= 0 else -1])
        for side in (a, b):
            if side >= 0:
                latest[side] = len(prevs) - 1
    return np.asarray(prevs, dtype=np.int32).reshape(-1, 2)


class TestLatest(unittest.TestCase):
    def test_each_item_finds_its_sides_latest_earlier_item(self):
        # The predecessor step against its definition, on the sides of the scenes' shapes: distinct sides (a robot's
        # runs one after another, a few sharing a pallet: the warehouses), one crowded side (every item on a tray: the
        # coins), a few sides only (every slot's chain long), and items without a side or with one.
        if not wp.get_cuda_devices():
            self.skipTest("the predecessor step is CUDA's")
        rng = np.random.default_rng(7)
        trees = np.repeat(np.arange(1037), rng.integers(3, 9, 1037))[:6000] * 6
        pallets = np.where(rng.random(trees.size) < 0.2, 6 * (2000 + rng.integers(0, 64, trees.size)), -1)
        bodies = 6 * rng.integers(1, 2000, 3000)
        cases = {
            "distinct": np.stack([trees, pallets], axis=1),
            "crowded": np.stack([np.zeros_like(bodies), bodies], axis=1),
            "few": rng.integers(0, 16, (2000, 2)),
            "sparse": np.where(rng.random((2000, 2)) < 0.4, -1, rng.integers(0, 300, (2000, 2))),
            "short": np.array([[5, -1], [5, 3], [-1, -1], [3, 5]]),
        }
        for name, case in cases.items():
            sides = case.astype(np.int32)
            sides[:, 1] = np.where(sides[:, 1] == sides[:, 0], -1, sides[:, 1])
            for device in wp.get_cuda_devices():
                with self.subTest(device=str(device), case=name):
                    np.testing.assert_array_equal(latest_prevs(sides, device), host_latest(sides))


class TestColoredSweep(unittest.TestCase):
    device = _cuda()

    def setUp(self):
        if self.device is None:
            self.skipTest("No CUDA device")

    def _simulate(self, scene, law: str, solvers: list | None = None, units: int = 1, parallelism: float = 0.0):
        physics = conf._physics(scene, law, 32)
        with colored(units, solvers, parallelism):
            return conf.simulate(physics.scene, _ROUTE, self.device, options=physics.options(32))

    def _built(self, law: str = "patch") -> tuple:
        """The tray's solver after its last step, with its colored units and the packed rows they came from."""
        solvers = []
        self._simulate(tray(), law, solvers)
        solver = solvers[-1]
        self.assertIsNotNone(solver.sweep.colored_units, "the tray's worlds take the colored mapping")
        host = solver.sweep.colored_units.host()
        # The free bodies' records (row_metadata.pack_row_header).
        placement = solver.placement
        free = record_views(
            placement.row_record.numpy(),
            placement.row_moving.numpy(),
            placement.body_base.numpy(),
            placement.dense_record_words,
        )[1]
        # A world's records are its line's (a run's first line where its rows run in the arena).
        metas = np.stack([free[line][: placement.mf_max_constraints] for line in placement.dense_first.numpy()])
        return solver, host, metas

    def test_units_follow_the_host_rules(self):
        """Units, row-order levels and the slot records by color equal the host reference's."""
        solver, host, metas = self._built()
        counts, ends = solver.placement.mf_constraint_count.numpy(), solver.placement.mf_contact_rows_end.numpy()
        for world in range(solver.forest.world_count):
            want = reference_units(metas[world], int(counts[world]), int(ends[world]))
            first = int(host["slot_first"][int(host["world_slot"][world])])
            units = int(host["unit_count"][world])
            self.assertGreater(units, 0)
            self.assertEqual(units, want["unit_count"])
            # The world's entries of the pool: its units and its colors' offsets, one more.
            self.assertEqual(int(host["slot_need"][int(host["world_slot"][world])]), units + 1)
            np.testing.assert_array_equal(host["unit_color"][first : first + units], want["unit_color"])
            colors = int(host["color_count"][world])
            self.assertEqual(colors, want["color_count"])
            np.testing.assert_array_equal(host["color_offset"][first : first + colors + 1], want["color_offset"])
            np.testing.assert_array_equal(host["color_slot"][first : first + units], want["color_slot"])
            np.testing.assert_array_equal(host["color_after"][first : first + units], want["color_after"])
            # A unit's color is one past its bodies' latest earlier colors: its place's color.
            place_color = np.repeat(np.arange(colors), np.diff(want["color_offset"]))
            np.testing.assert_array_equal(host["color_after"][first : first + units].max(axis=1) + 1, place_color)
        # The slots take their entries in slot order, one after another.
        need = host["slot_need"]
        np.testing.assert_array_equal(host["slot_first"], np.concatenate([[0], np.cumsum(need)[:-1]]))
        stats = solver.sweep.colored_units.stats()
        self.assertEqual(len(stats), solver.forest.world_count)
        self.assertTrue(all(world["largest_color"] <= world["units"] for world in stats))
        self.assertFalse(solver.sweep.colored_units.capacity_status())

    def test_the_route_record_reports_the_storage(self):
        """The path selection records the colored kernel, its capable worlds and their storage's bytes."""
        solver, _, _ = self._built()
        record = solver.get_path_selection()["routes"]["sweep"]["mf_colored"]
        units = solver.sweep.colored_units
        self.assertEqual(record["capable_worlds"], solver.forest.world_count)
        self.assertEqual(record["waves"], 1, "the tray's worlds fit one wave on the device's SMs")
        self.assertEqual(record["storage_bytes"], units.nbytes)
        self.assertGreater(record["storage_bytes"], 0)
        # The pool is rows of a pool that follows the contact pool: an entry for every contact it holds now and one for
        # every slot (a unit is a contact's normal row), its fields at their reserved entries; the contact pool's
        # published rows are its own members' cover, not the units'.
        contacts = solver.placement.contact_pool
        mapped = units.host()
        self.assertGreaterEqual(mapped["unit_row"].shape[0], contacts.ready + units.slot_count)
        self.assertEqual(mapped["slot_data"].shape, (units.layout.fields, mapped["unit_row"].shape[0]))
        self.assertNotIn(units._unit_rows, contacts._live_members())
        self.assertEqual(units.slots["slot_data"].shape, (units.layout.fields, units.pool))
        self.assertGreaterEqual(units.pool, contacts.ready + units.slot_count)

    def test_a_color_never_shares_a_body_or_a_patch(self):
        """No two units of a color touch the same body, and a patch's contacts never share a color."""
        solver, host, metas = self._built()
        parents = metas[:, :, 3] >> 16
        for world in range(solver.forest.world_count):
            first = int(host["slot_first"][int(host["world_slot"][world])])
            offsets = host["color_offset"][first:]
            for color in range(int(host["color_count"][world])):
                records = host["color_slot"][first + offsets[color] : first + offsets[color + 1]]
                bodies = [dof for record in records for dof in set(record[2:]) if dof >= 0]
                self.assertEqual(len(bodies), len(set(bodies)), f"color {color} shares a body")
                rows = {int(record[0]) for record in records}
                for row in rows:
                    ring, hop = int(parents[world, row]), 0
                    while ring >= 0 and ring != row and hop < 64:
                        self.assertNotIn(ring, rows, f"color {color} holds two contacts of one patch")
                        ring, hop = int(parents[world, ring]), hop + 1

    def test_colors_keep_the_row_order(self):
        """Units that share a body run in row order: the earlier one takes the lower color."""
        solver, host, _ = self._built()
        for world in range(solver.forest.world_count):
            first, last = int(host["slot_first"][int(host["world_slot"][world])]), {}
            for unit in range(int(host["unit_count"][world])):
                color = int(host["unit_color"][first + unit])
                dofs = int(host["unit_dofs"][first + unit])
                for dof in {dofs >> 32, _signed(dofs, 32)}:
                    if dof < 0:
                        continue
                    if dof in last:
                        self.assertGreater(color, last[dof], f"unit {unit} on body {dof}")
                    last[dof] = color

    def test_a_world_past_the_pool_keeps_the_warp(self):
        """A world of more units than the pool holds from its first entry keeps the one-warp mapping and sets the
        status: bitwise the world the rule refuses (both are the one-warp mapping beside a built colored one, today's
        rows). A model with no colored mapping solves its free bodies' contacts as regions, another law, until the
        colored route's unit is the region too."""
        # The tray's 76 units in a pool of one entry a slot: the contact pool's rows cut to their slots' entries.
        solvers = []
        shaped = sweep_units.ColoredUnits._shaped

        def slots_only(units, views):
            entries = {field.name: entry for field, entry in units._pooled}
            return shaped(units, {name: view[: entries[name] * units.slot_count] for name, view in views.items()})

        with mock.patch.object(sweep_units.ColoredUnits, "_shaped", slots_only):
            over = self._simulate(tray(), "patch", solvers)
        units = solvers[-1].sweep.colored_units
        self.assertIsNotNone(units)
        self.assertTrue(units.capacity_status())
        stats = units.stats()
        self.assertTrue(stats and not any(world["colored"] for world in stats), stats)
        self.assertTrue(all(world["units"] + 1 > units.slot_count for world in stats), stats)
        refused = []
        thin = self._simulate(tray(), "patch", refused, parallelism=5.0)
        self.assertIsNotNone(refused[-1].sweep.colored_units)
        for name in ("body_q", "body_qd"):
            np.testing.assert_array_equal(getattr(over, name), getattr(thin, name), err_msg=name)

    def test_a_world_past_its_share_keeps_its_units_in_the_pool(self):
        """A world of more units than its slot's share (a unit is a contact's normal row; under friction patches most
        contacts carry no friction pair) keeps its units where the pool has room: it takes the colored mapping and
        steps bitwise as with a share that holds it (the same units, colors and records, elsewhere in memory). The
        worlds take their entries in world order; one past the pool's end keeps the one-warp mapping."""
        # The tray's 76 units a world against a share of one unit: the pool holds one world's every row past it.
        default, solvers = [], []
        held = self._simulate(tray(), "patch", default)
        with mock.patch.object(sweep_units, "UNIT_ROWS", 1024):
            shared = self._simulate(tray(), "patch", solvers)
        units = solvers[-1].sweep.colored_units
        self.assertEqual(units.unit_capacity, max(solvers[-1].placement.mf_max_constraints // 1024, 1))
        stats = units.stats()
        colored_worlds = [world["world"] for world in stats if world["colored"]]
        self.assertTrue(colored_worlds, stats)
        self.assertTrue(all(world["units"] > units.unit_capacity for world in stats), stats)
        # Entries in world order: the colored worlds are the first ones, and a world past the end sets the status.
        self.assertEqual(colored_worlds, list(range(len(colored_worlds))))
        self.assertEqual(units.capacity_status(), len(colored_worlds) < len(stats))
        bodies = held.body_q.shape[0] // solvers[-1].forest.world_count
        for name in ("body_q", "body_qd"):
            for world in colored_worlds:
                span = slice(world * bodies, (world + 1) * bodies)
                np.testing.assert_array_equal(
                    getattr(shared, name)[span], getattr(held, name)[span], err_msg=f"{name} world {world}"
                )

    def test_repeats_bitwise_and_splits_the_worlds(self):
        """A repeat gives the same trajectory bitwise; a rule past the row capacity builds no colored mapping."""
        first, second = (self._simulate(tray(), "patch") for _ in range(2))
        for name in ("body_q", "body_qd"):
            np.testing.assert_array_equal(getattr(first, name), getattr(second, name), err_msg=name)
        solvers = []
        self._simulate(tray(), "patch", solvers, units=4096)
        self.assertIsNone(solvers[-1].sweep.colored_units, "no world's row capacity holds 4096 contact units")

    def test_every_sweep_reads_the_records_the_placement_wrote(self):
        """Where the one-warp sweep streams its dense rows' records and the colored mapping stages them, each its own
        stage's decision (coins at 512 worlds on the GB300), the colored mapping reads its records where the placement
        wrote them: its worlds step bitwise as where both stage."""
        original = sweep_plan.Sweep._staged

        def streamed(plan, config, items):
            staged = original(plan, config, items)
            if config.colored:
                return staged
            return dataclasses.replace(staged, places=dataclasses.replace(staged.places, metadata=Place.STREAMED))

        physics = conf._physics(tray(), "patch", 32)
        options = physics.options(32)
        runs, solvers = [], []
        for stage in (original, streamed):
            with mock.patch.object(sweep_plan.Sweep, "_staged", stage), colored(1, solvers):
                runs.append(conf.simulate(physics.scene, _ROUTE, self.device, options=options))
        placement, sweep = solvers[-1].placement, solvers[-1].sweep
        self.assertEqual(placement.record_first, 0, "the streamed sweep's dense records lead the line")
        self.assertEqual(sweep.colored_sweep.places.metadata, Place.SHARED)
        words = record_layout(placement.record_first, placement.dense_max_constraints, placement.row_pitch)[1]
        # The sweep reads each line's records at the store's line, the free rows' after the dense rows' (from the
        # line's body base).
        self.assertEqual(placement.row_record.shape[1], words)
        source = sweep_routes.mf_gs_source(sweep.colored_sweep)[0]
        free = f"free_row0 * {fixed_words()}"
        self.assertIn(f"const int off_rec_mf = line * {line_size('row_record')} + {free};", source)
        for name in ("body_q", "body_qd"):
            np.testing.assert_array_equal(getattr(runs[0], name), getattr(runs[1], name), err_msg=name)

    def test_the_rule_leaves_thin_worlds_to_the_warp(self):
        """A world under the rule's units per color keeps the one-warp mapping beside a built colored one; the
        same model with no colored mapping (a rule past the row capacity) solves its free bodies' contacts as regions
        (the known gap of the colored route, which keeps today's rows: the two are compared where both run rows,
        :meth:`test_a_world_past_the_pool_keeps_the_warp`)."""
        # Five units per color: the tray's 19 free bodies admit it, its 76 units in 44 colors do not take it.
        solvers = []
        thin = self._simulate(tray(), "patch", solvers, parallelism=5.0)
        built = solvers[-1].sweep.colored_units
        self.assertIsNotNone(built)
        stats = built.stats()
        self.assertTrue(stats and not any(world["colored"] for world in stats), stats)
        self.assertIsNone(solvers[-1].sweep.regions, "beside a colored mapping the free bodies keep their rows")
        # The plain one-warp sweep: a rule past the row capacity builds no colored mapping (the default rule takes
        # the tray's worlds of 1.75 units per color and more), and the free bodies' contacts are regions.
        plain = []
        self._simulate(tray(), "patch", plain, units=4096)
        self.assertIsNone(plain[-1].sweep.colored_units)
        self.assertIsNotNone(plain[-1].sweep.regions)
        self.assertTrue(np.isfinite(thin.body_q).all())

    def test_wide_colors_take_the_world_group(self):
        """A world of more free bodies than the colored block's threads holds colors wider than the block (the
        ground's color: a unit a sphere). Where its units pass the block's threads times its colors
        (:func:`.sweep_units.takes_group`) the device's other blocks join its block on its units, which wait for their
        bodies' earlier units across the blocks; without the group form its block takes each color in rounds of its
        threads. Each body's units keep their row order, so the published motion is the one block's bit for bit."""
        self._wide_colors(warm=False)

    def test_a_warm_start_seeds_wide_colors(self):
        """The warm start on colors wider than the block (the sweep starts from the seed pass's change): both
        forms start from the same change and step bit for bit, and the spheres rest."""
        self._wide_colors(warm=True)

    def _wide_colors(self, warm: bool):
        model = _sphere_floor(self.device, side=18)
        runs = []
        for world_group in (True, False):
            pins = SolverFeatherPGS.Pins(velocity="global", world_group=world_group)
            pipeline = scenes.model_pipeline(model, "sticky" if warm else "disabled")
            solver = SolverFeatherPGS(model, pins=pins, mf_max_constraints=16_384)
            self.assertEqual(solver.sweep.world_blocks > 1, world_group)
            self.assertEqual("_carried" in solver.sweep.colored_sweep.name, warm)
            self.assertEqual(solver.sweep.colored_group_sweep is not None, world_group)
            if world_group:
                self.assertIn("_beside", solver.sweep.colored_sweep.name)
                self.assertEqual("_carried" in solver.sweep.colored_group_sweep.name, warm)
                self.assertIn("_glambda", solver.sweep.colored_group_sweep.name)
                self.assertIn("_group", solver.sweep.colored_group_sweep.name)
            contacts = pipeline.contacts()
            states = [model.state(), model.state()]
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            control = model.control()
            for i in range(40):
                src, dst = states[i % 2], states[(i + 1) % 2]
                pipeline.collide(src, contacts)
                src.clear_forces()
                solver.step(src, dst, control, contacts, 1.0 / 240.0)
            stats = solver.sweep.colored_units.stats()
            self.assertTrue(stats[0]["colored"], stats)
            self.assertGreater(stats[0]["largest_color"], sweep_routes.COLORED_THREADS, "a color wider than the block")
            self.assertGreater(
                stats[0]["units"], sweep_routes.COLORED_THREADS * stats[0]["colors"], "the world takes the group"
            )
            runs.append((states[0].body_q.numpy(), states[0].body_qd.numpy()))
        for name, grouped, alone in zip(("body_q", "body_qd"), *runs, strict=True):
            np.testing.assert_array_equal(grouped, alone, err_msg=name)
        # The spheres rest on the ground.
        self.assertGreater(float(runs[0][0][:, 2].min()), 0.05 - 1.0e-3)

    def test_dense_runs_follow_their_sides(self):
        """A colored world's dense rows (hinged pairs on the ground among free boxes, boxes on the pairs) run on the
        block's warps by runs: the line's rows on the same sides one after another, each run after the latest earlier
        run on each side, a run's warp its first side's. The runs the launch built are the line's, in row order, each
        with its latest earlier run on each side as the host finds them where that run is on another warp (one on its
        own warp ran before it there: none), spread over more than one warp."""
        model = _hinged_pairs(self.device, pairs=12)
        solvers = []
        with colored(1, solvers):
            solver = SolverFeatherPGS(model)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        states = [model.state(), model.state()]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        for i in range(30):
            src, dst = states[i % 2], states[(i + 1) % 2]
            pipeline.collide(src, contacts)
            src.clear_forces()
            solver.step(src, dst, control, contacts, 1.0 / 240.0)
        self.assertIsNotNone(solver.sweep.colored_sweep)
        check_dense_runs(self, solver)
        self.assertTrue(np.isfinite(states[0].body_q.numpy()).all())
        self.assertGreater(float(states[0].body_q.numpy()[:, 2].min()), 0.0)

    def test_dense_runs_take_the_world_group(self):
        """A world whose dense rows' runs can run more at once than the block holds warps (their rows past the
        critical path times the warps: 150 hinged pairs on the ground) takes the device's blocks for its runs and its
        units (:func:`.sweep_units.takes_group`; the warehouse's robots among its few boxes). Each tree's and each
        body's rows keep their order, so the published motion is the world's block alone's, bit for bit."""
        model = _hinged_pairs(self.device, pairs=150)
        runs = []
        for world_group in (True, False):
            pins = SolverFeatherPGS.Pins(velocity="global", world_group=world_group)
            solver = SolverFeatherPGS(model, pins=pins, mf_max_constraints=16_384, dense_max_constraints=4_096)
            self.assertEqual(solver.sweep.world_blocks > 1, world_group)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            states = [model.state(), model.state()]
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            control = model.control()
            for i in range(30):
                src, dst = states[i % 2], states[(i + 1) % 2]
                pipeline.collide(src, contacts)
                src.clear_forces()
                solver.step(src, dst, control, contacts, 1.0 / 240.0)
            words = solver.sweep.dense_runs.numpy()[0]
            rows = int(solver.placement.constraint_count.numpy()[0])
            self.assertGreater(rows, int(words[2]) * 8, "the runs' rows pass their critical path times the warps")
            self.assertEqual(int(words[1]), int(world_group), "the runs take the group only beside it")
            stats = solver.sweep.colored_units.stats()
            self.assertTrue(stats[0]["colored"], stats)
            form = int(solver.sweep.colored_units.island_first.numpy()[0, -1])
            self.assertEqual(form, int(world_group), "the world takes the group where it is built")
            runs.append((states[0].body_q.numpy(), states[0].body_qd.numpy()))
        for name, grouped, alone in zip(("body_q", "body_qd"), *runs, strict=True):
            np.testing.assert_array_equal(grouped, alone, err_msg=name)

    def test_a_pass_keeps_its_dense_runs(self):
        """A collision pass's later steps keep a colored world's dense rows' runs where no step adds a dense row (no
        limit rows: 150 hinged pairs on the ground without joint limits, a collision pass every four steps) and clear
        only their marks: the published motion is the runs' built anew at every step (a pin), bit for bit. Where the
        trees' limits take rows, every step builds the runs."""
        model = _hinged_pairs(self.device, pairs=150)
        for limits in (False, True):
            runs = []
            for kept in (True, False):
                pins = SolverFeatherPGS.Pins(velocity="global", kept_runs=kept)
                solver = SolverFeatherPGS(
                    model,
                    pins=pins,
                    mf_max_constraints=16_384,
                    dense_max_constraints=4_096,
                    enable_joint_limits=limits,
                )
                self.assertEqual(solver.sweep.colored_units.kept_runs, kept and not limits)
                pipeline = newton.CollisionPipeline(model)
                contacts = pipeline.contacts()
                states = [model.state(), model.state()]
                newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
                control = model.control()
                for i in range(32):
                    src, dst = states[i % 2], states[(i + 1) % 2]
                    if i % 4 == 0:
                        pipeline.collide(src, contacts)
                    src.clear_forces()
                    solver.step(src, dst, control, contacts, 1.0 / 240.0)
                self.assertTrue(solver.sweep.colored_units.stats()[0]["colored"])
                runs.append((states[0].body_q.numpy(), states[0].body_qd.numpy()))
            for name, held, built in zip(("body_q", "body_qd"), *runs, strict=True):
                np.testing.assert_array_equal(held, built, err_msg=f"{name} limits={limits}")
            self.assertTrue(np.isfinite(runs[0][0]).all())

    def test_held_rows_settle_the_tray_as_formed_rows(self):
        """The tray's free bodies' contact rows, colored, held two substeps of three (a row life of 3) re-form
        their rhs on the held substeps at the bodies' poses and predicted velocities: the boxes settle within 0.2 mm of
        where rows formed every substep settle them, after 40 frames of six substeps."""
        model = tray().build(self.device)
        settled = []
        for life in (1, 3):
            with colored(1):
                solver = SolverFeatherPGS(
                    model, substeps=6, pgs_iterations=8, pins=SolverFeatherPGS.Pins(row_life=life)
                )
            pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
            contacts = pipeline.contacts()
            states = [model.state(), model.state()]
            control = model.control()
            for frame in range(40):
                src, dst = states[frame % 2], states[(frame + 1) % 2]
                pipeline.collide(src, contacts)
                src.clear_forces()
                solver.step(src, dst, control, contacts, 6.0 / 240.0)
            self.assertTrue(solver.sweep.colored_units.stats()[0]["colored"])
            settled.append(states[0].body_q.numpy())
        self.assertTrue(np.isfinite(settled[1]).all())
        np.testing.assert_allclose(settled[1][:, :3], settled[0][:, :3], rtol=0.0, atol=2.0e-4)

    def test_free_rows_form_every_third_substep_of_a_pass_of_eight(self):
        """The tray's free bodies' contact rows, colored, in steps of eight substeps: they keep their own schedule
        (:func:`.step_plan.free_row_life`), formed every third substep and held between, while a tree's rows would live
        the pass. The published motion is a row life of 3 pinned for every row's, bit for bit."""
        model = tray().build(self.device)
        runs = []
        for pins in (SolverFeatherPGS.Pins(), SolverFeatherPGS.Pins(row_life=3)):
            with colored(1):
                solver = SolverFeatherPGS(model, substeps=8, pgs_iterations=8, pins=pins)
            self.assertEqual(solver.spec.free_row_life, 3)
            pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
            contacts = pipeline.contacts()
            states = [model.state(), model.state()]
            control = model.control()
            for frame in range(20):
                src, dst = states[frame % 2], states[(frame + 1) % 2]
                pipeline.collide(src, contacts)
                src.clear_forces()
                solver.step(src, dst, control, contacts, 8.0 / 240.0)
            self.assertTrue(solver.sweep.colored_units.stats()[0]["colored"])
            runs.append((states[0].body_q.numpy(), states[0].body_qd.numpy()))
        self.assertEqual(SolverFeatherPGS(model, substeps=8).spec.row_life, 8)
        for name, scheduled, pinned in zip(("body_q", "body_qd"), *runs, strict=True):
            np.testing.assert_array_equal(scheduled, pinned, err_msg=name)
        self.assertTrue(np.isfinite(runs[0][0]).all())

    def test_a_mixed_world_keeps_each_family_s_row_life(self):
        """A colored world of hinged pairs on the ground among free boxes, a free box on each pair (a unit of a body
        that also holds the tree's dense rows), in steps of eight substeps: on each substep the free bodies' writer, the
        colored slots and the sweep hold the free bodies' rows on the substeps between every third
        (:func:`.step_plan.free_row_life`), and the one writer holds the trees' rows from the second substep on,
        counting the substeps since the pass formed them (:func:`.step_plan.row_life`). The capacities hold every
        row and the first steps run unwatched, so no substep repeats for a capacity's growth."""
        model = _hinged_pairs(self.device, pairs=12, stacked=True)
        with colored(1):
            solver = SolverFeatherPGS(model, substeps=8, mf_max_constraints=16_384, dense_max_constraints=4_096)
        pipeline = newton.CollisionPipeline(model, contact_matching="sticky")
        contacts = pipeline.contacts()
        states = [model.state(), model.state()]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()

        def run(steps):
            for _ in range(steps):
                pipeline.collide(states[0], contacts)
                states[0].clear_forces()
                solver.step(states[0], states[1], control, contacts, 8.0 / 240.0)
                states.reverse()

        run(2)
        seen = {"write_free_bodies": [], "write_walked": [], "build": [], "solve": []}
        # Each owner's class: the step plans anew where the contacts carry identity.
        owners = {"write_free_bodies": RowLaws, "write_walked": RowLaws, "build": sweep_units.ColoredUnits}
        owners["solve"] = type(solver.sweep)

        def spy(name):
            method = getattr(owners[name], name)

            def call(owner, *args):
                # The one writer's rest's hold (a write of the topology's rows alone holds none); the others' flag.
                if name != "write_walked" or len(args) > 5:
                    seen[name].append(args[-1])
                return method(owner, *args)

            return call

        with contextlib.ExitStack() as stack:
            for name, owner in owners.items():
                stack.enter_context(mock.patch.object(owner, name, spy(name)))
            run(4)
        self.assertTrue(solver.sweep.colored_units.stats()[0]["colored"])
        free = [False, True, True, False, True, True, False, True] * 4
        for name in ("write_free_bodies", "build", "solve"):
            self.assertEqual([bool(held) for held in seen[name]], free, name)
        self.assertEqual(seen["write_walked"], [0, 2, 3, 4, 5, 6, 7, 8] * 4)
        self.assertTrue(np.isfinite(states[0].body_q.numpy()).all())

    def test_wide_dense_runs_take_the_colored_form_without_units(self):
        """A world whose free bodies touch nothing (the boxes aloft, as asleep ones) has no units, but its trees' dense
        rows' runs are wider than its block (150 hinged pairs on the ground): it takes the colored mapping for its runs
        alone, no colors, on its block or over its group, and a collision pass's later steps keep its runs (a pass
        every four steps). Each tree's rows keep their order on every form, so the published motion is the one-warp
        sweep's (pinned: no units), bit for bit."""
        self._wide_runs_take_the_colored_form(_hinged_pairs(self.device, pairs=150, aloft=True), units=0)

    def test_wide_dense_runs_take_the_colored_form_with_few_units(self):
        """As :meth:`test_wide_dense_runs_take_the_colored_form_without_units`, with four free boxes on the ground (16
        contact rows, under the rule's 32 units): the world takes the colored mapping for its runs and solves its few
        units there. The colored unit visit is not the one-warp sweep's arithmetic for free contacts (a rounding
        change): the grounded boxes rest on the ground and every pose stays within 1e-5 m of the one-warp sweep's."""
        self._wide_runs_take_the_colored_form(_hinged_pairs(self.device, pairs=150, aloft=True, grounded=4), units=16)

    def _wide_runs_take_the_colored_form(self, model, units: int):
        runs = []
        for pins in ({"velocity": "global"}, {"velocity": "global", "world_group": False}, {"units": False}):
            solver = SolverFeatherPGS(
                model, pins=SolverFeatherPGS.Pins(**pins), mf_max_constraints=16_384, dense_max_constraints=4_096
            )
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            states = [model.state(), model.state()]
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            control = model.control()
            for i in range(30):
                src, dst = states[i % 2], states[(i + 1) % 2]
                if i % 4 == 0:
                    pipeline.collide(src, contacts)
                src.clear_forces()
                solver.step(src, dst, control, contacts, 1.0 / 240.0)
            if pins.get("units", True):
                colored = solver.sweep.colored_units
                host = colored.host()
                self.assertEqual(int(host["unit_count"][0]), units)
                self.assertEqual(int(host["color_count"][0]) > 0, units > 0)
                count, items = colored.claims.bucket(colored.colored)
                self.assertEqual(items.numpy()[: int(count.numpy()[0])].tolist(), [0], "the colored bucket holds it")
                form = int(colored.island_first.numpy()[0, -1])
                self.assertEqual(form, int(solver.sweep.world_blocks > 1), "the runs take the group where it is built")
            runs.append((states[0].body_q.numpy(), states[0].body_qd.numpy()))
        self.assertTrue(np.isfinite(runs[0][0]).all())
        if units:
            start = model.body_q.numpy()
            grounded = (start[:, 2] < 0.5) & np.isclose(np.mod(start[:, 0], 0.5), 0.25)
            for body_q, _ in runs:
                np.testing.assert_allclose(body_q[grounded, 2], start[grounded, 2], atol=1e-3, err_msg="grounded box")
            for body_q, _ in runs[:-1]:
                np.testing.assert_allclose(body_q, runs[-1][0], rtol=0.0, atol=1e-5, err_msg="body_q")
            return
        for other in runs[1:]:
            for name, a, b in zip(("body_q", "body_qd"), runs[0], other, strict=True):
                np.testing.assert_array_equal(a, b, err_msg=name)

    def test_boxes_on_trees_take_the_world_group(self):
        """Where a free box holds a tree's dense rows and a unit (a second box stacked on each hinged pair's box), the
        group form's warps take their dense rows' runs and then their units in one sweep, a box's first unit waiting
        for the latest run on the box: every coordinate takes its dense rows' updates, then its units', in row order,
        so the published motion is the world's block alone's (its runs, then its units), bit for bit."""
        model = _hinged_pairs(self.device, pairs=150, stacked=True)
        runs = []
        for world_group in (True, False):
            pins = SolverFeatherPGS.Pins(velocity="global", world_group=world_group)
            solver = SolverFeatherPGS(model, pins=pins, mf_max_constraints=16_384, dense_max_constraints=4_096)
            self.assertEqual(solver.sweep.world_blocks > 1, world_group)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            states = [model.state(), model.state()]
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            control = model.control()
            for i in range(30):
                src, dst = states[i % 2], states[(i + 1) % 2]
                pipeline.collide(src, contacts)
                src.clear_forces()
                solver.step(src, dst, control, contacts, 1.0 / 240.0)
            form = int(solver.sweep.colored_units.island_first.numpy()[0, -1])
            self.assertEqual(form != 0, world_group, "the world takes the group where it is built")
            runs.append((states[0].body_q.numpy(), states[0].body_qd.numpy()))
        for name, grouped, alone in zip(("body_q", "body_qd"), *runs, strict=True):
            np.testing.assert_array_equal(grouped, alone, err_msg=name)
        self.assertTrue(np.isfinite(runs[0][0]).all())

    def test_body_pairs_take_the_world_group(self):
        """A world of more free bodies than the colored block's threads whose bodies touch the ground at several
        contacts each (a box's four corners: a body pair's run of four units, consecutive in row order) is levelled by
        its body pairs where it can take the device's blocks (:data:`.sweep_units.RUN_LATER`): one level for the boxes
        on the ground, against four by contacts. Its units are wider than the block at the pairs' level, so it takes
        the group, whose lanes chain each run's units in their row order; without the group form it keeps its units'
        levels on its block. Each body's units keep their row order, so the two step bit for bit, the warm start's
        seed by runs too: the group's turns carried by the bodies' velocity words, each body's line stored by its last
        run of a sweep."""
        model = _box_floor(self.device, side=18)
        for warm in (False, True):
            runs = []
            for world_group in (True, False):
                pins = SolverFeatherPGS.Pins(velocity="global", world_group=world_group)
                # Warm where the contacts carry identity.
                pipeline = scenes.model_pipeline(model, "sticky" if warm else "disabled")
                solver = SolverFeatherPGS(model, pins=pins, mf_max_constraints=16_384)
                self.assertEqual(solver.sweep.world_blocks > 1, world_group)
                contacts = pipeline.contacts()
                states = [model.state(), model.state()]
                newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
                control = model.control()
                for i in range(30):
                    src, dst = states[i % 2], states[(i + 1) % 2]
                    pipeline.collide(src, contacts)
                    src.clear_forces()
                    solver.step(src, dst, control, contacts, 1.0 / 240.0)
                stats = solver.sweep.colored_units.stats()
                self.assertTrue(stats[0]["colored"], stats)
                after = solver.sweep.colored_units.operands()["color_after"][: stats[0]["units"]].numpy()[:, 0]
                later = int((after == sweep_units.RUN_LATER).sum())
                if world_group:
                    self.assertGreater(later, 0, "the boxes' pairs run their units together")
                    line = solver.sweep.colored_units.island_first.numpy()[0]
                    self.assertEqual(int(line[-1]), 1)
                    # A box's patch is its run: its rings' impulses need no order past its lanes'.
                    self.assertEqual(int(line[-2]), 0, "the patches' rings lie in their runs")
                else:
                    self.assertEqual(later, 0, "a world of one block keeps its units' levels")
                runs.append((stats[0]["colors"], states[0].body_q.numpy(), states[0].body_qd.numpy()))
            self.assertLess(runs[0][0], runs[1][0], "the pairs take fewer levels than the units")
            for name, grouped, alone in zip(("body_q", "body_qd"), runs[0][1:], runs[1][1:], strict=True):
                np.testing.assert_array_equal(grouped, alone, err_msg=f"{name} warm={warm}")
            self.assertGreater(float(runs[0][1][:, 2].min()), 0.05 - 2.0e-3)

    def test_cut_runs_take_the_world_group(self):
        """A body pair of more contacts than a warp's lanes (a plate of 81 vertices on the ground beside the boxes of
        :meth:`test_body_pairs_take_the_world_group`) is levelled a warp of its units a level: its runs are cut at 32
        units, each after the one before it, so the world is levelled by its pairs and takes the group. The plate's
        patch rings cross its cut runs, so the group orders their impulses by its turns. Each body's units keep their
        row order, so the group and the world's block alone step bit for bit."""
        model = _box_floor(self.device, side=18, plate=8)
        runs = []
        for world_group in (True, False):
            pins = SolverFeatherPGS.Pins(velocity="global", world_group=world_group)
            solver = SolverFeatherPGS(model, pins=pins, mf_max_constraints=16_384)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            states = [model.state(), model.state()]
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            control = model.control()
            for i in range(30):
                src, dst = states[i % 2], states[(i + 1) % 2]
                pipeline.collide(src, contacts)
                src.clear_forces()
                solver.step(src, dst, control, contacts, 1.0 / 240.0)
            stats = solver.sweep.colored_units.stats()
            self.assertTrue(stats[0]["colored"], stats)
            operands = solver.sweep.colored_units.operands()
            units = stats[0]["units"]
            slots = operands["color_slot"][:units].numpy()
            heads = operands["color_after"][:units].numpy()[:, 0] != sweep_units.RUN_LATER
            pairs = {}
            for a, b in slots[:, 2:]:
                pairs[(int(a), int(b))] = pairs.get((int(a), int(b)), 0) + 1
            self.assertGreater(max(pairs.values()), 32, "a body pair holds more contacts than a warp")
            line = solver.sweep.colored_units.island_first.numpy()[0]
            if world_group:
                starts = np.flatnonzero(heads)
                lengths = np.diff(np.append(starts, units))
                self.assertEqual(int(lengths.max()), 32, "the plate's runs are cut at a warp")
                self.assertEqual(int(line[-1]), 1, "the world takes the group")
                self.assertEqual(int(line[-2]), 1, "the plate's rings cross its cut runs")
            else:
                self.assertTrue(heads.all(), "a world of one block keeps its units' levels")
            runs.append((states[0].body_q.numpy(), states[0].body_qd.numpy()))
        for name, grouped, alone in zip(("body_q", "body_qd"), *runs, strict=True):
            np.testing.assert_array_equal(grouped, alone, err_msg=name)
        # The plate (its origin on its mesh) and the boxes rest on the ground.
        self.assertGreater(float(runs[0][0][:, 2].min()), -1.0e-3)

    def test_open_runs_take_the_rounds(self):
        """A world that takes the group whose units mostly keep zero at the predictor (boxes falling from 2 cm: each
        box's four corners open, a run of four) takes its rounds form (:func:`.sweep_units.takes_rounds`: its open units
        outnumber its pushing units plus its runs); once the boxes rest every corner pushes and it takes the group's
        chain. The rounds step the same units in the same order, so the world steps bit for bit as its block alone
        (no group form), in both forms."""
        model = _box_floor(self.device, side=18, gap=0.02)
        runs = []
        for world_group in (True, False):
            pins = SolverFeatherPGS.Pins(velocity="global", world_group=world_group)
            solver = SolverFeatherPGS(model, pins=pins, mf_max_constraints=16_384)
            self.assertEqual(solver.sweep.colored_rounds_sweep is not None, world_group)
            if world_group:
                self.assertIn("_rounds", solver.sweep.colored_rounds_sweep.name)
                self.assertNotIn("_rounds", solver.sweep.colored_group_sweep.name)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            states = [model.state(), model.state()]
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            control = model.control()
            forms, trajectory = [], []
            for i in range(60):
                src, dst = states[i % 2], states[(i + 1) % 2]
                pipeline.collide(src, contacts)
                src.clear_forces()
                solver.step(src, dst, control, contacts, 1.0 / 240.0)
                if world_group:
                    forms.append(int(solver.sweep.colored_units.island_first.numpy()[0, -1]))
                if i in (3, 59):
                    trajectory.append((dst.body_q.numpy(), dst.body_qd.numpy()))
            if world_group:
                self.assertEqual(forms[0], -1, "the falling boxes' open corners take the rounds")
                self.assertEqual(forms[-1], 1, "the resting boxes' pushing corners take the chain")
            runs.append(trajectory)
        for k, (grouped, alone) in enumerate(zip(*runs, strict=True)):
            for name, a, b in zip(("body_q", "body_qd"), grouped, alone, strict=True):
                np.testing.assert_array_equal(a, b, err_msg=f"{name} at {k}")
        # The boxes rest on the ground.
        self.assertGreater(float(runs[0][-1][0][:, 2].min()), 0.05 - 2.0e-3)


def check_dense_runs(test: unittest.TestCase, solver, world: int = 0):
    """The dense rows' runs world ``world``'s colored block last built (:func:`.sweep_units.dense_run_build`, by the
    unit builder or by the colored sweep of a world whose contacts are regions) are its line's, in row order: a run the
    rows on the same sides, each with its latest earlier run on each side as the host finds them where that run is on
    another warp (one on its own warp ran before it there: none), its chain's end its latest earlier runs' plus its
    rows (the longest the critical path), taken by the world's block alone and spread over more than one warp: a
    tree's runs (their first side) on one warp, the k-th tree in run order on the k-th warp from the block's last. Each
    warp holds its stretch of the runs at the head's end (the first it takes and one past its last, the first warp's
    last; a warp with none the runs' count and zero), which bound exactly its runs."""
    placement = solver.placement
    line = int(placement.dense_first.numpy()[world])
    rows = int(placement.constraint_count.numpy()[world])
    test.assertGreater(rows, 0)
    first = solver.sweep.forest.articulation_world_dof_offset
    first = first.numpy() if hasattr(first, "numpy") else np.asarray(first)
    keys = []
    for side_a, side_b in placement.row_sides.numpy()[line, :rows]:
        a, b = (int(first[side_a]) if side_a >= 0 else -1), (int(first[side_b]) if side_b >= 0 else -1)
        keys.append((a, -1 if b == a else b))
    words = solver.sweep.dense_runs.numpy()[world]
    runs = int(words[0])
    # The runs' records, a row's slot a run of the world's line in the row store: first row, latest earlier runs on the
    # two sides, mark, warp.
    records = solver.sweep.dense_run_rows.numpy()[line, :runs]
    starts = np.append(records[:, 0], rows)
    prev = records[:, 1:3]
    warps = records[:, 4]
    expected = [0] + [i for i in range(1, rows) if keys[i] != keys[i - 1]] + [rows]
    np.testing.assert_array_equal(starts, expected)
    latest, ends = {}, []
    for run in range(runs):
        sides = keys[starts[run]]
        test.assertTrue(all(keys[i] == sides for i in range(starts[run], starts[run + 1])))
        earlier = [latest.get(side, -1) if side >= 0 else -1 for side in sides]
        want = [p if p >= 0 and warps[p] != warps[run] else -1 for p in earlier]
        np.testing.assert_array_equal(prev[run], want, err_msg=f"run {run}")
        ends.append(max([ends[p] for p in earlier if p >= 0] or [0]) + starts[run + 1] - starts[run])
        for side in sides:
            if side >= 0:
                latest[side] = run
    # Each run's chain ends where its latest earlier runs' end, plus its rows; the longest is the critical path.
    test.assertEqual(int(words[2]), max(ends))
    test.assertEqual(int(words[1]), 0, "a world's block alone takes its runs")
    trees = {}
    for run in range(runs):
        a, b = keys[starts[run]]
        tree = trees.setdefault(a if a >= 0 else max(b, 0), len(trees))
        test.assertEqual(int(warps[run]), sweep_units.SWEEP_WARPS - 1 - tree % sweep_units.SWEEP_WARPS, f"run {run}")
    test.assertGreater(len(set(warps.tolist())), 1)
    for warp in range(sweep_units.SWEEP_WARPS):
        span = words[words.size - 2 * (warp + 1) :][:2]
        mine = np.flatnonzero(warps == warp)
        want = [mine[0], mine[-1] + 1] if mine.size else [runs, 0]
        np.testing.assert_array_equal(span, want, err_msg=f"warp {warp}")


def add_hinged_pair(builder, x: float, y: float = 0.0, half: float = 0.05, lift: float = 0.0):
    """A hinged box pair (an articulation: a free root and a hinged child) lying on the ground at ``(x, y)``, a free box
    on its root (``lift`` above it): its contacts are dense rows, a run of them a tree."""
    root = builder.add_link(xform=wp.transform((x, y, half), wp.quat_identity()), mass=1.0)
    builder.add_shape_box(root, hx=half, hy=half, hz=half)
    child = builder.add_link(xform=wp.transform((x + 2.2 * half, y, half), wp.quat_identity()), mass=1.0)
    builder.add_shape_box(child, hx=half, hy=half, hz=half)
    joints = [
        builder.add_joint_free(root),
        builder.add_joint_revolute(
            root,
            child,
            axis=newton.Axis.Y,
            parent_xform=wp.transform((1.1 * half, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform((-1.1 * half, 0.0, 0.0), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    body = builder.add_body(xform=wp.transform((x, y, 3.0 * half + 0.001 + lift), wp.quat_identity()))
    builder.add_shape_box(body, hx=half, hy=half, hz=half)


def _hinged_pairs(device, pairs: int, spheres: int = 0, stacked: bool = False, aloft: bool = False, grounded: int = 0):
    """One world of ``pairs`` hinged box pairs (:func:`add_hinged_pair`) lying on the ground apart and, between pairs,
    a free box or ``spheres`` free spheres far from every other body (a contact each). ``stacked``: a second free box
    on each pair's free box, whose contact with it is a unit of a body that also holds the tree's dense rows.
    ``aloft``: every free box a metre up or more, apart from every other body past the contact margin for an eighth
    of a second, but the ``grounded`` first boxes between pairs, on the ground."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    half = 0.05
    for k in range(pairs):
        x = 0.5 * k
        add_hinged_pair(builder, x, half=half, lift=1.0 if aloft else 0.0)
        if stacked:
            body = builder.add_body(xform=wp.transform((x, 0.0, 5.0 * half + 0.002), wp.quat_identity()))
            builder.add_shape_box(body, hx=half, hy=half, hz=half)
        if not spheres:
            lift = 3.0 if aloft and k >= grounded else half
            body = builder.add_body(xform=wp.transform((x + 0.25, 0.0, lift), wp.quat_identity()))
            builder.add_shape_box(body, hx=half, hy=half, hz=half)
        for k_sphere in range(spheres):
            body = builder.add_body(xform=wp.transform((x + 0.25, 0.5 * (k_sphere + 1), half), wp.quat_identity()))
            builder.add_shape_sphere(body, radius=half)
    return builder.finalize(device=device)


def _box_floor(device, side: int, plate: int = 0, gap: float = 0.0005):
    """One world of ``side`` x ``side`` free 0.1 m boxes ``gap`` above the ground, far apart: a body pair of four
    contacts a box; with ``plate`` a free 0.4 m square plate beside them, a triangle mesh of ``plate`` x ``plate`` cells
    resting on the ground at each of its vertices: a body pair of ``(plate + 1) ** 2`` contacts."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for i in range(side):
        for j in range(side):
            body = builder.add_body(xform=wp.transform((0.5 * i, 0.5 * j, 0.05 + gap), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    if plate:
        xs = np.linspace(-0.2, 0.2, plate + 1)
        vertices = np.array([(x, y, 0.0) for y in xs for x in xs], dtype=np.float32)
        cells = [(j * (plate + 1) + i, j * (plate + 1) + i + 1) for j in range(plate) for i in range(plate)]
        indices = [k for a, b in cells for k in (a, b, b + plate + 1, a, b + plate + 1, a + plate + 1)]
        body = builder.add_body(
            xform=wp.transform((0.5 * side, 0.0, 0.0005), wp.quat_identity()),
            mass=1.0,
            inertia=scenes._box_inertia(1.0, 0.2, 0.2, 0.005),
        )
        builder.add_shape_mesh(
            body, mesh=newton.Mesh(vertices, np.array(indices, dtype=np.int32)), cfg=scenes._cfg(density=0.0)
        )
    return builder.finalize(device=device)


def _sphere_floor(device, side: int):
    """One world of ``side`` x ``side`` free 0.05 m spheres resting on the ground, far apart: a contact a sphere."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    for i in range(side):
        for j in range(side):
            body = builder.add_body(xform=wp.transform((0.5 * i, 0.5 * j, 0.0505), wp.quat_identity()))
            builder.add_shape_sphere(body, radius=0.05)
    return builder.finalize(device=device)


class TestSpilledImpulses(unittest.TestCase):
    """The free rows' impulses past the block's staged slots, in place (:attr:`.sweep_routes.RowPlaces.free_slots`)."""

    def test_spilled_impulses_hold_the_staged_values(self):
        """The tray's free impulses with staged slots, the form a block that cannot hold every row's takes, step bit
        for bit as with every impulse staged: in place where the world's rows outgrow four slots, staged where they
        fit 256, on the CPU's sweep, and on CUDA on the colored mapping and the warp's."""
        for slots in (4, 256):
            with self.subTest(slots=slots):
                self._spilled(slots)

    def test_two_heads_hold_the_staged_values(self):
        """With a wide head too (a launch a head, each world swept by the launch whose head holds its live rows), the
        tray steps bit for bit as with every impulse staged: its world in the wide launch where its rows outgrow the
        stage's four slots, in the stage's launch where they fit its 256 (on CUDA at a prefix of the kernel's dynamic
        stage, whose wide head passes the static stage), and in place where they outgrow both heads."""
        for slots, wide in ((4, 12288), (256, 12288), (4, 8)):
            with self.subTest(slots=slots, wide=wide):
                self._spilled(slots, wide)

    def _spilled(self, slots: int, wide: int = 0):
        original = sweep_plan.Sweep._staged

        def spilled(plan, config, items):
            staged = original(plan, config, items)
            if not config.free_rows or staged.places.impulses is not Place.SHARED:
                return staged
            places = dataclasses.replace(staged.places, free_slots=slots, wide_slots=wide)
            return dataclasses.replace(staged, places=places)

        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
        physics = conf._physics(tray(), "patch", 32)
        for device in devices:
            route = conf.REFERENCE_CPU if device == "cpu" else _ROUTE
            with self.subTest(device=device):
                runs, solvers = [], []
                for stage in (original, spilled):
                    with mock.patch.object(sweep_plan.Sweep, "_staged", stage), colored(1, solvers):
                        runs.append(conf.simulate(physics.scene, route, device, options=physics.options(32)))
                sweeps = [solvers[-1].sweep.general_sweep]
                if device != "cpu":
                    sweeps.append(solvers[-1].sweep.colored_sweep)
                for sweep in sweeps:
                    self.assertEqual(sweep.places.free_slots, slots, sweep.name)
                    self.assertEqual(sweep.places.wide_slots, wide, sweep.name)
                    self.assertIn(f"_slots{slots}" + (f"to{wide}" if wide else ""), sweep.name)
                launches = [launch for launch in solvers[-1].sweep.launches if launch.config in sweeps]
                self.assertEqual(len(launches), len(sweeps) * (2 if wide else 1))
                rows = int(solvers[-1].placement.mf_constraint_count.numpy().max())
                self.assertTrue(4 < rows <= 256, "the tray's rows outgrow four slots and fit 256")
                for name in ("body_q", "body_qd"):
                    np.testing.assert_array_equal(getattr(runs[0], name), getattr(runs[1], name), err_msg=name)


def _conformance_tests():
    """One conformance check per (scene, law, contact torsion): the gate's laws and the distance to its converged
    reference; and the compliant stack's material contacts, whose units step by the weights their slots stage."""
    variants = ({}, {"contact_torsion": True})
    problems = [
        conf._physics(scene, law, 32, "torsion" if variant else "", **variant)
        for law, variant, scene in itertools.product(("point", "patch"), variants, (tray(), conf.scenes.box_stack()))
    ]
    problems.append(conf._physics(conf.scenes.compliant_stack(), "point", 32, "compliance", contact_compliance=True))
    for physics in problems:
        group = conf.Group(physics, conf.REFERENCE_CUDA, ())

        def test(self, group=group):
            # The reference runs first, outside the colored mapping.
            conf.reference(group.physics, group.reference, self.device)
            with colored():
                failures = conf._failures(conf.run_checks(group, _ROUTE, self.device))
            self.assertFalse(failures, f"{group.name} through {_ROUTE.name}:\n{conf._message(failures)}")

        test.__doc__ = f"Check {group.name} through the colored mapping against the gate."
        setattr(TestColoredSweep, f"test_{group.name}_conforms", test)


_conformance_tests()


if __name__ == "__main__":
    unittest.main(verbosity=2)
