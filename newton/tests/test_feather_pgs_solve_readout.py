# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Count the Gauss-Seidel sweeps every solve executes without changing a computed bit.

Under ``Diagnostics(solve_readout="sweeps")`` each sweep kernel records, per world, the
sweeps a solve executed and whether it stopped before its budget. A sweep
stops a world after a sweep whose changes all lie within the exit law's
rounding floor, so a world that stops after ``s`` sweeps has the same impulses
and velocities at every budget from ``s`` on, and its outputs change at every
budget before: they settle at ``s``, or at ``s - 1`` when sweep ``s`` changed
nothing. The kernel tests replay a solve at every sweep budget and check the
counts against that rule. That every route's readout leaves the trajectory
unchanged and counts each world-solve is conformance's route matrix
(:mod:`newton.tests.test_feather_pgs_conformance`, the ownership tests).
"""

import unittest

import numpy as np
import warp as wp

from newton._src.solvers.feather_pgs.factor.walk import WalkTrees
from newton._src.solvers.feather_pgs.packed_rows import NO_CLASS
from newton._src.solvers.feather_pgs.solve_policy import (
    TRACE_GRID,
    TRACE_KINDS,
    TRACE_REASONS,
    SolvePolicy,
    SolveReadout,
    SolveTrace,
)
from newton._src.solvers.feather_pgs.sweep import sweep_kernel
from newton._src.solvers.feather_pgs.sweep_routes_sparse import SparseSweep
from newton.tests.feather_pgs_law_harness import row_lines

SWEEPS = SolvePolicy(readout="sweeps")
STATE_FIELDS = ("joint_q", "joint_qd", "body_q", "body_qd")
BUDGET = 8


def _readout(device, worlds, budget=BUDGET):
    """A fresh counter operand for ``worlds`` worlds and a budget of ``budget`` sweeps."""
    operand = SolveReadout()
    operand.sweeps = wp.zeros((budget + 1, worlds), dtype=wp.int32, device=device)
    operand.exhausted = wp.zeros(worlds, dtype=wp.int32, device=device)
    return operand


def _trace(device, worlds, budget=BUDGET):
    """A fresh trace operand for ``worlds`` worlds and a budget of ``budget`` sweeps."""
    operand = SolveTrace()
    operand.sweeps = wp.zeros((budget + 1, worlds), dtype=wp.int32, device=device)
    operand.exhausted = wp.zeros(worlds, dtype=wp.int32, device=device)
    operand.stops = wp.zeros((len(TRACE_GRID), budget + 2), dtype=wp.int64, device=device)
    operand.reasons = wp.zeros(len(TRACE_REASONS), dtype=wp.int64, device=device)
    operand.limits = wp.zeros((len(TRACE_KINDS), 26), dtype=wp.int64, device=device)
    return operand


def _expected_counts(outputs):
    """Return the sweeps each world may have executed, from per-budget outputs ``outputs[s][world]``.

    The outputs settle at budget ``c``, the first from which they never change. A world stops after the first
    sweep whose changes were all quiet: sweep ``c`` (its changes within the floor) or ``c + 1`` (no change).
    A world whose outputs settle only at the budget may have run it out. Returns per world the allowed counts.
    """
    budget = len(outputs) - 1
    allowed = []
    for world in range(len(outputs[0])):

        def same(a, b, world=world):
            return all(np.array_equal(x, y) for x, y in zip(outputs[a][world], outputs[b][world], strict=True))

        settle = next(c for c in range(budget + 1) if all(same(c, later) for later in range(c, budget + 1)))
        first = max(settle, 1)
        counts = {first, min(first + 1, budget)} if first == settle else {first}
        allowed.append(counts)
    return allowed


def _assert_counts(test, operand, allowed, solved, *, repeats=1):
    """Check one record of ``repeats`` identical solves per world in ``solved`` at one of its allowed counts (a
    count below the budget stopped the world), none elsewhere."""
    sweeps, exhausted = operand.sweeps.numpy(), operand.exhausted.numpy()
    budget = sweeps.shape[0] - 1
    for world, counts in enumerate(allowed):
        with test.subTest(world=world):
            if world not in solved:
                np.testing.assert_array_equal(sweeps[:, world], 0)
                test.assertEqual(exhausted[world], 0)
                continue
            (recorded,) = np.flatnonzero(sweeps[:, world])
            test.assertIn(int(recorded), counts)
            test.assertEqual(int(sweeps[recorded, world]), repeats)
            if recorded < budget:
                test.assertEqual(exhausted[world], 0)
            else:
                test.assertIn(int(exhausted[world]), (0, repeats))


class _SparseCase:
    """One sparse sweep problem in three worlds (the middle one without rows) and its launch buffers: the rows by
    their one support class in the one store, the change read back from the walk's ``du``."""

    def __init__(self, device, problem, options, omega):
        from newton.tests.test_feather_pgs_sparse_pgs import _CFM  # noqa: PLC0415

        _, indices, rows, _, bias, types, parents, mu, impulses, _, _, incident, diagonal = problem
        if options.get("active_rows"):
            parents[types == 0] = -1  # A linked normal keeps the full sweep.
        count, worlds, dofs, support = len(types), 3, rows.shape[1], len(indices)
        capacity = count + 2
        self.shape, self.options, self.device = (capacity, dofs, support), {**options, "layout": "classes"}, device

        def padded(values, dtype=np.float32):
            result = np.zeros((worlds, capacity), dtype=dtype)
            result[:, : len(values)] = values
            return wp.array(result, device=device)

        row_factor = np.zeros((worlds, capacity, support), dtype=np.float32)
        row_factor[:, :count] = rows[:, indices]
        self.initial = padded(impulses)
        self.impulses = wp.clone(self.initial)
        self.walk = WalkTrees()
        self.walk.du = wp.zeros(worlds * dofs, device=device)
        self.named = {
            "world_count": worlds,
            "world_constraint_count": wp.array([count, 0, count], dtype=int, device=device),
            "dense_first": row_lines(device),
            "rhs_bias": padded(bias),
            "world_diag": padded(diagonal),
            "world_impulses": self.impulses,
            "packed_Z": wp.array(row_factor, device=device),
            "row_sides": wp.zeros((1, 1), dtype=wp.vec2i, device=device),
            "row_classes": wp.full((worlds, capacity), int(NO_CLASS << 13 | support << 26), dtype=int, device=device),
            "class_dof": wp.array(np.asarray(indices, np.int32)[None], dtype=int, device=device),
            "response_dofs": wp.zeros(1, dtype=int, device=device),
            "articulation_world_dof_offset": wp.zeros(1, dtype=int, device=device),
            "row_incident": padded(incident),
            "world_row_type": padded(types, np.int32),
            "world_row_parent": padded(parents, np.int32),
            "world_row_mu": padded(mu),
            "world_dof_indices": wp.array(np.arange(worlds * dofs).reshape(worlds, dofs), dtype=int, device=device),
            "v_hat": wp.zeros(worlds * dofs, device=device),
            "omega": omega,
            "cfm": _CFM,
            "walk": self.walk,
        }
        worlds_per_block = 64 // options.get("lanes_per_world", 32)
        self.blocks = (worlds + worlds_per_block - 1) // worlds_per_block
        self.worlds, self.dofs = worlds, dofs

    def kernel(self, policy=None):
        options = self.options if policy is None else {**self.options, "solve_policy": policy}
        return sweep_kernel(SparseSweep(*self.shape, **options))

    def run(self, kernel, iterations, *extra):
        """Restore the initial impulses and sweep; capturable. ``extra``: the readout's arguments, the kernel's last."""
        wp.copy(self.impulses, self.initial)
        self.walk.du.zero_()
        named = {**self.named, "iterations": iterations}
        args = kernel.adj.args[: len(kernel.adj.args) - len(extra)]
        wp.launch_tiled(
            kernel,
            dim=[self.blocks],
            inputs=[*(named[arg.label] for arg in args), *extra],
            block_dim=64,
            device=self.device,
        )

    def read(self):
        """Per-world outputs: the velocity change and the impulses."""
        return list(zip(self.walk.du.numpy().reshape(self.worlds, self.dofs), self.impulses.numpy(), strict=True))


def _assert_bitwise(actual, expected):
    """Check per-world outputs bitwise equal."""
    for actual_world, expected_world in zip(actual, expected, strict=True):
        for actual_array, expected_array in zip(actual_world, expected_world, strict=True):
            np.testing.assert_array_equal(actual_array, expected_array)


@unittest.skipUnless(wp.is_cuda_available(), "Native Gauss-Seidel sweeps run on CUDA")
class TestSolveReadoutKernels(unittest.TestCase):
    """Counts of single kernels against the stationary-sweep rule, replayed at every budget."""

    def test_sparse_counts_sweeps_to_the_stationary_exit(self):
        """Count each world's sweeps to its first stationary sweep, bitwise outputs, eager and replayed."""
        from newton.tests.test_feather_pgs_sparse_pgs import _problem  # noqa: PLC0415

        device = wp.get_device("cuda:0")
        cases = (
            ((43, 18, False, None), {}, 1.0),
            ((43, 18, True, None), {}, 0.7),
            ((43, 18, False, None), {"active_rows": True}, 1.0),
            ((3, 3, False, "late_activation"), {"lanes_per_world": 16}, 1.0),
        )
        for (dofs, support, seeded, activity), options, omega in cases:
            with self.subTest(dofs=dofs, seeded=seeded, activity=activity, options=options):
                problem = _problem(dofs, support, seeded, contact_activity=activity)
                case = _SparseCase(device, problem, options, omega)
                exact, counted = case.kernel(), case.kernel(SWEEPS)
                outputs = []
                for budget in range(BUDGET + 1):
                    case.run(exact, budget)
                    outputs.append(case.read())
                allowed = _expected_counts(outputs)
                operand = _readout(device, case.worlds)
                case.run(counted, BUDGET, operand)
                for actual, expected in zip(case.read(), outputs[BUDGET], strict=True):
                    for actual_array, expected_array in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(actual_array, expected_array)
                _assert_counts(self, operand, allowed, solved=range(case.worlds))
                # Graph replays add one record per replay to the captured operand.
                operand = _readout(device, case.worlds)
                with wp.ScopedCapture(device=device) as capture:
                    case.run(counted, BUDGET, operand)
                for _ in range(2):
                    wp.capture_launch(capture.graph)
                for actual, expected in zip(case.read(), outputs[BUDGET], strict=True):
                    for actual_array, expected_array in zip(actual, expected, strict=True):
                        np.testing.assert_array_equal(actual_array, expected_array)
                _assert_counts(self, operand, allowed, solved=range(case.worlds), repeats=2)


if __name__ == "__main__":
    unittest.main()
