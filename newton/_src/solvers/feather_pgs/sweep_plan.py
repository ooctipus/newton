# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The sweep (BACKBONE 2): which worlds each schedule claims, the impulses it starts from and carries, the launches.

:class:`Sweep` owns the solve of one step:

- the sweeps that own their worlds, each a configuration (:class:`.sweep.SweepConfig`) the plan binds from the class
  plan's choices, the laws and the placement, built by the one factory (:func:`.sweep.sweep_kernel`), and their streams
  (:meth:`Sweep.build`, :meth:`Sweep.open_streams`);
- the claims: the worlds the row pass left to each owner (:meth:`Sweep.claim_worlds`), none of them one whose rows all
  separate;
- the warm start: the normal impulses gathered by contact identity (:meth:`Sweep.warm_start`), and what a step
  carries to the next (:meth:`Sweep.carry`);
- the launches, one bound launch a sweep (:class:`SweepLaunch`), in line or on the claims' streams
  (:meth:`Sweep.solve`): the step holds no case;
- the contact forces the impulses export (:meth:`Sweep.forces`).

The sweeps' mathematics lives in :mod:`.sweep` and the route modules; the schedule of case K2 in :mod:`.sweep_levels`.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

import numpy as np
import warp as wp

from ...core.execution import Beside, Buckets, Queue, shape, staged_launch
from ...core.memory import L1_LINE_BYTES, STATIC_SHARED_BYTES, Place, Staging, arch_budget, device, resident_blocks
from . import (
    class_plan,
    packed_rows,
    row_slots,
    sweep_levels,
    sweep_routes,
    sweep_routes_diag,
    sweep_routes_sparse,
    sweep_routes_tiers,
    sweep_units,
    walk_rows,
)
from .contact_forces import compute_contact_linear_force_from_impulses, pack_contact_linear_force_as_spatial
from .contact_input import bind as bind_contact_input
from .contact_input import bind_routes as bind_contact_routes
from .field_group import Field, FieldGroup
from .friction_patches import patch_routes, patch_row_law
from .path_selection import json_value, kernel_key
from .region_sweep import PAIR_SIDE, Regions
from .solve_policy import QUIET_UNITS, UNIT_ROUNDOFF, SolvePolicy, SolveReadoutRecord
from .sweep import EXACT, FREE_HEAD, FRICTION_METRIC_FLOATS, LevelLaw, SweepConfig, sweep_kernel
from .sweep_levels import (
    _get_mark_independent_sparse_contact_candidates_kernel,
    _get_sparse_contact_levels_kernel,
)
from .tree_scan import classes_half
from .warm_start import (
    bind_carry,
    carry_contacts,
    forget_carried_contacts,
    gather_carried_contacts,
    reset_world_impulses,
    row_lanes,
)

_COLORED = {
    "levels": LevelLaw(EXACT),
    "active_rows": False,
    "contact_units": False,
    "lanes_per_world": 32,
    "block_warps": 1,
}
"""The colored mapping's fields over the warp mapping's."""

DENSE_ROUTE, FREE_ROUTE = 0, 1
"""The patch rows' routes (:meth:`Sweep.patch_row_arrays`, a contact's ``path``): the line's dense rows and the free
bodies' rows."""

FRICTION_METRIC = FieldGroup(
    Field("friction_metric", wp.float32, ("line", "contact", "metric"), owner="placement"),
    Field("friction_arrivals", wp.int32, ("line", "contact"), owner="placement"),
)
"""Where spin rows may appear, a world can take the colored mapping or K1 fuses contact units, each friction contact's
record, formed once per launch (:func:`.sweep.friction_record_stage`, :func:`.walk_rows.contact_record`,
:func:`.sweep.friction_metric_stage`): a slot per row of the row store's line. A record sits at its contact's normal
row over three, or at its unit's place, and under friction patches every contact's normal row is a unit (only a
patch's anchor carries a friction pair), so a world's records reach as many slots as it holds rows. Where the one
writer forms a dense contact's record (:func:`.walk_rows.store_contact_record`) from rows two lane groups wrote, each
group's arrival at its slot's word (``friction_arrivals``, zero between launches) tells the last one to form it."""


__all__ = ["Sweep"]

GROUP_THREADS = 256
"""Threads of a block of a group form's start and way back (:func:`group_velocity`)."""


@wp.kernel(enable_backward=False, module="unique")
def group_velocity(
    back: int,
    general_world_count: wp.array[int],
    general_worlds: wp.array[int],
    island_first: wp.array2d[wp.int32],
    forms: int,
    turns: int,
    carried: int,
    dofs: int,
    world_dof_indices: wp.array2d[int],
    sweep_velocity: wp.array2d[float],
    tree_runs: wp.array2d[int],
    du: wp.array[float],
):
    """A group form's start (``back`` 0) or way back (1) over its bucket's worlds, a coordinate of a world a thread
    (launch tiled over the bucket's capacity times ``dofs``): the start clears each world's velocity change and, by
    ``turns``, its turns (1: a tree's count a coordinate, the grouped form's; 2: a body's 64-bit velocity word a
    coordinate, no unit ran, the colored units'); the way back adds the change into the walk's ``du``; where the warm start ``carried``
    its seed the start takes each coordinate's change from the walk's ``du`` (:func:`.factor.walk.walk_seed_kernel`) and
    the way back writes it there. With ``forms``
    (the colored units' three forms over one bucket) a world whose form at the pass is its block
    (:func:`.sweep_units.group_word`) is the block's, which clears and adds its own. Each coordinate takes the step the
    world's block took in the kernel, so the result is the same bits."""
    item, t = wp.tid()
    i = item * wp.block_dim() + t
    k = i // dofs
    if k >= general_world_count[0]:
        return
    world = general_worlds[k]
    if forms != 0 and island_first[world, island_first.shape[1] - 1] == 0:
        return
    d = i - k * dofs
    dof = world_dof_indices[world, d]
    if back != 0:
        if dof >= 0:
            if carried != 0:
                du[dof] = sweep_velocity[world, d]
            else:
                du[dof] += sweep_velocity[world, d]
        return
    start = float(0.0)
    if carried != 0 and dof >= 0:
        start = du[dof]
    sweep_velocity[world, d] = start
    if turns == 1:
        tree_runs[world, d] = 0
    elif turns == 2:
        tree_runs[world, 2 * d] = 0
        tree_runs[world, 2 * d + 1] = -1


@dataclasses.dataclass(frozen=True)
class SweepLaunch:
    """One sweep's launch, bound once by the plan (:meth:`Sweep.build`): its configuration and kernel, the layer's
    shape of its work over its worlds (``grid`` blocks of ``block`` threads), and the operands it takes beside the
    step's (:meth:`Sweep._operands`), read at each launch (``named``): its claim's bucket, its placement's arrays, the
    walk."""

    config: SweepConfig
    kernel: wp.Kernel
    grid: int
    block: int
    named: Callable[[], dict]
    stage: int = 0
    """The launch's dynamic shared memory [B] where it stages less than its kernel declares (a two-head sweep's first
    launch, :attr:`.sweep_routes.RowPlaces.wide_slots`); 0: the kernel's own."""
    formed: bool = False
    """The launch forms records from the rows' entries alone (the colored units' friction records ahead of their sweep,
    :meth:`Sweep._block_records`): a substep that holds its rows (:func:`.step_plan.free_row_life`) keeps the forming
    substep's."""


class Sweep:
    """The solve of one step, with the owners that claim their worlds (see the module's docstring).

    Args:
        model: The solver's model.
        options: The checked options.
        forest: The forest plan.
        laws: The row laws.
        placement: The placement.
        factor: The tree factor.
        classes: The class plan (:class:`.class_plan.ClassPlan`): its choices, from which the plan binds the sweeps.
        pins: The test-only route pins (:class:`.route_table.Pins`).
    """

    def __init__(self, model, options, forest, laws, placement, factor, classes, pins):
        self.model = model
        self.options = options
        self.forest = forest
        self.laws = laws
        self.placement = placement
        self.factor = factor
        self.classes = classes
        self.pins = pins
        # Every sweep compiles the exit law and the policy's readout.
        self.policy = SolvePolicy(readout=options.diagnostics.solve_readout)
        self.readout = SolveReadoutRecord(self.policy)
        # The warm start carries contacts' impulses: its gather sums each body's carried wrench (a joint's six
        # integers, warm_start.gather_carried_contacts), which the seed pass walks into the walk's du.
        self.carried = bool(options.contact_identity)
        self.carried_wrench = (
            wp.zeros((max(int(model.joint_count), 1), 6), dtype=wp.int64, device=model.device) if self.carried else None
        )

    def place_diagonal(self, choice) -> None:
        """Case K2, a tree beside a star: each world's dense arm's offset and group, from the class plan's choice
        (:class:`.class_plan.Diagonal`, ``None`` where the class is another case)."""
        model, placement, chosen = self.model, self.placement, choice is not None
        placement.sparse_diagonal_dense_offsets = wp.array(
            choice.dense_offsets if chosen else np.zeros(1, dtype=np.int32), dtype=wp.int32, device=model.device
        )
        placement.sparse_diagonal_dense_groups = wp.array(
            choice.dense_groups if chosen else np.zeros(1, dtype=np.int32), dtype=wp.int32, device=model.device
        )

    def place_packed(self, choice) -> None:
        """Case K1, a single tree: native sparse factors with independent rigid-body response blocks, from the class
        plan's choice (:class:`.class_plan.Packed`, ``None`` where the class is another case). Its rows are the one
        store's (the packed rows, :mod:`.packed_rows`), placed with every class's, so its sweep is built with its
        writer (:meth:`plan_support_walk`)."""
        self.support_rows = self.support_units_kernel = self._support_sink = None
        self.support_units = None
        self.leaves = False
        self.placement.friction_metric = self.placement.friction_arrivals = None
        # Where the sweep reads no record, the writers form none: stand-ins they never write.
        self.no_records = self.writer_records = wp.zeros((1, 1, 1), dtype=wp.float32, device=self.model.device)
        self.writer_arrivals = wp.zeros((1, 1), dtype=wp.int32, device=self.model.device)
        self.sparse_sweep = self.sparse_kernel = None

    def plan_support_walk(self) -> None:
        """Case K1 on the walk (FL3.4): the class's writer and sweep, once the factor holds the walk
        (:meth:`.tree_factor.TreeFactor.plan_walk`) and the placement its packed rows
        (:meth:`.placement.Placement.allocate_packed_rows`).

        The class's tree (every articulation of the factored size shares it) is baked into the writer's walkers
        (:func:`.walk_rows.support_rows_kernel`), which store the rows into the packed rows in their layout, by class or
        by side, a footprint at its rank in its side's support mask (a bit a tree coordinate). The writer's first launch
        (:func:`.walk_rows.support_units_kernel`) lists the step's units, a world's lane group of
        :data:`.walk_rows.SUPPORT_UNIT_LANES` over its rows; its walkers stride over the list on lanes sized to the GPU
        (:func:`.walk_rows.support_threads`). The release is the factor's (:attr:`.factor.walk.WalkTrees.release`), built
        by :func:`.walk_rows.walk_release_kernel`. The sparse sweep reads the rows in the same layout and adds its change
        into the walk's ``du``, which the step's one leave walks down (:func:`.factor.walk.walk_leave_kernel`).

        Raises:
            ValueError: For a factored size whose articulations do not share one tree.
        """
        model, forest, factor, placement = self.model, self.forest, self.factor, self.placement
        size = self.classes.packed_size
        arts = forest.group_to_art_host[size]
        # The group's tree: its articulations' walking classes' one path table.
        classes = factor.walk_classes
        tables = {
            (classes[cls].parent, classes[cls].first) if cls >= 0 else None for cls in factor.walk_class_host[arts]
        }
        if len(tables) != 1 or None in tables:
            raise ValueError("The native sparse factor's articulations must share one tree")
        parent, first = next(iter(tables))
        # Each body's and coordinate's support mask: its root path's coordinates, a bit each.
        node_mask = packed_rows.path_masks(parent, first)
        body_mask = np.zeros(max(int(model.body_count), 1), dtype=np.uint64)
        starts, child = model.articulation_start.numpy(), model.joint_child.numpy()
        for art in arts.tolist():
            joints = child[starts[art] : forest.articulation_joint_end_host[art]]
            body_mask[joints[joints >= 0]] = node_mask[joints >= 0]
        self.support_masks = (
            wp.array(body_mask, dtype=wp.uint64, device=model.device),
            wp.array(np.repeat(node_mask, np.diff(first)), dtype=wp.uint64, device=model.device),
        )
        layout = "classes" if placement.classed else "dense" if placement.packed_dense else "sides"
        one_tree = self._one_tree() and not np.any(
            forest.articulation_world_dof_offset.numpy()[forest.response_dof_count > 0]
        )
        if one_tree and placement.classed and placement.row_classes.class_dof.shape[1] != placement.packed_support:
            # A row of one tree holds one side: its class's table holds the rows' width.
            raise RuntimeError("A world of one tree reads its rows' classes at the rows' width")
        torsion = bool(self.laws.spin_rows)
        self.support_lanes = walk_rows.support_lanes(forest.world_count, placement.dense_max_constraints, model.device)
        arch = model.device.arch
        self.support_units_kernel = walk_rows.support_units_kernel(4 if torsion else 3, self.support_lanes, arch)
        self.support_rows = walk_rows.support_rows_kernel(
            parent,
            first,
            layout,
            torsion=torsion,
            half=classes_half(walk for walk in factor.walk_classes if (walk.parent, walk.first) == (parent, first)),
            device_arch=arch,
        )
        # Contact torsion: each friction contact's spin row is the fourth of its unit (the laws' torsion). Where every
        # world holds one tree at its first coordinate, a row's one side starts there (``sides`` off).
        self.sparse_sweep = sweep_routes_sparse.SparseSweep(
            placement.dense_max_constraints,
            forest.max_world_dofs,
            placement.packed_support,
            **dict(self.classes.packed.sweep),
            layout=layout,
            sides=not one_tree,
            carried=self.carried,
            linked_rows=True,
            device_arch=arch,
            **self.law_fields,
        )
        self.sparse_kernel = self.sweep("sparse_pgs", self.sparse_sweep)

    def support_sink(self, solver) -> walk_rows.RowSink:
        """Case K1: what its writer reads and writes besides each unit's seeds (:class:`.walk_rows.RowSink`): the packed
        rows' sink (:func:`.walk_rows.packed_sink`) and the support masks, bound once: every array is the placement's
        for the solver's life."""
        if self._support_sink is None:
            sink = walk_rows.packed_sink(solver)
            sink.body_mask, sink.dof_mask = self.support_masks
            self._support_sink = sink
            worlds, capacity = sink.entries.shape[0], sink.entries.shape[1]
            self.support_units = walk_rows.unit_list(
                worlds, capacity, self.model.device, spin_rows=bool(self.laws.spin_rows)
            )
            self.support_threads = walk_rows.support_threads(worlds * capacity, self.model.device)
        return self._support_sink

    def place_tiers(self, choice) -> None:
        """Case K4, the Jacobi tiers: their in-kernel response's trees, from the class plan's choice
        (:class:`.class_plan.Tiers`, ``None`` where the class is another case)."""
        if choice is not None:
            self.placement.ink_meta = wp.array(choice.meta.reshape(-1), dtype=wp.int32, device=self.model.device)

    def _tier_frame(self) -> tuple[int, int]:
        """Each of the tiers' trees' slip capacity (:meth:`.tree_factor.TreeFactor.slip_capacity`): the release its rows
        and leave compile, none where no tree of that size holds a limited drive."""
        na, nb = self.classes.tiers.sizes[0], self.classes.tiers.sizes[1]
        return tuple(
            self.factor.slip_capacity(self.forest.group_to_art[size].numpy()) if size else 0 for size in (na, nb)
        )

    def _parallel_tier_sweeps(self, tiers) -> tuple[list[int], str, str]:
        """Return each parallel tier's sweep budget, the rule that set it, and why (``routes.sweep.tiers``).

        ``tiers`` lists ``(rows, min_rows)`` per tier. Every tier, under either friction law, sweeps
        :func:`.sweep_routes_tiers.tier_sweeps` of its row bound: the equal-accuracy rule, from ``pgs_iterations``
        at construction. A world stops earlier under the sweeps' exit law. A test pin (``tier_sweeps``) sets every
        tier's budget.
        """
        pinned = self.pins.tier_sweeps
        if pinned is not None:
            return [int(pinned)] * len(tiers), "pinned", f"A test pin sets every tier's budget (tier_sweeps={pinned})."
        reason = (
            f"auto: a tier serving up to R rows sweeps ceil({sweep_routes_tiers.TIER_SWEEPS_PER_ITERATION} * "
            f"pgs_iterations * sqrt(R / 32)) times with pgs_iterations={int(self.options.pgs_iterations)}, at most "
            f"{sweep_routes_tiers.TIER_SWEEPS_CAP}; a world stops earlier under the sweeps' exit law."
        )
        return [sweep_routes_tiers.tier_sweeps(rows, self.options.pgs_iterations) for rows, _ in tiers], "auto", reason

    @property
    def law_fields(self) -> dict:
        """The row laws every sweep configuration compiles (:class:`.sweep.SweepConfig`): the solve policy, material
        contacts, spin rows and the free-body contact rows' spring."""
        return {
            "solve_policy": self.policy,
            "material": bool(self.laws.set.material),
            "torsion": bool(self.laws.spin_rows),
            "free_spring": self.laws.free_contact_omega_dt,
        }

    def sweep(
        self, route: str, config: SweepConfig, readout_budget: int | None = None, shares: wp.Kernel | None = None
    ) -> wp.Kernel:
        """Build the sweep of ``config`` (:func:`.sweep.sweep_kernel`) and allocate its readout counters, outside any
        graph capture.

        Args:
            route: Owner of the sweep in the records, such as ``"sparse_pgs"``.
            config: The sweep's configuration, its laws :attr:`law_fields`.
            readout_budget: The sweep budget the kernel compiles in (a parallel tier's), or ``None`` for the
                solver's iteration counts.
            shares: The mapping's kernel whose readout counters this one shares (a dense head's launch,
                :meth:`_dense_heads`: one sweep).
        """
        kernel = sweep_kernel(config)
        self._register(route, kernel, readout_budget, shares)
        return kernel

    def _register(
        self, route: str, kernel: wp.Kernel, readout_budget: int | None, shares: wp.Kernel | None = None
    ) -> None:
        policy = self.policy
        budget = int(self.options.pgs_iterations if readout_budget is None else readout_budget)
        self.readout.register(
            kernel,
            route,
            readout=policy.readout if policy.counts else None,
            world_count=int(self.forest.world_count),
            budget=max(budget, 1),
            device=self.model.device,
            shares=shares,
        )

    def build(self) -> None:
        """Build the sweeps."""
        model = self.model
        device_arch = model.device.arch

        # The sweeps start from the closed loop's projection (the kept rows' impulses), and where the warm start carries
        # contacts' impulses from the walk's du, which its seed pass fills (factor.walk.walk_seed_kernel).
        self.seeded = bool(self.factor.eliminates)
        diagonal = self.classes.diagonal
        sparse_contact_schedule = diagonal is not None and diagonal.units
        self.sparse_contact_marker = (
            _get_mark_independent_sparse_contact_candidates_kernel(
                self.classes.diagonal_size,
                device_arch,
                torsion=self.laws.spin_rows,
            )
            if sparse_contact_schedule
            else None
        )
        self.sparse_contact_schedule = (
            _get_sparse_contact_levels_kernel(
                self.placement.dense_max_constraints,
                self.forest.max_world_dofs,
                device_arch,
                build_serial_contacts=diagonal.speculative_batches,
                torsion=self.laws.spin_rows,
            )
            if sparse_contact_schedule
            else None
        )
        self.diagonal_sweep = self.sparse_diagonal_kernel = None
        # The sparse diagonal's launches: each dense head's (the worlds whose live rows it holds), then its own at the
        # capacity (the worlds past every head; _dense_heads), one sweep: each head's kernel counts its solves into the
        # capacity's readout.
        self.diagonal_heads = ()
        if diagonal is not None:
            *heads, self.diagonal_sweep = self._dense_heads(
                sweep_routes_diag.DiagonalSweep(
                    self.placement.dense_max_constraints,
                    self.forest.max_world_dofs,
                    diagonal.dense_size,
                    device_arch,
                    speculative_contact_batches=diagonal.speculative_batches,
                    levels=LevelLaw(EXACT) if diagonal.units else LevelLaw(),
                    **self.law_fields,
                ),
                int(self.forest.world_count),
            )
            self.sparse_diagonal_kernel = self.sweep("sparse_diagonal", self.diagonal_sweep)
            self.diagonal_heads = tuple(
                (head, self.sweep("sparse_diagonal", head, shares=self.sparse_diagonal_kernel)) for head in heads
            )
        row_by_row = self.sparse_diagonal_kernel is not None
        mapped = (self.laws.spin_rows or self.placement.free_contact_rows) and (self.classes.mf_sweeps or row_by_row)
        if mapped or (self.sparse_sweep is not None and self.sparse_sweep.records):
            # Static storage for graph capture: the friction contacts' records, formed per launch by the sweeps that
            # read them (sweep.friction_record_stage) or by K1's writer (walk_rows.contact_record).
            self.placement.arrays.allocate(
                FRICTION_METRIC,
                line=self.placement.lines,
                contact=self.placement.row_pitch,
                metric=FRICTION_METRIC_FLOATS,
            )
        self.mf_gs_kernel = None
        # The warp mapping's launches before its own (its sweep at the capacity, the last): the dense heads'
        # (_dense_heads), each with its config, kernel, records config and records kernel.
        self.dense_heads = ()
        # The general sweep's dense friction records, formed by a launch of its text without its sweeps ahead of it
        # (sweep_routes.GeneralSweep.formed), where it forms them.
        self.general_records = None
        self.mf_records_kernel = None
        # The free bodies' contacts as regions (region_sweep.Regions), where the general sweep takes every world.
        self.regions = None
        # The colored mapping of the matrix-free sweep and its units, when a world can take it.
        self.mf_colored_kernel = None
        self.colored_units = None
        # The colored units' group form beside the block (a world takes it where its colors pass the block's threads),
        # and its rounds form (where its units that change nothing outnumber the rounds that pass them).
        self.colored_group_sweep = None
        self.mf_colored_group_kernel = None
        self.colored_rounds_sweep = None
        self.mf_colored_rounds_kernel = None
        # The dense line by colors of groups (sweep_routes.group_rows), when a world of many trees can take it.
        self.grouped_sweep = None
        self.mf_grouped_kernel = None
        # The block forms' friction records (the colored units', a grouped world's), formed by a launch of their text
        # without the sweeps ahead of them, spread over each world's group of blocks (GeneralSweep.spread): each
        # form's records config, kernel and blocks a world.
        self.block_records = {}
        self.claim_grouped = -1
        self.region_slot = None
        self.general_active_reason = None
        # The Jacobi tiers ahead of the matrix-free sweep (their SweepLaunch each).
        self.tiers = []
        self.par_tiers = []
        # The claims' worlds (sweep_levels.claim_worlds): a bucket a tier, then the general sweep's.
        self.claims = None
        # The general sweep's velocity lines where it keeps its velocity change in global memory (_velocity_lines).
        self.sweep_velocity = None
        # Blocks a world of the colored launch (sweep_routes.worlds' ranks) and their job words (region_phase,
        # _colored_units), where a world's region levels or colored units may outgrow its block.
        self.world_blocks = 1
        # Blocks a world of the grouped launch, where a world's colors of groups may outgrow its block, and the turns of
        # either launch's group (_tree_runs: a line a world, a tree's count at its first coordinate, a free body's
        # velocity words at its coordinates).
        self.grouped_blocks = 1
        self.tree_runs = None
        self.wide_jobs = None
        # A colored block's dense rows' runs: a head a world, and the runs' records in the row store
        # (sweep_units.dense_run_build).
        self.dense_runs = self.dense_run_rows = None
        self.claims_beside = None
        # The one writer's EMIT sink (walk_rows.RowSeeds): none until a tier walks its rows.
        self.placement.row_seeds = walk_rows.row_seeds(self.placement, 0, 0, sweep_routes_tiers.TIER_ROWS)
        if self.classes.mf_sweeps:
            # Test pins put row operands in place: the free bodies' impulses ("streamed"), or every row's record and
            # impulses ("line"); the stage places the others (memory.stage, through the layer's shape).
            line = self.pins.mf_storage == "line"
            in_place = Place.GLOBAL if line or self.pins.mf_storage == "streamed" else Place.SHARED
            pinned = sweep_routes.RowPlaces(
                Place.STREAMED if line else Place.SHARED, in_place, Place.GLOBAL if line else Place.SHARED
            )
            parallel_rows = self.classes.tier_rows
            # The warp mapping: the placement's rows, the sparse sweep's rule for the enumeration and units, lanes by the
            # rows' support where the stage a world keeps alone fits a warp's worlds (two warps a block where theirs
            # do), and the places the stage gives the mapping's launch.
            budget = arch_budget(device_arch)
            support_lanes = sweep_routes.world_lanes(
                self.placement.packed_support, free_rows=bool(self.placement.free_contact_rows)
            )
            small = support_lanes if support_lanes < 32 else 0
            general = functools.partial(
                sweep_routes.GeneralSweep,
                self.placement.dense_max_constraints,
                self.placement.mf_max_constraints,
                self.forest.max_world_dofs,
                device_arch,
                places=pinned,
                max_row_dofs=self.placement.packed_support,
                seeded=self.seeded,
                carried=self.carried,
                wide_rows=self.placement.packed_dense == packed_rows.WIDE,
                support_classes=self.placement.classed,
                contact_units=self.pins.contact_units == "triplets" and not small,
                free_rows=bool(self.placement.free_contact_rows),
                one_tree=self._one_tree(),
                split=self.placement.split_records,
                topology=self.placement.topology_kinds,
                **self.law_fields,
            )
            # The world's velocity change in the block's stage where the block holds it beside every other operand at
            # its alternative place, else (a world past a block's reach) in a line of global memory a world, read and
            # written as the stage's (RowPlaces.velocity); a test pin puts it there.
            if self.pins.velocity in ("global", "marks") or not sweep_routes.velocity_fits(general(), budget):
                pinned = dataclasses.replace(pinned, velocity=Place.GLOBAL)
                general = functools.partial(general, places=pinned)
            self.sweep_velocity = self._velocity_lines(general())
            active_rows, self.general_active_reason = class_plan.active_rows_rule(
                self.pins, small_world_lanes=small, fits=lambda: general(active_rows=True).staging().fits(budget)
            )
            general = functools.partial(general, active_rows=active_rows)
            worlds = self.forest.world_count
            alone = self._staged(general(), worlds)
            lanes, block_warps = 32, 1
            if model.device.is_cuda:
                if dataclasses.replace(alone, lanes_per_world=support_lanes).staging().fits(budget):
                    lanes = support_lanes
                pair = dataclasses.replace(alone, lanes_per_world=lanes, block_warps=sweep_routes.BLOCK_WARPS)
                if pair.staging().fits(budget):
                    block_warps = pair.block_warps
            declared = general(lanes_per_world=lanes, block_warps=block_warps)
            *general_heads, self.general_sweep = self._dense_heads(self._staged(declared, worlds), worlds)
            # The colored mapping takes the worlds the unit builder's rule picks at every pack
            # (sweep_units.COLORED_RULE), among those whose free bodies and row capacity admit it: built, with a
            # storage slot each, for those worlds only, it runs beside the one-warp mapping. More of them than the
            # device holds colored blocks run in waves, which scales the rule (ColoredRule.at_scale).
            rule = sweep_units.COLORED_RULE
            # The colored mapping sweeps the free bodies' run, which exists only where a world can take it.
            capable = np.zeros(0, dtype=np.int32)
            if self.placement.free_contact_rows:
                capable = sweep_units.capable_worlds(
                    self.forest.free_rigid_per_world, self.placement.mf_max_constraints, rule
                )
            if model.device.is_cuda and capable.size > 0:
                found = device(model.device)
                # The block's shape (its units).
                colored_work = dataclasses.replace(self.general_sweep, **_COLORED).work()
                rule = rule.at_scale(capable.size, shape(colored_work, found).blocks_per_sm * found.sms)
                capable = sweep_units.capable_worlds(
                    self.forest.free_rigid_per_world, self.placement.mf_max_constraints, rule
                )
            # Its contact units' builder reads packed or split records (a unit holds its sides whole); a test pin keeps
            # the free bodies' contacts regions.
            colored = bool(model.device.is_cuda and capable.size > 0 and self.pins.units)
            # The free bodies' contacts are regions where no world can take the colored mapping's contact units; the
            # sweeps then start from rest (the warm start by contact identity seeds rows).
            if (
                self.placement.free_contact_rows
                and not colored
                and self.pins.regions
                and not self.options.contact_identity
                and self.factor.walk_arts is not None
                and self.forest.free_rigid_body_count > 0
            ):
                self.regions = Regions(
                    model, self.forest, self.placement, self.factor, self.options, leave_out=self.pins.left_regions
                )
                # The region visit holds more values than the register line of two warps a block keeps in registers
                # (sweep_routes.WARP_LINE): a sweep that visits regions takes one warp a block and no line.
                *general_heads, self.general_sweep = self._dense_heads(
                    self._staged(dataclasses.replace(declared, regions=True, block_warps=1), worlds), worlds
                )
            # The colored mapping's block takes its worlds' regions where their contacts are regions (a world that
            # forms pair blocks keeps the warp, whose lanes team on them, region_sweep.PAIR_SIDE).
            self.region_slot = None
            if self.regions is not None and model.device.is_cuda and self.pins.region_block:
                capable = capable[np.asarray(self.forest.free_rigid_per_world)[capable] > int(PAIR_SIDE)]
                capable = capable.astype(np.int32)
                colored = capable.size > 0
                if colored:
                    slot = np.full(self.forest.world_count, -1, dtype=np.int32)
                    slot[capable] = np.arange(capable.size, dtype=np.int32)
                    self.region_slot = wp.array(slot, dtype=wp.int32, device=model.device)
            colored_sweep = group_sweep = None
            if colored:
                colored_declared = dataclasses.replace(declared, regions=self.regions is not None, **_COLORED)
                # A world past the block's reach keeps its velocity change in its line of global memory, read and
                # written as the stage's (RowPlaces.velocity), as the warp mapping's does.
                places = dataclasses.replace(colored_declared.places, velocity=Place.GLOBAL)
                reach = colored_declared.places.velocity is not Place.SHARED or not sweep_routes.velocity_fits(
                    colored_declared, budget
                )
                if reach:
                    # Its bodies' marks after the velocity change in its line where the block cannot hold them
                    # either (RowPlaces.marks).
                    if self.pins.velocity == "marks" or not sweep_routes.velocity_fits(
                        dataclasses.replace(colored_declared, places=places), budget
                    ):
                        places = dataclasses.replace(places, marks=Place.GLOBAL)
                    colored_declared = dataclasses.replace(colored_declared, places=places)
                # A world's block flows its regions (_region_flow) or runs its units (_colored_units) with its
                # velocity change and its bodies' marks in its stage. Where its free bodies outnumber the block's
                # threads (so a level of regions or a color of units can be wider than its block: neither shares a
                # body) a world can take the device's blocks beside its own, as many each as the device holds over
                # the worlds (their own form's stage, which holds no marks), every operand its blocks share in global
                # memory (the units' impulses too, which any of them may visit, and the dense rows' records and
                # impulses, whose runs they may take; the regions publish theirs). The units' group is a form of its
                # own beside the block, which a world takes at a pack where its colors are wider than the block
                # (sweep_units.takes_group, from the builder's counts); the regions' group replaces the block for a
                # world past its reach.
                found = device(model.device)
                if self.region_slot is None:
                    places = dataclasses.replace(
                        places,
                        metadata=Place.STREAMED,
                        impulses=Place.GLOBAL,
                        dense_impulses=Place.GLOBAL,
                        free_slots=0,
                        wide_slots=0,
                    )
                grouped = dataclasses.replace(colored_declared, places=places, world_blocks=True)
                held = shape(grouped.work(), found).blocks_per_sm
                group = held * found.sms // int(capable.size)
                bodies = int(np.asarray(self.forest.free_rigid_per_world)[capable].max())
                regions = self.region_slot is not None
                if (
                    group > 1
                    and bodies > sweep_routes.COLORED_THREADS
                    and self.pins.world_group
                    and (reach or not regions)
                ):
                    self.world_blocks = group
                    self.wide_jobs = wp.zeros(
                        self.forest.world_count * sweep_routes.WIDE_JOB, dtype=wp.int32, device=model.device
                    )
                    if regions:
                        colored_declared = grouped
                    else:
                        # The units' bodies' velocity words (the grouped form's tree counts' array).
                        self.tree_runs = self._tree_runs()
                        colored_declared = dataclasses.replace(colored_declared, group_beside=True)
                        # Its dense rows' runs where a capable world holds a tree that is not a free body.
                        forest = self.forest
                        trees = forest.articulation_world[
                            (forest.is_free_rigid_host == 0) & (forest.response_dof_count > 0)
                        ]
                        grouped = dataclasses.replace(grouped, trees=bool(np.isin(trees, capable).any()))
                        group_sweep = self._staged(grouped, capable.size)
                # The general sweep's lines where they hold the colored forms', else the colored forms'.
                lines = self._velocity_lines(group_sweep or colored_declared)
                if lines.size > self.sweep_velocity.size:
                    self.sweep_velocity = lines
                colored_sweep = self._staged(colored_declared, capable.size)
                self.dense_runs, self.dense_run_rows = self._dense_runs(colored_sweep)
            # A world of many trees on the dense line: its contact rows by colors of groups (row_slots.RowGroups), a
            # block a world, a color's groups a warp each, for the worlds whose trees can meet the colored mapping's
            # rule (a color holds a group of the busiest tree: at least groups / trees share one), each taking it at
            # a reservation where its groups do; the others keep the warp mapping.
            grouped_worlds = self._grouped_worlds()
            grouped_sweep = None
            if grouped_worlds.size > 0:
                grouped_declared = self._grouped(declared)
                # A color holds at most a group a tree, so a world holds a color wider than its block's warps only
                # where its trees outnumber them: such worlds take the device's blocks beside their own, as many each
                # as the device holds over the worlds and their widest color can use, with every operand the group's
                # blocks read or write in global memory.
                trees = np.bincount(
                    self.forest.articulation_world[self.forest.response_dof_count > 0],
                    minlength=self.forest.world_count,
                )[grouped_worlds]
                found = device(model.device)
                held = shape(grouped_declared.work(), found).blocks_per_sm
                wanted = -(-int(trees.max()) // sweep_routes.GROUP_WARPS)
                group = min(held * found.sms // int(grouped_worlds.size), wanted)
                # A world that wants more blocks than the device holds takes more warps a block, a group each at
                # once, up to the line its block holds (GROUP_WARPS_MOST); a world the device holds keeps its block's.
                warps = sweep_routes.GROUP_WARPS
                if wanted > group:
                    warps = min(sweep_routes.GROUP_WARPS_MOST, -(-int(trees.max()) // group))
                if group > 1 and self.pins.world_group:
                    self.grouped_blocks = group
                    self.tree_runs = self._tree_runs()
                    places = dataclasses.replace(
                        grouped_declared.places,
                        metadata=Place.STREAMED,
                        dense_impulses=Place.GLOBAL,
                        velocity=Place.GLOBAL,
                    )
                    # Each warp's window holds a group's most rows and the rows its tests read past them, and the
                    # block the classes' table, where the stage holds them (sweep_routes.row_window).
                    grouped_declared = dataclasses.replace(
                        grouped_declared,
                        places=places,
                        world_blocks=True,
                        group_warps=warps,
                        window_rows=row_slots.group_row_bound(model) + sweep_routes.WINDOW_AHEAD,
                        class_entries=int(self.placement.row_classes.class_dof.size) if self.placement.classed else 0,
                    )
                    if self.wide_jobs is None:
                        self.wide_jobs = wp.zeros(
                            self.forest.world_count * sweep_routes.WIDE_JOB, dtype=wp.int32, device=model.device
                        )
                    if self.sweep_velocity.size < self.forest.world_count * self.forest.max_world_dofs:
                        self.sweep_velocity = self._velocity_lines(grouped_declared)
                grouped_sweep = self._staged(grouped_declared, grouped_worlds.size)
                if grouped_sweep.window_rows and not grouped_sweep.windowed:
                    # The stage places a window's parts by size: where a warp's window of every part does not fit,
                    # its records and impulses, the entries read at their place.
                    grouped_sweep = self._staged(
                        dataclasses.replace(grouped_declared, window_entries=False), grouped_worlds.size
                    )
            # The streamed rows' records, in the worlds the sweeps and the unit builder read: one layout, which every
            # sweep reads whatever its own stage holds, with the dense rows' where any sweep streams theirs.
            staged = [
                sweep
                for sweep in (
                    *general_heads,
                    self.general_sweep,
                    colored_sweep,
                    group_sweep,
                    grouped_sweep,
                )
                if sweep is not None
            ]
            self.placement.allocate_row_records(
                min(sweep_routes.record_first(self.placement.dense_max_constraints, sweep.places) for sweep in staged)
            )

            # The one writer forms the dense friction contacts' records where it stages its rows and the sweeps read
            # records (walk_rows.store_contact_record); the sweeps' record stages form the free rows' alone.
            written = bool(self.laws.spin_rows) and self.placement.friction_metric is not None
            written = written and walk_rows.writer_stage(self.factor, self.placement, model.device.arch) > 0
            if written:
                self.writer_records, self.writer_arrivals = (
                    self.placement.friction_metric,
                    self.placement.friction_arrivals,
                )

            def recorded(sweep):
                return dataclasses.replace(sweep, records=self.placement.record_first, written=written)

            self.general_sweep = recorded(self.general_sweep)
            general_heads = [recorded(head) for head in general_heads]
            if self.general_sweep.torsion and not written:
                # The dense contacts' records form in a launch of their own, ahead of the sweep: the formation's
                # code (its eigen solves) leaves the sweep's, whose instruction supply bounds it (SAT). The stage is no
                # solve: it runs no sweep, so it carries no readout and no route counts it.
                self.general_records = dataclasses.replace(
                    self.general_sweep, formed="stage", solve_policy=SolvePolicy()
                )
                self.general_sweep = dataclasses.replace(self.general_sweep, formed="ahead")
                self.mf_records_kernel = sweep_kernel(self.general_records)
            self.mf_gs_kernel = self.sweep("mf_gs", self.general_sweep)
            self.dense_heads = tuple(self._head_kernels(head) for head in general_heads)
            if colored:
                colored_sweep = recorded(colored_sweep)
                colored_sweep = self._block_records("colored", colored_sweep, capable.size, model)
                self.colored_sweep = colored_sweep
                self.mf_colored_kernel = self.sweep("mf_colored", self.colored_sweep)
                group_kernel = self.mf_colored_kernel
                if group_sweep is not None:
                    # The units' group form: its own launch, the block's records and readout.
                    self.colored_group_sweep = dataclasses.replace(
                        recorded(group_sweep), formed=self.colored_sweep.formed
                    )
                    self.mf_colored_group_kernel = self.sweep(
                        "mf_colored", self.colored_group_sweep, shares=self.mf_colored_kernel
                    )
                    group_kernel = self.mf_colored_group_kernel
                    # Its rounds form, compiled from the same text (sweep_units.takes_rounds).
                    self.colored_rounds_sweep = dataclasses.replace(self.colored_group_sweep, rounds=True)
                    self.mf_colored_rounds_kernel = self.sweep(
                        "mf_colored", self.colored_rounds_sweep, shares=self.mf_colored_kernel
                    )
                # The group as resident as the less resident of its forms.
                self.world_blocks = self._resident_group(
                    self.colored_group_sweep or self.colored_sweep, group_kernel, int(capable.size), self.world_blocks
                )
                if self.colored_rounds_sweep is not None:
                    self.world_blocks = self._resident_group(
                        self.colored_rounds_sweep, self.mf_colored_rounds_kernel, int(capable.size), self.world_blocks
                    )
            if grouped_sweep is not None:
                grouped_sweep = recorded(grouped_sweep)
                self.grouped_sweep = self._block_records("grouped", grouped_sweep, grouped_worlds.size, model)
                self.mf_grouped_kernel = self.sweep("mf_grouped", self.grouped_sweep)
                self.grouped_blocks = self._resident_group(
                    self.grouped_sweep, self.mf_grouped_kernel, int(grouped_worlds.size), self.grouped_blocks
                )
            if parallel_rows > 0:
                # The producer's sink, a tier's by data and the device (sweep_routes_tiers.emits): a tier that takes EMIT
                # walks its rows from their seeds in its prologue.
                emit, sinks = self._emits(), 0
                width = sweep_routes_tiers.TIER_ROWS
                tiers = [(min(first + width, parallel_rows), first) for first in range(0, parallel_rows, width)]
                self.par_tiers = list(tiers)
                tier_sweeps, self.par_sweeps_rule, self.par_sweeps_reason = self._parallel_tier_sweeps(tiers)
                for tier_index, ((rows_, _), sweeps_) in enumerate(zip(tiers, tier_sweeps, strict=True)):
                    config = sweep_routes_tiers.TierSweep(
                        self.placement.dense_max_constraints,
                        self.placement.mf_max_constraints,
                        self.forest.max_world_dofs,
                        device_arch,
                        rows=rows_,
                        levels=LevelLaw.split(sweeps_),
                        inkernel_response=self.classes.tiers.sizes,
                        linked_rows=True,
                        frame=self._tier_frame(),
                        classes=self.factor.walk_classes,
                        **self.law_fields,
                    )
                    emits = self.pins.sink == "emit" or sweep_routes_tiers.emits(config)
                    config = dataclasses.replace(config, emit=emit and emits)
                    sinks |= int(config.emit) << tier_index
                    kernel = self.sweep("parallel_tier", config, readout_budget=sweeps_)
                    # On its own list, a tier takes a block a world of the list's capacity (its work's shape); it
                    # grid-strides over its bucket.
                    layout = shape(config.work(self.forest.world_count), device(model.device))
                    named = functools.partial(self._tier_operands, config, tier_index, layout.grid)
                    self.tiers.append(SweepLaunch(config, kernel, layout.grid, layout.block, named))
                if sinks:
                    self.placement.row_seeds = walk_rows.row_seeds(self.placement, sinks, parallel_rows, width)
            # Each sweep walks its bucket of the claims' worlds (claim_worlds), a bucket of every world's slots: a tier's,
            # the general sweep's, and with the colored mapping its candidates' (which the unit builder walks) and the
            # colored worlds' (which it appends).
            # The general sweep's buckets are its cost classes (sweep_levels.COST_CLASSES), heaviest first, by each
            # world's own cycles in the sweep's last call (world_cost, which the sweep writes).
            self.claim_general = len(self.tiers)
            classes = self.claim_general + sweep_levels.COST_CLASSES
            self.claim_candidate = classes if colored else -1
            self.claim_colored = classes + 1 if colored else -1
            self.claim_grouped = classes + (2 if colored else 0) if grouped_sweep is not None else -1
            buckets = classes + (2 if colored else 0) + (1 if grouped_sweep is not None else 0)
            self.claims = Queue(buckets * worlds, model.device, buckets=buckets)
            self.world_cost = wp.zeros(worlds, dtype=wp.int32, device=model.device)
            # The claim stage runs beside the step's stream until its first reader (claim_worlds).
            self.claims_beside = Beside(model.device)
            if colored and self.region_slot is None:
                self.colored_units = sweep_units.ColoredUnits(
                    self.forest.world_count,
                    self.placement.mf_max_constraints,
                    self.forest.max_world_dofs,
                    model.device,
                    contact_pool=self.placement.contact_pool,
                    worlds=capable,
                    rule=rule,
                    torsion=self.laws.spin_rows,
                    material=self.laws.set.material,
                    claims=self.claims,
                    buckets=(self.claim_candidate, self.claim_colored, self.claim_general),
                    world_cost=self.world_cost,
                    support=self.placement.packed_support,
                    group=self.world_blocks,
                    split=self.placement.split_records,
                    dense_runs=(self.dense_runs, self.dense_run_rows, self.colored_sweep.max_constraints),
                    world_offset=self.forest.articulation_world_dof_offset,
                    # A pass's dense rows are its contacts' where no step writes limit rows (links and mimics are the
                    # model's): its later steps keep their runs.
                    kept_runs=self.pins.kept_runs
                    and not (self.options.enable_joint_limits and self.laws.limit_sizes(self.forest, self.classes)),
                )
            # The general sweep walks its bucket on a persistent grid, a warp a world (its work's shape); the colored
            # bucket a block a world of its slots, a color's units at once.
            # A mapping's launches: each dense head's (the worlds whose live dense rows it holds), then its own at the
            # capacity (the worlds past every head; _dense_heads).
            general = (*self.dense_heads, (self.general_sweep, self.mf_gs_kernel, None, None))
            mapped = ()
            for config, kernel, _records, _records_kernel in general:
                mapped += self._claim_launch(config, kernel, worlds, self.claim_general, sweep_levels.COST_CLASSES)
            if self.general_records is not None:
                # In line with the sweeps, on their stream: the records they read, then the sweeps.
                records = ((*head[2:],) for head in self.dense_heads)
                records = (*records, (self.general_records, self.mf_records_kernel))
                staged = ()
                for config, kernel in records:
                    staged += self._claim_launch(config, kernel, worlds, self.claim_general, sweep_levels.COST_CLASSES)
                mapped = (*staged, *mapped)
            if colored:
                slots = self.colored_units.slot_count if self.colored_units is not None else int(capable.size)
                if "colored" in self.block_records:
                    # In line with the sweep, on its stream: the records it reads, then the sweep.
                    config, kernel, ranks = self.block_records["colored"]
                    mapped += tuple(
                        dataclasses.replace(launch, formed=True)
                        for launch in self._claim_launch(config, kernel, slots, self.claim_colored, ranks=ranks)
                    )
                # Where the units have a group form, the three forms over the colored worlds, each world returning from
                # the ones that are not its own.
                forms = ((self.colored_sweep, self.mf_colored_kernel, self.world_blocks),)
                if self.colored_group_sweep is not None:
                    forms = (
                        (self.colored_sweep, self.mf_colored_kernel, 1),
                        (self.colored_group_sweep, self.mf_colored_group_kernel, self.world_blocks),
                        (self.colored_rounds_sweep, self.mf_colored_rounds_kernel, self.world_blocks),
                    )
                launches = ()
                for config, kernel, ranks in forms:
                    launches += self._claim_launch(config, kernel, slots, self.claim_colored, ranks=ranks)
                group = self.colored_group_sweep or self.colored_sweep
                mapped += self._group_passes(group, self.claim_colored, slots, launches)
            if grouped_sweep is not None:
                if "grouped" in self.block_records:
                    config, kernel, ranks = self.block_records["grouped"]
                    mapped += self._claim_launch(
                        config, kernel, int(grouped_worlds.size), self.claim_grouped, ranks=ranks
                    )
                launches = self._claim_launch(
                    self.grouped_sweep,
                    self.mf_grouped_kernel,
                    int(grouped_worlds.size),
                    self.claim_grouped,
                    ranks=self.grouped_blocks,
                )
                mapped += self._group_passes(self.grouped_sweep, self.claim_grouped, int(grouped_worlds.size), launches)
            # In line, the tiers and then the general sweep; on the claims' streams (open_streams) the first tier in
            # line and the general sweep and the other tiers beside it.
            self.launches = (*self.tiers, *mapped)
            self.claim_groups = (*((tier,) for tier in self.tiers[:1]), mapped, *((tier,) for tier in self.tiers[1:]))
        else:
            # A class whose one sweep owns every world (K1, K2): its launches over the worlds, in line (K2's at its
            # dense heads, then at the capacity).
            single = (
                (self.sparse_sweep, self.sparse_kernel, self._sparse_operands),
                *((config, kernel, self._diagonal_operands) for config, kernel in self.diagonal_heads),
                (self.diagonal_sweep, self.sparse_diagonal_kernel, self._diagonal_operands),
            )
            self.launches = tuple(
                self._world_launch(config, kernel, named) for config, kernel, named in single if config is not None
            )
            self.claim_groups = ()
        if self.classes.mf_sweeps:
            # No matrix-free sweep enters a world without rows; the readout counts those solves as skipped.
            self.readout.register_skipped(world_count=int(self.forest.world_count), device=model.device)
        # The sweeps that walk their rows (and the Jacobi tiers, which always leave by the walk) add their change to the
        # walk's du in its coordinates; the step's one leave walks every tree down (factor.walk.walk_leave_kernel).
        self.leaves = self.factor.walk_arts is not None and bool(self.placement.walks or self.tiers)

    def open_streams(self, *, overlap: bool) -> None:
        """Open the claims' streams: the sweeps that own their worlds run on them beside the matrix-free sweep.

        The claims touch nothing the matrix-free sweep touches, so they fork after the rows are published and join
        before the leave: the Jacobi tiers, whose worlds hold no free-body row, none of the matrix-free sweep's. A tier's worlds are those of its row count, so each tier is a claim of its own.

        The claims' worlds are written before the fork (:func:`.sweep_levels.claim_worlds`), since the matrix-free sweep
        walks its bucket of them too. A stream a tier.

        The other side streams (inertia, dynamics, memset) read no contact rows nor the contact pool's ready count:
        they run factorizations and articulation data. The claims do (the tiers), between the fork and the join
        only, and the launch stream, which the pool registers, waits for the join before it goes on. A trim that waits
        for the launch stream therefore waits for them too (:meth:`ContactPool.add_reader_stream`).

        The closed free bodies' sweep (:meth:`.region_sweep.Regions.sweep_closed`) is a claim of the same kind: its
        bodies' regions, rows and twists are no other sweep's, and it stores its change, which the launch stream adds
        to the walk's after the join (a world's sweep adds its whole span, zero at a closed body's coordinates). Its
        call is its slowest warps' chains, a few warps an SM: beside the matrix-free sweep it takes their time.
        """
        model = self.model
        cuda = wp.get_device(model.device).is_cuda and overlap
        claims = len(self.tiers) if cuda else 0
        self.claim_streams = tuple(wp.Stream(model.device) for _ in range(claims))
        self.claims_ready = wp.Event(model.device) if claims else None
        self.claims_done = tuple(wp.Event(model.device) for _ in range(claims))
        closed = cuda and self.regions is not None and self.regions.count > 0
        self.closed_stream = wp.Stream(model.device) if closed else None
        self.closed_ready = wp.Event(model.device) if closed else None
        self.closed_done = wp.Event(model.device) if closed else None

    def claim_worlds(self) -> None:
        """The claim stage: every world with rows into its claim's bucket of :attr:`claims`
        (:func:`.sweep_levels.claim_worlds`), once the row counts are final (after the status latch): a tier's (only dense
        rows, inside the tiers' row bound), the colored candidates' (a world with a colored storage slot) or the
        general sweep's. The one writer, the unit builder and every sweep read their buckets.

        Its first reader is the unit builder or the sweep: it runs beside the stage's stream until
        :meth:`join_claims`."""
        if self.claims_beside is not None:
            self.claims_beside.start(self._claim_worlds)
        else:
            self._claim_worlds()

    def join_claims(self) -> None:
        """Make the step's stream wait for the claim stage (before its first reader)."""
        if self.claims_beside is not None:
            self.claims_beside.join()

    def _claim_worlds(self) -> None:
        claims, units = self.claims, self.colored_units
        claims.count.zero_()
        wp.launch(
            sweep_levels.claim_worlds,
            dim=self.forest.world_count,
            inputs=[
                self.placement.constraint_count,
                self.placement.mf_constraint_count,
                units.units["world_slot"]
                if units is not None
                else self.region_slot
                if self.region_slot is not None
                else self.placement.dummy_is_free_rigid,
                self.world_cost,
                self.par_tiers[-1][0] if self.par_tiers else 0,
                sweep_routes_tiers.TIER_ROWS,
                self.claim_general,
                self.claim_candidate if self.region_slot is None else self.claim_colored,
                int(units is not None),
                claims.region,
                self.placement.world_acts,
                self.placement.row_groups.slot,
                self.placement.row_groups.colors,
                self.placement.row_groups.offsets,
                self.placement.row_groups.rows,
                self.placement.topology_rows,
                self.claim_grouped,
            ],
            outputs=[claims.items, claims.count],
            device=self.model.device,
        )

    def general_claims(self) -> Buckets:
        """The claims' worlds the general sweep and the unit builder read: the general sweep's cost classes and the
        candidates' (consecutive), which the unit builder splits."""
        general = self.claim_general + sweep_levels.COST_CLASSES
        return self.claims.span(self.claim_general, general + (0 if self.colored_units is None else 1))

    def _emits(self) -> bool:
        """Whether the tiers' rows take the one writer's EMIT sink (:class:`.walk_rows.RowSeeds`): where the writer
        closes no bilateral block, whose closure reads every row's stored ``Z``, and no test pins the store."""
        return not (self.factor.eliminates and self.factor.block_capacity) and self.pins.sink != "store"

    def schedule_diagonal(self) -> None:
        """Publish K2's levels of the rows written (after every producer and the records), from its slots; a world's
        warp, several a block (their levels' shared working set)."""
        placement = self.placement
        dim, block = sweep_levels.levels_launch(
            self.forest.world_count, self.forest.max_world_dofs, self.model.device.arch
        )
        levels = [placement.sparse_contact_level_count, placement.sparse_contact_level_offsets]
        levels += [placement.sparse_contact_level_units]
        inputs = [placement.constraint_count, placement.dense_first, placement.topology_rows, placement.row_type]
        outputs = [placement.sparse_diagonal_row_dof, *levels, placement.sparse_contact_serial_count]
        outputs += [placement.sparse_contact_serial_normals]
        wp.launch(
            self.sparse_contact_schedule,
            dim=dim,
            inputs=inputs,
            outputs=outputs,
            block_dim=block,
            device=self.model.device,
        )

    def warm_start(self, solver, state_in, contacts, dt: float) -> None:
        """The impulses' start under the warm start: the rows' clear (:meth:`.placement.Placement.prepare_impulses`,
        which keeps the contact rows of a world that holds its contacts' slots), then the previous step's normal
        impulses gathered by contact identity into both row classes' normal rows and, with the friction a held world
        kept, their bodies' carried wrenches, one launch over the contacts (:func:`.warm_start.gather_carried_contacts`):
        by the contacts' own index where the step keeps the last step's contact set (the friction patches' word, which
        the row pass decided), else by their match index."""
        self.placement.prepare_impulses(keep=True)
        # The sweeps' change starts here: zero, then the carried contacts' response (the seed pass, after the gather).
        if self.leaves:
            self.factor.walk_view().du.zero_()
        if contacts is not None:
            self._gather(solver, state_in, contacts, dt)
        if self.leaves:
            self.factor.seed(self.carried_wrench)

    def _gather(self, solver, state_in, contacts, dt: float) -> None:
        """The warm start's gather (:func:`.warm_start.gather_carried_contacts`) over the step's contacts."""
        placement = self.placement
        pool = placement.contact_pool
        pool.launch(
            gather_carried_contacts,
            pool.launch_rows(),
            inputs=[
                bind_contact_routes(placement, contacts),
                contacts.rigid_contact_match_index,
                self.laws.friction_patches.kept_frame(),
                bind_carry(placement),
                placement.dense_first,
                placement.world_acts,
                placement.world_held,
                # Carried support impulses are proportional to dt: the step clock rescales them.
                self.factor.clock,
                bind_contact_input(solver, state_in, self.factor, contacts, dt),
                patch_row_law(solver),
                self.factor.walk_view(),
                self.forest.articulation_response_dof_count,
            ],
            outputs=[placement.impulses, self.carried_wrench],
            extent=contacts.rigid_contact_count,
            max_blocks=placement.contact_capacity_blocks,
        )

    def _velocity_lines(self, config) -> wp.array:
        """The worlds' lines of the velocity change where it lives in global memory (``config.places.velocity``): a
        world's ``s_v``, then where rows are wide its ``s_sweep_v``, then where they live there the colored block's
        marks (``config.places.marks``); one element elsewhere."""
        if config.places.velocity is Place.SHARED:
            return wp.zeros((1, 1), dtype=float, device=self.model.device)
        dofs = self.forest.max_world_dofs
        width = dofs * (2 if config.wide_rows else 1)
        if config.places.marks is not Place.SHARED:
            width += sweep_routes.ran_slots(dofs)
        return wp.zeros((self.forest.world_count, max(width, 1)), dtype=float, device=self.model.device)

    def list_regions(self, solver, state_in, contacts, dt: float) -> None:
        """The step's regions (:meth:`.region_sweep.Regions.list`), after the patch link."""
        self.regions.list(solver, state_in, contacts, dt)

    def _operands(self, v_hat: wp.array, v_out: wp.array) -> dict:
        """The step's sweep operands by parameter name, which every sweep kernel takes from (:meth:`_launch`). A row
        array is read here, each step: the contact pool's growth rebinds what a build would hold."""
        placement, forest = self.placement, self.forest
        return {
            **({} if self.regions is None else self.regions.operands()),
            "world_constraint_count": placement.constraint_count,
            "dense_first": placement.dense_first,
            "topology_rows": placement.topology_rows,
            "world_dof_indices": forest.world_dof_indices,
            "rhs_bias": placement.rhs,
            "row_incident": placement.row_incident,
            "world_diag": placement.diag,
            "world_row_w": placement.row_w,
            "world_row_eps": placement.row_eps,
            "world_impulses": placement.impulses,
            "body_base": placement.body_base,
            "response_dofs": forest.articulation_response_dof_count,
            "articulation_world_dof_offset": forest.articulation_world_dof_offset,
            "packed_dense": int(placement.packed_dense),
            "packed_Z": placement.packed_Z,
            "row_sides": placement.row_sides,
            "row_classes": placement.row_classes.row_class,
            "class_dof": placement.row_classes.class_dof,
            "class_count": placement.row_classes.class_count,
            "world_row_type": placement.row_type,
            "world_row_parent": placement.row_parent,
            "world_row_mu": placement.row_mu,
            "mf_constraint_count": placement.mf_constraint_count,
            "mf_contact_rows_end": placement.mf_contact_rows_end,
            # The streamed rows' records (the free bodies', and the dense rows' where they stream).
            "row_record": placement.row_record,
            "row_moving": placement.row_moving,
            "sweep_velocity": self.sweep_velocity,
            "wide_jobs": self.wide_jobs,
            "dense_runs": self.dense_runs,
            "dense_run_rows": self.dense_run_rows,
            "iterations": self.options.pgs_iterations,
            "omega": self.options.pgs_omega,
            "cfm": self.options.pgs_cfm,
            "friction_metric": placement.friction_metric,
            "v_hat": v_hat,
            "v_out": v_out,
        }

    def _world_launch(self, config: SweepConfig, kernel: wp.Kernel, named: Callable[[], dict]) -> SweepLaunch:
        """The launch of a sweep over every world (the layer's shape of its work over them)."""
        layout = shape(config.work(self.forest.world_count), device(self.model.device))
        return SweepLaunch(config, kernel, layout.grid, layout.block, named)

    def _grouped(self, declared: SweepConfig) -> SweepConfig:
        """The grouped mapping's configuration (:func:`.sweep_routes.group_rows`): the warp mapping's rows and laws, a
        block a world, its records formed in its own launch, its rows in slot order."""
        return dataclasses.replace(declared, grouped=True, lanes_per_world=32, block_warps=1, active_rows=False)

    def _grouped_worlds(self) -> np.ndarray:
        """The worlds that can take the dense line by colors of groups (:func:`.sweep_units.grouped_worlds`) where
        the contact rows are the dense line's (no free bodies' run), with a slot each and the rule in the reservation's
        tables (:meth:`.placement.Placement.allocate_row_groups`)."""
        if self.placement.free_contact_rows or self._one_tree():
            return np.zeros(0, dtype=np.int32)
        capable, rule = sweep_units.grouped_worlds(self.model, self.forest, self.placement.dense_max_constraints)
        if capable.size > 0:
            self.placement.allocate_row_groups(capable, rule.min_units, rule.units_per_color)
        return capable

    def _one_tree(self) -> bool:
        """Whether every world holds at most one tree with response coordinates: then every contact acts on one tree
        (against the world, a kinematic body or itself), and the general sweep takes K1's order whole."""
        worlds = self.forest.articulation_world[self.forest.response_dof_count > 0]
        return worlds.size == 0 or int(np.bincount(worlds).max()) <= 1

    def _launch_work(self, config: SweepConfig, items: int, staging: Staging | None = None):
        """A matrix-free mapping's work over ``items`` (its bucket's capacity) with its stage (``staging``, by default its
        working set): beside the tiers, which claim their worlds first (none of its own is sure to be live),
        persistent, so the tiers' launches start without waiting for its exiting blocks; alone, a full grid, which the
        device balances as blocks finish."""
        work = config.work(items, config.staging() if staging is None else staging)
        return (
            dataclasses.replace(work, live=0) if self.classes.tier_rows else dataclasses.replace(work, persistent=False)
        )

    def _staged(self, config: SweepConfig, items: int) -> SweepConfig:
        """``config`` at the places the stage gives its operands on its launch over ``items`` (:func:`.memory.stage`)."""
        layout = shape(self._launch_work(config, items), device(self.model.device))
        return dataclasses.replace(config, places=config.places.placed(layout.staging))

    def _tree_runs(self) -> wp.array:
        """A group of blocks' turns a world (``tree_runs``): the grouped form's counts, each tree's at its first
        coordinate; the colored group's velocity words, a 64-bit word a coordinate (its two entries); one array for both
        block forms, whose worlds differ."""
        if self.tree_runs is None:
            self.tree_runs = wp.zeros(
                (self.forest.world_count, 2 * max(self.forest.max_world_dofs, 1)), dtype=int, device=self.model.device
            )
        return self.tree_runs

    def _dense_runs(self, colored: SweepConfig) -> tuple[wp.array, wp.array]:
        """A colored block's dense rows' runs (:func:`.sweep_units.dense_run_build`): each world's head (its runs'
        count, the build's scan, its sides' latest runs and the stretches of its group's warps,
        :func:`.sweep_units.run_head_words`), and the runs' records, a row's slot a run, laid out by line as the row
        store's fields are (its lines at the store's line length, the arena's mapped as the store grows): a world's runs
        are at most its live dense rows, so a capacity past them holds addresses, not memory."""
        placement = self.placement
        head = wp.zeros(
            (self.forest.world_count, sweep_units.run_head_words(colored.max_world_dofs, self.world_blocks)),
            dtype=int,
            device=self.model.device,
        )
        strides = placement.arrays.line_strides
        if "row" in strides:
            strides["run"] = strides["row"]
        field = Field("dense_run_rows", wp.int32, ("line", "run", "word"))
        sizes = {"line": placement.lines, "run": placement.dense_max_constraints, "word": sweep_units.RUN_WORDS}
        return head, placement.arrays.array(field, sizes)

    def _block_records(self, form: str, config: SweepConfig, worlds: int, model) -> SweepConfig:
        """A block form's sweep (``form``: the colored units' or a grouped world's, over ``worlds`` worlds) with its friction
        records formed ahead of it, where it reads them: a launch of the form's text without its sweeps
        (:attr:`.sweep_routes.GeneralSweep.spread`), each world over as many blocks as its rows can fill at a contact a
        thread, within the blocks the device holds over the worlds (:attr:`block_records`). The sweep forms none.

        The stage runs no sweep and its blocks meet at no barrier across blocks, so the blocks it takes a
        multiprocessor are what its own loaded code keeps resident (:func:`~newton._src.core.memory.resident_blocks`),
        not the sweep's launch work (every register a thread may hold, one block a multiprocessor): the 32,000-figure
        ragdoll pile's stage holds 64 registers a thread, four blocks a multiprocessor."""
        # Where the one writer formed the dense records (``written``), a grouped world's stage keeps only its split
        # records' patch rings.
        if (
            not (config.torsion or config.colored)
            or config.regions
            or (config.written and not config.colored and not config.split)
        ):
            return config
        # The stage runs no sweep: no window, the classes' table read where the kernel holds it.
        records = dataclasses.replace(
            config,
            formed="stage",
            solve_policy=SolvePolicy(),
            world_blocks=False,
            group_beside=False,
            group_warps=sweep_routes.GROUP_WARPS,
            window_rows=0,
            class_entries=0,
        )
        kernel = sweep_kernel(records)
        held = resident_blocks(kernel, sweep_routes.COLORED_THREADS, model.device) * device(model.device).sms
        rows = self.placement.mf_max_constraints if config.colored else self.placement.dense_max_constraints
        ranks = max(min(held // max(int(worlds), 1), -(-int(rows) // sweep_routes.COLORED_THREADS)), 1)
        self.block_records[form] = (records, kernel, ranks)
        return dataclasses.replace(config, formed="ahead")

    def _resident_group(self, config: SweepConfig, kernel: wp.Kernel, worlds: int, group: int) -> int:
        """A world's ``group`` of blocks of ``kernel`` (``config``'s, over ``worlds`` worlds), at most as many as its
        loaded code keeps resident over the worlds (:func:`~newton._src.core.memory.resident_blocks`): a group's blocks
        meet at barriers (:data:`.sweep_routes.GROUP_BARRIER`), so every block of the launch runs at once or none
        passes them. The layer's estimate of the code (:func:`~newton._src.core.execution.shape`) sized the group; the
        driver's occupancy of the code bounds it (the 4,000-figure ragdoll pile's grouped sweep holds 252 registers a
        thread, one block a multiprocessor, where the estimate held more)."""
        if group <= 1:
            return group
        found = device(self.model.device)
        block = shape(self._launch_work(config, worlds), found).block
        held = resident_blocks(kernel, block, self.model.device)
        return max(min(group, held * found.sms // max(worlds, 1)), 1)

    def _dense_heads(self, full: SweepConfig, items: int) -> tuple[SweepConfig, ...]:
        """The launches of a sweep that stages a world's dense rows (the warp mapping ``full`` at the places its stage
        gives, :meth:`_staged`, or the sparse diagonal's), by the dense rows' head: where a head's stage holds the
        dense operands (staged metadata at the head's word stride, impulses and the active enumeration's bitsets), it
        holds them for the worlds whose live dense rows fit it, so their stage follows their live rows, not the
        capacity (D1: a capacity costs only memory).

        A head's launch is the capacity's but for its dense operands (:meth:`dense_head`): their length, and the dense
        impulses and metadata at the places the head's own stage gives them, so a capacity whose stage declines them
        (impulses in place, records streamed) costs the worlds a head holds nothing; every other operand at the
        capacity's place and the capacity's launch bound (its register line,
        :attr:`.sweep_routes.GeneralSweep.line_stage`), so the same arithmetic. The heads
        climb from one line of rows: each is the longest of whole lines whose stage holds the dense impulses, keeps
        the static stage (:data:`.memory.STATIC_SHARED_BYTES`, so the L1 stays) and its resident blocks, the first
        one line's, each later half the one's before it, so a world runs at no less than half the resident blocks its
        live rows allow (keyboard-so101's live rows reach 649 of 1,024: one head of 128 rows left a third of its worlds
        at the capacity's stage); the heads stop where the capacity's own stage keeps as many and holds the dense
        impulses, and the worlds past every head are the capacity's launch's. A capacity the first head would hold
        keeps the one launch, as do worlds the capacity's stage already keeps resident at once with their dense
        impulses staged (a head buys resident worlds or a stage for the impulses, nothing else: past them it only adds
        a launch). The CPU's one thread holds the whole stage: one launch.

        Returns the launches in order, the capacity's last."""
        line = L1_LINE_BYTES // 4
        capacity = int(full.max_constraints)
        if not self.model.device.is_cuda or capacity <= line:
            return (full,)
        found = device(self.model.device)

        def held(rows: int):
            head = self.dense_head(full, items, rows)
            return head, shape(self._launch_work(head, items), found)

        tight_head, tight = held(line)
        if not tight_head.dense_staged:
            return (full,)
        ceiling = max(STATIC_SHARED_BYTES, tight.staging.bytes)

        def keeps(rows: int, resident: int) -> bool:
            head, layout = held(rows)
            return head.dense_staged and layout.blocks_per_sm >= resident and layout.staging.bytes <= ceiling

        # A head buys resident worlds or a stage for the dense impulses: where the capacity's stage holds them and
        # already keeps every world resident at once, the head's launch would only add a launch (the bridge's one
        # world: an empty second launch a sweep).
        whole = shape(self._launch_work(full, items), found)
        resident_at_once = -(-items // whole.groups) <= whole.blocks_per_sm * found.sms
        if keeps(capacity, tight.blocks_per_sm) or (full.dense_staged and resident_at_once):
            return (full,)
        heads, lines, resident = [], 1, tight.blocks_per_sm
        while (resident > whole.blocks_per_sm or not full.dense_staged) and keeps(lines * line, resident):
            high = capacity // line
            while lines < high:
                middle = (lines + high + 1) // 2
                if keeps(middle * line, resident):
                    lines = middle
                else:
                    high = middle - 1
            if lines * line >= capacity:
                break
            heads.append(lines * line)
            resident, lines = held(lines * line)[1].blocks_per_sm // 2, lines + 1
        if not heads:
            return (full,)
        floors = (0, *heads)
        return (
            *(self.dense_head(full, items, rows, floor) for rows, floor in zip(heads, floors, strict=False)),
            self.dense_head(full, items, 0, heads[-1]),
        )

    def dense_head(self, full: SweepConfig, items: int, rows: int, floor: int = 0) -> SweepConfig:
        """The launch of ``full`` (a sweep at the capacity, its stage given) whose stage holds ``rows`` dense rows (0:
        the capacity's) for the worlds whose live dense rows pass ``floor`` (:meth:`_dense_heads`): the same
        arithmetic on a shorter stage, the dense impulses and metadata where the head's own stage over ``items`` places
        them beside the capacity's other operands, within the device's budget
        (:meth:`.sweep_routes.GeneralSweep.head_stage`)."""
        head = full.with_head(rows, floor)
        work = self._launch_work(head, items, head.head_stage())
        return head.head_placed(shape(work, device(self.model.device)).staging)

    def _head_kernels(self, head: SweepConfig) -> tuple:
        """A dense head's launch of the warp mapping (:meth:`_dense_heads`): its configuration and kernel, which counts its
        solves into the mapping's readout, and where the general sweep forms its dense records ahead (``formed``), the
        records launch's configuration and kernel."""
        if self.general_records is None:
            return head, self.sweep("mf_gs", head, shares=self.mf_gs_kernel), None, None
        records = dataclasses.replace(head, formed="stage", solve_policy=SolvePolicy())
        head = dataclasses.replace(head, formed="ahead")
        return head, self.sweep("mf_gs", head, shares=self.mf_gs_kernel), records, sweep_kernel(records)

    def _claim_launch(
        self, config: SweepConfig, kernel: wp.Kernel, items: int, bucket: int, buckets: int = 1, ranks: int = 1
    ) -> tuple[SweepLaunch, ...]:
        """The launches of a matrix-free mapping over its claim's ``buckets`` from ``bucket``: the layer's shape of
        :meth:`_launch_work`, each of its worlds ``ranks`` consecutive blocks (sweep_routes.worlds). Where the free rows
        keep two heads (:attr:`.sweep_routes.RowPlaces.wide_slots`), one launch a head, each staging its own: the
        first at the stage's head (a prefix of the kernel's stage, the wide head last), the second at the wide one; a
        world returns from the launch that is not its own (:meth:`.sweep.WorldRows.admission`)."""
        layout = shape(self._launch_work(config, items), device(self.model.device))
        named = functools.partial(self._mapped_operands, bucket, buckets, layout.grid * layout.groups)
        if ranks > 1 or getattr(config, "spread", False):
            named = functools.partial(lambda base: {**base(), "world_blocks": ranks}, named)
        places = config.places
        if not places.wide_slots:
            return (SweepLaunch(config, kernel, layout.grid * ranks, layout.block, named),)
        # On CUDA the kernel's stage is dynamic (its wide head passes the static stage) and the first launch takes its
        # prefix; the CPU's one thread holds the whole stage on its stack.
        first = config.staging().resized(sweep_routes.FREE_IMPULSES, places.free_slots)
        first = first.bytes - first.tile_bytes if config.staging().dynamic_bytes(config.device_arch) else 0
        return tuple(
            SweepLaunch(
                config,
                kernel,
                layout.grid * ranks,
                layout.block,
                functools.partial(lambda base, head: {**base(), FREE_HEAD: head}, named, head),
                stage,
            )
            for head, stage in ((places.free_slots, first), (places.wide_slots, 0))
        )

    def _group_passes(
        self, config: SweepConfig, bucket: int, items: int, launches: tuple[SweepLaunch, ...]
    ) -> tuple[SweepLaunch, ...]:
        """``launches`` of a form over ``bucket``'s worlds (at most ``items``), between their start and their way back
        where the form takes a world's group of blocks (``config.world_blocks``): passes over the device's threads, a
        coordinate a thread (:func:`group_velocity`), so no block of the group waits for one block's clearing or its
        adding back."""
        if not config.world_blocks:
            return launches
        forms = int(config.colored and not config.regions)
        turns = 1 if config.grouped else 2 if forms else 0
        dofs = int(self.forest.max_world_dofs)
        none = wp.zeros((1, 1), dtype=int, device=self.model.device)

        def named(back: int) -> dict:
            count, worlds = self.claims.bucket(bucket)
            return {
                "back": back,
                "general_world_count": count,
                "general_worlds": worlds,
                "island_first": self.colored_units.island_first if forms else none,
                "forms": forms,
                "turns": turns,
                "carried": int(config.carried),
                "dofs": dofs,
                "tree_runs": self.tree_runs if turns else none,
                "du": self.factor.walk_view().du,
            }

        grid = max(-(-items * dofs // GROUP_THREADS), 1)
        start, back = (
            SweepLaunch(config, group_velocity, grid, GROUP_THREADS, functools.partial(named, b)) for b in (0, 1)
        )
        return (start, *launches, back)

    def _walk(self) -> dict:
        """The walk's view, where the sweeps leave by the walk and find a free body's tree in it."""
        return {} if self.factor.walk_arts is None else {"walk": self.factor.walk_view()}

    def _queued(self, bucket: int, buckets: int, grid: int) -> dict:
        """The world list of the claims' ``buckets`` from ``bucket`` (claim_worlds, the step's claim stage), walked at
        ``grid``'s stride (the launch's lane groups): one bucket as its queue, more (the general sweep's cost classes)
        as one span."""
        if buckets > 1:
            return {"general_claims": self.claims.span(bucket, bucket + buckets), "general_world_grid_stride": grid}
        count, worlds = self.claims.bucket(bucket)
        return {"general_world_count": count, "general_worlds": worlds, "general_world_grid_stride": grid}

    def _tier_operands(self, config, bucket: int, grid: int) -> dict:
        """A Jacobi tier's operands: its bucket, the in-kernel response's trees and, under EMIT, the rows' seeds."""
        named = dict(self._walk(), **self._queued(bucket, 1, grid))
        named.update(self.placement.inkernel_response_inputs())
        if config.emit:
            named["row_seeds"] = self.placement.row_seeds
        return named

    def _mapped_operands(self, bucket: int, buckets: int, grid: int) -> dict:
        """A matrix-free mapping's operands: its buckets, the worlds' costs and the colored storage's units."""
        colored = {} if self.colored_units is None else self.colored_units.operands()
        groups = self.placement.row_groups
        grouped = {
            "row_group_slot": groups.slot,
            "row_group_colors": groups.colors,
            "row_group_offsets": groups.offsets,
            "row_group_rows": groups.rows,
            "row_group_follows": groups.follows,
            "tree_runs": self.tree_runs,
        }
        return {
            **self._walk(),
            **colored,
            **grouped,
            **self._queued(bucket, buckets, grid),
            "world_cost": self.world_cost,
            "world_writes": self.placement.world_writes,
        }

    def _sparse_operands(self) -> dict:
        """Case K1's operands: its worlds and the walk, whose ``du`` it adds its change into."""
        return {"world_count": self.forest.world_count, **self._walk()}

    def _diagonal_operands(self) -> dict:
        """Case K2's operands: its schedule (:meth:`schedule_diagonal`), its rows' slots, its fused limits."""
        placement = self.placement
        return {
            "sparse_contact_level_count": placement.sparse_contact_level_count,
            "sparse_contact_level_offsets": placement.sparse_contact_level_offsets,
            "sparse_contact_level_units": placement.sparse_contact_level_units,
            "sparse_contact_serial_count": placement.sparse_contact_serial_count,
            "sparse_contact_serial_normals": placement.sparse_contact_serial_normals,
            "dense_offsets": placement.sparse_diagonal_dense_offsets,
            "dense_groups": placement.sparse_diagonal_dense_groups,
            "walk": self.factor.walk_view(),
            "dense_Z": placement.J_by_size[self.classes.dense_size],
            "sparse_row_dof": placement.sparse_diagonal_row_dof,
            "sparse_row_z": placement.sparse_diagonal_row_z,
            "fused_limit_active": placement.fused_diagonal_limit_active,
            "fused_limit_lower_rhs": placement.fused_diagonal_limit_lower_rhs,
            "fused_limit_upper_rhs": placement.fused_diagonal_limit_upper_rhs,
            "diagonal_inverse_mass": self.factor.diagonal_inverse_mass,
            "fused_limit_lower_lambda": placement.fused_diagonal_limit_lower_lambda,
            "fused_limit_upper_lambda": placement.fused_diagonal_limit_upper_lambda,
        }

    def launch_variants(self):
        """Each sweep kernel with its threads per block (:func:`~newton._src.core.execution.compile_ahead`)."""
        for launch in self.launches:
            yield launch.kernel, launch.block, launch.stage

    def _launch(self, launch: SweepLaunch, operands: dict, rows_held: bool, stream=None) -> None:
        """Launch a sweep with each of its parameters read by name: its own operands first, then the step's; none that
        forms records from the rows' entries alone on a substep that holds its rows (``rows_held``)."""
        if rows_held and launch.formed:
            return
        kernel, named = launch.kernel, launch.named()
        named.update(zip(("readout",), self.readout.operands(kernel), strict=False))
        staged_launch(
            kernel,
            launch.grid,
            [named[arg.label] if arg.label in named else operands[arg.label] for arg in kernel.adj.args],
            launch.block,
            self.model.device,
            stream=stream,
            stage=launch.stage,
        )

    def sweeps(self) -> bool:
        """Whether a step sweeps (:meth:`solve`): with iterations, or from the seeds or the carry alone."""
        return self.options.pgs_iterations > 0 or self.seeded or self.carried

    def solve(self, v_hat: wp.array, v_out: wp.array, rows_held: bool) -> None:
        """Launch the step's sweeps from the predictor ``v_hat`` into ``v_out``: each claim's sweep over its worlds,
        in line, or on the claims' streams where they are open (:meth:`open_streams`), then the step's one leave. A
        substep that holds its rows (``rows_held``) skips the launches that form records from their entries alone
        (:attr:`SweepLaunch.formed`)."""
        self.join_claims()
        if not self.sweeps():
            return
        operands = self._operands(v_hat, v_out)
        main = None if self.claims_ready is None and self.closed_ready is None else wp.get_stream(self.model.device)
        # The closed free bodies' regions: their own launch, a lane a body (no other row touches them), on their
        # stream where it is open (open_streams). It forks before the launch stream clears du, which it does not read,
        # so that its blocks are placed before the other sweeps fill the device: its call is its slowest lanes' chains.
        closed = self.closed_stream
        if self.regions is not None:
            if closed is None:
                self.regions.sweep_closed()
            else:
                main.record_event(self.closed_ready)
                closed.wait_event(self.closed_ready)
                with wp.ScopedStream(closed, sync_enter=False):
                    self.regions.sweep_closed()
                closed.record_event(self.closed_done)
        # The sweeps' change: into the walk's du, from zero.
        # Where the warm start carries, its stage started du (warm_start); else it starts at zero here.
        if self.leaves and not self.carried:
            self.factor.walk_view().du.zero_()
        # A world's group of blocks counts its posts from zero (sweep_routes.region_phase).
        if self.wide_jobs is not None:
            self.wide_jobs.zero_()
        # Under a readout, count the worlds without rows of any family, which no sweep enters.
        self.readout.count_skipped(
            self.placement.constraint_count, self.placement.mf_constraint_count, self.placement.world_acts
        )
        streams = self.claim_streams
        if not streams:
            for launch in self.launches:
                self._launch(launch, operands, rows_held)
        else:
            main.record_event(self.claims_ready)
            first, *beside = self.claim_groups
            for launch in first:
                self._launch(launch, operands, rows_held)
            for stream, group, done in zip(streams, beside, self.claims_done, strict=True):
                stream.wait_event(self.claims_ready)
                with wp.ScopedStream(stream, sync_enter=False):
                    for launch in group:
                        self._launch(launch, operands, rows_held)
                stream.record_event(done)
                main.wait_event(done)
        if self.regions is not None:
            if closed is not None:
                main.wait_event(self.closed_done)
            self.regions.add_closed(self.factor.walk_view().du)
        if self.leaves:
            # The step's one leave: every walking tree's change in the walk's coordinates.
            self.factor.leave(v_out)

    @staticmethod
    def patch_frame_built(contacts):
        """Whether this step builds a patch frame, under the contact row stage's own condition."""
        return (
            contacts is not None
            and getattr(contacts, "rigid_contact_count", None) is not None
            and contacts._rigid_contact_rows > 0
        )

    def finish_patches(self, state_in, state_out, contacts, dt, moves=False):
        """Publish persistent patch history from the integrated public state; ``moves`` on a substep before its step's
        last, whose built frame the next substep holds: the finish moves it there
        (:meth:`.friction_patches._FrictionPatchState.finish`)."""
        if contacts is None:
            # A memset of today's rows: a capture of it is recaptured after growth.
            self.placement.contact_pool.note_unbound()
            self.laws.friction_patches.previous.valid.zero_()
            return
        # A step without a frame holds no patch rows; it stores the last frame again.
        routes = self.patch_routes() if self.patch_frame_built(contacts) else patch_routes(())
        self.laws.friction_patches.finish(
            state_in,
            state_out,
            self.model.body_com,
            self.placement.contact_world,
            self.placement.contact_slot,
            self.placement.contact_path,
            self.placement.contact_slots_needed,
            routes,
            dt,
            contacts.rigid_contact_surface_velocity,
            moves and self.patch_frame_built(contacts),
        )

    def patch_routes(self, route: int | None = None):
        """Pack the routes that can hold patch rows (or only ``route``: :data:`DENSE_ROUTE`, :data:`FREE_ROUTE`) into
        one launch argument, with the worlds' acts words."""
        rows = (row for row in self.patch_row_arrays() if row[1] is not None and route in (None, row[0]))
        routes = patch_routes(rows)
        routes.acts = self.placement.world_acts
        return routes

    def patch_row_arrays(self):
        """Yield the contact routes that can hold patch rows: ``(route, parents, mu, impulses, first)``."""
        # The line's rows hold every contact but the free bodies' where they keep their own run
        # (Placement.free_contact_rows): with only free response bodies there, the allocator routes every responsive
        # contact through the free bodies' rows. Dense bilateral rows can still exist, but have no patch links or
        # impulses.
        if self.forest.has_non_free_articulations or not self.placement.free_contact_rows:
            yield (
                0,
                self.placement.row_parent,
                self.placement.row_mu,
                self.placement.impulses,
                self.placement.dense_first,
            )
        if self.placement.free_contact_rows:
            # The free bodies' rows: the row store's, where their slots and parents count too.
            yield (
                1,
                self.placement.row_parent,
                self.placement.row_mu,
                self.placement.impulses,
                self.placement.dense_first,
            )

    def carry(self, contacts, early: bool = False) -> None:
        """Write the warm start's carry, one record by contact identity which the next step's gather reads: each
        contact's normal and its normal row's impulse (:func:`.warm_start.carry_contacts`), over every row the contact
        stream ever used; on a substep before its step's last (``early``) only where a later substep of the step can
        read it. Without contacts the record carries nothing."""
        placement = self.placement
        carry = bind_carry(placement)
        pool = placement.contact_pool
        if contacts is None:
            # A memset of today's rows: a capture of it is recaptured after growth.
            pool.note_unbound()
            carry.impulse.zero_()
            return
        used = pool.rows_used if contacts._rigid_contact_pool is pool else None
        pool.launch(
            carry_contacts,
            pool.launch_rows(),
            inputs=[
                bind_contact_routes(placement, contacts),
                placement.dense_first,
                placement.row_type,
                placement.world_held,
                placement.world_gated_rows,
                int(early),
            ],
            outputs=[placement.impulses, carry],
            extent=pool.ready_rows if used is None else used,
            max_blocks=placement.contact_capacity_blocks,
        )

    def clear_history(self, world_mask: wp.array | None) -> None:
        """Discard the masked worlds' impulses and their contacts' carry (every world's without a mask), independently
        of latched capacity status."""
        if self.forest.world_count == 0 or not self.options.contact_identity:
            return
        placement = self.placement
        lanes = row_lanes(self.forest.world_count, placement.impulses.shape[1], self.model.device)
        wp.launch(
            reset_world_impulses,
            dim=(self.forest.world_count, lanes),
            inputs=[placement.dense_first, world_mask, placement.row_count, placement.body_base, lanes],
            outputs=[placement.impulses],
            device=self.model.device,
        )
        # Each contact's world is the allocator's of the carried step until the next step allocates.
        pool = placement.contact_pool
        pool.launch(
            forget_carried_contacts,
            pool.launch_rows(),
            inputs=[placement.contact_world, world_mask],
            outputs=[bind_carry(placement)],
            extent=pool.ready_rows,
        )

    def forces(self, contacts, contact_f) -> None:
        """Write the linear contact forces of the step's solve into ``contacts.rigid_contact_force`` and the spatial
        ``contact_f`` (the ``CONTACT_F`` observable; rows past the contacts and soft rows zero), and into the
        deprecated ``contacts.force`` when allocated."""
        contact_f.zero_()
        if contacts is None or contacts.rigid_contact_count is None:
            return

        dt = self.factor.last_step_dt
        inv_dt = 0.0 if dt is None or dt <= 0.0 else 1.0 / dt
        pool = self.placement.contact_pool
        rows = pool.launch_rows()
        pool.launch(
            compute_contact_linear_force_from_impulses,
            rows,
            inputs=[
                self.placement.dense_first,
                self.placement.body_base,
                bind_contact_routes(self.placement, contacts),
                self.placement.impulses,
                self.placement.constraint_count,
                self.placement.mf_constraint_count,
                self.placement.row_type,
                self.placement.row_parent,
                int(self.options.enable_contact_friction),
                inv_dt,
            ],
            outputs=[contacts.rigid_contact_force],
            extent=contacts.rigid_contact_count,
            max_blocks=self.placement.contact_capacity_blocks,
        )

        for output in (contact_f, contacts.force):
            if output is None or (output is contacts.force and output.ptr == contact_f.ptr):
                continue
            pool.launch(
                pack_contact_linear_force_as_spatial,
                rows,
                inputs=[
                    contacts.rigid_contact_count,
                    contacts.rigid_contact_force,
                ],
                outputs=[output],
                extent=contacts.rigid_contact_count,
                max_blocks=self.placement.contact_capacity_blocks,
            )

    def record(self, plan) -> dict:
        """The sweep's route records, from the step's plan (:class:`.step_plan.StepPlan`)."""
        row, classes, forest = plan.route, self.classes, self.forest
        diagonal, packed = classes.diagonal, classes.packed
        # The class plan's choice holds native sparse factors' options and their reasons (class_plan.Packed).
        options, unselected = dict(packed.sweep) if packed else {}, "Native sparse factors are not selected."
        sparse = {
            "size": json_value(row.sizes["packed"]),
            "reason": row.reasons["packed"],
            "active_rows": bool(options.get("active_rows")),
            "active_rows_reason": packed.active_rows_reason if packed else unselected,
            "row_layout": self.sparse_sweep.layout if packed else None,
            "contact_triplets": bool(options.get("contact_triplets")),
            "contact_triplets_reason": packed.contact_triplets_reason if packed else unselected,
        }
        if packed:
            sparse.update(
                {
                    "max_row_support": int(self.placement.packed_support),
                    "solve_lanes": int(options["lanes_per_world"]),
                    "local_factors": bool(options["local_factors"]),
                    "units_kernel": kernel_key(self.support_units_kernel),
                    "writer_kernel": kernel_key(self.support_rows),
                    "leave_kernel": kernel_key(self.factor.walk_leave),
                    "sweep_kernel": kernel_key(self.sparse_kernel),
                    # The sweep's launch bounds from its shared memory and register budget (threads, minimum blocks).
                    "launch_bounds": json_value(self.sparse_kernel.options.get("launch_bounds")),
                }
            )
        count = int(forest.free_rigid_body_count)
        owners = []
        if count:
            if row.support == "factor":
                owners.append("sparse_free_rows")
            owners.append("matrix_free_rows")
        return {
            "sparse_diagonal": {
                "enabled": row.support == "diagonal",
                "response_dofs": json_value(row.sizes["diagonal"]),
                "dense_dofs": int(row.sizes["dense"] or 0),
                "contact_units": bool(diagonal is not None and diagonal.units),
                "speculative_contact_batches": bool(diagonal is not None and diagonal.speculative_batches),
                "fused_joint_limits": bool(classes.fused_sizes),
                "reason": row.reasons["diagonal"],
            },
            "sparse_mass_matrix": sparse,
            "sweep": self._record_sweep(plan),
            # A world none of whose rows can act at the predictor keeps zero impulse (Placement.hold_acts).
            "separated_worlds": {
                "enabled": self.placement.acts_reason is None,
                "contacts": self.placement.acts_twists.shape[0] > 0,
                "reason": self.placement.acts_reason or "Every row is separable and the claims take the worlds.",
            },
            "free_rigid_bodies": {
                "count": count,
                "mixed_worlds": bool(forest.has_mixed_contacts),
                # Whether their contacts keep a run of their own (the colored worlds'), or are rows of the line.
                "contact_run": bool(self.placement.free_contact_rows),
                "owners": owners,
                "reason": "No free rigid bodies."
                if not count
                else "Owners that can solve free-body rows, in claim order; contacts are routed per world at run time.",
            },
        }

    def _record_sweep(self, plan) -> dict:
        """``routes.sweep``: its kernels, the readout's counted kernels and the exit law (:mod:`.solve_policy`)."""
        placement = self.placement
        counted = self.readout.kernels
        readout = self.options.diagnostics.solve_readout
        return {
            "route": plan.solve.name,
            "reason": plan.solve.reason,
            "iterations": int(self.options.pgs_iterations),
            # The streamed rows' records, which the rows' writers store where a sweep streams a row.
            "row_records": {
                "written": bool(placement.writes_records),
                "first": int(placement.record_first),
                "reason": "The rows' writers store the streamed rows' records."
                if placement.writes_records
                else "Skipped: no sweep streams a row's metadata.",
            },
            **{name: plan.kernels[name] for name in ("sparse", "sparse_diagonal", "mf_gs")},
            "mf_gs_storage": self._record_storage(),
            "mf_gs_active_reason": self.general_active_reason,
            "mf_colored": self._record_colored(plan),
            "tiers": self._record_tiers(plan.route),
            "readout": {
                "mode": readout if counted else "off",
                "counted": dict(sorted(counted.items())),
                # Whether the solves of worlds without rows, which the matrix-free sweeps do not enter, count as skipped.
                "counts_skipped": bool(counted) and self.readout.counts_skipped,
                "reason": "The solve readout is off."
                if readout == "off"
                else "Each launch of a counted kernel solves its worlds.",
            },
            "exit_law": {
                "law": "rounding_floor",
                "quiet_units": QUIET_UNITS,
                "unit_roundoff": json_value(UNIT_ROUNDOFF),
                "reason": (
                    "Every sweep stops a world once each row update's change of its own velocity, |dlambda| A_ii, is "
                    f"within {QUIET_UNITS} rounding units of the magnitude its update combines: the right-hand side, the "
                    "terms of its velocity sum and its own impulse times A_ii."
                ),
            },
        }

    def _record_storage(self) -> dict | None:
        """The places of the general sweep's row operands, the stage's (:func:`.memory.stage`)."""
        if self.mf_gs_kernel is None:
            return None
        places = self.general_sweep.places
        names = {"metadata": places.metadata, "mf_impulses": places.impulses, "dense_impulses": places.dense_impulses}
        record = {name: "resident" if place is Place.SHARED else "streamed" for name, place in names.items()}
        if places.spilled:
            record["mf_impulse_slots"] = int(places.free_slots)
        if places.wide_slots:
            record["mf_impulse_wide_slots"] = int(places.wide_slots)
        return {**record, "reason": "The stage rule (memory.stage) on the sweep's launch."}

    def _record_colored(self, plan) -> dict | None:
        """The colored mapping of the matrix-free sweep: its kernel and the worlds it takes, or ``None`` unbuilt."""
        if self.colored_units is None:
            return None
        units = self.colored_units
        rule = units.rule
        return {
            "kernel": plan.kernels["mf_colored"],
            "min_units": int(rule.min_units),
            "parallelism": json_value(rule.parallelism),
            # The waves the capable worlds take on the device's SMs, which multiply the units per color a world needs.
            "waves": int(rule.waves),
            "units_per_color": json_value(rule.units_per_color),
            # The worlds whose free bodies admit the rule, each with a storage slot, and that storage's bytes.
            "capable_worlds": int(units.slot_count),
            "storage_bytes": int(units.nbytes),
            "reason": (
                f"At every pack the unit builder gives the colored mapping each capable world (at least "
                f"{rule.units_per_color:g} free bodies: a world's units per color are at most its free bodies) of at "
                f"least {rule.min_units} contact units and {rule.units_per_color:g} units per color: it sweeps a color's "
                "units at once, a block each; the others keep the one-warp mapping (the measured crossover of their "
                f"solve times, {rule.parallelism:g} units per color in one wave of colored worlds on the device, here "
                f"{rule.waves})."
            ),
        }

    def _record_tiers(self, row) -> dict | None:
        tiers = list(self.tiers)
        if not tiers:
            return None
        return {
            "family": "parallel",
            # Why the class takes the tiers (case K4: the in-kernel response's shape).
            "inkernel_response_reason": row.reasons["tiers"],
            # Every built tier projects each friction pair on its patch ring's pooled normal load (patch friction).
            "linked_rows": all(tier.config.linked_rows for tier in tiers),
            # The largest tier budget; each tier records its own (the equal-accuracy rule "auto", or "pinned").
            "sweeps": max(tier.config.levels.budget for tier in tiers),
            "sweeps_rule": self.par_sweeps_rule,
            "sweeps_reason": self.par_sweeps_reason,
            "tiers": [
                {
                    "rows": int(rows),
                    "min_rows": int(min_rows),
                    "sweeps": tier.config.levels.budget,
                    # The one writer's sink for the tier's worlds: its prologue walks their seeds, or reads stored Z.
                    "sink": "emit" if tier.config.emit else "store",
                    "kernel": kernel_key(tier.kernel),
                }
                for (rows, min_rows), tier in zip(self.par_tiers, tiers, strict=True)
            ],
        }
