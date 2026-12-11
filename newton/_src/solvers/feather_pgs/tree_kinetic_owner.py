# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Admission and live bindings for complete tree current/next kinetic state."""

import dataclasses

import numpy as np
import warp as wp

from ...core import execution, memory
from ...core.execution import Work
from ...sim import ModelFlags
from . import cached_state_binding, field_group
from . import tree_scan as ts
from .device_proof import DeviceProof
from .host_index import expand
from .path_selection import json_value, kernel_key
from .publication_data import PLAN_FIELDS
from .tree_kinetic_plan import make_plan
from .tree_plan import TreePlan

_NUMERIC_FLAGS = int(
    ModelFlags.JOINT_DOF_PROPERTIES
    | ModelFlags.BODY_INERTIAL_PROPERTIES
    | ModelFlags.SHAPE_PROPERTIES
    | ModelFlags.MODEL_PROPERTIES
)

_PLAN_FIELDS = (
    *PLAN_FIELDS,
    "joint_ancestor",
    "joint_axis",
)
# Joint frames are watched, not frozen: the kernels read joint_X_p and joint_X_c
# live, so a JOINT_PROPERTIES notification that moves a frame (Isaac Lab re-poses
# fixed roots this way on resets) invalidates the caches instead of raising.
_FRAME_FIELDS = ("joint_X_p", "joint_X_c")
_MAPPING_FIELDS = ("group_to_art", "art_to_world", "art_dof_start", "free_root_joint_indices")


def publish_twists(solver, arts) -> None:
    """Register articulations ``arts`` as ones whose predictor publishes its bodies' predicted twists
    (``solver._predicted_twist``, allocated by the first publisher): a contact's verdict reads them where every
    responding tree's is published (:meth:`.placement.Placement.hold_acts`)."""
    if getattr(solver, "_predicted_twist", None) is None:
        model = solver.model
        solver._predicted_twist = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=model.device)
        solver._predicted_twist_arts_host = np.zeros(model.articulation_count, np.int32)
    solver._predicted_twist_arts_host[np.asarray(arts, np.int64).reshape(-1)] = 1


def proof_runs(flags) -> bool:
    """Whether a held-tree group's ``validate_model`` runs its proof for a notification's flags.

    Numeric notifications alone (joint DOF, inertial, shape and model
    properties) cannot change what the proof covers and skip it; every other
    notification, and one without flags, runs it.
    """
    return flags is None or int(flags) == 0 or int(flags) & ~_NUMERIC_FLAGS != 0


def walk_solve_work(roots: int) -> Work:
    """The walk's solve (:func:`.tree_kinetic_state.get_walk_solve_kernel`): a thread a tree root in blocks of one warp
    (WALK_MAPPING E5), so g1's 16,384 trees spread over every SM (512 blocks)."""
    return Work(roots, lanes=1, block=32)


class TreeKineticState:
    """Own one current cache with device state-bank tags and a separate held W.

    Every step launches one repair, a block per group, and the device decides it group by group: a group whose cache
    stands for the step's input exits at once, every other group recomputes its state. The cache stands when it is
    valid, current for the step's geometry, and stamped with the input bank (the bank the last finish or repair
    published from), or, outside motion-velocity layouts (:attr:`bank_compare`), stamped with the step's output bank
    while the input bank holds the same words, as after a caller copies the output bank back into the input bank: the
    group is then restamped with the input bank and keeps its cache. The host keeps no record of which bank the stamps
    name.

    A motion-velocity layout's group also exits only where each of its velocities compares equal to the step's
    prescaled velocity (computed after the last finish): as when the articulation's prescale ratio stayed 1 and no
    velocity is NaN (a NaN velocity never compares equal, so its group repairs on every step).

    The cache is worth its stamps (UNB's PRO hold, 2026-11-05, 16,384 worlds): invalidated every step, g1 ran 11-13%
    slower, franka-reach 4-5%, allegro 2-3%. The classification pass and its listed repair, which this one launch
    replaced, saved g1 0.4-0.8% (a 16,384-block early-exit launch of the comparing repair is about 20 us).
    """

    def __init__(
        self,
        sparse_owner,
        *,
        complete=True,
        response="sparse",
        clocked=None,
    ):
        from . import tree_kinetic_state as native  # noqa: PLC0415

        self.sparse = sparse_owner
        self.solver = solver = sparse_owner.solver
        model, device = solver.model, solver.model.device
        self.complete = complete
        host = sparse_owner.host
        self.layout, parent, tables = make_plan(model, sparse_owner, complete=complete)
        # A repair compares its input bank with the bank its cache was published into.
        self.bank_compare = True
        self.group_count = sparse_owner.plan.group_to_art.size
        # A composite owner passes what it read for all of its groups; a direct construction reads it here.
        self.clocked = solver.options.diagnostics.stage_clocks if clocked is None else bool(clocked)
        if self.clocked:
            solver._stage_clocks = wp.zeros((self.group_count, 28), dtype=wp.int64, device=solver.model.device)
        self._cache_to_art = sparse_owner.plan.group_to_art.reshape((self.group_count, 1))
        bodies, dofs = self.layout.bodies, self.layout.dofs
        # Each body's coordinate range: the plan's dof_joint is contiguous per body, in body order.
        dof_joint = np.asarray(host["dof_joint"], dtype=np.int64)
        body_dof_count = np.bincount(dof_joint, minlength=bodies).astype(np.int32)
        if not np.array_equal(dof_joint, expand(body_dof_count)[0]):
            raise ValueError("Tree kinetic state requires each body's coordinates to be contiguous")
        # The group's template tree: every traversal structure the scans read (TreePlan).
        self.tree = tree = TreePlan.build(parent, body_dof_count)
        if tree.children.size != bodies - len(self.layout.roots):
            raise ValueError("Tree kinetic state requires every true parent edge")

        group_to_art = sparse_owner.plan.group_to_art.numpy()
        starts = model.articulation_start.numpy()
        q_starts = model.joint_q_start.numpy()
        free_roots = solver.forest.free_root_joint_indices
        # Transport slot of each free-root joint (its place in the free-root list), -1 for every other joint.
        joint_slot = np.full(model.joint_count, -1, np.int32)
        if free_roots is not None:
            joint_slot[free_roots.numpy()] = np.arange(free_roots.shape[0], dtype=np.int32)
        group_start = starts[group_to_art]
        root_slot = joint_slot[group_start]
        if self.layout.free_root and np.any(root_slot < 0):
            raise ValueError("Tree kinetic state is missing a free-root transport slot")
        # Coordinate of each DOF: the joint's first coordinate plus the DOF's
        # offset within its joint (one coordinate per DOF; a ball joint's
        # quaternion is never a spring coordinate, its stiffness is zero).
        dof_offset = np.arange(dofs) - tree.dof_start[dof_joint]
        q_index = np.full((self.group_count, dofs), -1, np.int32)
        first = self.layout.root_dofs if self.layout.free_root else 0
        q_index[:, first:] = q_starts[group_start[:, None] + dof_joint[first:]] + dof_offset[first:]
        # Each group's coordinates are one contiguous range, from its first joint's.
        first_joint = starts[group_to_art]
        coordinates = q_starts[first_joint + bodies] - q_starts[first_joint]
        if np.any(coordinates != coordinates[0]):
            raise ValueError("Tree kinetic state requires one coordinate count per group")
        self.bank_coordinates = int(coordinates[0])
        # Lanes and schedules from the tree's data: chain scans for a tree past a warp (its own block), not in forests;
        # within a warp a tree group keeps the warp scans and the predictor's twist publication.
        lanes = native.held_lanes(tree, self.group_count, memory.device(device))
        self.chains = not self.layout.forest and (complete or lanes > 32)
        self.layout = native.held_stage(
            dataclasses.replace(self.layout, lanes=lanes), self.group_count, memory.device(device)
        )
        self.schedules = native.held_schedules(tree, lanes, chains=self.chains)
        # Each group's slot in the rest law where a tree of the group can rest: its held kernels pass a tree asleep
        # (tree_kinetic_state.rest_exit).
        rest_slot = self._rest_slots()
        if rest_slot is not None:
            self.layout = dataclasses.replace(self.layout, rests=True)
            plan = sparse_owner.plan
            plan.rest_slot = wp.array(rest_slot, dtype=wp.int32, device=device)
            plan.tree_asleep = solver.sleep.tree_asleep.flatten()
            plan.asleep_substeps = solver.sleep.asleep_substeps
        # Forest metadata (a single tree is the one-root case of the same arrays).
        root_locals = np.asarray(self.layout.roots, np.int32)
        if not np.array_equal(root_locals, tree.roots):
            raise ValueError("Tree kinetic state requires its forest's roots in local order")
        root_of = np.searchsorted(tree.roots, tree.root_of).astype(np.int32)
        arts = getattr(sparse_owner, "forest_arts", None)
        arts = np.asarray(arts, np.int32) if arts is not None else group_to_art.reshape(-1, 1).astype(np.int32)
        self._root_arts = arts
        # Predicted body twists for the contacts' residuals at allocation: the predictor holds their publication for
        # warp-sized trees whose scans keep to their lane groups (a CUDA register scan).
        self.publishes_twists = native.publishes_twists(self.layout, self.schedules, cuda=device.is_cuda)
        self._no_twists = solver._arrays.placeholder(wp.spatial_vector)
        self._no_slots = solver._arrays.placeholder(wp.int32)
        # Whether the step leaves (its sweeps walk their change, TreeFactor.plan_ends): only then can the group's end
        # of substep take the leave into its one launch.
        self.step_leaves = False
        # The rest law's state a word a slot, which the end of substep in one launch holds by (finish).
        self._asleep = None if solver.sleep is None else solver.sleep.tree_asleep.flatten()
        if self.publishes_twists:
            publish_twists(solver, arts)
        free = [r for r, is_free in enumerate(self.layout.free_roots) if is_free]
        free_root_local = root_locals[free] if free else np.zeros(1, np.int32)
        free_root_dof = (
            np.asarray([self.layout.root_offsets[r] for r in free], np.int32) if free else np.zeros(1, np.int32)
        )
        dof_passive = np.ones(dofs, np.int32)
        for r in free:
            dof_passive[self.layout.root_offsets[r] : self.layout.root_offsets[r] + 6] = 0
        if self.layout.forest:
            root_slot = np.full((self.group_count, max(1, len(free))), -1, np.int32)
            if free:
                root_slot[:, : len(free)] = joint_slot[starts[arts[:, free]]]
                if np.any(root_slot[:, : len(free)] < 0):
                    raise ValueError("Tree kinetic state is missing a free-root transport slot")
            root_slot = root_slot.reshape(-1)
        self.plan = field_group.upload(
            native.HeldPlan,
            device,
            **ts.scan_arrays(tree),
            q_index=q_index.reshape(-1),
            root_slot=root_slot,
            body_dof_start=tree.dof_start[:-1],
            body_dof_count=body_dof_count,
            arts=arts,
            root_of=root_of,
            root_local=root_locals,
            free_root_local=free_root_local,
            free_root_dof=free_root_dof,
            dof_passive=dof_passive,
            **tables,
            scratch=np.zeros(1 if self.layout.staged else self.group_count * self.layout.total, np.float32),
        )
        groups = self.group_count
        # Whether the group's refresh reads H's diagonal (a compact diagonal's inverse): its collection keeps H_ii.
        self.diagonal_mass = bool(getattr(sparse_owner, "diagonal_mass", False))
        # Whether a coordinate of the group's trees has a step column of two halves at its frame (the walk's one rule,
        # tree_factor.TreeFactor.two_halves; walk_side is it over every walked tree): only then does its finish form
        # the walk's columns a second time.
        owned = self._root_arts.reshape(-1)
        owner, local = expand(solver.forest.articulation_dof_count_host[owned])
        self.two_half = solver.factor.two_halves(solver.forest.articulation_dof_start_host[owned][owner] + local)
        self.data = native.KineticData()
        field_group.SolverArrays(self.data, device).allocate(
            native.KINETIC_CACHE.owned("cache"),
            group=groups,
            dof=dofs,
            body=bodies,
            diagonal=dofs if self.diagonal_mass else 0,
        )
        self.data.current_valid = solver.factor.fk_id_cache_valid
        self.data.com_offset = solver.factor.joint_com_offset
        self.data.stage_clocks = cached_state_binding.stage_clocks(solver)
        # The bank argument of the shared launch ABI where no kernel reads it: no
        # arrays, so a read would fault rather than compare stale words.
        self._no_bank = native.StateBank()
        self._walk_solve = execution.shape(
            walk_solve_work(self.group_count * len(self.layout.roots)), memory.device(device)
        )
        self.data.current_valid.zero_()
        self.bias = self.data.bias
        self.mass_diagonal = self.data.diagonal
        self.geometry_valid = self.data.geometry_valid
        self.status = self.data.status
        # The bodies' twists about the origin (body_v_s) have one reader, a row's target at an endpoint of a prescribed
        # articulation (contact_laws.prescribed_target, row_slots' predictor speed): only a prescribed root's bodies
        # publish them, a bit a root. Prescribed membership is fixed at construction (TreeFactor.kinematic_state
        # refuses a change), and every tree of a root shares it (held_tree's groups).
        prescribed = solver.forest.prescribed_articulation_host[self._root_arts] != 0
        if np.any(prescribed != prescribed[0]):
            raise ValueError("Tree kinetic state requires each root prescribed in every group or in none")
        self._twist_roots = sum(1 << r for r, held in enumerate(prescribed[0].tolist()) if held)
        # A group every root of which is prescribed (kinematic free bodies) integrates nothing: its finish keeps its
        # own publication wherever its output bank already holds the input bank's words (get_state_kernel).
        self.prescribed = bool(np.all(prescribed))
        self._response = response
        self._bind_kernels()
        self._plan_dimensions = self._dimensions()
        # Everything make_plan and the kernels bake in, proven on the device, and the
        # joint frames, which the kernels read live, watched.
        self._proof = DeviceProof(
            [(name, getattr(model, name)) for name in (*_PLAN_FIELDS, *_FRAME_FIELDS)]
            + [(f"{name} mapping", self._mapping(name)) for name in _MAPPING_FIELDS],
            device,
            watched=_FRAME_FIELDS,
        )

    @property
    def kind(self) -> str:
        """The group's kind, its plan's (:attr:`.held_tree.HeldGroupPlan.kind`), as every held group declares it."""
        return self.sparse.kind

    def record(self) -> dict:
        """The group's record in the held tree's (``routes.held_tree.groups``)."""
        layout, operator = self.layout, self.sparse
        return {
            "operator": operator.kind,
            "size": json_value(getattr(operator, "size", None)),
            "group_count": int(self.group_count),
            "bodies": int(layout.bodies),
            "dofs": int(layout.dofs),
            "lanes": int(layout.lanes),
            "trees_per_block": int(layout.pack),
            "rests": bool(layout.rests),
            "block_dim": int(self.block_dim),
            # Where a block's state lies: the stage's place on the group's launch (tree_kinetic_state.held_stage).
            "state": "shared" if layout.staged else "global",
            "roots": json_value(layout.roots),
            "root_coordinates": json_value(layout.root_coordinates),
            # Per root, whether it stands on a free joint (a joint root's coordinates are a descendant's).
            "free_roots": json_value(layout.free_roots),
            # Factor family per root: its coordinate count, negated for a diagonal-mass family, 0 when prescribed.
            "root_families": json_value(layout.root_families),
            # The scans' schedules, chosen from the tree's data with its lanes (tree_kinetic_state.held_schedules).
            "schedules": {name: getattr(self.schedules, name).value for name in ("pose", "motion", "reduce")},
            "response": self._response,
            # "content": a repair whose input bank is not the bank the cache was published into compares the two banks
            # word for word; "identity": the bank's pointers alone.
            "input_validation": "content" if self.bank_compare else "identity",
            "publishes_twists": bool(self.publishes_twists),
            "kernels": {
                "repair": kernel_key(self.repair_kernel),
                "finish": kernel_key(self.finish_kernel),
                "predict": kernel_key(self.predictor_kernel),
                "predict_one": kernel_key(self.one_predictor_kernel),
            },
            # How the predictor fits the device in one launch and in three, and the shape it takes (predicts_in_one).
            "predictor": None
            if self.one_predictor_kernel is None
            else {"fit": self.predictor_fit(), "launches": "one" if self.predicts_in_one() else "split"},
            # The same of the end of substep (ends_in_one): the leave, the hold and the finish.
            "end": None
            if self.end_kernel is None
            else {"fit": self.end_fit(), "launches": "one" if self.ends_in_one() else "split"},
        }

    def _rest_slots(self):
        """Each group's slot in the rest law (:mod:`.sleep`): the one slot every body of its trees takes, where that
        tree can rest, else -1; ``None`` where no group's tree can rest (or no tree of the model can)."""
        rest = self.solver.sleep
        if rest is None:
            return None
        model = self.solver.model
        start = model.articulation_start.numpy()[: model.articulation_count + 1]
        child = model.joint_child.numpy()[start[0] : start[-1]]
        body_slot = rest.body_slot.numpy()
        slot = np.where(child >= 0, body_slot[np.maximum(child, 0)], -1)
        # An articulation's one slot: the least and the most of its joints' slots agree.
        low = np.minimum.reduceat(slot, start[:-1] - start[0])
        high = np.maximum.reduceat(slot, start[:-1] - start[0])
        never = rest.slot_never.numpy()
        art_slot = np.where((low == high) & (low >= 0), low, -1)
        art_slot[art_slot >= 0] = np.where(never[art_slot[art_slot >= 0]] == 0, art_slot[art_slot >= 0], -1)
        arts = self.sparse.forest_arts
        if arts is None:
            arts = self.sparse.plan.group_to_art.numpy()[:, None]
        slots = art_slot[arts]
        group_slot = np.where((slots == slots[:, :1]).all(axis=1), slots[:, 0], -1).astype(np.int32)
        return group_slot if (group_slot >= 0).any() else None

    def _bind_kernels(self):
        from . import tree_kinetic_state as native  # noqa: PLC0415

        layout = self.layout
        self.block_dim = layout.block
        # Whole blocks of the group's trees; the kernels guard the last block's tail.
        self.launch_count = -(-self.group_count // layout.pack)
        # The one repair a step launches; a comparing owner's compares the banks inside its blocks.
        self.repair_kernel = native.get_state_kernel(
            False,
            self.schedules,
            layout=layout,
            twist_roots=self._twist_roots,
            bank_coordinates=self.bank_coordinates if self.bank_compare else 0,
            clocked=self.clocked,
            diagonal=self.diagonal_mass,
            two_half=self.two_half,
        )
        self.finish_kernel = native.get_state_kernel(
            True,
            self.schedules,
            layout=layout,
            twist_roots=self._twist_roots,
            bank_coordinates=self.bank_coordinates if self.prescribed else 0,
            clocked=self.clocked,
            diagonal=self.diagonal_mass,
            two_half=self.two_half,
        )
        # A rest tree (no coordinates) predicts nothing: no force, solve or response launch.
        self.force_kernel = self.walk_solve_kernel = self.predictor_kernel = self.one_predictor_kernel = None
        self.end_kernel = None
        self._predictor_fit = self._end_fit = None
        if not layout.dofs:
            return
        classes = self._walk_classes()
        arch = self.solver.model.device.arch
        response = {
            "response": self._response,
            "clocked": self.clocked,
            "twists": self.publishes_twists,
            "classes": classes,
            "slips": self.solver.factor.walk_slip_capacity,
            "side": self.solver.factor.walk_side,
        }
        self.force_kernel = (
            native.get_force_kernel(
                self.schedules, layout=layout, response=self._response, classes=classes, device_arch=arch
            )
            if native.forces(layout)
            else None
        )
        self.walk_solve_kernel = (
            native.get_walk_solve_kernel(layout=layout, classes=classes) if native.walk_solves(layout) else None
        )
        self.predictor_kernel = native.get_predictor_kernel(self.schedules, layout=layout, device_arch=arch, **response)
        # The same three in one launch, which the group takes where it fits the device as they do (predictor_fit).
        self.one_predictor_kernel = native.get_one_predictor_kernel(self.schedules, layout=layout, **response)
        # The group's end of substep in one launch, which it takes where it predicts in one (ends_in_one): the step's
        # leave and hold of its trees, then its finish. A prescribed group keeps its own finish, as does a clocked one
        # and one under the audit, which reads the solved velocities between the leave and the finish.
        if not (self.clocked or self.prescribed or self.solver.options.diagnostics.audit):
            factor = self.solver.factor
            walking = getattr(factor, "walk_class_host", None)
            words = layout.words_roots or (False,) * len(layout.roots)
            roots = tuple(
                ()
                if walking is None or words[r]
                else tuple(sorted(int(k) for k in np.unique(walking[self._root_arts[:, r]]) if k >= 0))
                for r in range(len(layout.roots))
            )
            ends = (roots, tuple(factor.walk_classes) if walking is not None else (), factor.walk_slip_capacity > 0)
            self.end_kernel = native.get_state_kernel(
                True,
                self.schedules,
                layout=layout,
                twist_roots=self._twist_roots,
                diagonal=self.diagonal_mass,
                two_half=self.two_half,
                ends=(*ends, self.solver.sleep is not None),
            )
        # The trial's words between the predictor's halves and the walk's solve, at their global coordinates.
        if getattr(self, "trial", None) is None:
            dofs = max(int(self.solver.model.joint_dof_count), 1)
            self.trial = native.TrialWords()
            self.trial.force = wp.zeros(dofs, dtype=float, device=self.solver.model.device)
            self.trial.response = wp.zeros(dofs, dtype=float, device=self.solver.model.device)

    def launch_variants(self):
        """Each kernel the group launches with its threads per block (:func:`~newton._src.core.execution.compile_ahead`)."""
        for kernel in (
            self.repair_kernel,
            self.finish_kernel,
            self.force_kernel,
            self.predictor_kernel,
            self.one_predictor_kernel,
            self.end_kernel,
        ):
            yield kernel, self.block_dim
        yield self.walk_solve_kernel, self._walk_solve.block

    def predictor_fit(self) -> dict[str, dict[str, int]] | None:
        """How the group's predictor fits the device, read once from the compiled code: in one launch (``one``) and in
        its three launches (``split``, the largest of the three), the waves (:func:`~newton._src.core.execution.waves`:
        a launch's grid over the blocks its registers, block and shared memory keep resident on the device's
        multiprocessors) and the local memory a thread holds (:func:`~newton._src.core.memory.local_bytes`); ``None``
        for a rest tree. The group predicts in one launch (:meth:`predicts_in_one`) where each of its three launches
        holds the group's trees at once (one wave each: its phases are latency-bound, and joining them in the block
        loses no throughput) and the one launch holds no more local memory than the largest of them."""
        if self.one_predictor_kernel is None:
            return None
        if self._predictor_fit is None:
            device = self.solver.model.device
            walk = self.group_count * len(self.layout.roots)
            split = [
                (kernel, grid, block)
                for kernel, grid, block in (
                    (self.force_kernel, self.launch_count, self.block_dim),
                    (self.walk_solve_kernel, -(-walk // self._walk_solve.block), self._walk_solve.block),
                    (self.predictor_kernel, self.launch_count, self.block_dim),
                )
                if kernel is not None
            ]
            self._predictor_fit = {
                "one": {
                    "waves": execution.waves(self.one_predictor_kernel, self.launch_count, self.block_dim, device),
                    "local": memory.local_bytes(self.one_predictor_kernel, self.block_dim, device),
                },
                "split": {
                    "waves": max(execution.waves(kernel, grid, block, device) for kernel, grid, block in split),
                    "local": max(memory.local_bytes(kernel, block, device) for kernel, _, block in split),
                },
            }
        return self._predictor_fit

    def predicts_in_one(self) -> bool:
        """Whether the group's predictor runs in one launch (:meth:`predictor_fit`)."""
        fit = self.predictor_fit()
        return fit is not None and fit["split"]["waves"] == 1 and fit["one"]["local"] <= fit["split"]["local"]

    def end_fit(self) -> dict[str, dict[str, int]] | None:
        """How the group's end of substep fits the device in one launch (``one``) and as the finish and the step's leave
        (``split``, the larger of the two), as :meth:`predictor_fit` reads them; ``None`` without the one launch."""
        if self.end_kernel is None:
            return None
        if self._end_fit is None:
            device, factor = self.solver.model.device, self.solver.factor
            split = [(self.finish_kernel, self.block_dim)]
            if factor.walk_leave is not None:
                split.append((factor.walk_leave, factor.leave_shape.block))
            self._end_fit = {
                "one": {
                    "waves": execution.waves(self.end_kernel, self.launch_count, self.block_dim, device),
                    "local": memory.local_bytes(self.end_kernel, self.block_dim, device),
                },
                "split": {
                    "waves": execution.waves(self.finish_kernel, self.launch_count, self.block_dim, device),
                    "local": max(memory.local_bytes(kernel, block, device) for kernel, block in split),
                },
            }
        return self._end_fit

    def ends_in_one(self) -> bool:
        """Whether the group's end of substep runs in one launch: where the step leaves (``step_leaves``), by the
        predictor's rule (:meth:`predicts_in_one`), where the one launch holds the finish's waves and no more local
        memory than the finish or the leave (:meth:`end_fit`)."""
        fit = self.end_fit()
        return (
            self.step_leaves
            and fit is not None
            and self.predicts_in_one()
            and fit["one"]["waves"] == fit["split"]["waves"]
            and fit["one"]["local"] <= fit["split"]["local"]
        )

    def _walk_classes(self):
        """Each root's walking class (:class:`.tree_scan.WalkClass`, its path table in the walk the predictor solves
        by), or ``None`` for a prescribed root (no coordinates to solve) and a diagonal root (a negative family: its walk
        is the compact inverse, no table); every group's tree of a root has the same table."""
        from .tree_scan import WALK_BOTH, WalkClass  # noqa: PLC0415

        factor, layout = self.solver.factor, self.layout
        walking = getattr(factor, "walk_class_host", None)
        classes = []
        words = layout.words_roots or (False,) * len(layout.root_families)
        for r, family in enumerate(layout.root_families):
            # A free body on its words holds no walk (the predictor's words case answers it).
            if family <= 0 or words[r]:
                classes.append(None)
                continue
            arts = self._root_arts[:, r]
            if walking is None or np.any(walking[arts] < 0):
                raise RuntimeError("The predictor solves by the walk: the solver holds it for every responding tree")
            table = factor.walk_classes[walking[arts[0]]]
            for art in arts[1:].tolist():
                other = factor.walk_classes[walking[art]]
                if (other.parent, other.first) != (table.parent, table.first):
                    raise ValueError("A predictor group's trees of one root must share their walk's path table")
            count = table.coordinates
            # Each coordinate's column half where every tree of the root agrees, else read from its record.
            d0 = self.solver.forest.articulation_dof_start.numpy()
            halves = np.stack([factor.walk_half_host[int(d0[a]) : int(d0[a]) + count] for a in arts.tolist()])
            half = tuple(int(h[0]) if np.all(h == h[0]) else WALK_BOTH for h in halves.T)
            classes.append(WalkClass(table.parent, table.first, half))
        return tuple(classes)

    def _force_input(self, state_in, state_aug, control, dt):
        """Bind the predictor's inputs (tree_kinetic_state.FORCE_INPUT) for one step."""
        from .tree_kinetic_state import ForceInput  # noqa: PLC0415

        solver = self.solver
        twists = getattr(solver, "_predicted_twist", None)
        # Publish only when the contacts' residuals (Placement.hold_acts), decided after this owner, read them.
        consumer = solver.placement.acts_twists.shape[0] > 0
        return field_group.bind(
            ForceInput,
            solver=solver,
            factor=solver.factor,
            model=solver.model,
            state_in=state_in,
            state_aug=state_aug,
            control=control,
            dt=dt,
            stage_clocks=cached_state_binding.stage_clocks(solver),
            predicted_twist=self._no_twists if twists is None else twists,
            publish_twists=int(self.publishes_twists and consumer),
        )

    def _dimensions(self):
        model = self.solver.model
        return (
            self.solver.forest.world_count,
            model.world_count,
            model.articulation_count,
            model.body_count,
            model.joint_count,
            model.joint_coord_count,
            model.joint_dof_count,
        )

    def _mapping(self, name):
        return (
            self.solver.forest.free_root_joint_indices
            if name == "free_root_joint_indices"
            else getattr(self.sparse.plan, name)
        )

    def validate_model(self, flags=None):
        """Reject changed baked ownership before notification invalidates any state.

        Numeric notifications (joint DOF, inertial, shape and model properties)
        change values the caches refresh from, never parents, axes or body
        membership, so they are accepted outright. Every other notification
        compares the baked plan arrays on the device (one small readback)
        instead of fingerprinting them on the host; Isaac Lab issues a
        notification on every reset. Joint frames are not baked but watched:
        the kernels read them live, so a ``JOINT_PROPERTIES`` notification may
        move them, as Isaac Lab does to re-pose a fixed root; the proof then
        reports them moved and stores their new checksums, and the solver
        invalidates every cache. Body flags are not baked either: the kernels
        read the kinematic masks and armature the solver re-derives in place,
        after rejecting any flag change it cannot absorb.

        Returns:
            Whether the proof ran and found every input unchanged: the device
            checksums of every baked plan array, the joint axes included, and
            of the joint frames ``joint_X_p`` and ``joint_X_c`` match the
            values stored at construction or at the last notification that
            moved a frame. ``False`` when a frame moved. A device checksum is
            two position-sensitive 32-bit sums, not a word-by-word compare: one
            changed word always shows, and a random multi-word change collides
            with a probability of about 2**-64. Arrays the proof cannot view as
            device words (every array on CPU) compare by an exact host
            fingerprint. Numeric notifications skip the proof and return
            ``False``.
        """
        if not proof_runs(flags):
            return False
        if self._dimensions() != self._plan_dimensions:
            raise RuntimeError("Tree kinetic dimensions changed; reconstruct and recapture")

        def current(label):
            if label.endswith(" mapping"):
                return self._mapping(label[: -len(" mapping")])
            return getattr(self.solver.model, label)

        # A moved frame invalidates instead of raising; any other change raises.
        return not self._proof.validate(current, "Tree kinetic static")

    def invalidate(self, world_mask=None):
        """Invalidate current state for every owned articulation in selected worlds."""
        cached_state_binding.invalidate(
            self.solver.forest.world_count,
            world_mask,
            self._cache_to_art,
            self.sparse.plan.art_to_world,
            self.data.current_valid,
            self.data.geometry_valid,
        )

    def _publication(self, state_in, state_aug, state_out, dt):
        """Bind live current and next-state publication descriptors."""
        return cached_state_binding.publication(self.solver, state_in, state_aug, state_out, dt)

    @staticmethod
    def _bank(state):
        """Bind the bank a repair compares the input bank with."""
        from .tree_kinetic_state import StateBank  # noqa: PLC0415

        bank = StateBank()
        bank.joint_q, bank.joint_qd, bank.body_q, bank.body_qd = (
            state.joint_q,
            state.joint_qd,
            state.body_q,
            state.body_qd,
        )
        return bank

    def begin(self, state_in, state_aug, dt, *, state_out=None):
        """Repair current caches or late-request geometry before any factor read.

        Args:
            state_in: The step's input bank, which the repair publishes into.
            state_aug: The solver's augmented state.
            dt: The step duration [s].
            state_out: The step's output bank. A group whose cache the last finish
                published into it keeps that cache when ``state_in`` holds the same
                words (see :func:`~.tree_kinetic_state._bank_binding`). ``None``
                validates by the input bank's stamps alone.
        """
        data = self._publication(state_in, state_aug, state_in, dt)
        # The repair takes the launch ABI of the finish (get_state_kernel): a comparing repair reads a bank, the output
        # bank, or the input bank itself where there is none to compare (every group stamped with it exits before
        # comparing).
        bank = self._bank(state_out if self.bank_compare and state_out is not None else state_in)
        wp.launch_tiled(
            self.repair_kernel,
            dim=[self.launch_count],
            inputs=[
                self.sparse.plan,
                self.plan,
                data,
                self.data,
                self.solver.factor.mass_update_requested,
                self.solver.factor.clock,
                bank,
            ],
            block_dim=self.block_dim,
            device=self.solver.model.device,
        )

    def predict(self, state_in, state_aug, control, dt):
        """Apply live force buckets through held W with original root transport (a rest tree has none)."""
        if self.predictor_kernel is None:
            return
        solver = self.solver
        force = self._force_input(state_in, state_aug, control, dt)
        # A group of prescribed roots answers zero, and nothing reads that answer: its coordinates' v_hat and qdd, which
        # the finish overwrites (v_out = qd, qdd = 0) and the rows never read (a row takes a prescribed body's motion
        # from its published twist, contact_laws.prescribed_target). It launches only where the contacts read its
        # predicted twists (publish_twists).
        if self.prescribed and not force.publish_twists:
            return
        walk = solver.factor.walk_view()
        inputs = [self.sparse.plan, self.sparse.data, self.plan, self.data, force, walk, self.trial]
        device = solver.model.device
        # In one launch where it fits as the three do (predicts_in_one), else the force half (none where every root is
        # prescribed), the walk's solve (a thread a tree root; none where no root is walked), the response half (Z4.2).
        if self.predicts_in_one():
            wp.launch_tiled(
                self.one_predictor_kernel,
                dim=[self.launch_count],
                inputs=inputs,
                block_dim=self.block_dim,
                device=device,
            )
            return
        if self.force_kernel is not None:
            wp.launch_tiled(
                self.force_kernel, dim=[self.launch_count], inputs=inputs, block_dim=self.block_dim, device=device
            )
        if self.walk_solve_kernel is not None:
            wp.launch(
                self.walk_solve_kernel,
                dim=self.group_count * len(self.layout.roots),
                inputs=[self.group_count, self.sparse.plan, self.plan, walk, self.trial],
                block_dim=self._walk_solve.block,
                device=device,
            )
        wp.launch_tiled(
            self.predictor_kernel, dim=[self.launch_count], inputs=inputs, block_dim=self.block_dim, device=device
        )

    def finish(self, state_in, state_aug, state_out, dt):
        """Integrate once, publish complete public state and construct next bias; where the group ends its substep in
        one launch (:meth:`ends_in_one`), its trees' leave and hold first, which the step's leave and hold pass."""
        solver = self.solver
        data = self._publication(state_in, state_aug, state_out, dt)
        inputs = [
            self.sparse.plan,
            self.plan,
            data,
            self.data,
            solver.factor.mass_update_requested,
            solver.factor.clock,
            # The input bank, which a prescribed group's finish compares its output bank with.
            self._bank(state_in) if self.prescribed else self._no_bank,
        ]
        kernel = self.finish_kernel
        if self.ends_in_one():
            kernel = self.end_kernel
            rest, walk_class = solver.sleep, solver.factor.walk_class
            inputs += [
                solver.factor.walk_view(),
                self._no_slots if walk_class is None else walk_class,
                self._no_slots if rest is None else rest.dof_slot,
                self._no_slots if rest is None else self._asleep,
            ]
        wp.launch_tiled(
            kernel, dim=[self.launch_count], inputs=inputs, block_dim=self.block_dim, device=solver.model.device
        )

    def ends(self) -> tuple[np.ndarray, np.ndarray]:
        """The articulations and the coordinates whose leave and hold the group's end of substep runs (:meth:`finish`),
        none where it ends in the step's: the step's one leave and hold pass them."""
        if not self.ends_in_one():
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        # Each group's coordinates, from its articulation's first on (the finish's: accelerations), but its free bodies
        # on their words (layout.words_roots): the step's leave and hold pass them.
        forest = self.solver.forest
        first = forest.articulation_dof_start.numpy()[self.sparse.plan.group_to_art.numpy()]
        dofs = (first[:, None] + np.arange(self.layout.dofs)).ravel()
        arts = self._root_arts.ravel().astype(np.int32)
        words = arts[forest.free_body_host[arts]]
        if words.size:
            free = (forest.articulation_dof_start_host[words][:, None] + np.arange(6)).ravel()
            dofs = dofs[~np.isin(dofs, free)]
        return arts[~forest.free_body_host[arts]], dofs.astype(np.int32)
