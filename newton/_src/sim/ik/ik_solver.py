# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Frontend wrapper for inverse-kinematics optimizers with sampling/selection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import Any

import numpy as np
import warp as wp

from ..model import Model
from .ik_common import IKJacobianType, IKMemoryEstimate, IKSolveResult
from .ik_lbfgs_optimizer import IKOptimizerLBFGS
from .ik_lm_optimizer import IKOptimizerLM, _lm_global_workspace_bytes
from .ik_objectives import IKObjective


class IKOptimizer(StrEnum):
    """Optimizer backends supported by :class:`~newton.ik.IKSolver`."""

    LM = "lm"
    """Use a Levenberg-Marquardt optimizer."""

    LBFGS = "lbfgs"
    """Use an L-BFGS quasi-Newton optimizer."""


class IKSampler(StrEnum):
    """Sampling strategies used by :class:`~newton.ik.IKSolver` before optimization."""

    NONE = "none"
    """Disable sampling and use the input seed as-is."""

    GAUSS = "gauss"
    """Perturb the input seed with Gaussian noise, clamped to joint limits."""

    ROBERTS = "roberts"
    """Use a deterministic low-discrepancy (Roberts) sequence over joint limits."""

    UNIFORM = "uniform"
    """Sample each bounded joint uniformly within its limits."""


@wp.kernel
def _sample_none_kernel(
    joint_q_in: wp.array2d[wp.float32],
    n_seeds: int,
    n_coords: int,
    joint_q_out: wp.array2d[wp.float32],
):
    expanded_idx = wp.tid()
    problem_idx = expanded_idx // n_seeds

    for coord in range(n_coords):
        joint_q_out[expanded_idx, coord] = joint_q_in[problem_idx, coord]


@wp.kernel
def _sample_gauss_kernel(
    joint_q_in: wp.array2d[wp.float32],
    n_seeds: int,
    n_coords: int,
    noise_std: float,
    joint_lower: wp.array[wp.float32],
    joint_upper: wp.array[wp.float32],
    joint_bounded: wp.array[wp.int32],
    base_seed: wp.array[wp.uint32],
    joint_q_out: wp.array2d[wp.float32],
):
    expanded_idx = wp.tid()
    problem_idx = expanded_idx // n_seeds
    seed_idx = expanded_idx % n_seeds

    for coord in range(n_coords):
        base = joint_q_in[problem_idx, coord]
        if seed_idx == 0:
            val = base
        else:
            seed = wp.int32(base_seed[0])
            offset = wp.int32(expanded_idx) * wp.int32(n_coords) + wp.int32(coord)
            state = wp.rand_init(seed, offset)
            val = base + wp.randn(state) * noise_std
            if joint_bounded[coord]:
                lo = joint_lower[coord]
                hi = joint_upper[coord]
                val = wp.min(wp.max(val, lo), hi)
        joint_q_out[expanded_idx, coord] = val


@wp.kernel
def _sample_uniform_kernel(
    n_coords: int,
    joint_lower: wp.array[wp.float32],
    joint_upper: wp.array[wp.float32],
    joint_bounded: wp.array[wp.int32],
    base_seed: wp.array[wp.uint32],
    joint_q_out: wp.array2d[wp.float32],
):
    expanded_idx = wp.tid()

    for coord in range(n_coords):
        if joint_bounded[coord]:
            lo = joint_lower[coord]
            hi = joint_upper[coord]
            span = hi - lo
            seed = wp.int32(base_seed[0])
            offset = wp.int32(expanded_idx) * wp.int32(n_coords) + wp.int32(coord)
            state = wp.rand_init(seed, offset)
            val = lo + wp.randf(state) * span
        else:
            val = 0.0
        joint_q_out[expanded_idx, coord] = val


@wp.kernel
def _sample_roberts_kernel(
    n_seeds: int,
    n_coords: int,
    roberts_basis: wp.array[wp.float32],
    joint_lower: wp.array[wp.float32],
    joint_upper: wp.array[wp.float32],
    joint_bounded: wp.array[wp.int32],
    joint_q_out: wp.array2d[wp.float32],
):
    expanded_idx = wp.tid()
    seed_idx = expanded_idx % n_seeds

    for coord in range(n_coords):
        if joint_bounded[coord]:
            lo = joint_lower[coord]
            hi = joint_upper[coord]
            span = hi - lo
            basis = roberts_basis[coord]
            val = lo + wp.mod(float(seed_idx) * basis, 1.0) * span
        else:
            val = 0.0
        joint_q_out[expanded_idx, coord] = val


@wp.kernel
def _select_best_seed_indices(
    costs: wp.array[wp.float32],
    n_seeds: int,
    best: wp.array[wp.int32],
):
    problem_idx = wp.tid()
    base = problem_idx * n_seeds
    best_seed = wp.int32(0)
    best_cost = wp.float32(costs[base])

    for seed_idx in range(1, n_seeds):
        idx = base + seed_idx
        cost = wp.float32(costs[idx])
        if cost < best_cost:
            best_cost = cost
            best_seed = wp.int32(seed_idx)

    best[problem_idx] = best_seed


@wp.kernel
def _gather_best_seed(
    joint_q_expanded: wp.array2d[wp.float32],
    best: wp.array[wp.int32],
    n_seeds: int,
    n_coords: int,
    joint_q_out: wp.array2d[wp.float32],
):
    problem_idx, coord_idx = wp.tid()
    best_seed = best[problem_idx]
    expanded_idx = problem_idx * n_seeds + best_seed
    joint_q_out[problem_idx, coord_idx] = joint_q_expanded[expanded_idx, coord_idx]


@wp.kernel
def _pull_seed(
    seed_state: wp.array[wp.uint32],
    out_seed: wp.array[wp.uint32],
):
    out_seed[0] = seed_state[0]
    seed_state[0] = seed_state[0] + wp.uint32(1)


@wp.kernel
def _set_seed(
    seed_state: wp.array[wp.uint32],
    value: wp.uint32,
):
    seed_state[0] = value


class IKSolver:
    """High-level inverse-kinematics front end with optional multi-seed sampling.

    ``IKSolver`` expands each base problem into one or more candidate seeds,
    delegates optimization to :class:`~newton.ik.IKOptimizerLM` or
    :class:`~newton.ik.IKOptimizerLBFGS`, and keeps the lowest-cost candidate for each
    base problem.

    Forward kinematics follows articulation tree joints. Joints outside
    articulations, including loop-closing joints, do not contribute to link
    poses or their position/rotation Jacobians; loop-closure constraints are
    not enforced by this solver. Position and rotation objectives require a
    link with an incoming articulation joint and raise :class:`ValueError`
    otherwise. External root parents retain their :attr:`Model.body_q` pose
    from solver initialization. Models with multiple incoming articulation
    joints for any body are rejected with :class:`ValueError`, even when the
    objective targets a different link. Rebuild the solver after changing an
    external root parent's model pose; ``reset()`` does not refresh that pose.

    Args:
        model: Shared articulation model.
        n_problems: Number of base IK problems solved together.
        objectives: Ordered IK objectives shared by all problems.
        optimizer: Optimizer backend to use.
        jacobian_mode: Jacobian backend to use inside the optimizer.
        sampler: Initial-seed sampling strategy.
        n_seeds: Number of candidate seeds generated per base problem.
        noise_std: Standard deviation used by
            :attr:`~newton.ik.IKSampler.GAUSS` [m or rad].
        rng_seed: Seed for stochastic samplers.
        lambda_initial: Initial LM damping factor.
        lambda_factor: LM damping update factor.
        lambda_min: Minimum LM damping value.
        lambda_max: Maximum LM damping value.
        rho_min: Minimum LM acceptance ratio.
        joint_dof_mask: Optional model-wide mask, shape ``[joint_dof_count]``,
            indexed in DOF (velocity) space per :attr:`Model.joint_qd_start` —
            a free joint has 6 entries. ``True`` entries are optimized;
            ``False`` entries receive an exactly-zero update. Quaternion-
            integrated joints (free/ball/distance) must be masked
            all-or-nothing, which the constructor enforces. The mask array
            must not be modified after construction. Currently supported by
            the LM optimizer with sampling disabled.
        history_len: Number of correction pairs retained by L-BFGS.
        h0_scale: Initial inverse-Hessian scale for L-BFGS.
        line_search_alphas: Candidate line-search step sizes for L-BFGS.
        wolfe_c1: Armijo constant for the L-BFGS line search.
        wolfe_c2: Curvature constant for the L-BFGS line search.
    """

    @staticmethod
    def estimate_memory(
        model: Model,
        n_problems: int,
        objectives: Sequence[IKObjective],
        *,
        optimizer: IKOptimizer | str = IKOptimizer.LM,
        jacobian_mode: IKJacobianType | str = IKJacobianType.AUTODIFF,
        sampler: IKSampler | str = IKSampler.NONE,
        n_seeds: int = 1,
    ) -> IKMemoryEstimate:
        """Estimate persistent solver device memory before allocation.

        Objective instances may be one-row representatives. Their
        :meth:`~newton.ik.IKObjective.estimate_memory` implementations receive
        the requested production dimensions and must include persistent objective
        workspaces created during initialization. Constructor-supplied target
        arrays are caller-owned and excluded.

        Args:
            model: Shared articulation model.
            n_problems: Number of base IK problems.
            objectives: Representative ordered objective tuple.
            optimizer: Optimizer backend to estimate.
            jacobian_mode: Jacobian backend used by the optimizer.
            sampler: Initial-seed sampling strategy.
            n_seeds: Candidate seeds generated per base problem.

        Returns:
            Persistent device-memory estimate [byte].
        """
        optimizer = IKOptimizer(optimizer) if isinstance(optimizer, str) else optimizer
        jacobian_mode = IKJacobianType(jacobian_mode) if isinstance(jacobian_mode, str) else jacobian_mode
        sampler = IKSampler(sampler) if isinstance(sampler, str) else sampler
        if n_problems < 1:
            raise ValueError("n_problems must be positive")
        if n_seeds < 1:
            raise ValueError("n_seeds must be positive")
        if sampler is IKSampler.NONE and n_seeds != 1:
            raise ValueError("sampler 'none' requires n_seeds == 1")
        if optimizer is not IKOptimizer.LM:
            raise NotImplementedError("IK memory estimation currently supports the LM optimizer")

        float_bytes = wp.types.type_size_in_bytes(wp.float32)
        int_bytes = wp.types.type_size_in_bytes(wp.int32)
        transform_bytes = wp.types.type_size_in_bytes(wp.transform)
        spatial_bytes = wp.types.type_size_in_bytes(wp.spatial_vector)
        n_expanded = n_problems * n_seeds
        n_coords = model.joint_coord_count
        n_dofs = model.joint_dof_count
        n_bodies = model.body_count
        n_joints = model.joint_count
        n_residuals = sum(objective.residual_dim() for objective in objectives)
        if n_residuals < 1:
            raise ValueError("objectives must contribute at least one residual")

        frontend_bytes = (
            n_expanded * n_coords * float_bytes
            + n_problems * int_bytes
            + 2 * int_bytes
            + n_expanded * int_bytes
            + 3 * n_coords * float_bytes
        )
        if sampler is IKSampler.ROBERTS:
            frontend_bytes += n_coords * float_bytes

        uses_autodiff = jacobian_mode in (IKJacobianType.AUTODIFF, IKJacobianType.MIXED)
        optimizer_bytes = n_expanded * (
            n_dofs * float_bytes
            + n_bodies * transform_bytes * (2 if uses_autodiff else 1)
            + (n_bodies * spatial_bytes if uses_autodiff else 0)
            + n_residuals * float_bytes * (5 if uses_autodiff else 3)
            + n_residuals * n_dofs * float_bytes
            + n_dofs * float_bytes * (2 if uses_autodiff else 1)
            + n_coords * float_bytes * (2 if uses_autodiff else 1)
            + 6 * int_bytes
            + n_joints * transform_bytes
            + wp.types.type_size_in_bytes(wp.bool)
        )
        has_analytic = any(objective.supports_analytic() for objective in objectives)
        if jacobian_mode != IKJacobianType.AUTODIFF and has_analytic:
            optimizer_bytes += n_expanded * n_dofs * spatial_bytes
        available_shared_bytes = model.device.max_shared_memory_per_block if model.device.is_cuda else None
        optimizer_bytes += _lm_global_workspace_bytes(n_expanded, n_dofs, n_residuals, available_shared_bytes)
        optimizer_bytes += float_bytes + int_bytes

        objective_bytes = 0
        for objective in objectives:
            objective_mode = jacobian_mode
            if jacobian_mode == IKJacobianType.MIXED:
                objective_mode = IKJacobianType.ANALYTIC if objective.supports_analytic() else IKJacobianType.AUTODIFF
            estimate = objective.estimate_memory(model, objective_mode, n_problems, n_expanded, n_residuals)
            if estimate < 0:
                raise ValueError(f"{type(objective).__name__}.estimate_memory() returned a negative value")
            objective_bytes += estimate

        return IKMemoryEstimate(
            frontend_bytes=frontend_bytes,
            optimizer_bytes=optimizer_bytes,
            objective_bytes=objective_bytes,
        )

    def __init__(
        self,
        model: Model,
        n_problems: int,
        objectives: Sequence[IKObjective],
        *,
        optimizer: IKOptimizer | str = IKOptimizer.LM,
        jacobian_mode: IKJacobianType | str = IKJacobianType.AUTODIFF,
        sampler: IKSampler | str = IKSampler.NONE,
        n_seeds: int = 1,
        noise_std: float = 0.1,
        rng_seed: int = 12345,
        # LM parameters
        lambda_initial: float = 0.1,
        lambda_factor: float = 2.0,
        lambda_min: float = 1e-5,
        lambda_max: float = 1e10,
        rho_min: float = 1e-3,
        joint_dof_mask: wp.array[wp.bool] | None = None,
        # L-BFGS parameters
        history_len: int = 10,
        h0_scale: float = 1.0,
        line_search_alphas: Sequence[float] | None = None,
        wolfe_c1: float = 1e-4,
        wolfe_c2: float = 0.9,
    ) -> None:
        if isinstance(optimizer, str):
            optimizer = IKOptimizer(optimizer)
        if isinstance(jacobian_mode, str):
            jacobian_mode = IKJacobianType(jacobian_mode)
        if isinstance(sampler, str):
            sampler = IKSampler(sampler)

        if n_seeds < 1:
            raise ValueError("n_seeds must be >= 1")
        if sampler is IKSampler.NONE and n_seeds != 1:
            raise ValueError("sampler 'none' requires n_seeds == 1")
        if joint_dof_mask is not None:
            if optimizer is not IKOptimizer.LM:
                raise ValueError("joint_dof_mask is only supported by the LM optimizer")
            if sampler is not IKSampler.NONE:
                raise ValueError("joint_dof_mask requires sampler='none'")
            # remaining mask validation happens in IKOptimizerLM

        self.model = model
        self.device = model.device
        self.objectives = objectives
        self.optimizer_type = optimizer
        self.sampler = sampler
        self.n_problems = n_problems
        self.n_seeds = n_seeds
        self.n_expanded = n_problems * n_seeds
        self.n_coords = model.joint_coord_count
        self.noise_std = noise_std
        self._rng_seed = np.uint32(rng_seed)

        self.joint_q_expanded = wp.zeros((self.n_expanded, self.n_coords), dtype=wp.float32, device=self.device)
        self.best_indices = wp.zeros(self.n_problems, dtype=wp.int32, device=self.device)
        self._seed_state = wp.array(np.array([self._rng_seed], dtype=np.uint32), dtype=wp.uint32, device=self.device)
        self._seed_tmp = wp.zeros(1, dtype=wp.uint32, device=self.device)

        base_idx_np = np.repeat(np.arange(self.n_problems, dtype=np.int32), self.n_seeds)
        self.problem_idx_expanded = wp.array(base_idx_np, dtype=wp.int32, device=self.device)

        lower_np = model.joint_limit_lower.numpy()[: self.n_coords].astype(np.float32)
        upper_np = model.joint_limit_upper.numpy()[: self.n_coords].astype(np.float32)
        span_np = upper_np - lower_np
        bounded_mask_np = (np.isfinite(lower_np) & np.isfinite(upper_np) & (np.abs(span_np) < 1.0e5)).astype(np.int32)
        lower_np = np.where(bounded_mask_np, lower_np, 0.0).astype(np.float32)
        upper_np = np.where(bounded_mask_np, upper_np, 0.0).astype(np.float32)

        self.joint_lower = wp.array(lower_np, dtype=wp.float32, device=self.device)
        self.joint_upper = wp.array(upper_np, dtype=wp.float32, device=self.device)
        self.joint_bounded = wp.array(bounded_mask_np, dtype=wp.int32, device=self.device)

        if sampler is IKSampler.ROBERTS:
            roberts_basis = self._compute_roberts_basis(self.n_coords)
            self.roberts_basis = wp.array(roberts_basis, dtype=wp.float32, device=self.device)
        else:
            self.roberts_basis = None

        if optimizer is IKOptimizer.LM:
            self._impl = IKOptimizerLM(
                model,
                self.n_expanded,
                objectives,
                problem_idx=self.problem_idx_expanded,
                lambda_initial=lambda_initial,
                jacobian_mode=jacobian_mode,
                lambda_factor=lambda_factor,
                lambda_min=lambda_min,
                lambda_max=lambda_max,
                rho_min=rho_min,
                joint_dof_mask=joint_dof_mask,
            )
        elif optimizer is IKOptimizer.LBFGS:
            self._impl = IKOptimizerLBFGS(
                model,
                self.n_expanded,
                objectives,
                problem_idx=self.problem_idx_expanded,
                jacobian_mode=jacobian_mode,
                history_len=history_len,
                h0_scale=h0_scale,
                line_search_alphas=line_search_alphas,
                wolfe_c1=wolfe_c1,
                wolfe_c2=wolfe_c2,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer}")

        self.costs_expanded = self._impl.costs

    def solve(
        self,
        joint_q_in: wp.array2d[wp.float32],
        joint_q_out: wp.array2d[wp.float32],
        max_iterations: int = 50,
        step_size: float = 1.0,
        *,
        active_problem_count: int | None = None,
        convergence_tolerance: float | None = 1.0e-6,
        convergence_check_interval: int = 1,
        projection: Callable[[wp.array2d[wp.float32]], None] | None = None,
        projection_interval: int = 1,
        active: wp.array[wp.bool] | None = None,
        use_cuda_graph: bool = False,
    ) -> IKSolveResult:
        """Solve all base problems continuously and select the best seeds.

        Sampling and optimizer state are initialized once. Convergence checks
        and projections occur inside that same solve, so accepted LM damping
        state is preserved across every interval.

        Args:
            joint_q_in: Input joint coordinates [m or rad], shape
                [n_problems, joint_coord_count].
            joint_q_out: Selected joint coordinates [m or rad], shape
                [n_problems, joint_coord_count]. It may alias ``joint_q_in``.
            max_iterations: Maximum number of optimizer iterations.
            step_size: Unitless LM update scale.
            active_problem_count: Valid leading base problems included in
                convergence and reported costs. Padded rows are not executed.
            convergence_tolerance: Absolute mean-cost change that terminates
                the solve. Set to ``None`` to run exactly ``max_iterations``.
            convergence_check_interval: Iterations between convergence checks.
            projection: Optional in-place projection of the active expanded
                sampled coordinates. Residuals and costs are refreshed after
                each call.
            projection_interval: Iterations between projection calls.
            active: Optional mask over expanded sampled candidates, shape
                [n_problems * n_seeds], with the in-place semantics of
                :meth:`IKOptimizerLM.solve`. Projections see the same rows.
            use_cuda_graph: Replay optimizer steps between projections and
                checks as captured CUDA graphs; see :meth:`IKOptimizerLM.solve`.

        Returns:
            Immutable solve summary over expanded sampled candidates.
        """
        if joint_q_in.shape != (self.n_problems, self.n_coords):
            raise ValueError("joint_q_in has incompatible shape")
        if joint_q_out.shape != (self.n_problems, self.n_coords):
            raise ValueError("joint_q_out has incompatible shape")
        if self.optimizer_type is not IKOptimizer.LM:
            raise NotImplementedError("continuous solve currently supports the LM optimizer")
        active_problem_count = self.n_problems if active_problem_count is None else active_problem_count
        if active_problem_count < 1 or active_problem_count > self.n_problems:
            raise ValueError("active_problem_count must be within the solver capacity")

        self._sample(joint_q_in, active_problem_count)
        result = self._impl.solve(
            self.joint_q_expanded,
            self.joint_q_expanded,
            max_iterations=max_iterations,
            step_size=step_size,
            active_batch_count=active_problem_count * self.n_seeds,
            convergence_tolerance=convergence_tolerance,
            convergence_check_interval=convergence_check_interval,
            projection=projection,
            projection_interval=projection_interval,
            active=active,
            use_cuda_graph=use_cuda_graph,
        )
        self._select(joint_q_out, active_problem_count)
        return result

    def step(
        self,
        joint_q_in: wp.array2d[wp.float32],
        joint_q_out: wp.array2d[wp.float32],
        iterations: int = 50,
        step_size: float = 1.0,
    ) -> None:
        """Solve all base problems and write the best result for each one.

        Args:
            joint_q_in: Input joint coordinates [m or rad] for the base
                problems, shape [n_problems, joint_coord_count].
            joint_q_out: Output joint coordinates [m or rad] for the selected
                solution of each base problem, shape [n_problems, joint_coord_count].
                It may alias ``joint_q_in``.
            iterations: Number of optimizer iterations to run for each sampled
                seed.
            step_size: Unitless LM step scale. Ignored by the L-BFGS backend.
        """
        if joint_q_in.shape != (self.n_problems, self.n_coords):
            raise ValueError("joint_q_in has incompatible shape")
        if joint_q_out.shape != (self.n_problems, self.n_coords):
            raise ValueError("joint_q_out has incompatible shape")

        self._sample(joint_q_in)

        self._impl.reset()

        if self.optimizer_type is IKOptimizer.LM:
            self._impl.step(self.joint_q_expanded, self.joint_q_expanded, iterations=iterations, step_size=step_size)
        elif self.optimizer_type is IKOptimizer.LBFGS:
            self._impl.step(self.joint_q_expanded, self.joint_q_expanded, iterations=iterations)
        else:
            raise RuntimeError(f"Unsupported optimizer: {self.optimizer_type}")

        self._impl.compute_costs(self.joint_q_expanded)
        self._select(joint_q_out)

    def _select(self, joint_q_out: wp.array2d[wp.float32], active_problem_count: int | None = None) -> None:
        """Write the lowest-cost sampled seed for every active base problem."""
        active_problem_count = self.n_problems if active_problem_count is None else active_problem_count
        if self.n_seeds == 1:
            if joint_q_out.ptr != self.joint_q_expanded.ptr:
                wp.copy(joint_q_out[:active_problem_count], self.joint_q_expanded[:active_problem_count])
            return

        wp.launch(
            _select_best_seed_indices,
            dim=active_problem_count,
            inputs=[self.costs_expanded, self.n_seeds],
            outputs=[self.best_indices],
            device=self.device,
        )
        wp.launch(
            _gather_best_seed,
            dim=[active_problem_count, self.n_coords],
            inputs=[self.joint_q_expanded, self.best_indices, self.n_seeds, self.n_coords],
            outputs=[joint_q_out],
            device=self.device,
        )

    def reset(self) -> None:
        """Reset optimizer state, selected seeds, and the sampler RNG."""
        self._impl.reset()
        self.best_indices.zero_()
        wp.launch(
            _set_seed,
            dim=1,
            inputs=[self._seed_state, int(self._rng_seed)],
            device=self.device,
        )

    @property
    def joint_q(self) -> wp.array2d[wp.float32]:
        """Expanded joint-coordinate buffer that stores all sampled seeds."""
        return self.joint_q_expanded

    @property
    def costs(self) -> wp.array[wp.float32]:
        """Expanded per-seed objective costs from the most recent solve."""
        return self.costs_expanded

    def __getattr__(self, name: str) -> Any:
        return getattr(self._impl, name)

    def _sample(self, joint_q_in: wp.array2d[wp.float32], active_problem_count: int | None = None) -> None:
        active_problem_count = self.n_problems if active_problem_count is None else active_problem_count
        active_expanded_count = active_problem_count * self.n_seeds
        wp.launch(
            _pull_seed,
            dim=1,
            inputs=[self._seed_state],
            outputs=[self._seed_tmp],
            device=self.device,
        )

        if self.sampler is IKSampler.NONE:
            wp.launch(
                _sample_none_kernel,
                dim=active_expanded_count,
                inputs=[joint_q_in, self.n_seeds, self.n_coords],
                outputs=[self.joint_q_expanded],
                device=self.device,
            )
            return

        if self.sampler is IKSampler.GAUSS:
            wp.launch(
                _sample_gauss_kernel,
                dim=active_expanded_count,
                inputs=[
                    joint_q_in,
                    self.n_seeds,
                    self.n_coords,
                    self.noise_std,
                    self.joint_lower,
                    self.joint_upper,
                    self.joint_bounded,
                    self._seed_tmp,
                ],
                outputs=[self.joint_q_expanded],
                device=self.device,
            )
            return

        if self.sampler is IKSampler.UNIFORM:
            wp.launch(
                _sample_uniform_kernel,
                dim=active_expanded_count,
                inputs=[
                    self.n_coords,
                    self.joint_lower,
                    self.joint_upper,
                    self.joint_bounded,
                    self._seed_tmp,
                ],
                outputs=[self.joint_q_expanded],
                device=self.device,
            )
            return

        if self.sampler is IKSampler.ROBERTS:
            wp.launch(
                _sample_roberts_kernel,
                dim=active_expanded_count,
                inputs=[
                    self.n_seeds,
                    self.n_coords,
                    self.roberts_basis,
                    self.joint_lower,
                    self.joint_upper,
                    self.joint_bounded,
                ],
                outputs=[self.joint_q_expanded],
                device=self.device,
            )
            return

        raise RuntimeError(f"Unsupported sampler: {self.sampler}")

    @staticmethod
    def _compute_roberts_basis(n_coords: int) -> np.ndarray:
        x = 1.5
        for _ in range(20):
            f = x ** (n_coords + 1) - x - 1.0
            df = (n_coords + 1) * x**n_coords - 1.0
            x_next = x - f / df
            if abs(x_next - x) < 1.0e-12:
                break
            x = x_next
        basis = 1.0 - 1.0 / x ** (1 + np.arange(n_coords))
        return basis.astype(np.float32)
