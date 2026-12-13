# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import unittest

import numpy as np
import warp as wp

import newton
import newton.ik as ik
from newton._src.sim.ik.ik_common import eval_fk_batched
from newton.tests.unittest_utils import (
    add_function_test,
    assert_np_equal,
    get_selected_cuda_test_devices,
    get_test_devices,
)

# ----------------------------------------------------------------------------
# helpers: planar 2-revolute baseline
# ----------------------------------------------------------------------------


def _build_two_link_planar(device) -> newton.Model:
    """Returns a singleton model with one 2-DOF planar arm."""
    builder = newton.ModelBuilder()

    link1 = builder.add_link(
        xform=wp.transform([0.5, 0.0, 0.0], wp.quat_identity()),
        mass=1.0,
    )
    joint1 = builder.add_joint_revolute(
        parent=-1,
        child=link1,
        parent_xform=wp.transform([0.0, 0.0, 0.0], wp.quat_identity()),
        child_xform=wp.transform([-0.5, 0.0, 0.0], wp.quat_identity()),
        axis=[0.0, 0.0, 1.0],
    )

    link2 = builder.add_link(
        xform=wp.transform([1.5, 0.0, 0.0], wp.quat_identity()),
        mass=1.0,
    )
    joint2 = builder.add_joint_revolute(
        parent=link1,
        child=link2,
        parent_xform=wp.transform([0.5, 0.0, 0.0], wp.quat_identity()),
        child_xform=wp.transform([-0.5, 0.0, 0.0], wp.quat_identity()),
        axis=[0.0, 0.0, 1.0],
    )

    # Create articulation from joints
    builder.add_articulation([joint1, joint2])

    model = builder.finalize(device=device, requires_grad=True)
    return model


# ----------------------------------------------------------------------------
# helpers - FREE-REV
# ----------------------------------------------------------------------------


def _build_free_plus_revolute(device) -> newton.Model:
    """
    Returns a model whose root link is attached with a FREE joint
    followed by one REV link.
    """
    builder = newton.ModelBuilder()

    link1 = builder.add_link(
        xform=wp.transform([0.0, 0.0, 0.0], wp.quat_identity()),
        mass=1.0,
    )
    joint1 = builder.add_joint_free(
        parent=-1,
        child=link1,
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform_identity(),
    )

    link2 = builder.add_link(
        xform=wp.transform([1.0, 0.0, 0.0], wp.quat_identity()),
        mass=1.0,
    )
    joint2 = builder.add_joint_revolute(
        parent=link1,
        child=link2,
        parent_xform=wp.transform([0.5, 0.0, 0.0], wp.quat_identity()),
        child_xform=wp.transform([-0.5, 0.0, 0.0], wp.quat_identity()),
        axis=[0.0, 0.0, 1.0],
    )

    # Create articulation from joints
    builder.add_articulation([joint1, joint2])

    model = builder.finalize(device=device, requires_grad=True)
    return model


def _add_free_distance_joint(builder, joint_type, parent, child, parent_xform, child_xform):
    if joint_type == newton.JointType.FREE:
        return builder.add_joint_free(
            parent=parent,
            child=child,
            parent_xform=parent_xform,
            child_xform=child_xform,
        )
    if joint_type == newton.JointType.DISTANCE:
        return builder.add_joint_distance(
            parent=parent,
            child=child,
            parent_xform=parent_xform,
            child_xform=child_xform,
            min_distance=-1.0,
            max_distance=-1.0,
        )
    raise AssertionError(f"Unsupported joint type: {joint_type}")


def _joint_type_name(joint_type):
    if joint_type == newton.JointType.FREE:
        return "free"
    if joint_type == newton.JointType.DISTANCE:
        return "distance"
    raise AssertionError(f"Unsupported joint type: {joint_type}")


def _build_descendant_free_distance(device, joint_type) -> tuple[newton.Model, int]:
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0), up_axis=newton.Axis.Y)
    base = builder.add_link(mass=1.0)
    child = builder.add_link(mass=1.0)
    builder.body_com[child] = wp.vec3(0.21, -0.07, 0.16)

    root = builder.add_joint_revolute(
        parent=-1,
        child=base,
        axis=newton.Axis.Z,
        parent_xform=wp.transform(
            wp.vec3(0.2, -0.1, 0.3),
            wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, -0.2, 1.0)), 0.55),
        ),
        child_xform=wp.transform_identity(),
    )
    child_joint = _add_free_distance_joint(
        builder=builder,
        joint_type=joint_type,
        parent=base,
        child=child,
        parent_xform=wp.transform(
            wp.vec3(0.7, -0.2, 0.4),
            wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.2, 1.0, -0.3)), 0.7),
        ),
        child_xform=wp.transform(
            wp.vec3(0.15, -0.05, 0.2),
            wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, -0.2, 0.4)), -0.9),
        ),
    )
    builder.add_articulation([root, child_joint])
    return builder.finalize(device=device, requires_grad=True), child


def _build_root_free_distance(device, joint_type) -> tuple[newton.Model, int]:
    builder = newton.ModelBuilder()
    body = builder.add_link(mass=1.0, inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    builder.body_com[body] = wp.vec3(0.2, -0.1, 0.3)
    joint = _add_free_distance_joint(
        builder=builder,
        joint_type=joint_type,
        parent=-1,
        child=body,
        parent_xform=wp.transform(
            wp.vec3(0.3, -0.4, 0.6),
            wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.2, 1.0, -0.3)), 0.7),
        ),
        child_xform=wp.transform_identity(),
    )
    builder.add_articulation([joint])
    return builder.finalize(device=device, requires_grad=True), body


# ----------------------------------------------------------------------------
# helpers - D6
# ----------------------------------------------------------------------------


def _build_single_d6(device) -> newton.Model:
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.JointDofConfig
    link = builder.add_link(xform=wp.transform_identity(), mass=1.0)
    joint = builder.add_joint_d6(
        parent=-1,
        child=link,
        linear_axes=[cfg(axis=newton.Axis.X), cfg(axis=newton.Axis.Y), cfg(axis=newton.Axis.Z)],
        angular_axes=[cfg(axis=[1, 0, 0]), cfg(axis=[0, 1, 0]), cfg(axis=[0, 0, 1])],
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform_identity(),
    )
    # Create articulation from the joint
    builder.add_articulation([joint])
    return builder.finalize(device=device, requires_grad=True)


# ----------------------------------------------------------------------------
# common FK utility
# ----------------------------------------------------------------------------


def _fk_end_effector_positions(
    model: newton.Model, body_q_2d: wp.array, n_problems: int, ee_link_index: int, ee_offset: wp.vec3
) -> np.ndarray:
    """Returns an (N,3) array with end-effector world positions for every problem."""
    positions = np.zeros((n_problems, 3), dtype=np.float32)
    body_q_np = body_q_2d.numpy()  # shape: [n_problems, model.body_count]

    for prob in range(n_problems):
        body_tf = body_q_np[prob, ee_link_index]
        pos = wp.vec3(body_tf[0], body_tf[1], body_tf[2])
        rot = wp.quat(body_tf[3], body_tf[4], body_tf[5], body_tf[6])
        ee_world = wp.transform_point(wp.transform(pos, rot), ee_offset)
        positions[prob] = [ee_world[0], ee_world[1], ee_world[2]]
    return positions


# ----------------------------------------------------------------------------
# 1.  Convergence tests
# ----------------------------------------------------------------------------


def _convergence_test_planar(test, device, mode: ik.IKJacobianType):
    with wp.ScopedDevice(device):
        n_problems = 3
        model = _build_two_link_planar(device)

        # Create 2D joint_q array [n_problems, joint_coord_count]
        requires_grad = mode in [ik.IKJacobianType.AUTODIFF, ik.IKJacobianType.MIXED]
        joint_q_2d = wp.zeros((n_problems, model.joint_coord_count), dtype=wp.float32, requires_grad=requires_grad)

        # Create 2D joint_qd array [n_problems, joint_dof_count]
        joint_qd_2d = wp.zeros((n_problems, model.joint_dof_count), dtype=wp.float32)

        # Create 2D body arrays for output
        body_q_2d = wp.zeros((n_problems, model.body_count), dtype=wp.transform)
        body_qd_2d = wp.zeros((n_problems, model.body_count), dtype=wp.spatial_vector)

        # simple reachable XY targets
        targets = wp.array([[1.5, 1.0, 0.0], [1.5, 1.0, 0.0], [1.5, 1.0, 0.0]], dtype=wp.vec3)
        ee_link = 1
        ee_off = wp.vec3(0.5, 0.0, 0.0)

        pos_obj = ik.IKObjectivePosition(
            link_index=ee_link,
            link_offset=ee_off,
            target_positions=targets,
        )

        solver = ik.IKSolver(model, n_problems, [pos_obj], lambda_initial=1e-3, jacobian_mode=mode)

        # Run initial FK
        eval_fk_batched(model, joint_q_2d, joint_qd_2d, body_q_2d, body_qd_2d)
        initial = _fk_end_effector_positions(model, body_q_2d, n_problems, ee_link, ee_off)

        solver.step(joint_q_2d, joint_q_2d, iterations=40, step_size=1.0)

        # Run final FK
        eval_fk_batched(model, joint_q_2d, joint_qd_2d, body_q_2d, body_qd_2d)
        final = _fk_end_effector_positions(model, body_q_2d, n_problems, ee_link, ee_off)

        for prob in range(n_problems):
            err0 = np.linalg.norm(initial[prob] - targets.numpy()[prob])
            err1 = np.linalg.norm(final[prob] - targets.numpy()[prob])
            test.assertLess(err1, err0, f"mode {mode} problem {prob} did not improve")
            test.assertLess(err1, 1e-4, f"mode {mode} problem {prob} final error too high ({err1:.3f})")


def test_convergence_autodiff(test, device):
    _convergence_test_planar(test, device, ik.IKJacobianType.AUTODIFF)


def test_convergence_analytic(test, device):
    _convergence_test_planar(test, device, ik.IKJacobianType.ANALYTIC)


def test_convergence_mixed(test, device):
    _convergence_test_planar(test, device, ik.IKJacobianType.MIXED)


def test_solve_converges_without_restarting(test, device):
    with wp.ScopedDevice(device):
        n_problems = 3
        model = _build_two_link_planar(device)
        joint_q = wp.zeros((n_problems, model.joint_coord_count), dtype=wp.float32)
        targets = wp.array([[1.5, 1.0, 0.0]] * n_problems, dtype=wp.vec3, device=device)
        objective = ik.IKObjectivePosition(1, wp.vec3(0.5, 0.0, 0.0), targets)
        solver = ik.IKSolver(
            model,
            n_problems,
            [objective],
            lambda_initial=1.0e-3,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )

        result = solver.solve(
            joint_q,
            joint_q,
            max_iterations=40,
            convergence_tolerance=1.0e-6,
            convergence_check_interval=2,
        )

        test.assertIsInstance(result, ik.IKSolveResult)
        test.assertTrue(result.converged)
        test.assertLess(result.iterations, 40)
        test.assertGreater(result.iterations, 0)
        test.assertLess(result.final_mean_cost, result.initial_mean_cost)


def test_solve_respects_minimum_damping_after_accepted_steps(test, device):
    with wp.ScopedDevice(device):
        model = _build_two_link_planar(device)
        initial = np.array([[0.2, 0.5]], dtype=np.float32)
        target = np.array([[1.5, 1.0, 0.0]], dtype=np.float32)
        objective = ik.IKObjectivePosition(1, wp.vec3(0.5, 0.0, 0.0), wp.array(target, dtype=wp.vec3))
        solver = ik.IKSolver(
            model, 1, [objective], lambda_initial=1.0, lambda_min=0.75, jacobian_mode=ik.IKJacobianType.ANALYTIC
        )
        expected = initial[0].astype(np.float64)
        for damping in (1.0, 0.75):
            a, b = expected
            residual = np.array([np.cos(a) + np.cos(a + b), np.sin(a) + np.sin(a + b)]) - target[0, :2]
            jacobian = np.array(
                [[-np.sin(a) - np.sin(a + b), -np.sin(a + b)], [np.cos(a) + np.cos(a + b), np.cos(a + b)]]
            )
            expected += np.linalg.solve(jacobian.T @ jacobian + damping * np.eye(2), -jacobian.T @ residual)
        q = wp.array(initial)
        solver.solve(q, q, max_iterations=2, convergence_tolerance=None)
        assert_np_equal(q.numpy(), expected[None], tol=1.0e-5)


def test_solve_projection_uses_declared_intervals(test, device):
    with wp.ScopedDevice(device):
        n_problems = 1
        model = _build_two_link_planar(device)
        joint_q = wp.zeros((n_problems, model.joint_coord_count), dtype=wp.float32)
        targets = wp.array([[1.5, 1.0, 0.0]], dtype=wp.vec3, device=device)
        objective = ik.IKObjectivePosition(1, wp.vec3(0.5, 0.0, 0.0), targets)
        solver = ik.IKSolver(
            model,
            n_problems,
            [objective],
            lambda_initial=1.0e-3,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        projected_at = []

        def project(values: wp.array2d[wp.float32]) -> None:
            test.assertEqual(values.ptr, solver.joint_q.ptr)
            test.assertEqual(values.shape, solver.joint_q.shape)
            values.zero_()
            projected_at.append(len(projected_at) + 1)

        result = solver.solve(
            joint_q,
            joint_q,
            max_iterations=4,
            convergence_tolerance=None,
            projection=project,
            projection_interval=2,
        )

        test.assertEqual(result.iterations, 4)
        test.assertFalse(result.converged)
        test.assertEqual(projected_at, [1, 2])
        test.assertAlmostEqual(result.final_mean_cost, result.initial_mean_cost, places=6)
        assert_np_equal(joint_q.numpy(), np.zeros_like(joint_q.numpy()), tol=0.0)


def _planar_solver(device, targets, **kwargs):
    model = _build_two_link_planar(device)
    objective = ik.IKObjectivePosition(1, wp.vec3(0.5, 0.0, 0.0), wp.array(targets, dtype=wp.vec3, device=device))
    solver = ik.IKSolver(model, len(targets), [objective], jacobian_mode=ik.IKJacobianType.ANALYTIC, **kwargs)
    return model, solver


def test_solve_active_mask_freezes_rows_without_changing_others(test, device):
    with wp.ScopedDevice(device):
        targets = [[1.5, 1.0, 0.0], [0.2, 1.4, 0.0], [-1.0, 1.2, 0.0]]
        model, solver = _planar_solver(device, targets, lambda_initial=1.0e-3)
        initial = np.full((3, model.joint_coord_count), 0.3, dtype=np.float32)
        reference = wp.array(initial)
        solver.solve(reference, reference, max_iterations=12, convergence_tolerance=None)
        masked = wp.array(initial)
        active = wp.array([True, False, True], dtype=wp.bool)
        result = solver.solve(masked, masked, max_iterations=12, convergence_tolerance=None, active=active)
        test.assertEqual(result.iterations, 12)
        assert_np_equal(masked.numpy()[1], initial[1], tol=0.0)
        assert_np_equal(masked.numpy()[[0, 2]], reference.numpy()[[0, 2]], tol=0.0)
        test.assertFalse(active.numpy()[1])


def test_solve_retires_rows_rejected_at_maximum_damping(test, device):
    with wp.ScopedDevice(device):
        # An unreachable target leaves a stationary point where every step is rejected.
        targets = [[5.0, 0.0, 0.0], [1.5, 1.0, 0.0]]
        model, solver = _planar_solver(device, targets, lambda_initial=1.0e-3, lambda_max=1.0e-2)
        initial = np.full((2, model.joint_coord_count), 0.3, dtype=np.float32)
        retired, stepped = wp.array(initial), wp.array(initial)
        retired_active = wp.full(2, True, dtype=wp.bool)
        stepped_active = wp.full(2, True, dtype=wp.bool)

        def keep(values: wp.array2d[wp.float32]) -> None:
            del values

        def resume(values: wp.array2d[wp.float32]) -> None:
            del values
            stepped_active.fill_(True)

        early = solver.solve(
            retired,
            retired,
            max_iterations=400,
            convergence_tolerance=None,
            projection=keep,
            projection_interval=5,
            active=retired_active,
        )
        test.assertTrue(early.converged)
        test.assertLess(early.iterations, 380)
        test.assertFalse(retired_active.numpy().any())
        # Resuming every row keeps iterating the retired steps; they must change nothing.
        late = solver.solve(
            stepped,
            stepped,
            max_iterations=early.iterations + 20,
            convergence_tolerance=None,
            projection=resume,
            projection_interval=5,
            active=stepped_active,
        )
        test.assertEqual(late.iterations, early.iterations + 20)
        assert_np_equal(retired.numpy(), stepped.numpy(), tol=0.0)


def test_solve_projection_can_resume_rows(test, device):
    with wp.ScopedDevice(device):
        model, solver = _planar_solver(device, [[1.5, 1.0, 0.0]], lambda_initial=1.0e-3)
        initial = np.full((1, model.joint_coord_count), 0.3, dtype=np.float32)
        values = wp.array(initial)
        active = wp.array([False], dtype=wp.bool)

        def resume(projected: wp.array2d[wp.float32]) -> None:
            del projected
            active.fill_(True)

        result = solver.solve(
            values,
            values,
            max_iterations=8,
            convergence_tolerance=None,
            projection=resume,
            projection_interval=4,
            active=active,
        )
        test.assertEqual(result.iterations, 8)
        test.assertGreater(np.abs(values.numpy() - initial).max(), 0.0)
        frozen = wp.array([False], dtype=wp.bool)
        stopped = solver.solve(
            wp.array(initial), wp.empty_like(values), max_iterations=8, convergence_check_interval=2, active=frozen
        )
        test.assertTrue(stopped.converged)
        test.assertEqual(stopped.iterations, 2)
        with test.assertRaises(ValueError):
            solver.solve(values, values, active=wp.full(2, True, dtype=wp.bool))


def test_solve_cuda_graph_matches_eager_iterations(test, device):
    with wp.ScopedDevice(device):
        targets = [[1.5, 1.0, 0.0], [5.0, 0.0, 0.0], [-1.0, 1.2, 0.0]]
        model, solver = _planar_solver(device, targets, lambda_initial=1.0e-3, lambda_max=1.0e-2)
        initial = np.full((3, model.joint_coord_count), 0.3, dtype=np.float32)
        results = []
        for use_cuda_graph in (False, True, True):
            values = wp.array(initial)
            active = wp.array([True, True, False], dtype=wp.bool)
            projected = []

            def project(projected_values: wp.array2d[wp.float32], projected=projected) -> None:
                del projected_values
                projected.append(len(projected))

            result = solver.solve(
                values,
                values,
                max_iterations=23,
                convergence_tolerance=1.0e-12,
                convergence_check_interval=7,
                projection=project,
                projection_interval=5,
                active=active,
                use_cuda_graph=use_cuda_graph,
            )
            results.append((values.numpy(), active.numpy(), result, len(projected)))
        for values, active, result, projections in results[1:]:
            assert_np_equal(values, results[0][0], tol=0.0)
            assert_np_equal(active, results[0][1], tol=0.0)
            test.assertEqual((result.iterations, result.converged), (results[0][2].iterations, results[0][2].converged))
            test.assertEqual(projections, results[0][3])


def test_solve_rejected_step_relinearizes_at_retained_pose(test, device):
    """Rejecting a trial must not leave its transforms in the next analytic Jacobian."""
    with wp.ScopedDevice(device):
        model = _build_two_link_planar(device)
        initial = np.array([[0.08086459, -0.08343891]], dtype=np.float32)
        target = np.array([[0.63854444, -0.26508057, 0.0]], dtype=np.float32)
        objective = ik.IKObjectivePosition(1, wp.vec3(0.5, 0.0, 0.0), wp.array(target, dtype=wp.vec3))
        solver = ik.IKSolver(model, 1, [objective], lambda_initial=1.0e-4, jacobian_mode=ik.IKJacobianType.ANALYTIC)
        q_in = wp.array(initial)
        q_out = wp.empty_like(q_in)
        solver.solve(q_in, q_out, max_iterations=1, convergence_tolerance=None)
        assert_np_equal(q_out.numpy(), initial, tol=0.0)

        # The first trial is rejected. The next trial uses twice the damping
        # and the unchanged pose. Derive its Jacobian from planar arm geometry.
        a, b = initial[0].astype(np.float64)
        residual = np.array([np.cos(a) + np.cos(a + b), np.sin(a) + np.sin(a + b)]) - target[0, :2]
        jacobian = np.array([[-np.sin(a) - np.sin(a + b), -np.sin(a + b)], [np.cos(a) + np.cos(a + b), np.cos(a + b)]])
        delta = np.linalg.solve(jacobian.T @ jacobian + 2.0e-4 * np.eye(2), -jacobian.T @ residual)
        solver.solve(q_in, q_out, max_iterations=2, convergence_tolerance=None)
        assert_np_equal(q_out.numpy(), initial + delta[None], tol=3.0e-3)


def test_solve_active_prefix_ignores_padded_tail(test, device, mode: ik.IKJacobianType):
    with wp.ScopedDevice(device):
        model = _build_two_link_planar(device)
        active_target = [1.5, 1.0, 0.0]
        q_active = wp.zeros((1, model.joint_coord_count), dtype=wp.float32, device=device)
        active_objective = ik.IKObjectivePosition(
            1,
            wp.vec3(0.5, 0.0, 0.0),
            wp.array([active_target], dtype=wp.vec3, device=device),
        )
        active_result = ik.IKSolver(
            model,
            1,
            [active_objective],
            lambda_initial=1.0e-3,
            jacobian_mode=mode,
        ).solve(
            q_active,
            q_active,
            max_iterations=40,
            convergence_tolerance=1.0e-6,
            convergence_check_interval=2,
        )

        padded_initial = np.array([[0.0, 0.0], [0.3, -0.4]], dtype=np.float32)
        q_padded = wp.array(padded_initial, dtype=wp.float32, device=device)
        padded_objective = ik.IKObjectivePosition(
            1,
            wp.vec3(0.5, 0.0, 0.0),
            wp.array([active_target, [10.0, -10.0, 0.0]], dtype=wp.vec3, device=device),
        )
        padded_result = ik.IKSolver(
            model,
            2,
            [padded_objective],
            lambda_initial=1.0e-3,
            jacobian_mode=mode,
        ).solve(
            q_padded,
            q_padded,
            max_iterations=40,
            active_problem_count=1,
            convergence_tolerance=1.0e-6,
            convergence_check_interval=2,
        )

        test.assertEqual(active_result.iterations, padded_result.iterations)
        test.assertEqual(active_result.converged, padded_result.converged)
        test.assertAlmostEqual(active_result.initial_mean_cost, padded_result.initial_mean_cost, places=7)
        test.assertAlmostEqual(active_result.final_mean_cost, padded_result.final_mean_cost, places=7)
        assert_np_equal(q_active.numpy()[0], q_padded.numpy()[0], tol=1.0e-6)
        assert_np_equal(q_padded.numpy()[1], padded_initial[1], tol=0.0)


def test_solve_mean_cost_is_residual_width_invariant(test, device):
    with wp.ScopedDevice(device):
        model = _build_two_link_planar(device)
        target = [[1.5, 1.0, 0.0]]
        one_objective = [
            ik.IKObjectivePosition(
                1,
                wp.vec3(0.5, 0.0, 0.0),
                wp.array(target, dtype=wp.vec3, device=device),
            )
        ]
        two_objectives = [
            ik.IKObjectivePosition(
                1,
                wp.vec3(0.5, 0.0, 0.0),
                wp.array(target, dtype=wp.vec3, device=device),
            ),
            ik.IKObjectivePosition(
                1,
                wp.vec3(0.5, 0.0, 0.0),
                wp.array(target, dtype=wp.vec3, device=device),
            ),
        ]
        q_one = wp.zeros((1, model.joint_coord_count), dtype=wp.float32, device=device)
        q_two = wp.zeros((1, model.joint_coord_count), dtype=wp.float32, device=device)
        result_one = ik.IKSolver(
            model,
            1,
            one_objective,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        ).solve(q_one, q_one, max_iterations=0)
        result_two = ik.IKSolver(
            model,
            1,
            two_objectives,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        ).solve(q_two, q_two, max_iterations=0)

        test.assertAlmostEqual(result_one.initial_mean_cost, result_two.initial_mean_cost, places=7)
        test.assertAlmostEqual(result_one.final_mean_cost, result_two.final_mean_cost, places=7)


def test_solver_memory_estimate_includes_objectives(test, device):
    class ObjectiveWithMemory(ik.IKObjectivePosition):
        def estimate_memory(self, model, jacobian_mode, n_problems, n_batch, total_residuals):
            del model, jacobian_mode, n_problems, total_residuals
            return n_batch * 17

    with wp.ScopedDevice(device):
        model = _build_two_link_planar(device)
        targets = wp.array([[1.5, 1.0, 0.0]] * 4, dtype=wp.vec3, device=device)
        objective = ObjectiveWithMemory(1, wp.vec3(0.5, 0.0, 0.0), targets)

        estimate = ik.IKSolver.estimate_memory(
            model,
            4,
            [objective],
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )

        test.assertIsInstance(estimate, ik.IKMemoryEstimate)
        test.assertGreater(estimate.frontend_bytes, 0)
        test.assertGreater(estimate.optimizer_bytes, 0)
        test.assertEqual(estimate.objective_bytes, 4 * 17)
        test.assertEqual(
            estimate.total_bytes,
            estimate.frontend_bytes + estimate.optimizer_bytes + estimate.objective_bytes,
        )

        for mode in (
            ik.IKJacobianType.ANALYTIC,
            ik.IKJacobianType.AUTODIFF,
            ik.IKJacobianType.MIXED,
        ):
            mode_targets = wp.array([[1.5, 1.0, 0.0]] * 4, dtype=wp.vec3, device=device)
            built_in_objective = ik.IKObjectivePosition(1, wp.vec3(0.5, 0.0, 0.0), mode_targets)
            built_in_estimate = ik.IKSolver.estimate_memory(
                model,
                4,
                [built_in_objective],
                jacobian_mode=mode,
            )
            solver = ik.IKSolver(model, 4, [built_in_objective], jacobian_mode=mode)
            arrays = {}

            def add_arrays(value, output):
                if isinstance(value, wp.array):
                    if value.device == model.device:
                        output[(str(value.device), value.ptr)] = value.capacity
                        if value.grad is not None:
                            add_arrays(value.grad, output)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        add_arrays(item, output)

            for owner in (solver, solver._impl, built_in_objective):
                for value in vars(owner).values():
                    add_arrays(value, arrays)
            arrays.pop((str(mode_targets.device), mode_targets.ptr))
            test.assertEqual(built_in_estimate.total_bytes, sum(arrays.values()), str(mode))


def test_builtin_objective_memory_excludes_caller_rotation_targets(test, device):
    with wp.ScopedDevice(device):
        model = _build_two_link_planar(device)
        targets = wp.array([[0.0, 0.0, 0.0, 1.0]] * 4, dtype=wp.vec4, device=device)
        objective = ik.IKObjectiveRotation(1, wp.quat_identity(), targets)
        estimate = ik.IKSolver.estimate_memory(
            model,
            4,
            [objective],
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )

        test.assertEqual(estimate.objective_bytes, model.joint_dof_count)


def _convergence_test_free(test, device, mode: ik.IKJacobianType):
    with wp.ScopedDevice(device):
        n_problems = 3
        model = _build_free_plus_revolute(device)

        requires_grad = mode in [ik.IKJacobianType.AUTODIFF, ik.IKJacobianType.MIXED]
        joint_q_2d = wp.zeros((n_problems, model.joint_coord_count), dtype=wp.float32, requires_grad=requires_grad)
        joint_qd_2d = wp.zeros((n_problems, model.joint_dof_count), dtype=wp.float32)
        body_q_2d = wp.zeros((n_problems, model.body_count), dtype=wp.transform)
        body_qd_2d = wp.zeros((n_problems, model.body_count), dtype=wp.spatial_vector)

        targets = wp.array([[1.0, 1.0, 0.0]] * n_problems, dtype=wp.vec3)
        ee_link = 1  # second body
        ee_off = wp.vec3(0.5, 0.0, 0.0)

        pos_obj = ik.IKObjectivePosition(
            link_index=ee_link,
            link_offset=ee_off,
            target_positions=targets,
        )

        solver = ik.IKSolver(model, n_problems, [pos_obj], lambda_initial=1e-3, jacobian_mode=mode)

        eval_fk_batched(model, joint_q_2d, joint_qd_2d, body_q_2d, body_qd_2d)
        initial = _fk_end_effector_positions(model, body_q_2d, n_problems, ee_link, ee_off)

        solver.step(joint_q_2d, joint_q_2d, iterations=60, step_size=1.0)

        eval_fk_batched(model, joint_q_2d, joint_qd_2d, body_q_2d, body_qd_2d)
        final = _fk_end_effector_positions(model, body_q_2d, n_problems, ee_link, ee_off)

        for prob in range(n_problems):
            err0 = np.linalg.norm(initial[prob] - targets.numpy()[prob])
            err1 = np.linalg.norm(final[prob] - targets.numpy()[prob])
            test.assertLess(err1, err0, f"[FREE] mode {mode} problem {prob} did not improve")
            test.assertLess(err1, 1e-3, f"[FREE] mode {mode} problem {prob} final error too high ({err1:.3f})")


def test_convergence_autodiff_free(test, device):
    _convergence_test_free(test, device, ik.IKJacobianType.AUTODIFF)


def test_convergence_analytic_free(test, device):
    _convergence_test_free(test, device, ik.IKJacobianType.ANALYTIC)


def test_convergence_mixed_free(test, device):
    _convergence_test_free(test, device, ik.IKJacobianType.MIXED)


def _convergence_test_d6(test, device, mode: ik.IKJacobianType):
    with wp.ScopedDevice(device):
        n_problems = 3
        model = _build_single_d6(device)
        requires_grad = mode in [ik.IKJacobianType.AUTODIFF, ik.IKJacobianType.MIXED]
        joint_q_2d = wp.zeros((n_problems, model.joint_coord_count), dtype=wp.float32, requires_grad=requires_grad)
        joint_qd_2d = wp.zeros((n_problems, model.joint_dof_count), dtype=wp.float32)
        body_q_2d = wp.zeros((n_problems, model.body_count), dtype=wp.transform)
        body_qd_2d = wp.zeros((n_problems, model.body_count), dtype=wp.spatial_vector)

        pos_targets = wp.array([[0.2, 0.3, 0.1]] * n_problems, dtype=wp.vec3)
        angles = [math.pi / 6 + prob * math.pi / 8 for prob in range(n_problems)]
        rot_targets = wp.array([[0.0, 0.0, math.sin(a / 2), math.cos(a / 2)] for a in angles], dtype=wp.vec4)

        pos_obj = ik.IKObjectivePosition(
            link_index=0,
            link_offset=wp.vec3(0.0, 0.0, 0.0),
            target_positions=pos_targets,
        )
        rot_obj = ik.IKObjectiveRotation(
            link_index=0,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=rot_targets,
        )

        solver = ik.IKSolver(model, n_problems, [pos_obj, rot_obj], lambda_initial=1e-3, jacobian_mode=mode)

        eval_fk_batched(model, joint_q_2d, joint_qd_2d, body_q_2d, body_qd_2d)
        initial = _fk_end_effector_positions(model, body_q_2d, n_problems, 0, wp.vec3(0.0, 0.0, 0.0))

        solver.step(joint_q_2d, joint_q_2d, iterations=80, step_size=1.0)

        eval_fk_batched(model, joint_q_2d, joint_qd_2d, body_q_2d, body_qd_2d)
        final = _fk_end_effector_positions(model, body_q_2d, n_problems, 0, wp.vec3(0.0, 0.0, 0.0))

        for prob in range(n_problems):
            err0 = np.linalg.norm(initial[prob] - pos_targets.numpy()[prob])
            err1 = np.linalg.norm(final[prob] - pos_targets.numpy()[prob])
            test.assertLess(err1, err0)
            test.assertLess(err1, 1e-3)


def test_convergence_autodiff_d6(test, device):
    _convergence_test_d6(test, device, ik.IKJacobianType.AUTODIFF)


def test_convergence_analytic_d6(test, device):
    _convergence_test_d6(test, device, ik.IKJacobianType.ANALYTIC)


def test_convergence_mixed_d6(test, device):
    _convergence_test_d6(test, device, ik.IKJacobianType.MIXED)


def test_optimizer_public_residuals_reuse_active_prefix_without_jacobian(test, device, mode):
    """Residual-only evaluation must preserve mode semantics without touching Jacobian storage."""
    with wp.ScopedDevice(device):
        batch = 3
        capacity = 5
        model = _build_two_link_planar(device)
        objective = _pos_objective_builder(model, capacity)[0]
        optimizer = ik.IKOptimizerLM(model, capacity, [objective], jacobian_mode=mode)
        joint_q = wp.array(
            [[0.2, -0.4], [-0.7, 0.3], [1.1, -0.2]],
            dtype=wp.float32,
            device=device,
        )
        optimizer.compute_costs(joint_q)
        expected_np = optimizer.residuals.numpy()[:batch].copy()

        optimizer.jacobian.fill_(37.0)
        output = wp.empty((batch, optimizer.n_residuals), dtype=wp.float32, device=device)
        residual_view = optimizer.compute_residuals(joint_q, output)

        test.assertEqual(residual_view.ptr, output.ptr)
        assert_np_equal(residual_view.numpy(), expected_np, tol=1.0e-6)
        assert_np_equal(optimizer.jacobian.numpy(), np.full(optimizer.jacobian.shape, 37.0, dtype=np.float32))

        internal_view = optimizer.compute_residuals(joint_q)
        test.assertEqual(internal_view.ptr, optimizer.residuals.ptr)
        test.assertEqual(internal_view.shape, (batch, optimizer.n_residuals))
        assert_np_equal(internal_view.numpy(), expected_np, tol=1.0e-6)


def test_joint_dof_mask(test, device, mode: ik.IKJacobianType):
    """The LM solver must leave masked joint DOFs exactly unchanged while the
    free DOFs still converge, across the batch dimension."""
    with wp.ScopedDevice(device):
        model = _build_two_link_planar(device)
        requires_grad = mode in (ik.IKJacobianType.AUTODIFF, ik.IKJacobianType.MIXED)
        seeds = np.array([[0.4, 0.0], [-0.2, 0.1]], dtype=np.float32)
        targets = wp.array([[1.0, 1.0, 0.0], [0.5, 1.2, 0.0]], dtype=wp.vec3, device=device)
        position_objective = ik.IKObjectivePosition(
            link_index=1,
            link_offset=wp.vec3(0.5, 0.0, 0.0),
            target_positions=targets,
        )

        def solve(mask):
            joint_q = wp.array(seeds, dtype=wp.float32, device=device, requires_grad=requires_grad)
            solver = ik.IKSolver(
                model,
                2,
                [position_objective],
                jacobian_mode=mode,
                joint_dof_mask=mask,
            )
            solver.step(joint_q, joint_q, iterations=40)
            return joint_q.numpy()

        result = solve(wp.array([False, True], dtype=wp.bool, device=device))

        # Masked deltas are exactly zero by construction (zeroed Jacobian
        # columns + lambda damping), so fixedness is bit-exact, per problem.
        for row in range(2):
            test.assertEqual(float(result[row, 0]), float(seeds[row, 0]))
        # The free DOF must actually converge, not merely move: compare the
        # end-effector error against the 1-DOF optimum found by a dense scan.
        for row in range(2):
            theta0 = float(seeds[row, 0])
            tx, ty = float(targets.numpy()[row][0]), float(targets.numpy()[row][1])
            thetas = np.linspace(-np.pi, np.pi, 20001)
            ee_x = np.cos(theta0) + np.cos(theta0 + thetas)
            ee_y = np.sin(theta0) + np.sin(theta0 + thetas)
            best = float(np.min(np.hypot(ee_x - tx, ee_y - ty)))
            x = np.cos(theta0) + np.cos(theta0 + result[row, 1])
            y = np.sin(theta0) + np.sin(theta0 + result[row, 1])
            achieved = float(np.hypot(x - tx, y - ty))
            test.assertLess(achieved, best + 1.0e-3)

        # An all-True mask must be exactly equivalent to no mask.
        all_true = solve(wp.ones(model.joint_dof_count, dtype=wp.bool, device=device))
        no_mask = solve(None)
        assert_np_equal(all_true, no_mask, tol=0.0)


def test_joint_dof_mask_respects_active_prefix(test, device, mode: ik.IKJacobianType):
    """A masked ``solve()`` over an active prefix must keep masked DOFs fixed on the
    active rows, leave padded rows untouched, and match an unpadded masked solve."""
    with wp.ScopedDevice(device):
        model = _build_two_link_planar(device)
        requires_grad = mode in (ik.IKJacobianType.AUTODIFF, ik.IKJacobianType.MIXED)
        mask = wp.array([False, True], dtype=wp.bool, device=device)
        seeds = np.array([[0.4, 0.0], [-0.2, 0.1], [0.3, -0.4]], dtype=np.float32)
        targets = np.array([[1.0, 1.0, 0.0], [0.5, 1.2, 0.0], [10.0, -10.0, 0.0]], dtype=np.float32)

        def solve(rows, active):
            joint_q = wp.array(seeds[:rows], dtype=wp.float32, device=device, requires_grad=requires_grad)
            objective = ik.IKObjectivePosition(
                link_index=1,
                link_offset=wp.vec3(0.5, 0.0, 0.0),
                target_positions=wp.array(targets[:rows], dtype=wp.vec3, device=device),
            )
            solver = ik.IKSolver(model, rows, [objective], jacobian_mode=mode, joint_dof_mask=mask)
            result = solver.solve(
                joint_q,
                joint_q,
                max_iterations=40,
                active_problem_count=active,
                convergence_tolerance=None,
            )
            return result, joint_q.numpy()

        padded_result, padded = solve(3, 2)
        reference_result, reference = solve(2, None)

        # Masked DOFs stay bit-exact on the active rows; the padded row is never touched.
        for row in range(2):
            test.assertEqual(float(padded[row, 0]), float(seeds[row, 0]))
        assert_np_equal(padded[2], seeds[2], tol=0.0)
        # The active prefix must reproduce the unpadded masked solve.
        test.assertEqual(padded_result.iterations, reference_result.iterations)
        assert_np_equal(padded[:2], reference, tol=1.0e-6)


def test_joint_dof_mask_free_joint(test, device):
    """A fully-masked FREE joint must keep its pose fixed (up to quaternion
    renormalization roundoff) while the remaining revolute DOF still updates."""
    with wp.ScopedDevice(device):
        model = _build_free_plus_revolute(device)
        seed = np.zeros((1, model.joint_coord_count), dtype=np.float32)
        seed[0, 0:3] = [0.1, -0.2, 0.3]
        rot = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 3.0)), 0.7)
        seed[0, 3:7] = [rot[0], rot[1], rot[2], rot[3]]
        joint_q = wp.array(seed, dtype=wp.float32, device=device)
        target = wp.array([[1.0, 0.5, 0.0]], dtype=wp.vec3, device=device)
        position_objective = ik.IKObjectivePosition(
            link_index=1,
            link_offset=wp.vec3(0.5, 0.0, 0.0),
            target_positions=target,
        )
        mask = np.ones(model.joint_dof_count, dtype=bool)
        mask[0:6] = False  # freeze the free joint (6 DOFs, 7 coordinates)
        solver = ik.IKSolver(
            model,
            1,
            [position_objective],
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
            joint_dof_mask=wp.array(mask, dtype=wp.bool, device=device),
        )

        solver.step(joint_q, joint_q, iterations=40)

        result = joint_q.numpy()[0]
        assert_np_equal(result[0:7], seed[0, 0:7], tol=1.0e-6)
        test.assertGreater(abs(float(result[7])), 1.0e-3)


def test_joint_dof_mask_validation(test, device):
    """IKSolver must reject incompatible joint DOF masks and modes."""
    with wp.ScopedDevice(device):
        model = _build_two_link_planar(device)
        target = wp.array([[1.0, 1.0, 0.0]], dtype=wp.vec3, device=device)
        objective = ik.IKObjectivePosition(
            link_index=1,
            link_offset=wp.vec3(0.5, 0.0, 0.0),
            target_positions=target,
        )

        with test.assertRaisesRegex(ValueError, "dtype wp.bool"):
            ik.IKSolver(
                model,
                1,
                [objective],
                joint_dof_mask=wp.ones(model.joint_dof_count, dtype=wp.int32, device=device),
            )
        with test.assertRaisesRegex(ValueError, "shape"):
            ik.IKSolver(
                model,
                1,
                [objective],
                joint_dof_mask=wp.ones(model.joint_dof_count + 1, dtype=wp.bool, device=device),
            )
        with test.assertRaisesRegex(ValueError, "LM optimizer"):
            ik.IKSolver(
                model,
                1,
                [objective],
                optimizer=ik.IKOptimizer.LBFGS,
                joint_dof_mask=wp.ones(model.joint_dof_count, dtype=wp.bool, device=device),
            )
        with test.assertRaisesRegex(ValueError, "sampler='none'"):
            ik.IKSolver(
                model,
                1,
                [objective],
                sampler=ik.IKSampler.GAUSS,
                joint_dof_mask=wp.ones(model.joint_dof_count, dtype=wp.bool, device=device),
            )
        if device.is_cuda:
            with test.assertRaisesRegex(ValueError, "model device"):
                ik.IKSolver(
                    model,
                    1,
                    [objective],
                    joint_dof_mask=wp.ones(model.joint_dof_count, dtype=wp.bool, device="cpu"),
                )

        free_model = _build_free_plus_revolute(device)
        free_target = wp.array([[1.0, 0.5, 0.0]], dtype=wp.vec3, device=device)
        free_objective = ik.IKObjectivePosition(
            link_index=1,
            link_offset=wp.vec3(0.5, 0.0, 0.0),
            target_positions=free_target,
        )
        partial = np.ones(free_model.joint_dof_count, dtype=bool)
        partial[0:3] = False  # linear DOFs of the free joint only
        with test.assertRaisesRegex(ValueError, "masked together"):
            ik.IKSolver(
                free_model,
                1,
                [free_objective],
                joint_dof_mask=wp.array(partial, dtype=wp.bool, device=device),
            )


def test_convergence_analytic_descendant_free_distance(test, device, joint_type):
    with wp.ScopedDevice(device):
        n_problems = 2
        model, ee_link = _build_descendant_free_distance(device, joint_type)
        joint_q_2d = wp.zeros((n_problems, model.joint_coord_count), dtype=wp.float32, requires_grad=False)
        joint_qd_2d = wp.zeros((n_problems, model.joint_dof_count), dtype=wp.float32)
        body_q_2d = wp.zeros((n_problems, model.body_count), dtype=wp.transform)
        body_qd_2d = wp.zeros((n_problems, model.body_count), dtype=wp.spatial_vector)

        q_np = joint_q_2d.numpy()
        q_start = model.joint_q_start.numpy()
        child_start = q_start[1]
        root_angles = [0.35, -0.28]
        child_translations = [
            np.array([0.24, -0.17, 0.12], dtype=np.float32),
            np.array([-0.18, 0.11, 0.16], dtype=np.float32),
        ]
        child_axes = [wp.normalize(wp.vec3(1.0, 0.3, -0.2)), wp.normalize(wp.vec3(-0.4, 0.8, 0.5))]
        child_angles = [0.42, -0.31]
        for prob in range(n_problems):
            q_np[prob, 0] = root_angles[prob]
            q_np[prob, child_start : child_start + 3] = child_translations[prob]
            child_rot = wp.quat_from_axis_angle(child_axes[prob], child_angles[prob])
            q_np[prob, child_start + 3 : child_start + 7] = np.array(
                [child_rot[0], child_rot[1], child_rot[2], child_rot[3]],
                dtype=np.float32,
            )
        joint_q_2d.assign(q_np)

        ee_off = wp.vec3(0.08, -0.04, 0.06)
        eval_fk_batched(model, joint_q_2d, joint_qd_2d, body_q_2d, body_qd_2d)
        initial_pos = _fk_end_effector_positions(model, body_q_2d, n_problems, ee_link, ee_off)
        body_q_np = body_q_2d.numpy()

        pos_targets = initial_pos + np.array([[0.16, -0.09, 0.12], [-0.11, 0.08, -0.07]], dtype=np.float32)
        rot_targets = np.zeros((n_problems, 4), dtype=np.float32)
        rot_axes = [wp.normalize(wp.vec3(0.5, -0.1, 0.8)), wp.normalize(wp.vec3(-0.2, 0.9, 0.3))]
        rot_angles = [0.33, -0.27]
        initial_rot = []
        for prob in range(n_problems):
            q_init = wp.quat(*body_q_np[prob, ee_link, 3:7])
            initial_rot.append(np.array([q_init[0], q_init[1], q_init[2], q_init[3]], dtype=np.float32))
            q_target = wp.normalize(wp.quat_from_axis_angle(rot_axes[prob], rot_angles[prob]) * q_init)
            rot_targets[prob] = np.array([q_target[0], q_target[1], q_target[2], q_target[3]], dtype=np.float32)

        pos_obj = ik.IKObjectivePosition(ee_link, ee_off, wp.array(pos_targets, dtype=wp.vec3))
        rot_obj = ik.IKObjectiveRotation(ee_link, wp.quat_identity(), wp.array(rot_targets, dtype=wp.vec4))
        solver = ik.IKSolver(
            model,
            n_problems,
            [pos_obj, rot_obj],
            lambda_initial=1e-3,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )

        solver.step(joint_q_2d, joint_q_2d, iterations=70, step_size=1.0)

        eval_fk_batched(model, joint_q_2d, joint_qd_2d, body_q_2d, body_qd_2d)
        final_pos = _fk_end_effector_positions(model, body_q_2d, n_problems, ee_link, ee_off)
        final_q_np = body_q_2d.numpy()
        for prob in range(n_problems):
            pos_err_0 = np.linalg.norm(initial_pos[prob] - pos_targets[prob])
            pos_err_1 = np.linalg.norm(final_pos[prob] - pos_targets[prob])
            rot_err_0 = 2.0 * math.acos(np.clip(abs(np.dot(initial_rot[prob], rot_targets[prob])), 0.0, 1.0))
            rot_err_1 = 2.0 * math.acos(
                np.clip(abs(np.dot(final_q_np[prob, ee_link, 3:7], rot_targets[prob])), 0.0, 1.0)
            )
            test.assertLess(pos_err_1, pos_err_0, f"[{joint_type}] problem {prob} position did not improve")
            test.assertLess(rot_err_1, rot_err_0, f"[{joint_type}] problem {prob} rotation did not improve")
            test.assertLess(pos_err_1, 5e-3, f"[{joint_type}] problem {prob} final position error too high")
            test.assertLess(rot_err_1, 2e-2, f"[{joint_type}] problem {prob} final rotation error too high")


# ----------------------------------------------------------------------------
# 2.  Jacobian equality helpers
# ----------------------------------------------------------------------------


def _jacobian_compare(test, device, objective_builder):
    """Build autodiff + analytic solvers for the same objective(s) and compare J."""
    with wp.ScopedDevice(device):
        n_problems = 3
        model = _build_two_link_planar(device)

        # Create 2D joint_q array [n_problems, joint_coord_count]
        joint_q_2d = wp.zeros((n_problems, model.joint_coord_count), dtype=wp.float32, requires_grad=True)

        objectives_auto = objective_builder(model, n_problems)
        objectives_ana = objective_builder(model, n_problems)

        solver_auto = ik.IKSolver(model, n_problems, objectives_auto, jacobian_mode=ik.IKJacobianType.AUTODIFF)
        solver_ana = ik.IKSolver(model, n_problems, objectives_ana, jacobian_mode=ik.IKJacobianType.ANALYTIC)

        solver_auto._impl._compute_residuals(joint_q_2d)
        solver_ana._impl._compute_residuals(joint_q_2d)

        ctx_auto = solver_auto._impl._ctx_solver(joint_q_2d)
        J_auto = solver_auto._impl._jacobian_at(ctx_auto).numpy()
        ctx_ana = solver_ana._impl._ctx_solver(joint_q_2d)
        J_ana = solver_ana._impl._jacobian_at(ctx_ana).numpy()

        assert_np_equal(J_auto, J_ana, tol=1e-4)


# ----------------------------------------------------------------------------
# 2a.  Position Jacobian
# ----------------------------------------------------------------------------


def _pos_objective_builder(model, n_problems):
    targets = wp.array([[1.5, 0.8, 0.0] for _ in range(n_problems)], dtype=wp.vec3)
    pos_obj = ik.IKObjectivePosition(
        link_index=1,
        link_offset=wp.vec3(0.5, 0.0, 0.0),
        target_positions=targets,
    )
    return [pos_obj]


def test_position_jacobian_compare(test, device):
    _jacobian_compare(test, device, _pos_objective_builder)


# ----------------------------------------------------------------------------
# 2b.  Rotation Jacobian
# ----------------------------------------------------------------------------


def _rot_objective_builder(model, n_problems):
    angles = [math.pi / 6 + prob * math.pi / 8 for prob in range(n_problems)]
    quats = [[0.0, 0.0, math.sin(a / 2), math.cos(a / 2)] for a in angles]
    rot_obj = ik.IKObjectiveRotation(
        link_index=1,
        link_offset_rotation=wp.quat_identity(),
        target_rotations=wp.array(quats, dtype=wp.vec4),
    )
    return [rot_obj]


def test_rotation_jacobian_compare(test, device):
    _jacobian_compare(test, device, _rot_objective_builder)


# ----------------------------------------------------------------------------
# 2c.  Joint-limit Jacobian
# ----------------------------------------------------------------------------


def _jl_objective_builder(model, n_problems):
    # Joint limits for singleton model
    dof = model.joint_coord_count
    joint_limit_lower = wp.array([-1.0] * dof, dtype=wp.float32)
    joint_limit_upper = wp.array([1.0] * dof, dtype=wp.float32)

    jl_obj = ik.IKObjectiveJointLimit(
        joint_limit_lower=joint_limit_lower,
        joint_limit_upper=joint_limit_upper,
        weight=0.1,
    )
    return [jl_obj]


def test_joint_limit_jacobian_compare(test, device):
    _jacobian_compare(test, device, _jl_objective_builder)


# ----------------------------------------------------------------------------
# 2d.  D6 jacobian
# ----------------------------------------------------------------------------


def _d6_objective_builder(model, n_problems):
    pos_targets = wp.array([[0.2, 0.3, 0.1]] * n_problems, dtype=wp.vec3)
    angles = [math.pi / 6 + prob * math.pi / 8 for prob in range(n_problems)]
    rot_targets = wp.array([[0.0, 0.0, math.sin(a / 2), math.cos(a / 2)] for a in angles], dtype=wp.vec4)

    pos_obj = ik.IKObjectivePosition(0, wp.vec3(0.0, 0.0, 0.0), pos_targets)
    rot_obj = ik.IKObjectiveRotation(0, wp.quat_identity(), rot_targets)
    return [pos_obj, rot_obj]


def test_d6_jacobian_compare(test, device):
    _jacobian_compare(test, device, _d6_objective_builder)


def test_free_distance_translated_jacobian_compare(test, device, joint_type, optimizer):
    """Match analytic and autodiff Jacobians for a translated floating body."""
    with wp.ScopedDevice(device):
        translations = (0.0, 1.0, 5.0, 20.0)
        model, body = _build_root_free_distance(device, joint_type)
        joint_q = np.zeros((len(translations), model.joint_coord_count), dtype=np.float32)
        joint_q[:, 0] = translations
        joint_q[:, 6] = 1.0
        target_positions = wp.zeros(len(translations), dtype=wp.vec3, device=device)

        solver_auto = ik.IKSolver(
            model,
            len(translations),
            [ik.IKObjectivePosition(body, wp.vec3(), target_positions)],
            optimizer=optimizer,
            jacobian_mode=ik.IKJacobianType.AUTODIFF,
        )
        solver_ana = ik.IKSolver(
            model,
            len(translations),
            [ik.IKObjectivePosition(body, wp.vec3(), target_positions)],
            optimizer=optimizer,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        q_auto = wp.array(joint_q, device=device, requires_grad=True)
        q_ana = wp.array(joint_q, device=device)

        solver_auto._impl._compute_residuals(q_auto)
        solver_ana._impl._compute_residuals(q_ana)
        if optimizer == ik.IKOptimizer.LM:
            jacobian_auto = solver_auto._impl._jacobian_at(solver_auto._impl._ctx_solver(q_auto)).numpy()
            jacobian_ana = solver_ana._impl._jacobian_at(solver_ana._impl._ctx_solver(q_ana)).numpy()
            for problem_idx, translation in enumerate(translations):
                with test.subTest(translation=translation):
                    assert_np_equal(jacobian_auto[problem_idx], jacobian_ana[problem_idx], tol=1e-4)
        else:
            gradient_auto = wp.zeros((len(translations), model.joint_dof_count), dtype=wp.float32, device=device)
            gradient_ana = wp.zeros_like(gradient_auto)
            solver_auto._impl._gradient_at(solver_auto._impl._ctx_solver(q_auto), gradient_auto)
            solver_ana._impl._gradient_at(solver_ana._impl._ctx_solver(q_ana), gradient_ana)
            assert_np_equal(gradient_auto.numpy(), gradient_ana.numpy(), tol=1e-4)

        motion_subspace = solver_ana._impl.joint_S_s.numpy()
        for problem_idx, translation in enumerate(translations[1:], start=1):
            with test.subTest(motion_subspace_translation=translation):
                assert_np_equal(motion_subspace[0], motion_subspace[problem_idx], tol=1e-6)


# ----------------------------------------------------------------------------
# 3.  Test-class registration per device
# ----------------------------------------------------------------------------

devices = get_test_devices()
cuda_devices = get_selected_cuda_test_devices()


class TestIKModes(unittest.TestCase):
    pass


add_function_test(
    TestIKModes,
    "test_solve_respects_minimum_damping_after_accepted_steps",
    test_solve_respects_minimum_damping_after_accepted_steps,
    cuda_devices,
)

# Planar REV-REV convergence
add_function_test(
    TestIKModes,
    "test_solve_active_mask_freezes_rows_without_changing_others",
    test_solve_active_mask_freezes_rows_without_changing_others,
    devices,
)
add_function_test(
    TestIKModes,
    "test_solve_retires_rows_rejected_at_maximum_damping",
    test_solve_retires_rows_rejected_at_maximum_damping,
    devices,
)
add_function_test(TestIKModes, "test_solve_projection_can_resume_rows", test_solve_projection_can_resume_rows, devices)
add_function_test(
    TestIKModes,
    "test_solve_cuda_graph_matches_eager_iterations",
    test_solve_cuda_graph_matches_eager_iterations,
    cuda_devices,
)
add_function_test(TestIKModes, "test_convergence_autodiff", test_convergence_autodiff, devices)
add_function_test(TestIKModes, "test_convergence_analytic", test_convergence_analytic, devices)
add_function_test(TestIKModes, "test_convergence_mixed", test_convergence_mixed, devices)
add_function_test(
    TestIKModes, "test_solve_converges_without_restarting", test_solve_converges_without_restarting, devices
)
add_function_test(
    TestIKModes, "test_solve_projection_uses_declared_intervals", test_solve_projection_uses_declared_intervals, devices
)
add_function_test(
    TestIKModes,
    "test_solve_rejected_step_relinearizes_at_retained_pose",
    test_solve_rejected_step_relinearizes_at_retained_pose,
    cuda_devices,
)
for mode in ik.IKJacobianType:
    add_function_test(
        TestIKModes,
        f"test_solve_active_prefix_ignores_padded_tail_{mode.value}",
        test_solve_active_prefix_ignores_padded_tail,
        devices,
        mode=mode,
    )
add_function_test(
    TestIKModes,
    "test_solve_mean_cost_is_residual_width_invariant",
    test_solve_mean_cost_is_residual_width_invariant,
    devices,
)
add_function_test(
    TestIKModes,
    "test_solver_memory_estimate_includes_objectives",
    test_solver_memory_estimate_includes_objectives,
    devices,
)
add_function_test(
    TestIKModes,
    "test_builtin_objective_memory_excludes_caller_rotation_targets",
    test_builtin_objective_memory_excludes_caller_rotation_targets,
    devices,
)

for mode in ik.IKJacobianType:
    add_function_test(
        TestIKModes,
        f"test_optimizer_public_residuals_reuse_active_prefix_without_jacobian_{mode.value}",
        test_optimizer_public_residuals_reuse_active_prefix_without_jacobian,
        devices,
        mode=mode,
    )

# FREE-joint convergence
add_function_test(TestIKModes, "test_convergence_autodiff_free", test_convergence_autodiff_free, devices)
add_function_test(TestIKModes, "test_convergence_analytic_free", test_convergence_analytic_free, devices)
add_function_test(TestIKModes, "test_convergence_mixed_free", test_convergence_mixed_free, devices)
for joint_type in (newton.JointType.FREE, newton.JointType.DISTANCE):
    add_function_test(
        TestIKModes,
        f"test_convergence_analytic_descendant_{_joint_type_name(joint_type)}",
        test_convergence_analytic_descendant_free_distance,
        devices,
        joint_type=joint_type,
    )

# D6-joint convergence
add_function_test(TestIKModes, "test_convergence_autodiff_d6", test_convergence_autodiff_d6, cuda_devices)
add_function_test(TestIKModes, "test_convergence_analytic_d6", test_convergence_analytic_d6, devices)
add_function_test(TestIKModes, "test_convergence_mixed_d6", test_convergence_mixed_d6, devices)
for mode in ik.IKJacobianType:
    add_function_test(
        TestIKModes,
        f"test_joint_dof_mask_{mode.value}",
        test_joint_dof_mask,
        devices,
        mode=mode,
    )
for mode in ik.IKJacobianType:
    add_function_test(
        TestIKModes,
        f"test_joint_dof_mask_respects_active_prefix_{mode.value}",
        test_joint_dof_mask_respects_active_prefix,
        devices,
        mode=mode,
    )
add_function_test(TestIKModes, "test_joint_dof_mask_free_joint", test_joint_dof_mask_free_joint, devices)
add_function_test(TestIKModes, "test_joint_dof_mask_validation", test_joint_dof_mask_validation, devices)

# Jacobian equality
add_function_test(TestIKModes, "test_position_jacobian_compare", test_position_jacobian_compare, devices)
add_function_test(TestIKModes, "test_rotation_jacobian_compare", test_rotation_jacobian_compare, cuda_devices)
add_function_test(TestIKModes, "test_joint_limit_jacobian_compare", test_joint_limit_jacobian_compare, devices)
add_function_test(TestIKModes, "test_d6_jacobian_compare", test_d6_jacobian_compare, cuda_devices)
for optimizer, optimizer_name in ((ik.IKOptimizer.LM, "lm"), (ik.IKOptimizer.LBFGS, "lbfgs")):
    for joint_type in (newton.JointType.FREE, newton.JointType.DISTANCE):
        add_function_test(
            TestIKModes,
            f"test_translated_{_joint_type_name(joint_type)}_{optimizer_name}_jacobian_compare",
            test_free_distance_translated_jacobian_compare,
            devices,
            joint_type=joint_type,
            optimizer=optimizer,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2, failfast=True)
