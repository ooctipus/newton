# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native sparse sweeps carry identity-matched contact impulses across steps."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.feather_pgs.row_laws import ROW_CONTACT
from newton._src.solvers.feather_pgs.solver_feather_pgs import SolverFeatherPGS
from newton.tests import feather_pgs_scenes as scenes

GRAVITY = 9.81


def _build(device, worlds=4, drop=0.01):
    """Floating torsos on two position-held legs whose sphere feet rest on the ground."""
    builder = newton.ModelBuilder()
    shape_cfg = builder.default_shape_cfg.copy()
    shape_cfg.density = 0.0
    shape_cfg.mu = 0.8
    masses = []
    for _world in range(worlds):
        builder.begin_world()
        torso = builder.add_link(
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.48 + drop), wp.quat_identity()),
            mass=2.0,
            inertia=wp.mat33(np.eye(3) * 0.1),
            lock_inertia=True,
        )
        joints = [builder.add_joint_free(child=torso)]
        mass = 2.0
        for side in (-1.0, 1.0):
            parent = torso
            for link in range(2):
                body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.05), lock_inertia=True)
                mass += 1.0
                offset = wp.vec3(0.0, 0.15 * side, 0.0) if link == 0 else wp.vec3(0.0, 0.0, -0.25)
                joints.append(
                    builder.add_joint_revolute(
                        parent=parent,
                        child=body,
                        axis=newton.Axis.Y if link else newton.Axis.X,
                        parent_xform=wp.transform(offset, wp.quat_identity()),
                        target_ke=400.0,
                        target_kd=20.0,
                    )
                )
                parent = body
            # Two feet per shin give a support polygon around the center of mass.
            for toe in (-0.1, 0.1):
                builder.add_shape_sphere(
                    parent,
                    radius=0.03,
                    xform=wp.transform(wp.vec3(toe, 0.0, -0.2), wp.quat_identity()),
                    cfg=shape_cfg,
                )
        builder.add_articulation(joints)
        builder.end_world()
        masses.append(mass)
    builder.add_ground_plane()
    return builder.finalize(device=device), masses


@unittest.skipUnless(wp.is_cuda_available(), "Native sparse factors are a CUDA path")
class TestFeatherPGSSparseWarmstart(unittest.TestCase):
    def _rollout(self, iterations, *, warmstart, steps=160, dt=1.0 / 240.0):
        device = wp.get_device("cuda:0")
        model, masses = _build(device)
        # Warm where the contacts carry identity.
        pipeline = scenes.model_pipeline(model, "latest" if warmstart else "disabled", growable_contacts=True)
        solver = SolverFeatherPGS(model, pgs_iterations=iterations)
        self.assertIsNotNone(solver.spec.classes.packed_size, solver._plan.route.reasons["packed"])
        self.assertEqual("_carried" in solver.sweep.sparse_kernel.key, warmstart)
        contacts = pipeline.contacts()
        states = [model.state() for _ in range(2)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        impulse_sums = np.zeros((steps, model.world_count))
        for i in range(steps):
            pipeline.collide(states[0], contacts)
            states[0].clear_forces()
            solver.step(states[0], states[1], control, contacts, dt)
            states.reverse()
            counts = solver.placement.constraint_count.numpy()
            rows = solver.placement.row_type.numpy()
            lam = solver.placement.impulses.numpy()
            for world in range(model.world_count):
                active = rows[world, : counts[world]] == ROW_CONTACT
                impulse_sums[i, world] = lam[world, : counts[world]][active].sum()
        wp.synchronize_device(device)
        body_q = states[0].body_q.numpy()
        body_qd = states[0].body_qd.numpy()
        self.assertTrue(np.isfinite(body_q).all() and np.isfinite(body_qd).all())
        torso = body_q.reshape(model.world_count, -1, 7)[:, 0, 2]
        return impulse_sums, torso, body_qd, np.asarray(masses) * GRAVITY * dt

    def test_warm_start_is_admitted_and_physical(self):
        """A warm-started sparse stance carries the weight impulse without ramping."""
        for warmstart in (False, True):
            with self.subTest(warmstart=warmstart):
                impulses, torso, body_qd, weight = self._rollout(8, warmstart=warmstart)
                # Settled stance: per-step normal impulse equals the weight impulse.
                settled = impulses[-40:]
                np.testing.assert_allclose(settled.mean(axis=0), weight, rtol=0.05)
                self.assertLess(float(np.abs(settled - settled.mean(axis=0)).max() / weight.max()), 0.05)
                np.testing.assert_allclose(torso, 0.48, atol=0.01)
                self.assertLess(float(np.abs(body_qd).max()), 0.05)

    def test_warm_start_improves_a_small_iteration_budget(self):
        """Carried impulses leave the torso nearer the converged stance's height than a cold two-sweep solve, and the
        warm stance's residual speed settles to the cold solve's order. A cold 32-sweep solve keeps a residual of its
        own (its four feet's load split stays open under the soft law), so the stance is judged by its own speed and
        the converged height, not by its velocities' distance from that solve's.

        The carried friction removes the cold friction's damping of the four-foot load split, and at two sweeps the
        split then settles at the sweeps' slow rate: about 1.6e-4 m/s at 160 steps, decaying to the cold solve's order
        by 640 (1.3e-5 against 9e-6). The sweeps' spring bound (:func:`.row_laws.contact_omega_dt`, 0.471 pi at two
        sweeps) would remove it, but tree contact rows keep pi: the ragdoll piles' contacts are tree contacts and
        rest 2-4x deeper under the bound."""
        _, cold_torso, _, _ = self._rollout(2, warmstart=False)
        _, warm_torso, warm_qd, _ = self._rollout(2, warmstart=True)
        _, reference_torso, _, _ = self._rollout(32, warmstart=False)
        self.assertLess(
            float(np.abs(warm_torso - reference_torso).max()), float(np.abs(cold_torso - reference_torso).max())
        )
        _, _, cold_settled_qd, _ = self._rollout(2, warmstart=False, steps=640)
        _, _, warm_settled_qd, _ = self._rollout(2, warmstart=True, steps=640)
        warm_settled = float(np.abs(warm_settled_qd).max())
        self.assertLess(warm_settled, 2.0 * float(np.abs(cold_settled_qd).max()))
        self.assertLess(warm_settled, 0.1 * float(np.abs(warm_qd).max()))

    def test_early_exit_with_warm_start(self):
        """A warm-started sweep that the exit law stops early stays close to a long solve."""
        _, torso_long, qd_long, _ = self._rollout(64, warmstart=True)
        _, torso_short, qd_short, _ = self._rollout(8, warmstart=True)
        np.testing.assert_allclose(torso_short, torso_long, atol=2.0e-3)
        self.assertLess(float(np.abs(qd_short - qd_long).max()), 2.0e-2)


if __name__ == "__main__":
    unittest.main()
