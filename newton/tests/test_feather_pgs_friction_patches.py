# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for persistent patch friction in FeatherPGS."""

import dataclasses
import itertools
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.geometry.contact_data import NORMAL_SURFACE_SHAPE0, NORMAL_SURFACE_SHAPE1
from newton._src.solvers.feather_pgs.friction_patches import (
    FrictionPatches,
    _FrictionPatchState,
    _pose_motion,
    patch_routes,
    region_normal,
)
from newton._src.solvers.feather_pgs.row_laws import ROW_CONTACT, ROW_FRICTION
from newton.tests.feather_pgs_law_harness import free_rows, line_rows, row_lines, unpacked_rows
from newton.tests.feather_pgs_patch_reference import store_frame
from newton.tests.test_feather_pgs_friction_anchors import _SQUEEZE_SOLVER, _build_v_jaws


@wp.kernel(enable_backward=False)
def _pose_motion_probe(
    before: wp.array[wp.transform],
    after: wp.array[wp.transform],
    point: wp.array[wp.vec3],
    result: wp.array[wp.vec3],
):
    i = wp.tid()
    result[i] = _pose_motion(after, before, i, point[i])


def _ground_box(device, **solver_kwargs):
    """Return a resting 1 kg box on the ground with patch friction enabled."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=125, mu=0.5))
    model = builder.finalize(device=device)
    kwargs = {
        "pgs_iterations": 32,
    }
    kwargs.update(solver_kwargs)
    solver = newton.solvers.SolverFeatherPGS(model, **kwargs)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, growable_contacts=True)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()

    # Every step writes the solve's contact forces.
    observables = solver.observables(contacts=contacts, kinds={solver.ObservableKind.CONTACT_F})

    def step():
        s0, s1 = states
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, 0.005, observables=observables)
        states.reverse()

    return model, solver, contacts, step


def _patch_fixture(
    points,
    *,
    shape0=None,
    normals=None,
    materials=(0.5, 0.5, 0.5),
    shape_bodies=(0, 1, 0),
    radius=0.2,
    device="cpu",
):
    """Construct patch geometry without a collision matcher or a solver step."""
    n = len(points)
    body_count = max(shape_bodies) + 1
    model = SimpleNamespace(
        device=wp.get_device(device),
        body_count=body_count,
        body_world=wp.zeros(body_count, dtype=int, device=device),
        shape_body=wp.array(shape_bodies, dtype=int, device=device),
        shape_collision_radius=wp.array([radius] * len(shape_bodies), dtype=float, device=device),
        shape_transform=wp.array([wp.transform_identity()] * len(shape_bodies), dtype=wp.transform, device=device),
        shape_scale=wp.ones(len(shape_bodies), dtype=wp.vec3, device=device),
        shape_type=wp.zeros(len(shape_bodies), dtype=int, device=device),
        shape_source_ptr=wp.zeros(len(shape_bodies), dtype=wp.uint64, device=device),
        shape_margin=wp.zeros(len(shape_bodies), dtype=float, device=device),
        shape_gap=wp.zeros(len(shape_bodies), dtype=float, device=device),
        shape_is_solid=wp.ones(len(shape_bodies), dtype=bool, device=device),
        shape_material_mu=wp.array(materials, dtype=float, device=device),
    )
    state = SimpleNamespace(body_q=wp.array([wp.transform_identity()] * body_count, dtype=wp.transform, device=device))
    contacts = SimpleNamespace(
        rigid_contact_count=wp.array([n], dtype=int, device=device),
        rigid_contact_shape0=wp.array(shape0 if shape0 is not None else [0] * n, dtype=int, device=device),
        rigid_contact_shape1=wp.ones(n, dtype=int, device=device),
        rigid_contact_point0=wp.array(points, dtype=wp.vec3, device=device),
        rigid_contact_point1=wp.array(points, dtype=wp.vec3, device=device),
        rigid_contact_normal=wp.array(
            normals if normals is not None else [[0.0, 0.0, -1.0]] * n, dtype=wp.vec3, device=device
        ),
        rigid_contact_margin0=wp.zeros(n, dtype=float, device=device),
        rigid_contact_margin1=wp.zeros(n, dtype=float, device=device),
        rigid_contact_normal_surface=wp.zeros(n, dtype=wp.int32, device=device),
        # Each contact's identity in its pass, which orders a pair's contacts in the frame.
        rigid_contact_key=wp.array(np.arange(n), dtype=wp.int64, device=device),
    )
    patches = _FrictionPatchState(model, max(n, 8))
    patches.build(model, state, contacts)
    return model, state, contacts, patches


@wp.kernel
def _region_normals(patches: FrictionPatches, normals: wp.array[wp.vec3], directions: wp.array[wp.vec3]):
    """Each contact's normal row direction (:func:`region_normal`), its own being its record from B to A."""
    c = wp.tid()
    directions[c] = region_normal(patches, c, -normals[c], normals)


def _yaw(points, angle):
    """Rotate ``points`` about the z axis by ``angle`` [rad]."""
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(points) @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


class TestFrictionPatchHistory(unittest.TestCase):
    def test_support_edge_centers_ignore_contact_order(self):
        """Keep identical edge centers when contact ordering changes at rest."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        points = np.array(
            [[x, y, 0.0] for x in np.linspace(-0.001, 0.001, 128) for y in (-0.05, 0.05)], dtype=np.float32
        )
        expected = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                order = np.random.default_rng(seed).permutation(len(points))
                _, _, _, patches = _patch_fixture(points[order], device=device)
                locations = patches.view.record.numpy()["point"][patches.view.record.numpy()["weight"] > 0.0]
                np.testing.assert_allclose(locations, expected, atol=1.0e-6)

    def test_narrow_patch_preserves_footprint_reflection_symmetry(self):
        """Avoid a diagonal friction couple on a symmetric narrow contact footprint."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        for angle in (0.0, 0.37, 1.1):
            axis = np.array([np.sin(angle), np.cos(angle), 0.0])
            across = np.array([np.cos(angle), -np.sin(angle), 0.0])
            points = [x * across + y * axis for x in (-0.001, 0.001) for y in (-0.025, 0.025)]
            with self.subTest(angle=angle):
                _, _, _, patches = _patch_fixture(points, device=device)
                active = patches.view.record.numpy()["weight"] > 0.0
                locations = patches.view.record.numpy()["point"][active]
                self.assertEqual(len(locations), 1)
                np.testing.assert_allclose(locations @ across, 0.0, atol=1.0e-7)
                np.testing.assert_allclose(locations @ axis, 0.0, atol=1.0e-6)

    def test_region_anchor_ignores_roundoff_and_placement(self):
        """Keep a region's one anchor on its footprint's hull centroid and its rows on its last contact, with the spin
        arm 0.94 times the hull's polar radius of gyration, when corners move one float32 ulp, at any yaw, near or far
        from the origin.

        The carrier follows contact order, so roundoff cannot move the rows; the location and the arm move by the
        roundoff only. A square, a tripod, a 2:1 rectangle and a near square (3% longer than wide), each a uniform
        convex patch whose gyration radius is closed form.
        """
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        angles = (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0)
        rectangle = lambda hx, hy: [[x, y, 0.0] for y in (-hy, hy) for x in (-hx, hx)]  # noqa: E731
        # Each footprint's polar radius of gyration: a rectangle's sqrt((a^2 + b^2) / 3) of its half sides, an
        # equilateral triangle's of side s, sqrt(s^2 / 12), R / 2 of its circumradius.
        footprints = {
            "square": (rectangle(0.05, 0.05), np.sqrt(2.0 * 0.05**2 / 3.0)),
            "tripod": ([[0.05 * np.cos(a), 0.05 * np.sin(a), 0.0] for a in angles], 0.05 / 2.0),
            "rectangle": (rectangle(0.06, 0.03), np.sqrt((0.06**2 + 0.03**2) / 3.0)),
            "near square": (rectangle(0.0515, 0.05), np.sqrt((0.0515**2 + 0.05**2) / 3.0)),
        }
        for name, (footprint, gyration) in footprints.items():
            for yaw, offset in itertools.product((0.0, 0.3, 0.25 * np.pi), (0.0, 1.5, 80.0)):
                points = (_yaw(footprint, yaw) + np.array([offset, offset, 0.0])).astype(np.float32)
                centroid = (_yaw(footprint, yaw) + np.array([offset, offset, 0.0])).mean(axis=0)
                # The quantization of the world coordinates the contact centres carry, and the walk's own rounding.
                tolerance = 8.0 * float(np.spacing(np.float32(offset + 0.1))) + 1.0e-7
                for corner, axis, step in itertools.product(range(len(points)), (0, 1), (-1, 0, 1)):
                    moved = points.copy()
                    if step != 0:
                        moved[corner, axis] = np.nextafter(moved[corner, axis], np.float32(step * np.inf))
                    _, _, _, patches = _patch_fixture(moved, device=device)
                    held = np.flatnonzero(patches.view.record.numpy()["weight"][: len(points)] > 0.0)
                    with self.subTest(footprint=name, yaw=yaw, offset=offset, corner=corner, axis=axis, step=step):
                        np.testing.assert_array_equal(held, [len(points) - 1])
                        np.testing.assert_allclose(
                            patches.view.record.numpy()["point"][held[0]], centroid, atol=tolerance
                        )
                        self.assertAlmostEqual(
                            float(patches.view.record.numpy()["spin_arm"][held[0]]),
                            0.94 * gyration,
                            delta=1.0e-5 * gyration + tolerance,
                        )

    def test_pose_increment_preserves_fixed_pivots_and_no_slip_rolling(self):
        """Distinguish rigid rotation from slip without querying the collision shape."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        pivot = wp.vec3(0.3, -0.2, 0.5)
        origin = wp.vec3(-0.1, 0.2, 0.3)
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1, 2, 3)), 0.7)
        before = [wp.transform(origin, wp.quat_identity()), wp.transform_identity()]
        after = [
            wp.transform(pivot + wp.quat_rotate(rotation, origin - pivot), rotation),
            wp.transform(wp.vec3(0.002, 0, 0), wp.quat_identity()),
        ]
        points = [pivot, wp.vec3(0)]
        for rate in (60, 120, 240):
            advance = 1.0 / rate
            # The rigid integrator advances translation and normalizes its
            # first-order quaternion update. Its no-slip rolling pair has
            # this relative rotation; a material chord falsely reports slip.
            angle = float(2.0 * np.arctan(0.5 * 20.0 / rate))
            before.append(wp.transform(wp.vec3(0, 0, 0.05), wp.quat_identity()))
            after.append(wp.transform(wp.vec3(advance, 0, 0.05), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), angle)))
            points.append(wp.vec3(advance, 0, 0))
        result = wp.zeros(len(points), dtype=wp.vec3, device=device)
        wp.launch(
            _pose_motion_probe,
            dim=len(points),
            inputs=[
                wp.array(before, dtype=wp.transform, device=device),
                wp.array(after, dtype=wp.transform, device=device),
                wp.array(points, dtype=wp.vec3, device=device),
                result,
            ],
            device=device,
        )
        values = result.numpy()
        np.testing.assert_allclose(values[0], 0.0, atol=1.0e-7)
        np.testing.assert_allclose(values[1], [0.002, 0, 0], atol=1.0e-7)
        np.testing.assert_allclose(values[2:, :2], 0.0, atol=1.0e-7)

    def test_supported_normal_turn_preserves_friction_history(self):
        """Retain supported history during small relative rotations on either body."""
        for body in (0, 1):
            for axis, retained in ((wp.vec3(0, 1, 0), True), (wp.vec3(0, 0, 1), True)):
                with self.subTest(body=body, axis=axis):
                    model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
                    types = model.shape_type.numpy()
                    types[body] = int(newton.GeoType.SPHERE)
                    model.shape_type.assign(types)
                    patches.build(model, state, contacts)
                    store_frame(patches, state)
                    patches.build(model, state, contacts)
                    self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
                    transforms = [wp.transform_identity(), wp.transform_identity()]
                    transforms[body] = wp.transform(wp.vec3(0), wp.quat_from_axis_angle(axis, 0.01))
                    state.body_q.assign(transforms)
                    patches.build(model, state, contacts)
                    self.assertEqual(int(patches.current.source.numpy()[0]) >= 0, retained)

    def test_normal_turn_transports_tangent_error_without_decay(self):
        """Preserve spring length during supported rocking without additional slip."""
        model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
        store_frame(patches, state)
        pivot = wp.vec3(0.0005, 0, 0)
        local_point = wp.vec3(-0.0005, 0, 0)
        state.body_q.assign([wp.transform(wp.vec3(0.001, 0, 0), wp.quat_identity()), wp.transform_identity()])
        contacts.rigid_contact_point0.assign([local_point])
        contacts.rigid_contact_point1.assign([pivot])
        patches.build(model, state, contacts)
        for step in range(100):
            store_frame(patches, state)
            rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 0.025 if step % 2 else -0.025)
            state.body_q.assign(
                [wp.transform(pivot - wp.quat_rotate(rotation, local_point), rotation), wp.transform_identity()]
            )
            patches.build(model, state, contacts)
            self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
            self.assertAlmostEqual(float(np.linalg.norm(patches.view.record.numpy()["phi"][0])), 0.001, delta=1.0e-7)

    def test_shared_pad_randomization_preserves_material_regions(self):
        """Pool one sampled pad material while keeping genuinely different coefficients separate."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]], shape0=[0, 2])
        for coefficient in np.random.default_rng(42).uniform(0.1, 1.0, 3):
            model.shape_material_mu.assign([coefficient, 0.5, coefficient])
            patches.update_geometry(model)
            patches.build(model, state, contacts)
            self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 1)
            self.assertAlmostEqual(float(patches.view.record.numpy()["weight"][:2].sum()), 1.0)
            store_frame(patches, state)
        model.shape_material_mu.assign([0.2, 0.5, 0.8])
        patches.build(model, state, contacts)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 2)
        np.testing.assert_allclose(patches.view.record.numpy()["weight"][:2], [1, 1])

    def test_pose_history_covers_bodies_beyond_contact_capacity(self):
        """Capture anchor body poses even when the body index exceeds the contact capacity."""
        model, state, contacts, patches = _patch_fixture([[0, 0, 0]], shape_bodies=(9, 10, 9))
        transforms = state.body_q.numpy()
        transforms[10, 0] = 0.002
        state.body_q.assign(transforms)
        patches.build(model, state, contacts)
        store_frame(patches, state)
        transforms[10, 0] = 0.003
        state.body_q.assign(transforms)
        patches.build(model, state, contacts)
        self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
        self.assertAlmostEqual(float(np.linalg.norm(patches.view.record.numpy()["phi"][0])), 0.001, delta=1.0e-7)

    def test_rocking_face_moves_the_anchor_to_the_supported_edge(self):
        """Move the region's one anchor to the supported edge after rocking. Its history carries where a solve placed
        the centre of pressure there; this fixture has no solve, so the build alone keeps one anchor on the edge."""
        points = [[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]]
        model, state, contacts, patches = _patch_fixture(points)
        store_frame(patches, state)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -np.pi / 60.0)
        pivot = wp.vec3(-0.1, 0, 0)
        state.body_q.assign([wp.transform(pivot - wp.quat_rotate(rotation, pivot), rotation), wp.transform_identity()])
        contacts.rigid_contact_count.assign([2])
        edge = [points[0], points[2], points[0], points[2]]
        contacts.rigid_contact_point0.assign(edge)
        contacts.rigid_contact_point1.assign(edge)
        patches.build(model, state, contacts)
        active = patches.current.valid.numpy() != 0
        self.assertEqual(np.count_nonzero(active), 1)
        np.testing.assert_allclose(patches.current.anchor_a.numpy()[active, 0], -0.1, atol=1.0e-5)

    def test_unloading_penetration_keeps_supported_anchors(self):
        """Retain history while decompression leaves the actual surfaces in contact."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_point0.assign([[-0.1, 0, -0.005], [0.1, 0, -0.005]])
        patches.build(model, state, contacts)
        store_frame(patches, state)
        state.body_q.assign([wp.transform(wp.vec3(0, 0, 0.003), wp.quat_identity()), wp.transform_identity()])
        patches.build(model, state, contacts)
        self.assertEqual(np.count_nonzero(patches.current.source.numpy() >= 0), 1)

    def test_support_witnesses_use_existing_contact_gap_limits(self):
        """Keep supported history within the contact envelope and respect tighter solver gates."""
        for limits, carried in (({}, True), ({"contact_gap_gate": 0.0001}, False), ({"friction_gap": 0.0001}, True)):
            with self.subTest(limits=limits):
                model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
                model.shape_gap.fill_(0.0005)
                store_frame(patches, state)
                state.body_q.assign([wp.transform(wp.vec3(0, 0, 0.0002), wp.quat_identity()), wp.transform_identity()])
                contacts.rigid_contact_point0.assign([[-0.1, 0, -0.0004], [0.1, 0, -0.0004]])
                patches.build(model, state, contacts, **limits)
                self.assertEqual(np.count_nonzero(patches.current.source.numpy() >= 0), 1 if carried else 0)
                # A fresh sample on the supported region cannot retain history
                # whose old footprint has lifted beyond the shape gap envelope.
                state.body_q.assign([wp.transform(wp.vec3(0, 0, 0.0012), wp.quat_identity()), wp.transform_identity()])
                contacts.rigid_contact_point0.assign([[-0.1, 0, -0.0014], [0.1, 0, -0.0014]])
                patches.build(model, state, contacts, **limits)
                self.assertEqual(np.count_nonzero(patches.current.source.numpy() >= 0), 0)

    def test_geometry_edits_retire_only_affected_history(self):
        """Invalidate edited surfaces across carrier seams while preserving unrelated patches."""
        for field in ("shape_transform", "shape_scale", "shape_margin", "shape_source_ptr"):
            for static in (False, True):
                with self.subTest(field=field, static=static):
                    model, state, contacts, patches = _patch_fixture(
                        [[0, 0, 0], [0, 0, 0]],
                        shape0=[0, 3],
                        shape_bodies=(0, -1 if static else 1, 0, 2, 3),
                        materials=(0.5,) * 5,
                    )
                    contacts.rigid_contact_shape1.assign([1, 4])
                    patches.build(model, state, contacts)
                    store_frame(patches, state)
                    np.testing.assert_array_equal(patches.previous.valid.numpy()[:2], [1, 1])
                    # Static geometry is identified by shape. A dynamic edit on
                    # shape 2 must also retire shape 0's anchor on the same body.
                    edited = 1 if static else 2
                    values = getattr(model, field).numpy()
                    if field == "shape_transform":
                        values[edited, 0] += 1
                    else:
                        values[edited] += 1
                    getattr(model, field).assign(values)
                    patches.update_geometry(model)
                    np.testing.assert_array_equal(patches.previous.valid.numpy()[:2], [0, 1])

    def test_geometry_updates_allow_contacts_without_a_shape(self):
        """Preserve implicit static contacts when an unrelated shape changes."""
        model, state, contacts, patches = _patch_fixture([[0, 0, 0]], shape_bodies=(0, 1, 1))
        contacts.rigid_contact_shape1.assign([-1])
        patches.build(model, state, contacts)
        store_frame(patches, state)
        self.assertEqual(int(patches.previous.valid.numpy()[0]), 1)
        # Editing the last shape must not alias the contact's -1 sentinel.
        transforms = model.shape_transform.numpy()
        transforms[-1, 0] = 1.0
        model.shape_transform.assign(transforms)
        patches.update_geometry(model)
        self.assertEqual(int(patches.previous.valid.numpy()[0]), 1)

    def test_reused_contacts_keep_anchors_across_substeps(self):
        """Accumulate slip across substeps regardless of stale collision match indices."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_match_index = wp.array([1, 0], dtype=int, device=model.device)
        active = patches.current.valid.numpy() != 0
        store_frame(patches, state)
        for substep in range(1, 4):
            displacement = substep * 0.001
            state.body_q.assign(
                [wp.transform(wp.vec3(displacement, 0, 0), wp.quat_identity()), wp.transform_identity()]
            )
            patches.build(model, state, contacts)
            active = patches.current.valid.numpy() != 0
            np.testing.assert_allclose(
                np.linalg.norm(patches.view.record.numpy()["phi"][active], axis=1), displacement, atol=1.0e-7
            )
            self.assertTrue(np.all(patches.current.source.numpy()[active] >= 0))
            store_frame(patches, state)

    def test_connected_convex_chain_forms_one_region(self):
        """Join a chain into one friction region even when the two end shapes do not overlap."""
        model, state, contacts, patches = _patch_fixture(
            [[-0.15, 0, 0], [0.15, 0, 0], [-0.05, 0, 0], [0.05, 0, 0]],
            shape0=[0, 4, 2, 3],
            shape_bodies=(0, 1, 0, 0, 0),
            materials=(0.5,) * 5,
        )
        model.shape_transform.assign(
            [wp.transform(wp.vec3(x, 0, 0), wp.quat_identity()) for x in (-0.15, 0, -0.05, 0.05, 0.15)]
        )
        model.shape_collision_radius.assign([0.06, 0.3, 0.06, 0.06, 0.06])
        patches.update_geometry(model)
        patches.build(model, state, contacts)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:4])), 1)
        self.assertAlmostEqual(float(patches.view.record.numpy()["weight"][:4].sum()), 1.0)

    def test_disconnected_convex_shapes_form_separate_regions(self):
        """Keep two separated pads on one body from pooling friction through empty space."""
        model, state, contacts, patches = _patch_fixture([[-0.15, 0, 0], [0.15, 0, 0]], shape0=[0, 2])
        model.shape_transform.assign(
            [
                wp.transform(wp.vec3(-0.15, 0, 0), wp.quat_identity()),
                wp.transform_identity(),
                wp.transform(wp.vec3(0.15, 0, 0), wp.quat_identity()),
            ]
        )
        model.shape_collision_radius.assign([0.03, 0.2, 0.03])
        patches.update_geometry(model)
        patches.build(model, state, contacts)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 2)
        np.testing.assert_allclose(patches.view.record.numpy()["weight"][:2], [1, 1])

    def test_reversed_contact_orientation_uses_same_patch(self):
        """Give a body pair one identity regardless of collision shape ordering."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_shape0.assign([0, 1])
        contacts.rigid_contact_shape1.assign([1, 0])
        contacts.rigid_contact_normal.assign([[0, 0, -1], [0, 0, 1]])
        patches.build(model, state, contacts)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 1)
        self.assertAlmostEqual(float(patches.view.record.numpy()["weight"][:2].sum()), 1.0)

    def test_region_members_act_along_their_carriers_record(self):
        """Act along the region carrier's record normal on every member, each in its own pair orientation."""
        tilt = 0.05
        record = [np.sin(tilt), 0.0, np.cos(tilt)]
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]], normals=[[0, 0, -1], record])
        contacts.rigid_contact_shape0.assign([0, 1])
        contacts.rigid_contact_shape1.assign([1, 0])
        patches.build(model, state, contacts)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 1)
        codes = patches.view.carrier.numpy()[:2]
        self.assertTrue(np.all(codes >= 0))
        self.assertEqual(len(np.unique(codes >> 1)), 1)
        carrier = int(codes[0] >> 1)
        normals = contacts.rigid_contact_normal
        directions = wp.empty(2, dtype=wp.vec3, device="cpu")
        wp.launch(_region_normals, dim=2, inputs=[patches.view, normals], outputs=[directions], device="cpu")
        # Each member's rows see the pair from body B to body A: the carrier its record negated, the reversed member
        # the record itself.
        carried = normals.numpy()[carrier]
        expected = [-carried, carried] if carrier == 0 else [carried, -carried]
        np.testing.assert_array_equal(directions.numpy(), expected)

    def test_turned_record_turns_its_rows_and_frame(self):
        """Past the held rows' bound, act along each contact's turned record: its frame's normal (the anchor's plane)
        along its own, and a region's rows along its carrier's, the carrier's (a free pair) and each member's alike."""
        tilt = 0.05
        record = [np.sin(tilt), 0.0, np.cos(tilt)]
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]], normals=[[0, 0, -1], record])
        contacts.rigid_contact_shape0.assign([0, 1])
        contacts.rigid_contact_shape1.assign([1, 0])
        # Body 0's surface gives both normals: the first contact's shape 0, the reversed second's shape 1.
        contacts.rigid_contact_normal_surface.assign([int(NORMAL_SURFACE_SHAPE0), int(NORMAL_SURFACE_SHAPE1)])
        contacts.contact_generation = wp.array([1], dtype=wp.int32, device="cpu")
        built = contacts.rigid_contact_normal.numpy().copy()
        patches.build(model, state, contacts, row_turn=0.05)
        # The store keeps the build's poses, from which the next substep's held frame moves.
        zeros = wp.zeros(2, dtype=int, device="cpu")
        lengths = wp.array([3, 3], dtype=int, device="cpu")
        parents = wp.array([[0, 0, 0], [0, 0, 0]], dtype=int, device="cpu")
        mu = wp.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=float, device="cpu")
        impulses = wp.array([[2, 1, 0], [2, 1, 0]], dtype=float, device="cpu")
        solved = SimpleNamespace(body_q=state.body_q, body_qd=wp.zeros(2, dtype=wp.spatial_vector, device="cpu"))
        routes = patch_routes([(0, parents, mu, impulses, row_lines(parents.device))])
        com = wp.zeros(2, dtype=wp.vec3, device="cpu")
        patches.finish(state, solved, com, zeros, zeros, zeros, lengths, routes, 0.005)
        # Body 0 turns 0.2 rad about x, past the bound: the held frame turns each record with body 0's surface.
        turn = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.2)
        state.body_q.assign([wp.transform(wp.vec3(0.0), turn), wp.transform_identity()])
        patches.build(model, state, contacts, row_turn=0.05)
        records = contacts.rigid_contact_normal.numpy()
        np.testing.assert_allclose(records, [wp.quat_rotate(turn, wp.vec3(*n)) for n in built], atol=1.0e-3)
        # The frame's normal is the record in the frame's order.
        words = patches.current.normal_word.numpy()[:2]
        self.assertTrue(np.all(words & 8))
        orientation = np.where(words & 1, 1.0, -1.0)[:, None]
        np.testing.assert_array_equal(patches.current.normal.numpy()[:2], orientation * records)
        # Each member's rows act along the carrier's turned record, each in its own pair orientation.
        codes = patches.view.carrier.numpy()[:2]
        self.assertEqual(len(np.unique(codes >> 1)), 1)
        carrier = int(codes[0] >> 1)
        directions = wp.empty(2, dtype=wp.vec3, device="cpu")
        normals = contacts.rigid_contact_normal
        wp.launch(_region_normals, dim=2, inputs=[patches.view, normals], outputs=[directions], device="cpu")
        carried = records[carrier]
        expected = [-carried, carried] if carrier == 0 else [carried, -carried]
        np.testing.assert_array_equal(directions.numpy(), expected)

    def test_saturation_only_releases_an_anchor_with_sliding_motion(self):
        """Keep history under impending slip, and release it under motion against saturated friction."""
        _, state, _, patches = _patch_fixture([[0, 0, 0]])
        zeros = wp.zeros(1, dtype=int, device="cpu")
        lengths = wp.array([3], dtype=int, device="cpu")
        parents = wp.array([[0, 0, 0]], dtype=int, device="cpu")
        mu = wp.array([[0.5, 0.5, 0.5]], dtype=float, device="cpu")
        impulses = wp.array([[2, 1, 0]], dtype=float, device="cpu")
        velocity = wp.zeros(2, dtype=wp.spatial_vector, device="cpu")
        solved = SimpleNamespace(body_q=state.body_q, body_qd=velocity)
        com = wp.zeros(2, dtype=wp.vec3, device="cpu")
        routes = patch_routes([(0, parents, mu, impulses, row_lines(parents.device))])

        def finish():
            patches.finish(state, solved, com, zeros, zeros, zeros, lengths, routes, 0.005)

        impulses.zero_()
        finish()
        self.assertEqual(patches.current.valid.numpy()[0], 0, "unloaded speculative contacts must not accrue stiction")
        patches.current.valid.fill_(1)
        impulses.assign([[2, 1, 0]])
        finish()
        self.assertEqual(patches.current.valid.numpy()[0], 1)
        velocity.assign([[0, -0.1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        finish()
        self.assertEqual(patches.current.valid.numpy()[0], 0)

    def test_convex_shapes_share_one_body_patch(self):
        """Pool friction load across adjacent convex pieces with compatible materials."""
        _, _, _, patches = _patch_fixture(
            [[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]], shape0=[0, 2, 0, 2]
        )
        self.assertEqual(np.count_nonzero(patches.view.record.numpy()["weight"]), 1)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:4])), 1)
        self.assertAlmostEqual(float(patches.view.record.numpy()["weight"].sum()), 1.0)

    def test_material_normal_and_disconnected_regions_stay_separate(self):
        """Keep friction from pooling across incompatible or spatially separate regions."""
        cases = (
            {"points": [[0, 0, 0], [0.01, 0, 0]], "shape0": [0, 2], "materials": (0.5, 0.5, 0.8)},
            {"points": [[0, 0, 0], [0.01, 0, 0]], "normals": [[0, 0, -1], [0, -1, 0]]},
            {"points": [[0, 0, 0], [0, 0, 0.05]]},
            {"points": [[0, 0, 0], [1, 0, 0]]},
        )
        for case in cases:
            with self.subTest(case=case):
                _, _, _, patches = _patch_fixture(**case)
                self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 2)
                np.testing.assert_array_equal(patches.view.record.numpy()["weight"][:2], [1, 1])

    def test_contact_churn_preserves_error_at_current_points(self):
        """Preserve a sticking region's history even when every contact sample changes."""
        points = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]], dtype=np.float32)
        model, state, contacts, patches = _patch_fixture(points)
        store_frame(patches, state)
        points = points[[3, 1, 0, 2]] * 0.98
        contacts.rigid_contact_point0.assign(points)
        contacts.rigid_contact_point1.assign(points)
        state.body_q.assign([wp.transform(wp.vec3(0.001, 0, 0), wp.quat_identity()), wp.transform_identity()])
        patches.build(model, state, contacts)
        active = patches.current.valid.numpy() != 0
        np.testing.assert_allclose(
            np.linalg.norm(patches.view.record.numpy()["phi"][active], axis=1), 0.001, atol=1.0e-7
        )
        self.assertTrue(np.all(patches.current.source.numpy()[active] >= 0))

    def test_contact_migration_carries_the_region_twist(self):
        """Carry a region's twist as its spin row's displacement, not as error at old lever arms, through contacts that
        move: the anchor at the footprint's centre has no translation, and the twist stays the turned angle."""
        points = np.array([[-0.1, 0, 0], [0.1, 0, 0]], dtype=np.float32)
        model, state, contacts, patches = _patch_fixture(points)
        store_frame(patches, state)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.01)
        state.body_q.assign([wp.transform(wp.vec3(0), rotation), wp.transform_identity()])
        contacts.rigid_contact_point0.assign([wp.quat_rotate(wp.quat_inverse(rotation), wp.vec3(*p)) for p in points])
        patches.build(model, state, contacts)
        carrier = np.flatnonzero(patches.view.record.numpy()["weight"][:2] > 0.0)
        np.testing.assert_array_equal(carrier, [1])
        twist = float(patches.view.record.numpy()["spin_phi"][1])
        self.assertAlmostEqual(abs(twist), 0.01, delta=1.0e-5)
        np.testing.assert_allclose(patches.view.record.numpy()["phi"][1], 0.0, atol=1.0e-7)
        store_frame(patches, state)
        points *= 0.8
        contacts.rigid_contact_point0.assign([wp.quat_rotate(wp.quat_inverse(rotation), wp.vec3(*p)) for p in points])
        contacts.rigid_contact_point1.assign(points)
        patches.build(model, state, contacts)
        self.assertAlmostEqual(float(patches.view.record.numpy()["spin_phi"][1]), twist, delta=1.0e-7)
        np.testing.assert_allclose(patches.view.record.numpy()["phi"][1], 0.0, atol=1.0e-7)
        self.assertGreaterEqual(int(patches.current.source.numpy()[1]), 0)

    def test_coincident_contacts_use_one_anchor(self):
        """Reject duplicate witnesses that would create two coincident friction constraints."""
        _, _, _, patches = _patch_fixture([[0, 0, 0]] * 4)
        self.assertEqual(np.count_nonzero(patches.view.record.numpy()["weight"]), 1)
        self.assertEqual(float(patches.view.record.numpy()["weight"].sum()), 1.0)

    def test_anchors_without_rows_keep_history(self):
        """Keep a valid anchor when its region gets no friction rows this step."""
        _model, state, _contacts, patches = _patch_fixture([[0, 0, 0]])
        zeros = wp.zeros(1, dtype=int, device="cpu")
        parents = wp.array([[-1] * 8], dtype=int, device="cpu")
        mu = wp.zeros((1, 8), dtype=float, device="cpu")
        impulses = wp.zeros((1, 8), dtype=float, device="cpu")
        solved = SimpleNamespace(body_q=state.body_q, body_qd=wp.zeros(2, dtype=wp.spatial_vector, device="cpu"))
        com = wp.zeros(2, dtype=wp.vec3, device="cpu")
        routes = patch_routes([(0, parents, mu, impulses, row_lines(parents.device))])
        for slot, length, load, retained in ((-1, 3, 0.0, 1), (0, 1, 2.0, 1), (0, 1, 0.0, 0)):
            with self.subTest(slot=slot, slots_needed=length):
                impulses.assign([[load] + [0.0] * 7])
                patches.current.valid.assign([1] + [0] * 7)
                slots = wp.array([slot], dtype=int, device="cpu")
                lengths = wp.array([length], dtype=int, device="cpu")
                patches.finish(state, solved, com, zeros, slots, zeros, lengths, routes, 0.005)
                self.assertEqual(int(patches.current.valid.numpy()[0]), retained)

    def test_stationary_history_does_not_accumulate_roundoff(self):
        """Avoid accumulating world round-trip error while a transformed contact remains stationary."""
        model, state, contacts, patches = _patch_fixture([[0.02, -0.03, 0.0]])
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 0.5, 0.8)), 1.1)
        state.body_q.assign([wp.transform(wp.vec3(1.3, -0.7, 2.1), rotation), wp.transform_identity()])
        patches.build(model, state, contacts)
        for _ in range(100):
            store_frame(patches, state)
            patches.build(model, state, contacts)
            self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
            np.testing.assert_array_equal(patches.view.record.numpy()["phi"][0], [0.0, 0.0])

    def test_filtered_members_carry_history_without_starting_it(self):
        """Carry existing anchors through a friction-filtered step with zero weight, and never create new ones."""
        model, state, contacts, patches = _patch_fixture([[-0.05, 0, 0], [0.05, 0, 0]])
        store_frame(patches, state)
        patches.build(model, state, contacts, friction_gap=-1.0)
        self.assertEqual(int(patches.current.valid.numpy().sum()), 1)
        self.assertTrue((patches.current.source.numpy()[:2] >= 0).any())
        self.assertEqual(float(patches.view.record.numpy()["weight"].max()), 0.0)
        patches.previous.valid.zero_()
        patches.build(model, state, contacts, friction_gap=-1.0)
        self.assertEqual(int(patches.current.valid.numpy().sum()), 0)
        self.assertEqual(float(patches.view.record.numpy()["weight"].max()), 0.0)


def _run_rolling(geometry, device, *, friction_anchor_beta=None, segments=64, hz=240, direction=1, launch_ulp=0):
    """Roll a generated wheel for one second and average speed over its final quarter; ``launch_ulp`` (+-1) moves the
    launch velocity's components by one float32 ulp, a draw of the run's one-ulp family."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.05), wp.quat_identity()))
    if geometry == "sphere":
        builder.add_shape_sphere(body, radius=0.05)
    elif geometry in ("mesh", "convex_hull"):
        mesh = newton.Mesh.create_cylinder(radius=0.05, half_height=0.025, segments=segments)
        getattr(builder, "add_shape_" + geometry)(body, mesh=mesh)
    else:
        rotation = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), np.pi / 2)
        add_shape = getattr(builder, "add_shape_" + geometry)
        add_shape(body, radius=0.05, half_height=0.025, xform=wp.transform(wp.vec3(0), rotation))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverFeatherPGS(model, friction_anchor_beta=friction_anchor_beta)
    pipeline = newton.CollisionPipeline(model, growable_contacts=True)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    launch = np.array([direction, 0, 0, 0, 20 * direction, 0], dtype=np.float32)
    if launch_ulp:
        launch = np.where(launch != 0, np.nextafter(launch, np.float32(launch_ulp * np.inf)), launch).astype(np.float32)
    s0.joint_qd.assign(launch)
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    control = model.control()
    final_velocity = []
    for step in range(hz):
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, 1.0 / hz)
        s0, s1 = s1, s0
        if step >= 3 * hz // 4:
            final_velocity.append(s0.body_qd.numpy()[0])
    pose, velocity = s0.body_q.numpy()[0], s0.body_qd.numpy()[0]
    return pose, velocity, np.mean(final_velocity, axis=0)


def _families_meet(test, actuals, references, index, delta):
    """The default runs' entry ``index`` and the reference runs' (each a launch's one-ulp draws) meet within ``delta``:
    their spans, one of them widened by ``delta``, overlap. A force that moves every default draw past every reference
    draw by more than ``delta`` fails."""
    values = [float(a[index[0]][index[1]]) for a in actuals]
    family = [float(r[index[0]][index[1]]) for r in references]
    test.assertGreaterEqual(max(values), min(family) - delta, f"{index}: {values} against {family}")
    test.assertLessEqual(min(values), max(family) + delta, f"{index}: {values} against {family}")


class TestFeatherPGSFrictionPatches(unittest.TestCase):
    def test_default_friction_preserves_free_rolling(self):
        """Roll at the default gain as at the gain's limit: the stick adds no persistent rearward friction force.

        The reference is the law at a negligible gain: the same patch rows with effectively no positional correction.
        """
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        for geometry in ("sphere", "capsule", "cylinder", "mesh", "convex_hull"):
            faceted = geometry in ("mesh", "convex_hull")
            reference_beta = 1.0e-8
            # A faceted wheel's travel is bimodal under its facet impacts (about 0.827 and 0.838-0.840 on the mesh):
            # one rounding unit of the launch moves a run between the modes, more than the bound (main 64e61f3a,
            # mesh reference: 0.83045, +1 ulp 0.83977, -1 ulp 0.82722). Both runs are taken as their launch's
            # one-ulp family (0, +1, -1 ulp), and the families must meet within the bound; a persistent rearward
            # friction force moves every default draw below every reference draw.
            draws = (0, 1, -1) if faceted else (0,)
            references = [
                _run_rolling(geometry, device, friction_anchor_beta=reference_beta, launch_ulp=u) for u in draws
            ]
            actuals = [_run_rolling(geometry, device, launch_ulp=u) for u in draws]
            for result in (*references, *actuals):
                self.assertTrue(all(np.isfinite(value).all() for value in result))
            reference, actual = references[0], actuals[0]

            with self.subTest(geometry=geometry):
                _families_meet(self, actuals, references, (0, 0), 0.01)
                _families_meet(self, actuals, references, (0, 1), 0.01)
                # Facet impacts lose energy even without positional correction;
                # compare averaged speed rather than individual impact phases.
                _families_meet(self, actuals, references, (2, 0), 0.02)
                _families_meet(self, actuals, references, (2, 4), 0.4)
                self.assertLess(abs(float(actual[2][1])), 0.01)
                if geometry not in ("mesh", "convex_hull"):
                    self.assertAlmostEqual(float(actual[1][0]), float(reference[1][0]), delta=0.01)
                    self.assertAlmostEqual(float(actual[1][4]), float(reference[1][4]), delta=0.2)
                    self.assertGreater(float(actual[1][0]), 0.9)
                    self.assertLess(abs(float(actual[1][0] - 0.05 * actual[1][4])), 0.01)

    def test_faceted_rolling_across_tessellation_direction_and_timestep(self):
        """Bound a faceted wheel's roll across tessellation, direction and timestep.

        The collision pipeline sorts its contacts, and a faceted wheel's travel follows that order through its facet
        impacts: under one order two runs agree, so a difference between the two runs is the solve's own. The bound
        below is the 0.01 to 0.03 m of 0.9 m of travel by which two runs of one mesh wheel differed in an unsorted
        order.
        """
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        for geometry in ("mesh", "convex_hull"):
            for segments in (32, 64, 128):
                for hz in (120, 240):
                    for direction in (-1, 1):
                        case = {"segments": segments, "hz": hz, "direction": direction}
                        reference = _run_rolling(geometry, device, **case)
                        actual = _run_rolling(geometry, device, **case)
                        with self.subTest(geometry=geometry, **case):
                            self.assertTrue(all(np.isfinite(value).all() for value in actual))
                            # The reference is the same law run again: nothing but the
                            # solve may differ between the two. Bound the one-second
                            # travel difference to 3% and the mean speed difference to
                            # 6% of launch speed; include lateral motion so steering
                            # differences cannot hide.
                            self.assertLess(np.max(np.abs(actual[0][:2] - reference[0][:2])), 0.03)
                            self.assertLess(abs(float(actual[2][0] - reference[2][0])), 0.06)
                            # Facet rocking can change the phase of lateral
                            # oscillations; bound their absolute speed as well
                            # as the lateral displacement checked above. The phase
                            # follows float32 rounding: the 128-segment hull at
                            # 120 Hz spans 0.02 to 0.065 on the CPU over its
                            # launch's one-ulp draws, so the bound reads the
                            # launch's one-ulp family (0, +1, -1 ulp): its median.
                            lateral = [abs(float(actual[2][1]))]
                            for ulp in (1, -1):
                                draw = _run_rolling(geometry, device, launch_ulp=ulp, **case)
                                lateral.append(abs(float(draw[2][1])))
                            self.assertLess(float(np.median(lateral)), 0.06, lateral)
                            # Same 6% margin on the 20 rad/s launch spin.
                            self.assertLess(abs(float(actual[2][4] - reference[2][4])), 1.2)

    def test_curved_grasp_preserves_history_under_small_disturbances(self):
        """Bound held sphere/capsule drift despite repeated small relative rotations."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        with wp.ScopedDevice(device):
            for geometry in ("sphere", "capsule"):
                model, jaws, obj = _build_v_jaws(5.0, geometry)
                kwargs = dict(_SQUEEZE_SOLVER)
                if not model.device.is_cuda:
                    kwargs.update(enable_bilateral_preelimination=False)
                solver = newton.solvers.SolverFeatherPGS(model, **kwargs)
                pipeline = newton.CollisionPipeline(
                    model, rigid_contact_max=256, broad_phase="nxn", growable_contacts=True
                )
                contacts = pipeline.contacts()
                s0, s1 = model.state(), model.state()
                control = model.control()
                newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
                relative_height = []
                retained = []
                for step in range(600):
                    if step >= 100:
                        # External pose disturbances exercise history through
                        # normal changes, even when stiction resists the torque.
                        q = s0.joint_q.numpy()
                        angle = 2.0e-4 * (np.sin(step * 0.07) - np.sin((step - 1) * 0.07))
                        q[-4:] = np.asarray(wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(angle)) * wp.quat(*q[-4:]))
                        s0.joint_q.assign(q)
                        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
                    pipeline.collide(s0, contacts)
                    s0.clear_forces()
                    force = s0.body_f.numpy()
                    force[obj, 4] = 2.0e-4 * np.sin(step * 0.07)
                    s0.body_f.assign(force)
                    solver.step(s0, s1, control, contacts, 0.005)
                    s0, s1 = s1, s0
                    pose = s0.body_q.numpy()
                    self.assertTrue(np.isfinite(pose).all())
                    relative_height.append(pose[obj, 2] - pose[jaws[0], 2])
                    if step >= 100:
                        retained.append(np.count_nonzero(solver.laws.friction_patches.current.source.numpy() >= 0) >= 2)
                with self.subTest(geometry=geometry):
                    self.assertGreater(np.mean(retained), 0.8)
                    self.assertLess(float(np.ptp(relative_height[100:])), 1.0e-4)

    def test_default_friction_keeps_a_box_stack_at_rest(self):
        """Settle an ordinary stack without grasp-specific settings or anchor opt-in."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for height in (0.05, 0.151, 0.252):
            body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, height), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverFeatherPGS(model)
        pipeline = newton.CollisionPipeline(model, growable_contacts=True)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        control = model.control()
        for _ in range(240):
            s0.clear_forces()
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, control, contacts, 1.0 / 240.0)
            s0, s1 = s1, s0
        poses, velocities = s0.body_q.numpy(), s0.body_qd.numpy()
        self.assertTrue(np.isfinite(poses).all() and np.isfinite(velocities).all())
        np.testing.assert_allclose(poses[:, 2], [0.05, 0.15, 0.25], atol=0.005)
        self.assertLess(float(np.max(np.abs(poses[:, :2]))), 0.005)
        self.assertLess(float(np.max(np.linalg.norm(velocities[:, :3], axis=1))), 0.05)
        self.assertGreater(np.count_nonzero(solver.laws.friction_patches.previous.valid.numpy()), 0)

    def test_resting_boxes_keep_their_anchor_carrier(self):
        """Keep each resting cube's and box's region anchor on the same carrier, so roundoff cannot kick it.

        The worlds sit 1.5 m to 80 m from the origin, where float32 contact centres carry 1e-7 m to 8e-6 m of
        quantization, with the boxes square to the world axes or yawed. At 8 iterations a carrier that moves between
        steps kicks a box by milliradians per second.
        """
        for half_width in (0.05, 0.075):
            with self.subTest(half_width=half_width):
                self._check_resting_anchor_corners(half_width)

    def _check_resting_anchor_corners(self, half_width):
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        # Worlds 1.5 m, 4 m, 10 m and 80 m from the origin, square to the world axes and yawed.
        for spacing, yaw in itertools.product((3.0, 8.0, 20.0, 160.0), (0.0, 0.3)):
            with self.subTest(spacing=spacing, yaw=yaw):
                corners, spin = self._rest_box(half_width, spacing, yaw, device)
                for world, held in enumerate(zip(*corners[30:], strict=True)):
                    with self.subTest(world=world):
                        pairs = set(held)
                        self.assertEqual(len(pairs), 1, f"anchor carriers changed between steps: {sorted(pairs)}")
                        self.assertEqual(len(next(iter(pairs))), 1)
                self.assertLess(float(np.abs(np.array(spin[60:])).max()), 1.0e-3)

    def _rest_box(self, half_width, spacing, yaw, device):
        """Return each step's anchor-carrying corners per world and the boxes' angular velocities."""
        # The free box of the mixed-tree parity scenes, alone, with half_width
        # along y: it lands from 1 cm.
        scene = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.6)
        rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
        box = scene.add_body(xform=wp.transform(wp.vec3(0.15, 0.05, 0.06), rotation), mass=0.5)
        scene.add_shape_box(box, hx=0.05, hy=half_width, hz=0.05, cfg=cfg)
        builder = newton.ModelBuilder()
        builder.replicate(scene, 4, spacing=(spacing, spacing, 0.0))
        builder.add_ground_plane(cfg=cfg)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverFeatherPGS(model, pgs_iterations=8)
        pipeline = newton.CollisionPipeline(model, growable_contacts=True)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        control = model.control()
        shape_body, body_world = model.shape_body.numpy(), model.body_world.numpy()
        corners, spin = [], []
        for _ in range(120):
            s0.clear_forces()
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, control, contacts, 1.0 / 240.0)
            s0, s1 = s1, s0
            # On the CPU .numpy() views the state buffer that a later step reuses.
            spin.append(s0.body_qd.numpy()[:, 3:].copy())
            count = int(contacts.rigid_contact_count.numpy()[0])
            weight = solver.laws.friction_patches.view.record.numpy()["weight"][:count]
            frame = slice(count)
            shape0, shape1 = contacts.rigid_contact_shape0.numpy()[frame], contacts.rigid_contact_shape1.numpy()[frame]
            point0, point1 = contacts.rigid_contact_point0.numpy()[frame], contacts.rigid_contact_point1.numpy()[frame]
            # Name each anchor by its world and the corner that carries its rows.
            held = [[] for _ in range(model.world_count)]
            for c in np.flatnonzero(weight > 0.0):
                box_first = shape_body[shape0[c]] >= 0
                corner = point0[c] if box_first else point1[c]
                world = body_world[shape_body[shape0[c] if box_first else shape1[c]]]
                held[world].append((bool(corner[0] > 0.0), bool(corner[1] > 0.0)))
            corners.append([tuple(sorted(anchors)) for anchors in held])
        return corners, spin

    def test_sliding_box_keeps_its_heading(self):
        """Slide a 0.1 x 0.15 m box diagonally at 8 iterations without yawing it or losing Coulomb friction.

        Each support edge's rows follow the edge's normal rows in the split
        sweep. Carriers between those rows made the two anchors read their
        pooled budget at fixed, different stages of the sweep, which spun this
        box at more than 1 rad/s; carriers chosen by roundoff, or edges split
        by roundoff 10 m from the origin, yawed it by a few hundredths to
        tenths. The last contact's rows follow its edge's normal rows only
        where row slots follow contact order, as serial CPU allocation
        guarantees; CUDA reserves each contact's slots with a per-world
        atomic, so a failure reports how often the slots kept contact order.
        """
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        # Worlds 1.5 m and 10 m from the origin.
        for spacing, heading in itertools.product((3.0, 20.0), (0.75 * np.pi + 0.4, np.pi + 0.4)):
            with self.subTest(spacing=spacing, heading=heading):
                yaw_rate, deceleration, weights, ordered = self._slide_box(heading, spacing, device)
                # Each sliding box keeps its two edge anchors, so patch friction carries the load.
                self.assertEqual(weights, {(1.0,)})
                self.assertLess(yaw_rate, 5.0e-3, f"row slots kept contact order in {ordered:.0%} of world steps")
                np.testing.assert_allclose(deceleration, 0.5 * 9.81, rtol=1.0e-3)

    def _slide_box(self, heading, spacing, device):
        """Slide four boxes and measure their yaw, deceleration, anchors and row order.

        Returns:
            The largest yaw rate while sliding, each world's fitted deceleration,
            the anchor weights seen while sliding, and the fraction of world
            steps whose row slots kept contact order.
        """
        scene = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        box = scene.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
        scene.add_shape_box(box, hx=0.05, hy=0.075, hz=0.05, cfg=cfg)
        builder = newton.ModelBuilder()
        builder.replicate(scene, 4, spacing=(spacing, spacing, 0.0))
        builder.add_ground_plane(cfg=cfg)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverFeatherPGS(model, pgs_iterations=8)
        pipeline = newton.CollisionPipeline(model, growable_contacts=True)
        contacts = pipeline.contacts()
        states = [model.state(), model.state()]
        control = model.control()
        shape_body, body_world = model.shape_body.numpy(), model.body_world.numpy()
        direction = np.array([np.cos(heading), np.sin(heading), 0.0])
        speeds, yaw_rates, weights, ordered = [], [], set(), []
        for step in range(84):
            if step == 24:
                # Launch every settled box at 1 m/s.
                qd = states[0].joint_qd.numpy().reshape(-1, 6)
                qd[:, :3] = direction
                qd[:, 3:] = 0.0
                states[0].joint_qd.assign(qd.reshape(-1))
                newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, 1.0 / 240.0)
            states.reverse()
            if step >= 24:
                body_qd = states[0].body_qd.numpy()
                speeds.append(body_qd[:, :3] @ direction)
                yaw_rates.append(body_qd[:, 5].copy())
                count = int(contacts.rigid_contact_count.numpy()[0])
                weight = solver.laws.friction_patches.view.record.numpy()["weight"][:count]
                frame = slice(count)
                bodies = np.maximum(
                    shape_body[contacts.rigid_contact_shape0.numpy()[frame]],
                    shape_body[contacts.rigid_contact_shape1.numpy()[frame]],
                )
                for world in np.flatnonzero(speeds[-1] > 0.2):
                    held = (body_world[bodies] == world) & (weight > 0.0)
                    weights.add(tuple(float(w) for w in np.sort(weight[held])))
                slots, paths = (
                    solver.placement.contact_slot.numpy()[:count],
                    solver.placement.contact_path.numpy()[:count],
                )
                for world in range(model.world_count):
                    for path in np.unique(paths[paths >= 0]):
                        mine = (body_world[bodies] == world) & (paths == path)
                        ordered.append(bool(np.all(np.diff(slots[mine]) > 0)))
        speeds, yaw_rates = np.array(speeds), np.array(yaw_rates)
        times = np.arange(len(speeds)) / 240.0
        deceleration = []
        for world in range(model.world_count):
            sliding = (speeds[:, world] > 0.2) & (speeds[:, world] < 0.8)
            deceleration.append(-np.polyfit(times[sliding], speeds[sliding, world], 1)[0])
        yaw_rate = float(np.abs(yaw_rates[speeds > 1.0e-3]).max())
        return yaw_rate, np.array(deceleration), weights, float(np.mean(ordered))

    def test_default_patch_friction(self):
        """Build persistent patches by default, at the stick's default gain."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        _, solver, _, step = _ground_box(device)
        for _ in range(3):
            step()
        self.assertAlmostEqual(solver.laws.friction_anchor_beta, 0.2)
        self.assertEqual(np.count_nonzero(solver.laws.friction_patches.current.source.numpy() >= 0), 1)

    def test_rocking_cube_assigns_friction_only_to_supported_edge(self):
        """Retire the lifted face anchor before building rows for a cube resting on one edge."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        builder = newton.ModelBuilder()
        builder.rigid_gap = 1.0e-4
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverFeatherPGS(model, friction_anchor_beta=0.2, contact_gap_gate=1.0e-4)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16, growable_contacts=True)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, model.control(), contacts, 0.005)
        self.assertEqual(np.count_nonzero(solver.laws.friction_patches.previous.valid.numpy()), 1)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -np.pi / 60.0)
        translation = wp.vec3(-0.1, 0, 0) - wp.quat_rotate(rotation, wp.vec3(-0.1, 0, -0.1))
        transform = np.array([*translation, *rotation], dtype=np.float32)
        s1.joint_q.assign(transform)
        newton.eval_fk(model, s1.joint_q, s1.joint_qd, s1)
        pipeline.collide(s1, contacts)
        solver.step(s1, s0, model.control(), contacts, 0.005)
        patches = solver.laws.friction_patches
        active = patches.view.record.numpy()["weight"] > 0
        self.assertEqual(np.count_nonzero(active), 1)
        # The anchor lies on the supported edge: within 1e-8 m at a converged solve; the default sweeps of the first
        # step, in its contacts' row order, leave it up to 1.6e-5 m away.
        np.testing.assert_allclose(patches.current.anchor_a.numpy()[active, 0], -0.1, atol=2.0e-5)

    def test_contact_churn_reports_linear_force_but_not_a_wrench(self):
        """Compare the linear export with solved rows under an off-centre load after churn."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverFeatherPGS(model, friction_anchor_beta=0.2, pgs_iterations=64)
        contacts = newton.Contacts(4, 0, requested_attributes=["force"], device=device)
        contacts.rigid_contact_count.assign([4])
        contacts.rigid_contact_shape0.assign([box] * 4)
        contacts.rigid_contact_shape1.assign([ground] * 4)
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 4)
        points = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]], dtype=np.float32)
        contacts.rigid_contact_point0.assign(points + np.array([0, 0, -0.1], dtype=np.float32))
        contacts.rigid_contact_point1.assign(points)
        s0, s1 = model.state(), model.state()
        dt = 0.005
        solver.step(s0, s1, model.control(), contacts, dt)
        points[:, :2] *= 0.8
        contacts.rigid_contact_point0.assign(points + np.array([0, 0, -0.1], dtype=np.float32))
        contacts.rigid_contact_point1.assign(points)
        # The x force and z torque correspond to an off-centre tangential load.
        s1.body_f.assign([[1, 0, 0, 0, 0, 0.05]])
        observables = solver.observables(contacts=contacts, kinds={solver.ObservableKind.CONTACT_F})
        solver.step(s1, s0, model.control(), contacts, dt, observables=observables)
        self.assertGreater(np.count_nonzero(solver.laws.friction_patches.current.source.numpy() >= 0), 0)
        # A free body is a one-node tree: its contacts are rows of the line, at the world's six coordinates.
        count = int(solver.placement.constraint_count.numpy()[0])
        self.assertTrue(np.all(solver.placement.contact_path.numpy()[:4] == 0))
        J = unpacked_rows(solver)[0]
        solved = np.einsum("ij,i->j", J[0, :count], solver.placement.impulses.numpy()[0, :count]) / dt
        self.assertGreater(np.linalg.norm(solved[3:]), 0.01, "fixture must exercise a nonzero contact moment")
        reported = contacts.force.numpy().sum(axis=0)
        np.testing.assert_allclose(reported[:3], solved[:3], atol=1.0e-4)
        # Torque is explicitly unsupported by this export, including on the base
        # branch. Preserve that limitation visibly instead of asserting a wrench.
        np.testing.assert_array_equal(reported[3:], [0, 0, 0])

    def test_shape_translation_retires_anchors_outside_new_geometry(self):
        """Retire the old contact footprint after changing a shape's local transform."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverFeatherPGS(model, friction_anchor_beta=0.2)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, growable_contacts=True)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, model.control(), contacts, 0.005)
        patches = solver.laws.friction_patches
        self.assertGreater(np.count_nonzero(patches.previous.valid.numpy()), 0)

        transforms = model.shape_transform.numpy()
        transforms[box, 0] = 1.0
        model.shape_transform.assign(transforms)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        pipeline.collide(s1, contacts)
        patches.build(model, s1, contacts)
        active = patches.current.valid.numpy() != 0
        self.assertEqual(np.count_nonzero(active), 1)
        np.testing.assert_array_equal(patches.current.source.numpy()[active], [-1])
        local_x = patches.current.anchor_a.numpy()[active, 0]
        self.assertTrue(np.all(local_x >= 0.89), "friction still acts on the removed x=-0.1..0.1 footprint")

    def test_rejected_contact_history_keeps_correct_reset_world(self):
        """Keep world ownership valid when contact order changes and normal gates reject rows."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        template = newton.ModelBuilder()
        template.add_ground_plane()
        body = template.add_body()
        template.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverFeatherPGS(model, friction_anchor_beta=0.2, contact_gap_gate=0.001)
        contacts = newton.CollisionPipeline(model, rigid_contact_max=2, growable_contacts=True).contacts()
        shape_body = model.shape_body.numpy()
        boxes = np.flatnonzero(shape_body >= 0)
        grounds = np.flatnonzero(shape_body < 0)
        contacts.rigid_contact_count.assign([2])
        contacts.rigid_contact_shape0.assign(boxes)
        contacts.rigid_contact_shape1.assign(grounds)
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 2)
        contacts.rigid_contact_point0.zero_()
        contacts.rigid_contact_point1.zero_()
        s0, s1 = model.state(), model.state()
        solver.step(s0, s1, model.control(), contacts, 0.005)
        patches = solver.laws.friction_patches
        self.assertEqual(int(patches.previous.valid.numpy().sum()), 2)

        contacts.rigid_contact_shape0.assign(boxes[::-1].copy())
        contacts.rigid_contact_shape1.assign(grounds[::-1].copy())
        contacts.rigid_contact_point0.assign([[0, 0, 0.002]] * 2)
        # A writer of new contacts advances their generation: the solver reads a frame's records once.
        contacts.contact_generation.assign(contacts.contact_generation.numpy() + 1)
        solver.step(s1, s0, model.control(), contacts, 0.005)
        self.assertTrue((solver.placement.contact_slot.numpy()[:2] == -1).all())
        bodies = patches.current.body_a.numpy()[:2]
        worlds = model.body_world.numpy()[bodies]
        np.testing.assert_array_equal(patches.previous_world.numpy()[:2], worlds)
        solver.reset(s0, wp.array([True, False], dtype=bool, device=device))
        valid = patches.previous.valid.numpy()[:2]
        np.testing.assert_array_equal(valid, (worlds != 0).astype(np.int32))

    def test_anchor_selection_respects_contact_gap_filters(self):
        """Keep filtered extreme points from removing friction from a loaded middle contact."""
        for gate in ("contact_friction_gap_threshold", "contact_gap_gate"):
            with self.subTest(gate=gate), wp.ScopedDevice("cpu"):
                builder = newton.ModelBuilder()
                ground = builder.add_ground_plane()
                body = builder.add_body()
                box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
                model = builder.finalize()
                solver = newton.solvers.SolverFeatherPGS(model, friction_anchor_beta=0.2, **{gate: 0.001})
                contacts = newton.CollisionPipeline(model, rigid_contact_max=3, growable_contacts=True).contacts()
                contacts.rigid_contact_count.assign([3])
                contacts.rigid_contact_shape0.assign([box] * 3)
                contacts.rigid_contact_shape1.assign([ground] * 3)
                contacts.rigid_contact_point0.assign([[-0.08, 0, 0.002], [0, 0, 0], [0.08, 0, 0.002]])
                contacts.rigid_contact_point1.assign([[-0.08, 0, 0], [0, 0, 0], [0.08, 0, 0]])
                contacts.rigid_contact_normal.assign([[0, 0, -1]] * 3)
                solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
                # A free body's contacts are rows of the line.
                rows = solver.placement.row_type.numpy()[0, line_rows(solver, 0)]
                self.assertEqual(np.count_nonzero(rows == ROW_FRICTION), 2)
                np.testing.assert_allclose(solver.laws.friction_patches.view.record.numpy()["weight"][:3], [0, 1, 0])

    def test_shape_updates_refresh_geometry_and_keep_history(self):
        """Refresh broadphase bounds without discarding anchors on unchanged geometry."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device="cpu")
        solver = newton.solvers.SolverFeatherPGS(model, friction_anchor_beta=0.2)
        patches = solver.laws.friction_patches
        radius = patches.body_radius.numpy().copy()
        patches.previous.valid.fill_(1)
        model.shape_collision_radius.assign(model.shape_collision_radius.numpy() * 2)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        np.testing.assert_allclose(patches.body_radius.numpy(), 2 * radius)
        self.assertEqual(np.count_nonzero(patches.previous.valid.numpy()), patches.previous.valid.shape[0])

    def test_patch_resists_twist_and_releases_above_its_limit(self):
        """Resist a static yaw torque with separated anchors, but permit a larger torque to spin."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        for torque in (0.2, 1.0):
            with self.subTest(torque=torque), wp.ScopedDevice(device):
                builder = newton.ModelBuilder()
                builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
                body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
                builder.add_shape_box(
                    body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=125, mu=0.5)
                )
                model = builder.finalize()
                solver = newton.solvers.SolverFeatherPGS(
                    model,
                    friction_anchor_beta=0.2,
                    pgs_iterations=64,
                )
                pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, growable_contacts=True)
                contacts = pipeline.contacts()
                s0, s1 = model.state(), model.state()
                control = model.control()
                for _ in range(100):
                    s0.body_f.assign([[0, 0, 0, 0, 0, torque]])
                    pipeline.collide(s0, contacts)
                    solver.step(s0, s1, control, contacts, 0.005)
                    s0, s1 = s1, s0
                angular_speed = abs(float(s0.body_qd.numpy()[0, 5]))
                self.assertTrue(np.isfinite(s0.body_q.numpy()).all())
                if torque == 0.2:
                    self.assertLess(angular_speed, 0.01)
                    self.assertLess(abs(float(s0.body_q.numpy()[0, 5])), 0.01)
                else:
                    self.assertGreater(angular_speed, 1.0)

    @unittest.skipUnless(wp.is_cuda_available(), "Grouped dynamics on the general route is a CUDA path")
    def test_lazy_publication_precedes_the_release_test(self):
        """Publish the integrated body state before the anchor release test reads it, eager and lazy alike.

        The release test (``_finish_frame``) reads ``state_out``'s body poses
        and twists. Every substep publishes them, with or without lazy
        kinematics. In each arm, the release test's inputs, captured as it
        launches, and the published state must equal forward kinematics of the
        integrated joint state while twisted boxes slip and release their
        anchors. Two arms do not reproduce each other bit for bit on CUDA
        (per-world atomic row reservations order the Gauss-Seidel rows), so no
        arm is compared with another. Basis: on CPU, where the integrated state
        is published directly, the captured inputs equal forward kinematics
        exactly; one float32 ulp at 4 m is 4.8e-7; a stale publication misses by
        at least 1.95e-3 m and 4.8e-2 in twist.
        """
        from newton._src.solvers.feather_pgs import friction_patches  # noqa: PLC0415
        from newton._src.solvers.feather_pgs import solver_feather_pgs as solver_module  # noqa: PLC0415
        from newton.tests.test_feather_pgs_mixed_tree_free_body import DT, _build  # noqa: PLC0415

        model = _build(wp.get_device("cuda:0"), quadruped=True)
        types, children = model.joint_type.numpy(), model.joint_child.numpy()
        starts, q_start = model.articulation_start.numpy(), model.joint_q_start.numpy()
        # One free box per world rests on the ground under a yaw torque its friction cannot hold.
        boxes = [
            int(starts[a])
            for a in range(model.articulation_count)
            if starts[a + 1] - starts[a] == 1 and types[starts[a]] == int(newton.JointType.FREE)
        ]
        self.assertEqual(len(boxes), model.world_count)
        joint_q = model.joint_q.numpy()
        joint_q[q_start[boxes] + 2] = 0.049
        # The boxes' patches hold up to about 0.7 N*m; 1.0 N*m spins them past 1 rad/s within two steps.
        torque = np.zeros((model.body_count, 6), dtype=np.float32)
        torque[children[boxes], 5] = 1.0
        box_bodies = {int(body) for body in children[boxes]}
        shape_body = model.shape_body.numpy()
        launch = wp.launch  # solver_module.wp is the warp module: keep the original before patching it
        released = []

        def release_inputs(kernel, *args, **kwargs):
            """Copy the poses and twists the release test reads, before it runs."""
            if kernel is friction_patches._finish_frame and kwargs["inputs"][2] is not None:
                released.append((kwargs["inputs"][2].numpy().copy(), kwargs["inputs"][3].numpy().copy()))
            return launch(kernel, *args, **kwargs)

        solver = newton.solvers.SolverFeatherPGS(
            model,
            pins=newton.solvers.SolverFeatherPGS.Pins(storage="dense"),
            pgs_iterations=8,
            enable_joint_limits=True,
            update_mass_matrix_interval=2,
            dense_max_constraints=256,
            friction_anchor_beta=0.2,
        )
        self.assertEqual(solver.get_path_selection()["publication"], "cached")
        # Sorted contacts: the narrow phase's output order no longer depends on thread scheduling.
        pipeline = newton.CollisionPipeline(model, growable_contacts=True)
        contacts, control = pipeline.contacts(), model.control()
        states, kinematics = [model.state(), model.state()], model.state()
        states[0].joint_q.assign(joint_q)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        carried = False
        for step in range(16):
            pipeline.collide(states[0], contacts)
            states[0].body_f.assign(torque)
            released.clear()
            with mock.patch.object(solver_module.wp, "launch", release_inputs):
                solver.step(states[0], states[1], control, contacts, DT)
            states.reverse()
            self.assertTrue(released, f"The release test must run at step {step}")
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, kinematics)
            published = (states[0].body_q.numpy(), states[0].body_qd.numpy())
            checked = [*(("release input", inputs) for inputs in released), ("published state", published)]
            for label, (body_q, body_qd) in checked:
                np.testing.assert_allclose(
                    body_q,
                    kinematics.body_q.numpy(),
                    rtol=0.0,
                    atol=2e-5,
                    err_msg=f"{label} body_q, step {step}",
                )
                np.testing.assert_allclose(
                    body_qd,
                    kinematics.body_qd.numpy(),
                    rtol=0.0,
                    atol=1e-4,
                    err_msg=f"{label} body_qd, step {step}",
                )
            carried |= bool(solver.laws.friction_patches.previous.valid.numpy().any())
        self.assertTrue(carried, "Anchors must carry history before they slip")
        spin = states[0].body_qd.numpy()[children[boxes], 5]
        self.assertTrue(np.all(np.abs(spin) > 1.0), "Every twisted box must slip")
        # Slipping boxes release their anchors at the release test.
        count = int(contacts.rigid_contact_count.numpy()[0])
        shapes = (contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count])
        box_contacts = [c for c in range(count) if {int(shape_body[s[c]]) for s in shapes} & box_bodies]
        self.assertTrue(box_contacts)
        stored = box_contacts
        np.testing.assert_array_equal(solver.laws.friction_patches.previous.valid.numpy()[stored], 0)

    def test_planar_patch_reduces_friction_rows(self):
        """Retain a box face's four normals while using only two friction anchors."""
        self._check_planar_patch("cpu")

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA required")
    def test_cuda_planar_patch_reduces_friction_rows(self):
        """Solve the patch layout with the fused CUDA kernels."""
        self._check_planar_patch("cuda:0")

    def _check_planar_patch(self, device):
        with wp.ScopedDevice(device):
            builder = newton.ModelBuilder()
            builder.add_ground_plane()
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
            model = builder.finalize()
            solver = newton.solvers.SolverFeatherPGS(model, friction_anchor_beta=0.2, dense_max_constraints=64)
            pipeline = newton.CollisionPipeline(
                model, rigid_contact_max=64, contact_matching="disabled", growable_contacts=True
            )
            contacts = pipeline.contacts()
            state = model.state()
            pipeline.collide(state, contacts)
            solver.step(state, model.state(), model.control(), contacts, 0.005)
            rows = np.concatenate(
                [
                    solver.placement.row_type.numpy()[0, : solver.placement.constraint_count.numpy()[0]],
                    free_rows(solver.placement, solver.placement.row_type.numpy())[
                        0, : solver.placement.mf_constraint_count.numpy()[0]
                    ],
                ]
            )
            normals = int(np.count_nonzero(rows == ROW_CONTACT))
            friction = int(np.count_nonzero(rows == ROW_FRICTION))
            self.assertEqual(normals, 4)
            self.assertEqual(friction, 2)

    def test_contact_forces_report_per_row_normal_load(self):
        """Report each contact's own normal force so a resting box's contact forces sum to its weight."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        with wp.ScopedDevice(device):
            model, solver, contacts, step = _ground_box(device)
            for _ in range(100):
                step()
            count = int(contacts.rigid_contact_count.numpy()[0])
            forces = contacts.rigid_contact_force.numpy()[:count]
        weight = float(model.body_mass.numpy()[0]) * 9.81
        self.assertGreaterEqual(count, 3)
        self.assertAlmostEqual(float(abs(forces[:, 2].sum())), weight, delta=0.05 * weight)
        self.assertLess(float(np.abs(forces[:, 2]).max()), weight)

    def test_gap_filtered_step_keeps_anchor_history(self):
        """Carry a region's anchors through a step in which the gap filter removes every friction row."""
        device = "cuda:0" if wp.is_cuda_available() else "cpu"
        with wp.ScopedDevice(device):
            _model, solver, _contacts, step = _ground_box(device, contact_friction_gap_threshold=0.001)
            patches = solver.laws.friction_patches
            for _ in range(40):
                step()
            self.assertGreater(int((patches.current.source.numpy() >= 0).sum()), 0)
            solver.options = solver.laws.options = solver.factor.options = solver.placement.options = (
                solver.sweep.options
            ) = dataclasses.replace(solver.options, contact_friction_gap_threshold=-1.0)
            step()
            self.assertEqual(float(patches.view.record.numpy()["weight"].max()), 0.0)
            self.assertGreater(int(patches.previous.valid.numpy().sum()), 0)
            solver.options = solver.laws.options = solver.factor.options = solver.placement.options = (
                solver.sweep.options
            ) = dataclasses.replace(solver.options, contact_friction_gap_threshold=0.001)
            step()
            weights = patches.view.record.numpy()["weight"]
            sources = patches.current.source.numpy()
            self.assertGreater(int(((weights > 0) & (sources >= 0)).sum()), 0)


if __name__ == "__main__":
    unittest.main()
