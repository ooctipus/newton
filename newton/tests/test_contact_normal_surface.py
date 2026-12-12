# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for whose surface the collision declares gives each contact's normal (``Contacts.rigid_contact_normal_surface``):
one test a narrow-phase path that declares it."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.contact_data import (
    NORMAL_SURFACE_BOTH_FLAT,
    NORMAL_SURFACE_BOTH_ROUNDED,
    NORMAL_SURFACE_SHAPE0,
    NORMAL_SURFACE_SHAPE1,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _collide(test, model, **pipeline_args):
    """The pass's contacts: shapes, keys, normals and declared surfaces."""
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", **pipeline_args)
    contacts = pipeline.contacts()
    pipeline.collide(model.state(), contacts)
    n = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(n, 0)
    return {
        name: getattr(contacts, f"rigid_contact_{name}").numpy()[:n]
        for name in ("shape0", "shape1", "key", "normal", "normal_surface")
    }


def _tilted_box(builder, z, angle):
    """A free 0.1 m cube at height ``z``, turned by ``angle`` about the x axis."""
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), angle)))
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    return body


def test_box_edge_on_box_face(test, device):
    """A cube resting on an edge on a cube's top face: the face below gives the normal, whichever path (the SAT axis
    or the convex manifold) and whichever side it is."""
    for sat in (True, False):
        builder = newton.ModelBuilder()
        base = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
        builder.add_shape_box(base, hx=0.2, hy=0.2, hz=0.05)
        _tilted_box(builder, 0.05 + 0.05 * np.sqrt(2.0) - 0.001, 0.25 * np.pi)
        model = builder.finalize(device=device)
        c = _collide(test, model, box_box_sat=sat)
        base_shape = 0
        for shape0, surface in zip(c["shape0"], c["normal_surface"], strict=True):
            expected = NORMAL_SURFACE_SHAPE0 if shape0 == base_shape else NORMAL_SURFACE_SHAPE1
            test.assertEqual(int(surface), int(expected), f"box_box_sat={sat}")


def test_crossed_box_edges(test, device):
    """Two cubes touching on crossed edges (the SAT path): both sides give the normal."""
    builder = newton.ModelBuilder()
    half_diagonal = 0.05 * np.sqrt(2.0)
    lower = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.25 * np.pi))
    )
    builder.add_shape_box(lower, hx=0.05, hy=0.05, hz=0.05)
    upper = builder.add_body(
        xform=wp.transform(
            wp.vec3(0.0, 0.0, 2.0 * half_diagonal - 0.001), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 0.25 * np.pi)
        )
    )
    builder.add_shape_box(upper, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    c = _collide(test, model, box_box_sat=True)
    test.assertTrue(np.all(c["normal_surface"] == NORMAL_SURFACE_BOTH_FLAT), c["normal_surface"])


def test_rounded_sides(test, device):
    """A capsule across a capsule: two rounded sides, the line of their centres. A sphere on the ground plane: the
    plane's surface."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    lower = builder.add_body(
        xform=wp.transform(wp.vec3(2.0, 0.0, 0.1), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 0.5 * np.pi))
    )
    builder.add_shape_capsule(lower, radius=0.05, half_height=0.2)
    upper = builder.add_body(
        xform=wp.transform(wp.vec3(2.0, 0.0, 0.199), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), 0.5 * np.pi))
    )
    builder.add_shape_capsule(upper, radius=0.05, half_height=0.2)
    sphere = builder.add_body(xform=wp.transform(wp.vec3(-2.0, 0.0, 0.049), wp.quat_identity()))
    builder.add_shape_sphere(sphere, radius=0.05)
    model = builder.finalize(device=device)
    c = _collide(test, model)
    shape_body = model.shape_body.numpy()
    seen = set()
    for shape0, shape1, surface in zip(c["shape0"], c["shape1"], c["normal_surface"], strict=True):
        bodies = {int(shape_body[shape0]), int(shape_body[shape1])}
        if bodies == {lower, upper}:
            test.assertEqual(int(surface), int(NORMAL_SURFACE_BOTH_ROUNDED))
            seen.add("capsules")
        elif sphere in bodies:
            plane_side = NORMAL_SURFACE_SHAPE0 if shape_body[shape0] < 0 else NORMAL_SURFACE_SHAPE1
            test.assertEqual(int(surface), int(plane_side))
            seen.add("sphere")
    test.assertEqual(seen, {"capsules", "sphere"})


def _sdf_cube():
    """A 0.1 m cube mesh with a signed distance field."""
    corners = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.05, 0.05)], np.float32)
    faces = [
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
        (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
    ]  # fmt: skip
    mesh = newton.Mesh(corners, np.array(faces, np.int32).flatten())
    mesh.build_sdf(max_resolution=32, narrow_band_range=(-0.02, 0.02), margin=0.01)
    return mesh


def test_sdf_passes(test, device):
    """Two meshes with distance fields, one tilted on the other: each contact's normal is its pass's queried field's
    surface (its key's pass bit: 0 shape 1's field, 1 shape 0's), and both passes write contacts."""
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.01)
    base = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()))
    builder.add_shape_mesh(base, mesh=_sdf_cube(), cfg=cfg)
    top = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.1 - 0.001), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.3))
    )
    builder.add_shape_mesh(top, mesh=_sdf_cube(), cfg=cfg)
    model = builder.finalize(device=device)
    passes = set()
    for reduce in (False, True):
        c = _collide(test, model, reduce_contacts=reduce)
        for key, surface in zip(c["key"], c["normal_surface"], strict=True):
            test.assertEqual(int(key) & 1, 0)
            mode = (int(key) >> 1) & 1
            passes.add(mode)
            test.assertEqual(int(surface), int(NORMAL_SURFACE_SHAPE1 if mode == 0 else NORMAL_SURFACE_SHAPE0))
    test.assertEqual(passes, {0, 1})


class TestContactNormalSurface(unittest.TestCase):
    pass


devices = get_test_devices()
add_function_test(TestContactNormalSurface, "test_box_edge_on_box_face", test_box_edge_on_box_face, devices=devices)
add_function_test(TestContactNormalSurface, "test_crossed_box_edges", test_crossed_box_edges, devices=devices)
add_function_test(TestContactNormalSurface, "test_rounded_sides", test_rounded_sides, devices=devices)
add_function_test(TestContactNormalSurface, "test_sdf_passes", test_sdf_passes, devices=get_cuda_test_devices())


if __name__ == "__main__":
    wp.clear_kernel_cache()
    unittest.main(verbosity=2, failfast=True)
