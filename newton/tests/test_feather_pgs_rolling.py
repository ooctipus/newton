# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for a held contact on a rolling body: where the collision declares a contact touches
(``Contacts.rigid_contact_point_share``), a cylinder's or cone's curved side held as its axis point plus a radius,
FeatherPGS rolling bodies that keep their energy while a collision pass's contacts are held over its substeps, and a
held contact's normal moved with the surface that gives it (``Contacts.rigid_contact_normal_surface``)."""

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
from newton._src.solvers.feather_pgs.contact_laws import contact_bodies
from newton._src.solvers.feather_pgs.friction_patches import (
    _from_octahedral,
    _held_normal,
    _held_word,
    _octahedral,
    _PatchContacts,
)
from newton.solvers import SolverFeatherPGS

_DT, _SUBSTEPS = 0.01, 8
_R, _HALF, _MASS = 0.008, 0.02, 0.019


def _lying(builder, mass=_MASS, z=_R, x=0.0, inertia=None):
    """A body with its local z axis along the world y axis (a lying cylinder or capsule), its centre at height z."""
    q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi)
    if inertia is None:
        inertia = np.diag([mass * (3 * _R * _R + 4 * _HALF * _HALF) / 12] * 2 + [0.5 * mass * _R * _R])
    return builder.add_body(
        xform=wp.transform(wp.vec3(x, 0.0, z), q), mass=mass, inertia=wp.mat33(*np.ravel(inertia)), lock_inertia=True
    )


def _contacts(model, device):
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state = model.state()
    pipeline.collide(state, contacts)
    n = int(contacts.rigid_contact_count.numpy()[0])
    return {
        name: getattr(contacts, f"rigid_contact_{name}").numpy()[:n]
        for name in ("shape0", "shape1", "point0", "point1", "normal", "margin0", "margin1", "point_share")
    }


@wp.func
def _centre(q: wp.array[wp.transform], body: int):
    if body < 0:
        return wp.vec3(0.0)
    return wp.transform_get_translation(q[body])


@wp.kernel
def _held_normals(
    poses: wp.array2d[wp.transform],
    inputs: _PatchContacts,
    normals: wp.array[wp.vec3],
    held: wp.array2d[wp.vec3],
):
    """Each contact's normal built at ``poses[0]`` (:func:`_held_word`) and held over ``poses[1:]`` in turn
    (:func:`_held_normal`), its record and word carried from one to the next; the witnesses at their bodies' origins."""
    c = wp.tid()
    a, b = contact_bodies(inputs.shape0[c], inputs.shape1[c], inputs.shape_body)
    record = normals[c]
    word = _held_word(inputs.normal_surface[c], a, b, poses[0], record)
    for k in range(1, poses.shape[0]):
        q = poses[k]
        if ((word >> 1) & 3) != 0:
            record, word = _held_normal(q, word, _centre(q, a) - _centre(q, b), a, b, record, inputs.row_turn_cosine)
        held[k - 1, c] = record


def _held(surfaces, shapes, normals, poses, row_turn):
    """Each contact's ``normals``, built at the poses ``poses[0]``, held over the poses ``poses[1:]`` under the bound
    ``row_turn`` [rad] (shape i on body i, shape 2 static, shape 3 on body 2)."""
    inputs = _PatchContacts()
    inputs.shape0 = wp.array([s[0] for s in shapes], dtype=int)
    inputs.shape1 = wp.array([s[1] for s in shapes], dtype=int)
    inputs.shape_body = wp.array([0, 1, -1, 2], dtype=int)
    inputs.normal_surface = wp.array(surfaces, dtype=wp.int32)
    inputs.row_turn_cosine = float(np.cos(row_turn))
    held = wp.zeros((len(poses) - 1, len(surfaces)), dtype=wp.vec3)
    wp.launch(
        _held_normals,
        len(surfaces),
        inputs=[wp.array(poses, dtype=wp.transform), inputs, wp.array(normals, dtype=wp.vec3), held],
    )
    return held.numpy()


@wp.kernel
def _octahedral_round_trip(normals: wp.array[wp.vec3], decoded: wp.array[wp.vec3]):
    c = wp.tid()
    decoded[c] = wp.normalize(_from_octahedral(_octahedral(normals[c])))


def _roll(model, body, radius, v, steps, inertia_axis, device):
    """Roll ``body`` at ``v`` along +x (spinning about +y, rolling without slip) under a collision pass a 10 ms step and
    8 substeps; return its kinetic energy [J] at the start and after each step."""
    state_0, state_1, control = model.state(), model.state(), model.control()
    qd = np.zeros((model.body_count, 6), dtype=np.float32)
    qd[body, 0] = v
    qd[body, 4] = v / radius
    state_0.body_qd.assign(qd)
    joint_qd = np.zeros(model.joint_dof_count, dtype=np.float32)
    joint_qd[0:6] = qd[body]
    state_0.joint_qd.assign(joint_qd)
    solver = SolverFeatherPGS(model, pgs_iterations=16)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    mass = float(model.body_mass.numpy()[body])

    def energy(state):
        w = state.body_qd.numpy()[body]
        return 0.5 * mass * float(w[:3] @ w[:3]) + 0.5 * inertia_axis * float(w[3:] @ w[3:])

    energies = [energy(state_0)]
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        for _ in range(_SUBSTEPS):
            solver.step(state_0, state_1, control, contacts, _DT / _SUBSTEPS)
            state_0, state_1 = state_1, state_0
        energies.append(energy(state_0))
    return np.array(energies)


class TestFeatherPGSRolling(unittest.TestCase):
    def _declared(self, device):
        # A sphere and a lying cylinder on the ground, a sphere on a box, two touching spheres, a box on a box, a
        # standing cylinder: the share and the held points the collision writes.
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        sphere = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, _R), wp.quat_identity()), mass=_MASS)
        builder.add_shape_sphere(sphere, radius=_R)
        cylinder = _lying(builder, x=1.0)
        builder.add_shape_cylinder(cylinder, radius=_R, half_height=_HALF)
        standing = builder.add_body(xform=wp.transform(wp.vec3(2.0, 0.0, _HALF), wp.quat_identity()), mass=_MASS)
        builder.add_shape_cylinder(standing, radius=_R, half_height=_HALF)
        model = builder.finalize(device=device)
        c = _contacts(model, device)
        shape_body = model.shape_body.numpy()
        for i in range(len(c["shape0"])):
            if int(shape_body[c["shape0"][i]]) >= 0 and int(shape_body[c["shape1"][i]]) >= 0:
                continue  # only the bodies' contacts with the ground
            side = 1 if int(shape_body[c["shape0"][i]]) < 0 else 0  # the body's side; the ground is the other
            body = int(shape_body[c["shape1" if side else "shape0"][i]])
            margin = float(c["margin1" if side else "margin0"][i])
            point = c["point1" if side else "point0"][i]
            share = float(c["point_share"][i])
            if body == sphere:
                # A sphere touches at its own point, held at its centre with its radius.
                self.assertEqual(share, float(side))
                np.testing.assert_allclose(point, 0.0, atol=1e-6)
                self.assertAlmostEqual(margin, _R, delta=1e-6)
            elif body == cylinder and margin > 0.0:
                # A lying cylinder's side: held at its axis point with its radius, touching at its own point.
                self.assertEqual(share, float(side))
                self.assertAlmostEqual(float(np.hypot(point[0], point[1])), 0.0, delta=1e-6)
                self.assertAlmostEqual(margin, _R, delta=1e-6)
            elif body == standing:
                # A standing cylinder's cap face: its rim points keep no radius and the midpoint.
                self.assertEqual(margin, 0.0)
                self.assertEqual(share, 0.5)

    def test_held_normal_moves_with_its_surface_cpu(self):
        # Since the build, body 0 turns 0.2 rad about x, then 0.21; body 1 0.1 rad about y and moves 0.01 m along x;
        # body 2 turns 0.03 rad about x, then 0.06; shape 2 is static. Under the held rows' bound of 0.05 rad, a
        # normal holds whole while the body whose surface gives it turns within the bound since the build, and once
        # past it follows that surface for the rest of the hold; it holds against a static surface and for two flat
        # sides (no surface alone gives it), and lies along its centres' line for two rounded sides, in either
        # orientation.
        with wp.ScopedDevice("cpu"):
            x, y = wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0)
            turn_0 = [wp.quat_from_axis_angle(x, 0.2), wp.quat_from_axis_angle(x, 0.21)]
            turn_1 = wp.quat_from_axis_angle(y, 0.1)
            turn_2 = [wp.quat_from_axis_angle(x, 0.03), wp.quat_from_axis_angle(x, 0.06)]
            poses = [
                [
                    wp.transform_identity(),
                    wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
                    wp.transform_identity(),
                ]
            ] + [
                [
                    wp.transform(wp.vec3(0.0), turn_0[k]),
                    wp.transform(wp.vec3(0.01, 0.0, 0.1), turn_1),
                    wp.transform(wp.vec3(0.0), turn_2[k]),
                ]
                for k in range(2)
            ]
            n = wp.vec3(0.0, 0.0, 1.0)
            line = wp.vec3(0.01, 0.0, 0.1)
            cases = [
                (NORMAL_SURFACE_SHAPE0, (0, 1), n, [wp.quat_rotate(t, n) for t in turn_0]),
                (NORMAL_SURFACE_SHAPE1, (0, 1), -n, [-wp.quat_rotate(turn_1, n)] * 2),
                (NORMAL_SURFACE_SHAPE0, (3, 1), n, [n, wp.quat_rotate(turn_2[1], n)]),
                (NORMAL_SURFACE_SHAPE1, (0, 3), -n, [-n, -wp.quat_rotate(turn_2[1], n)]),
                (NORMAL_SURFACE_SHAPE0, (2, 1), n, [n, n]),
                (NORMAL_SURFACE_SHAPE1, (2, 1), n, [wp.quat_rotate(turn_1, n)] * 2),
                (NORMAL_SURFACE_BOTH_FLAT, (0, 1), n, [n, n]),
                (NORMAL_SURFACE_BOTH_FLAT, (0, 2), n, [n, n]),
                (NORMAL_SURFACE_BOTH_ROUNDED, (0, 1), n, [line, line]),
                (NORMAL_SURFACE_BOTH_ROUNDED, (0, 1), -n, [-line, -line]),
            ]
            held = _held([c[0] for c in cases], [c[1] for c in cases], [c[2] for c in cases], poses, 0.05)
            for k in range(2):
                for (surface, shapes, _normal, directions), got in zip(cases, held[k], strict=True):
                    expected = np.array(directions[k]) / np.linalg.norm(directions[k])
                    # The body-frame normal is stored to 13-bit octahedral coordinates: axes exactly.
                    np.testing.assert_allclose(
                        got, expected, atol=1e-6, err_msg=f"surface {surface} shapes {shapes} pose {k + 1}"
                    )

    def test_octahedral_normal_round_trip_cpu(self):
        # A held normal's body-frame direction keeps the axes exactly and any unit vector within 1e-3 rad.
        rng = np.random.default_rng(0)
        normals = rng.normal(size=(4096, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        axes = np.concatenate((np.eye(3), -np.eye(3)))
        normals = np.concatenate((axes, normals))
        with wp.ScopedDevice("cpu"):
            decoded = wp.zeros(len(normals), dtype=wp.vec3)
            wp.launch(_octahedral_round_trip, len(normals), inputs=[wp.array(normals, dtype=wp.vec3), decoded])
            decoded = decoded.numpy()
        np.testing.assert_array_equal(decoded[: len(axes)], axes)
        angle = np.arccos(np.clip(np.sum(decoded * normals, axis=1), -1.0, 1.0))
        self.assertLess(angle.max(), 1.0e-3)

    def test_declared_share_and_curved_sides_cpu(self):
        self._declared(wp.get_device("cpu"))

    def test_shares_between_two_sides_cpu(self):
        # Two touching spheres of radii r and 3r meet at r / 4r of the way; a sphere on a box touches at the sphere's
        # point; a box on a box keeps the midpoint.
        builder = newton.ModelBuilder()
        small = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()), mass=1.0)
        builder.add_shape_sphere(small, radius=0.01)
        big = builder.add_body(xform=wp.transform(wp.vec3(0.0399, 0.0, 0.0), wp.quat_identity()), mass=1.0)
        builder.add_shape_sphere(big, radius=0.03)
        ball = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.0499), wp.quat_identity()), mass=1.0)
        builder.add_shape_sphere(ball, radius=0.01)
        slab = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()), mass=1.0)
        builder.add_shape_box(slab, hx=0.1, hy=0.1, hz=0.04)
        top = builder.add_body(xform=wp.transform(wp.vec3(2.0, 0.0, 0.0399), wp.quat_identity()), mass=1.0)
        builder.add_shape_box(top, hx=0.02, hy=0.02, hz=0.02)
        bottom = builder.add_body(xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()), mass=1.0)
        builder.add_shape_box(bottom, hx=0.1, hy=0.1, hz=0.02)
        model = builder.finalize(device="cpu")
        c = _contacts(model, "cpu")
        shape_body = model.shape_body.numpy()
        seen = set()
        for i in range(len(c["shape0"])):
            pair = {int(shape_body[c["shape0"][i]]), int(shape_body[c["shape1"][i]])}
            share = float(c["point_share"][i])
            body0 = int(shape_body[c["shape0"][i]])
            if pair == {small, big}:
                expected = 0.25 if body0 == small else 0.75
                self.assertAlmostEqual(share, expected, delta=1e-6)
                seen.add("spheres")
            elif pair == {ball, slab}:
                self.assertEqual(share, 0.0 if body0 == ball else 1.0)
                seen.add("ball on box")
            elif pair == {top, bottom}:
                self.assertEqual(share, 0.5)
                seen.add("box on box")
        self.assertEqual(seen, {"spheres", "ball on box", "box on box"})

    def _keeps_energy(self, shape, device):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        if shape == "sphere":
            inertia = 0.4 * _MASS * _R * _R
            body = builder.add_body(
                xform=wp.transform(wp.vec3(0.0, 0.0, _R), wp.quat_identity()),
                mass=_MASS,
                inertia=wp.mat33(*np.ravel(np.eye(3) * inertia)),
                lock_inertia=True,
            )
            builder.add_shape_sphere(body, radius=_R)
        else:
            inertia = 0.5 * _MASS * _R * _R
            body = _lying(builder)
            if shape == "capsule":
                builder.add_shape_capsule(body, radius=_R, half_height=_HALF)
            else:
                builder.add_shape_cylinder(body, radius=_R, half_height=_HALF)
        model = builder.finalize(device=device)
        energies = _roll(model, body, _R, 0.06, 50, inertia, device)
        # Rolling without slip on flat ground keeps its kinetic energy; main's midpoint row point pumped it 5-14x in
        # these 0.5 s.
        np.testing.assert_allclose(energies, energies[0], rtol=2e-3, err_msg=shape)

    def test_rolling_sphere_keeps_its_energy_cpu(self):
        self._keeps_energy("sphere", wp.get_device("cpu"))

    def test_rolling_capsule_keeps_its_energy_cpu(self):
        self._keeps_energy("capsule", wp.get_device("cpu"))

    def test_rolling_cylinder_keeps_its_energy_cpu(self):
        self._keeps_energy("cylinder", wp.get_device("cpu"))

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA")
    def test_rolling_cylinder_keeps_its_energy_cuda(self):
        self._keeps_energy("cylinder", wp.get_device("cuda:0"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
