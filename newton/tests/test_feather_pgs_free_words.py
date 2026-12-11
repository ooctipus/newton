# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A free body is its words (:data:`.factor.walk.free_words`): the rows and the leave they form equal the
float64 walk of the body's tree (:class:`.factor.walk.TreeWalk`) to rounding, at the poses its predict took, with
armature on its free joint and coordinates along a turned anchor."""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.feather_pgs.free_laws import free_leave, free_row, free_words
from newton.solvers import SolverFeatherPGS
from newton.tests.unittest_utils import add_function_test, get_test_devices

BODIES = 6
ROWS = 8


@wp.kernel
def _rows(
    words: wp.array[free_words],
    arts: wp.array[int],
    d: wp.array2d[wp.vec3],
    at: wp.array2d[wp.vec3],
    u: wp.array2d[wp.spatial_vector],
    z: wp.array2d[wp.spatial_vector],
    j: wp.array2d[wp.spatial_vector],
    leave: wp.array2d[wp.spatial_vector],
    origin: wp.array[wp.vec3],
):
    b, r = wp.tid()
    w = words[arts[b]]
    lever = at[b, r] - origin[arts[b]]
    jl, ja, zl, za = free_row(w, d[b, r], lever, int(r == ROWS - 1))
    z[b, r] = wp.spatial_vector(zl, za)
    j[b, r] = wp.spatial_vector(jl, ja)
    leave[b, r] = free_leave(w, u[b, r])


def _rotate(q, v):
    """``v`` rotated by the quaternion ``q`` (x, y, z, w)."""
    u, w = np.asarray(q[:3], dtype=np.float64), float(q[3])
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _scene(device):
    """Free boxes of uneven inertia at random poses and twists; armature on two bodies' joints (uneven by axis), and
    two bodies' joints anchored on turned frames."""
    rng = np.random.default_rng(7)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    for b in range(BODIES):
        axis = rng.normal(size=3)
        rotation = wp.quat_from_axis_angle(wp.vec3(*(axis / np.linalg.norm(axis))), float(rng.uniform(0.0, 3.0)))
        body = builder.add_link(xform=wp.transform(wp.vec3(2.0 * b, 0.0, 3.0), rotation))
        builder.add_shape_box(body, hx=0.1 + 0.1 * b, hy=0.2, hz=0.05 + 0.03 * b)
        anchor = wp.transform_identity()
        if b % 3 == 1:
            turn = rng.normal(size=3)
            anchor = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(*(turn / np.linalg.norm(turn))), 0.7))
        joint = builder.add_joint_free(body, parent_xform=anchor)
        builder.add_articulation([joint])
        if b % 2 == 0:
            start = builder.joint_qd_start[joint]
            for k in range(6):
                builder.joint_armature[start + k] = 0.01 * (k + 1) * (b + 1)
    model = builder.finalize(device=device)
    state = model.state()
    state.joint_qd.assign(rng.normal(size=model.joint_dof_count).astype(np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state


def test_words_meet_the_walk(test: unittest.TestCase, device):
    """Each free body's rows ``z = L^-1 S^T J^T`` (and their diagonals) and its leave ``L^-T u`` from the words its
    predict wrote equal the float64 walk's at the step's poses, within 1e-5 relative."""
    model, state_in = _scene(device)
    solver = SolverFeatherPGS(model)
    state_out = model.state()
    joint_q = state_in.joint_q.numpy().astype(np.float64)
    solver.step(state_in, state_out, model.control(), None, 1.0 / 240.0)
    walk = solver.factor.walk_view()
    arts = np.arange(BODIES, dtype=np.int32)
    test.assertTrue(np.all(walk.cls.numpy()[arts] == walk.free))
    rng = np.random.default_rng(11)
    d = rng.normal(size=(BODIES, ROWS, 3))
    d /= np.linalg.norm(d, axis=2, keepdims=True)
    pose = state_in.body_q.numpy().astype(np.float64)
    com = np.array([pose[b, :3] + _rotate(pose[b, 3:], model.body_com.numpy()[b]) for b in range(BODIES)])
    at = com[:, None, :] + rng.uniform(-0.3, 0.3, size=(BODIES, ROWS, 3))
    u = rng.normal(size=(BODIES, ROWS, 6))
    shape = (BODIES, ROWS)
    out = [wp.zeros(shape, dtype=wp.spatial_vector, device=device) for _ in range(3)]
    wp.launch(
        _rows,
        dim=shape,
        inputs=[
            walk.words,
            wp.array(arts, dtype=int, device=device),
            wp.array(d, dtype=wp.vec3, device=device),
            wp.array(at, dtype=wp.vec3, device=device),
            wp.array(u, dtype=wp.spatial_vector, device=device),
            *out,
            walk.origin,
        ],
        device=device,
    )
    z, _j, leave = (array.numpy().astype(np.float64) for array in out)
    for b in range(BODIES):
        tree = solver.factor.walk(joint_q, int(arts[b]))
        lever = np.cross(at[b] - com[b], d[b])
        wrench = np.concatenate((d[b], lever), axis=1).T
        wrench[:, ROWS - 1] = np.concatenate((np.zeros(3), d[b, ROWS - 1]))
        z_ref, _ = tree.up(body=np.zeros(ROWS, dtype=int), wrench=wrench)
        scale = np.abs(z_ref).max(axis=0)
        np.testing.assert_allclose(z[b].T / scale, z_ref / scale, atol=1e-5, err_msg=f"body {b}: rows")
        np.testing.assert_allclose(
            (z[b] ** 2).sum(axis=1), (z_ref**2).sum(axis=0), rtol=1e-5, err_msg=f"body {b}: diagonals"
        )
        leave_ref, _ = tree.down(u[b].T)
        np.testing.assert_allclose(
            leave[b].T / np.abs(leave_ref).max(axis=0),
            leave_ref / np.abs(leave_ref).max(axis=0),
            atol=1e-5,
            err_msg=f"body {b}: leave",
        )


def _twins(device):
    """Free boxes of uneven inertia at random poses and twists (armature uneven by axis on some, turned anchors on
    some), each twice: alone (the free class, :class:`.free_bodies.FreeBodies`) and with a massless body on a hinge of
    its own (a tree of two bodies, the held tree's walk; the hinge's armature carries it alone), the same body to the
    integrate."""
    rng = np.random.default_rng(3)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    for b in range(BODIES):
        axis = rng.normal(size=3)
        rotation = wp.quat_from_axis_angle(wp.vec3(*(axis / np.linalg.norm(axis))), float(rng.uniform(0.0, 3.0)))
        turn = rng.normal(size=3)
        anchor = wp.transform_identity()
        if b % 3 == 1:
            anchor = wp.transform(wp.vec3(0.0), wp.quat_from_axis_angle(wp.vec3(*(turn / np.linalg.norm(turn))), 0.7))
        for twin in range(2):
            body = builder.add_link(xform=wp.transform(wp.vec3(2.0 * b, 3.0 * twin, 3.0), rotation))
            builder.add_shape_box(body, hx=0.1 + 0.1 * b, hy=0.2, hz=0.05 + 0.03 * b)
            joints = [builder.add_joint_free(body, parent_xform=anchor)]
            if twin:
                rider = builder.add_link(xform=wp.transform(wp.vec3(2.0 * b, 3.0, 3.2), rotation))
                joints.append(
                    builder.add_joint_revolute(
                        body, rider, parent_xform=wp.transform((0.0, 0.0, 0.2), wp.quat_identity()), armature=1.0
                    )
                )
            builder.add_articulation(joints)
            if b % 2 == 0:
                start = builder.joint_qd_start[joints[0]]
                for k in range(6):
                    builder.joint_armature[start + k] = 0.01 * (k + 1) * (b + 1)
    model = builder.finalize(device=device)
    state = model.state()
    qd = rng.normal(size=(BODIES, 6)).astype(np.float32)
    values = state.joint_qd.numpy()
    starts = model.joint_qd_start.numpy()
    roots = model.articulation_start.numpy()[:-1]
    for b in range(BODIES):
        for twin in range(2):
            values[starts[roots[2 * b + twin]] : starts[roots[2 * b + twin]] + 6] = qd[b]
    state.joint_qd.assign(values)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state


def test_integrate_meets_the_tree(test: unittest.TestCase, device):
    """The free class's integrate on the words (:mod:`.free_bodies`) follows the held tree's step of the same body
    (its twin, a massless body welded to it) over 200 substeps without contacts within 1e-5 relative in the
    coordinates, the velocities and the published poses and twists: tumbling boxes, gravity, a body force and torque,
    the spin's damping, armature uneven by axis, turned anchors."""
    model, state = _twins(device)
    solver = SolverFeatherPGS(model)
    groups = solver.factor.held.record("factor")["held_tree"]["groups"]
    test.assertIn("free", [group["operator"] for group in groups])
    roots = model.articulation_start.numpy()[:-1]
    q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    bodies = model.joint_child.numpy()[roots]
    wrench = np.zeros((model.body_count, 6), dtype=np.float32)
    wrench[bodies[2:4]] = (0.5, -0.2, 0.3, 0.02, 0.01, -0.03)
    wrench[bodies[8:10]] = (-0.1, 0.4, 0.0, 0.0, -0.02, 0.01)
    a, b = state, model.state()
    worst = np.zeros(4)
    q0, pose0 = state.joint_q.numpy().astype(np.float64), state.body_q.numpy().astype(np.float64)
    start = {
        0: [q0[q_start[roots[2 * k + 1]] :][:3] - q0[q_start[roots[2 * k]] :][:3] for k in range(BODIES)],
        2: [pose0[bodies[2 * k + 1], :3] - pose0[bodies[2 * k], :3] for k in range(BODIES)],
    }
    for _ in range(200):
        a.body_f.assign(wrench)
        solver.step(a, b, model.control(), None, 1.0 / 240.0)
        a, b = b, a
        q, qd = a.joint_q.numpy().astype(np.float64), a.joint_qd.numpy().astype(np.float64)
        pose, twist = a.body_q.numpy().astype(np.float64), a.body_qd.numpy().astype(np.float64)
        for k in range(BODIES):
            one, two = 2 * k, 2 * k + 1
            pairs = (
                (q[q_start[roots[one]] :][:7], q[q_start[roots[two]] :][:7]),
                (qd[qd_start[roots[one]] :][:6], qd[qd_start[roots[two]] :][:6]),
                (pose[bodies[one]], pose[bodies[two]]),
                (twist[bodies[one]], twist[bodies[two]]),
            )
            for i, (x, y) in enumerate(pairs):
                other = y.copy()
                if i == 0 or i == 2:
                    # The twins stand apart by their start's offset (their positions' first three words).
                    other[:3] -= start[i][k]
                worst[i] = max(worst[i], float(np.max(np.abs(x - other)) / max(np.abs(other).max(), 1e-6)))
    test.assertLess(worst.max(), 1e-5, f"q, qd, body_q, body_qd relative: {worst}")


def _composite(device, welded: bool):
    """A tumbling box with a second box welded beside it (``welded``: a free root and a weld, one free body of two
    bodies) or the same two boxes as one body's shapes, under gravity, at a pose and twist about its centre of mass."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, -0.5, 0.8)), 0.9)
    root = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 3.0), rotation))
    builder.add_shape_box(root, hx=0.1, hy=0.15, hz=0.05)
    beside = wp.transform(wp.vec3(0.3, 0.05, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.4))
    joints = [builder.add_joint_free(root)]
    if welded:
        other = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 3.0), rotation) * beside)
        builder.add_shape_box(other, hx=0.2, hy=0.05, hz=0.1)
        joints.append(builder.add_joint_fixed(root, other, parent_xform=beside))
    else:
        builder.add_shape_box(root, xform=beside, hx=0.2, hy=0.05, hz=0.1)
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    state = model.state()
    # The same motion: the centre of mass's velocity and the spin; the root's public velocity is its own centre's.
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    pose, com, mass = state.body_q.numpy(), model.body_com.numpy(), model.body_mass.numpy()
    centres = np.array([pose[k, :3] + _rotate(pose[k, 3:], com[k]) for k in range(model.body_count)])
    centre = (mass[:, None] * centres).sum(axis=0) / mass.sum()
    spin = np.array([1.3, -2.1, 0.7])
    velocity = np.array([0.4, 0.2, 1.0]) + np.cross(spin, centres[0] - centre)
    qd = state.joint_qd.numpy()
    qd[:6] = (*velocity, *spin)
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return model, state


def test_composite_is_one_body(test: unittest.TestCase, device):
    """A welded composite is the free class's one rigid body (one definition of a free body): it moves as the same
    two boxes as one body's shapes, its root's pose to 1e-5 relative over 200 substeps of tumbling under gravity."""
    traces = []
    for welded in (True, False):
        model, a = _composite(device, welded)
        solver = SolverFeatherPGS(model)
        groups = solver.factor.held.record("factor")["held_tree"]["groups"]
        test.assertEqual([group["operator"] for group in groups], ["free"])
        b = model.state()
        trace = []
        for _ in range(200):
            solver.step(a, b, model.control(), None, 1.0 / 240.0)
            a, b = b, a
            trace.append(a.body_q.numpy()[0].astype(np.float64))
        traces.append(np.array(trace))
    scale = np.abs(traces[1]).max()
    test.assertLess(float(np.abs(traces[0] - traces[1]).max() / scale), 1e-5)


def test_composite_rests(test: unittest.TestCase, device):
    """A welded composite on the ground answers its contacts on every body as one body (its words the composite's):
    it comes to rest on the ground, its welded box level with its root."""
    builder = newton.ModelBuilder()
    root = builder.add_link(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_box(root, hx=0.1, hy=0.1, hz=0.1)
    child = builder.add_link(xform=wp.transform((0.25, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_box(child, hx=0.1, hy=0.1, hz=0.1)
    joints = [builder.add_joint_free(root)]
    joints.append(builder.add_joint_fixed(root, child, parent_xform=wp.transform((0.25, 0.0, 0.0), wp.quat_identity())))
    builder.add_articulation(joints)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    solver = SolverFeatherPGS(model)
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    for _ in range(240):
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, model.control(), contacts, 1.0 / 240.0)
        s0, s1 = s1, s0
    q = s0.body_q.numpy()
    test.assertTrue(np.isfinite(q).all())
    np.testing.assert_allclose(q[:, 2], 0.1, atol=2.0e-3)
    test.assertLess(float(np.abs(s0.body_qd.numpy()).max()), 2.0e-2)


class TestFeatherPGSFreeWords(unittest.TestCase):
    pass


add_function_test(
    TestFeatherPGSFreeWords, "test_composite_is_one_body", test_composite_is_one_body, devices=get_test_devices()
)
add_function_test(TestFeatherPGSFreeWords, "test_composite_rests", test_composite_rests, devices=get_test_devices())


add_function_test(
    TestFeatherPGSFreeWords, "test_integrate_meets_the_tree", test_integrate_meets_the_tree, devices=get_test_devices()
)
add_function_test(
    TestFeatherPGSFreeWords, "test_words_meet_the_walk", test_words_meet_the_walk, devices=get_test_devices()
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
