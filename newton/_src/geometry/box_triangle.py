# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Closed-form box-vs-triangle contacts for one-sided mesh triangles.

A separating-axis test over the triangle's front normal and both directions of the three box face normals and the
nine edge-cross axes picks the axis of least penetration, pointing from the triangle toward the box. Face axes clip the
incident polygon against the reference polygon's side planes and keep every clipped vertex within the contact
threshold; edge axes keep the closest points of the two edges. This replaces GJK/MPR plus manifold construction for
boxes, including convex meshes whose vertices are the eight corners of a centered box.
"""

from __future__ import annotations

from typing import Any

import warp as wp

from .contact_data import ContactData
from .support_function import closest_point_on_triangle

_poly = wp.types.matrix(shape=(8, 3), dtype=wp.float32)
"""Up to eight polygon vertices: a quad or triangle clipped by at most four planes."""

_FACE_BIAS = 1.0e-3
"""Relative penetration slack in favor of face axes, which give stable multi-point manifolds."""


@wp.func
def convex_mesh_box_half_extents(mesh_id: wp.uint64, scale: wp.vec3) -> wp.vec3:
    """Half extents of a convex mesh whose eight vertices are the corners of a box centered on its origin.

    Returns zero when the mesh is not such a box.
    """
    mesh = wp.mesh_get(mesh_id)
    if mesh.points.shape[0] != 8:
        return wp.vec3(0.0)
    half = wp.vec3(0.0)
    for i in range(8):
        p = wp.cw_mul(mesh.points[i], scale)
        half = wp.max(half, wp.vec3(wp.abs(p[0]), wp.abs(p[1]), wp.abs(p[2])))
    tolerance = 1.0e-5 * (half[0] + half[1] + half[2])
    for i in range(8):
        p = wp.cw_mul(mesh.points[i], scale)
        for k in range(3):
            if wp.abs(wp.abs(p[k]) - half[k]) > tolerance:
                return wp.vec3(0.0)
    return half


@wp.func
def _clip(poly: _poly, count: int, normal: wp.vec3, offset: float):
    """Keep the part of a convex polygon with ``dot(normal, x) <= offset`` (Sutherland-Hodgman)."""
    out = _poly()
    out_count = int(0)
    if count == 0:
        return out, out_count
    prev = poly[count - 1]
    prev_d = wp.dot(normal, prev) - offset
    for i in range(count):
        cur = poly[i]
        cur_d = wp.dot(normal, cur) - offset
        if prev_d <= 0.0:
            if out_count < 8:
                out[out_count] = prev
                out_count += 1
        if (prev_d <= 0.0) != (cur_d <= 0.0):
            t = prev_d / (prev_d - cur_d)
            if out_count < 8:
                out[out_count] = prev + t * (cur - prev)
                out_count += 1
        prev = cur
        prev_d = cur_d
    return out, out_count


@wp.func
def _segment_closest_points(p0: wp.vec3, p1: wp.vec3, q0: wp.vec3, q1: wp.vec3):
    """Closest points of segments ``p0 p1`` and ``q0 q1``."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    s = float(0.0)
    t = float(0.0)
    c = wp.dot(d1, r)
    b = wp.dot(d1, d2)
    denom = a * e - b * b
    if denom > 1.0e-12 * a * e:
        s = wp.clamp((b * f - c * e) / denom, 0.0, 1.0)
    t = (b * s + f) / wp.max(e, 1.0e-20)
    if t < 0.0:
        t = 0.0
        s = wp.clamp(-c / wp.max(a, 1.0e-20), 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = wp.clamp((b - c) / wp.max(a, 1.0e-20), 0.0, 1.0)
    return p0 + s * d1, q0 + t * d2


@wp.func
def _axis_penetration(axis: wp.vec3, half: wp.vec3, t0: wp.vec3, t1: wp.vec3, t2: wp.vec3) -> float:
    """Penetration along ``axis`` (pointing from the triangle toward the box at the origin)."""
    radius = half[0] * wp.abs(axis[0]) + half[1] * wp.abs(axis[1]) + half[2] * wp.abs(axis[2])
    top = wp.max(wp.dot(axis, t0), wp.max(wp.dot(axis, t1), wp.dot(axis, t2)))
    return top + radius


def create_collide_box_triangle(writer_func):
    """Create the box-triangle contact function that writes through ``writer_func``."""

    @wp.func
    def collide_box_triangle(
        box_position: wp.vec3,
        box_rotation: wp.quat,
        half: wp.vec3,
        v0: wp.vec3,
        v1: wp.vec3,
        v2: wp.vec3,
        threshold: float,
        template: ContactData,
        writer_data: Any,
    ) -> int:
        """Write the contacts of a box and a front-facing triangle (normal from triangle to box). Returns their count."""
        t0 = wp.quat_rotate_inv(box_rotation, v0 - box_position)
        t1 = wp.quat_rotate_inv(box_rotation, v1 - box_position)
        t2 = wp.quat_rotate_inv(box_rotation, v2 - box_position)
        face = wp.cross(t1 - t0, t2 - t0)
        face_length = wp.length(face)
        if face_length < 1.0e-12:
            return 0
        normal = face / face_length

        # Least penetration over all axes, each oriented toward the triangle's front side.
        best_axis = normal
        best_kind = int(0)  # 0 triangle face, 1..3 box face, 4.. edge pair
        best_pen = _axis_penetration(normal, half, t0, t1, t2)
        # Like GJK/MPR on the flat triangle, other axes may push either way; only the face normal is one-sided.
        for k in range(3):
            for side in range(2):
                axis = wp.vec3(0.0)
                axis[k] = wp.where(side == 0, 1.0, -1.0)
                pen = _axis_penetration(axis, half, t0, t1, t2)
                if pen < best_pen - _FACE_BIAS * wp.abs(best_pen):
                    best_pen = pen
                    best_axis = axis
                    best_kind = 1 + k
        edges = wp.matrix_from_rows(t1 - t0, t2 - t1, t0 - t2)
        for k in range(3):
            basis = wp.vec3(0.0)
            basis[k] = 1.0
            for j in range(3):
                axis = wp.cross(basis, edges[j])
                length = wp.length(axis)
                if length < 1.0e-6 * wp.length(edges[j]):
                    continue
                axis = axis / length
                for _side in range(2):
                    pen = _axis_penetration(axis, half, t0, t1, t2)
                    if pen < best_pen - _FACE_BIAS * wp.abs(best_pen) - 1.0e-6:
                        best_pen = pen
                        best_axis = axis
                        best_kind = 4 + 3 * k + j
                    axis = -axis
        if -best_pen > threshold:
            return 0

        written = int(0)
        if best_kind == 0:
            # Box face most opposed to the triangle normal, clipped by the triangle's edge planes.
            k = int(0)
            if wp.abs(normal[1]) > wp.abs(normal[k]):
                k = 1
            if wp.abs(normal[2]) > wp.abs(normal[k]):
                k = 2
            sign = wp.where(normal[k] >= 0.0, -1.0, 1.0)  # the face's outward normal points toward the triangle
            u = (k + 1) % 3
            v = (k + 2) % 3
            quad = _poly()
            for c in range(4):
                corner = wp.vec3(0.0)
                corner[k] = sign * half[k]
                corner[u] = wp.where(c == 0 or c == 3, -half[u], half[u])
                corner[v] = wp.where(c < 2, -half[v], half[v])
                quad[c] = corner
            count = int(4)
            tri = wp.matrix_from_rows(t0, t1, t2)
            for j in range(3):
                a = tri[j]
                edge = tri[(j + 1) % 3] - a
                outward = wp.cross(edge, normal)  # points away from the triangle interior
                quad, count = _clip(quad, count, outward, wp.dot(outward, a))
            for c in range(count):
                q = quad[c]
                distance = wp.dot(q - t0, normal)
                if distance <= threshold and written < 8:
                    contact = template
                    contact.contact_point_center = (
                        wp.quat_rotate(box_rotation, q - 0.5 * distance * normal) + box_position
                    )
                    contact.contact_normal_a_to_b = wp.quat_rotate(box_rotation, normal)
                    contact.contact_distance = distance
                    contact.sort_sub_key = (template.sort_sub_key << 3) | written
                    writer_func(contact, writer_data, -1)
                    written += 1
        elif best_kind <= 3:
            # Triangle clipped by the side planes of the box face that faces it.
            k = best_kind - 1
            axis_sign = best_axis[k]
            poly = _poly()
            poly[0] = t0
            poly[1] = t1
            poly[2] = t2
            count = int(3)
            for side in range(2):
                m = (k + 1 + side) % 3
                plane = wp.vec3(0.0)
                plane[m] = 1.0
                poly, count = _clip(poly, count, plane, half[m])
                poly, count = _clip(poly, count, -plane, half[m])
            for c in range(count):
                q = poly[c]
                distance = -half[k] - axis_sign * q[k]
                if distance <= threshold and written < 8:
                    contact = template
                    contact.contact_point_center = (
                        wp.quat_rotate(box_rotation, q + 0.5 * distance * best_axis) + box_position
                    )
                    contact.contact_normal_a_to_b = wp.quat_rotate(box_rotation, best_axis)
                    contact.contact_distance = distance
                    contact.sort_sub_key = (template.sort_sub_key << 3) | written
                    writer_func(contact, writer_data, -1)
                    written += 1
        else:
            # Box edge nearest the triangle along the axis, against the triangle edge.
            k = (best_kind - 4) // 3
            j = (best_kind - 4) % 3
            corner = wp.vec3(0.0)
            for m in range(3):
                corner[m] = wp.where(best_axis[m] > 0.0, -half[m], half[m])
            e0 = corner
            e1 = corner
            e0[k] = -half[k]
            e1[k] = half[k]
            tri = wp.matrix_from_rows(t0, t1, t2)
            pb, pt = _segment_closest_points(e0, e1, tri[j], tri[(j + 1) % 3])
            distance = wp.dot(pb - pt, best_axis)
            if distance <= threshold:
                contact = template
                contact.contact_point_center = wp.quat_rotate(box_rotation, 0.5 * (pb + pt)) + box_position
                contact.contact_normal_a_to_b = wp.quat_rotate(box_rotation, best_axis)
                contact.contact_distance = distance
                contact.sort_sub_key = template.sort_sub_key << 3
                writer_func(contact, writer_data, -1)
                written = 1
        return written

    return collide_box_triangle


@wp.func
def _inside_triangle(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3, normal: wp.vec3) -> bool:
    """Whether ``p``'s projection along ``normal`` falls inside triangle ``abc`` (boundary included)."""
    return (
        wp.dot(wp.cross(b - a, p - a), normal) >= 0.0
        and wp.dot(wp.cross(c - b, p - b), normal) >= 0.0
        and wp.dot(wp.cross(a - c, p - c), normal) >= 0.0
    )


def create_collide_capsule_triangle(writer_func):
    """Create the capsule-triangle contact function that writes through ``writer_func``."""

    @wp.func
    def collide_capsule_triangle(
        capsule_position: wp.vec3,
        capsule_rotation: wp.quat,
        radius: float,
        half_height: float,
        a: wp.vec3,
        b: wp.vec3,
        c: wp.vec3,
        threshold: float,
        template: ContactData,
        writer_data: Any,
    ) -> int:
        """Write the contacts of a Z-axis capsule and a front-facing triangle (normal from triangle to capsule).

        Endpoints over the face contact it along the face normal, which keeps a capsule lying on the face on two
        points; otherwise the closest points of the segment and the triangle give one contact. Distances are surface
        separations; ``threshold`` excludes the radius.
        """
        axis = wp.quat_rotate(capsule_rotation, wp.vec3(0.0, 0.0, half_height))
        p0 = capsule_position - axis
        p1 = capsule_position + axis
        face = wp.cross(b - a, c - a)
        face_length = wp.length(face)
        if face_length < 1.0e-12:
            return 0
        normal = face / face_length
        written = int(0)
        face_contacts = int(0)
        for e in range(2):
            p = wp.where(e == 0, p0, p1)
            height = wp.dot(p - a, normal)
            if height - radius <= threshold and height > -radius and _inside_triangle(p, a, b, c, normal):
                distance = height - radius
                contact = template
                contact.contact_point_center = p - 0.5 * (height + radius) * normal
                contact.contact_normal_a_to_b = normal
                contact.contact_distance = distance
                contact.sort_sub_key = (template.sort_sub_key << 3) | written
                writer_func(contact, writer_data, -1)
                written += 1
                face_contacts += 1
        if face_contacts == 2:
            return written

        # Closest points of the segment and the triangle: the endpoints against the face, the segment against the
        # three edges, and a crossing of the face.
        best_s = p0
        best_t = closest_point_on_triangle(p0, a, b, c)
        best = wp.length_sq(best_s - best_t)
        q = closest_point_on_triangle(p1, a, b, c)
        if wp.length_sq(p1 - q) < best:
            best_s = p1
            best_t = q
            best = wp.length_sq(p1 - q)
        tri = wp.matrix_from_rows(a, b, c)
        for j in range(3):
            ps, pt = _segment_closest_points(p0, p1, tri[j], tri[(j + 1) % 3])
            if wp.length_sq(ps - pt) < best:
                best_s = ps
                best_t = pt
                best = wp.length_sq(ps - pt)
        h0 = wp.dot(p0 - a, normal)
        h1 = wp.dot(p1 - a, normal)
        crossing = False
        if (h0 > 0.0) != (h1 > 0.0):
            x = p0 + (h0 / (h0 - h1)) * (p1 - p0)
            crossing = _inside_triangle(x, a, b, c, normal)
        if crossing:
            # The segment pierces the face: push out along the normal by the deeper endpoint.
            depth = wp.min(h0, h1)
            low = wp.where(h0 < h1, p0, p1)
            contact = template
            contact.contact_point_center = low - 0.5 * (depth + radius) * normal
            contact.contact_normal_a_to_b = normal
            contact.contact_distance = depth - radius
            contact.sort_sub_key = (template.sort_sub_key << 3) | written
            writer_func(contact, writer_data, -1)
            return written + 1
        separation = wp.sqrt(best)
        if separation - radius > threshold:
            return written
        # An endpoint already contacting the face covers a closest point inside it.
        if (
            face_contacts > 0
            and _inside_triangle(best_t, a, b, c, normal)
            and (wp.length_sq(best_s - p0) < 1.0e-12 or wp.length_sq(best_s - p1) < 1.0e-12)
        ):
            return written
        contact_normal = normal
        if separation > 1.0e-9:
            contact_normal = (best_s - best_t) / separation
        contact = template
        contact.contact_point_center = best_t + 0.5 * (separation - radius) * contact_normal
        contact.contact_normal_a_to_b = contact_normal
        contact.contact_distance = separation - radius
        contact.sort_sub_key = (template.sort_sub_key << 3) | written
        writer_func(contact, writer_data, -1)
        return written + 1

    return collide_capsule_triangle
