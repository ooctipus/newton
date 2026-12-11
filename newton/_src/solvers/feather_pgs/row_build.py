# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The contact row's law: its records, its position-pass rhs and its Jacobian entries.

Every contact row producer writes a contact's rows here (:func:`write_contact_row`): the one writer
(:mod:`.walk_rows`) and the compact contact boundary. Each producer forms the
contact's front end once (:func:`.contact_input.contact_frame`) and takes the friction row law (:class:`PatchRowLaw`):
a contact owns tangent rows where the allocation reserved them, and they follow the patch row law. Point friction is
the patch law with beta 0, a disabled view and a zero phi: its tangent rows act at the contact's point.
"""

from __future__ import annotations

from functools import cache

import warp as wp

from .contact_input import ContactFrame, ContactInput, contact_push_out
from .contact_laws import (
    CONTACT_SPIN_ROW,
    contact_authored,
    contact_friction,
    contact_materials,
    contact_row_entry,
    contact_row_frame,
    prescribed_spin_target,
    prescribed_target,
    surface_target,
)
from .friction_patches import PatchRowLaw, patch_spin_row, patch_tangent_row, ring_parent
from .row_laws import (
    ROW_CONTACT,
    ROW_FRICTION,
    ROW_TORSION,
    authored_contact_law,
    contact_capped_beta,
    contact_depenetration_cap,
    contact_material_rate,
    contact_material_rhs,
    contact_rhs_rate,
)
from .row_records import row_sides


@wp.func
def endpoint_projection(
    data: ContactInput, body: int, art: int, size: int, dof: int, row: int, point: wp.vec3, direction: wp.vec3
):
    """Read current response masks and current world-origin motion columns: contact row ``row``'s entry at
    coordinate ``dof`` (:func:`.contact_laws.contact_row_entry`)."""
    value = float(0.0)
    if body >= 0 and art >= 0 and data.response_dofs[art] == size:
        if (data.body_mask[body] & (wp.uint32(1) << wp.uint32(dof))) != wp.uint32(0):
            value = contact_row_entry(row, data.motion[data.dof_start[art] + dof], direction, point, data.origin[art])
    return value


@wp.func
def incident_projection(data: ContactInput, body: int, art: int, row: int, point: wp.vec3, direction: wp.vec3):
    """Contact row ``row``'s projection of ``body``'s frozen incident velocity (the predictor, not the live output
    velocity) at ``point`` along ``direction``: its current motion columns at the point (:func:`endpoint_projection`)."""
    result = float(0.0)
    if art >= 0 and body >= 0:
        size = data.response_dofs[art]
        for dof in range(size):
            result += (
                endpoint_projection(data, body, art, size, dof, row, point, direction)
                * data.incident[data.dof_start[art] + dof]
            )
    return result


@wp.func
def body_twist(data: ContactInput, body: int, art: int):
    """``body``'s predicted twist (linear part first) about its tree's origin, formed once a substep
    (:func:`body_twists`); zero off a tree. A held contact row's incident velocity and its bodies' turn over the hold
    read it (:func:`twist_incident`, ``contact_row_turn``)."""
    twist = wp.spatial_vector()
    if art >= 0 and body >= 0:
        twist = data.twist[body]
    return twist


@wp.kernel(enable_backward=False)
def body_twists(data: ContactInput, body_to_articulation: wp.array[int]):
    """Each body's predicted twist into ``data.twist``, once a substep that holds its rows, before the one writer reads
    it (:func:`body_twist`): its current motion columns times the frozen incident velocity (the predictor's ``v_hat``)
    over the coordinates its response mask sets, in ascending order."""
    body = wp.tid()
    art = body_to_articulation[body]
    twist = wp.spatial_vector()
    if art >= 0:
        mask = data.body_mask[body]
        first = data.dof_start[art]
        for dof in range(data.response_dofs[art]):
            if (mask & (wp.uint32(1) << wp.uint32(dof))) != wp.uint32(0):
                twist += data.motion[first + dof] * data.incident[first + dof]
    data.twist[body] = twist


@wp.func
def twist_incident(
    data: ContactInput,
    twist_a: wp.spatial_vector,
    art_a: int,
    twist_b: wp.spatial_vector,
    art_b: int,
    row: int,
    point: wp.vec3,
    direction: wp.vec3,
):
    """Contact row ``row``'s incident velocity ``J v_hat`` at ``point`` along ``direction`` from its bodies' twists
    (:func:`body_twist`): its first body's entry less its second's (:func:`.contact_laws.contact_row_entry`)."""
    incident = float(0.0)
    if art_a >= 0:
        incident = contact_row_entry(row, twist_a, direction, point, data.origin[art_a])
    other = float(0.0)
    if art_b >= 0:
        other = contact_row_entry(row, twist_b, direction, point, data.origin[art_b])
    incident -= other
    return incident


@wp.func
def contact_torsion_mu(data: ContactInput, c: int) -> float:
    """Contact ``c``'s authored torsional coefficient ``mu_t`` [m]: under contact torsion its shapes' torsional
    friction combined as the friction coefficient is (:func:`.contact_laws.contact_friction`), else 0. A region's
    footprint may raise it (:func:`.friction_patches.patch_spin_row`)."""
    authored = float(0.0)
    if data.torsion != 0:
        authored = contact_friction(data.shape0[c], data.shape1[c], data.material_mu_torsional)
    return authored


@wp.func
def contact_normal_beta(data: ContactInput, c: int, body_a: int, body_b: int, phi: float) -> float:
    """Contact ``c``'s normal row ``beta``: its class's push-out (:func:`contact_push_out`, its run ``data.path``)
    under the depenetration cap of the bodies that respond (:func:`.row_laws.contact_capped_beta`,
    :func:`.row_laws.contact_depenetration_cap`). Zero-coordinate articulations stand as ground."""
    art_a = data.art0[c]
    art_b = data.art1[c]
    if art_a < 0 or data.response_dofs[art_a] <= 0:
        body_a = -1
    if art_b < 0 or data.response_dofs[art_b] <= 0:
        body_b = -1
    cap = contact_depenetration_cap(body_a, body_b, data.max_depenetration_velocity)
    return contact_capped_beta(phi, contact_push_out(data, data.path[c] != 0), cap, data.dt)


@wp.func
def contact_gap_rate(data: ContactInput, c: int, phi: float, beta: float, bias_scale: float, rebounds: bool) -> float:
    """``|d rhs / d phi|`` [1/s] of contact ``c``'s normal row at its gap ``phi`` and capped ``beta``, by the law
    :func:`contact_row_writer` gives it: a material contact's (:func:`.row_laws.contact_material_rate`, its stiffness
    an authored material's spring by :func:`.row_laws.authored_contact_law`), zero for a row whose rebound replaced
    its bias (``rebounds``: restitution's target has no gap term), else the hard law's
    (:func:`.row_laws.contact_rhs_rate` at ``bias_scale``). Times the gap's rounding it is the rounding of the row's
    right-hand side."""
    stiffness = float(0.0)
    if data.material != 0:
        stiffness = data.stiffness[c]
    if stiffness > 0.0:
        return contact_material_rate(phi, stiffness, data.damping[c], data.dt)
    if data.authored != 0:
        if contact_authored(data.shape0[c], data.shape1[c], data.shape_flags):
            s0 = data.shape0[c]
            s1 = data.shape1[c]
            kappa, damping = authored_contact_law(
                data.material_ke[s0], data.material_kd[s0], data.material_ke[s1], data.material_kd[s1], phi, data.dt
            )
            return contact_material_rate(phi, kappa, damping, data.dt)
    if rebounds:
        return 0.0
    return contact_rhs_rate(phi, beta, 1.0 / data.dt, bias_scale, data.speculative_scale)


@cache
def contact_row_writer(kinds: bool = True, laws: bool = True, stores: bool = True) -> wp.Function:
    """Write contact ``c``'s row ``row`` (0 the normal, 1 and 2 the tangents, 3 the spin row under contact torsion) at
    ``slot + row``: with ``kinds`` its kind (its type and parent, what the warm start reads before any reader; a
    normal's parent its ring's next row, :func:`.friction_patches.ring_parent`) where its world's rows are not the
    collision pass's (``data.writes[0]``, :data:`.placement.CONTACT_PASS`: a step that holds the pass's slots and patch
    regions holds the kinds and parents its writer wrote, and with them its friction coefficients and sides), with
    ``laws`` its other records from its front end ``frame`` (:func:`.contact_input.contact_frame`), returning
    ``(body_a, body_b, direction, row_point)``; both, :data:`write_contact_row`. A row's law words
    that only its rhs reads (``phi``, ``beta``, ``target``, ``restitution``) and its sides are stored where ``stores``,
    for the readers of the one writer's rows (the seeds' rhs, the streamed records); a region member's rows have no
    reader of them after their fill, which forms their rhs from the words the writer returns in place
    (:func:`.region_sweep.member_laws`: :data:`member_row_law`, :data:`member_contact_row`), ``(phi, beta, target,
    restitution)``.

    A tangent row follows the friction row law (:func:`.friction_patches.patch_tangent_row`): the anchor's tangential
    displacement as its gap, the law's beta and the undivided coefficient ``mu``; its target adds the contact's moving
    surfaces' (:func:`.contact_laws.surface_target`), where the pipeline samples them. A normal row's rhs is
    :func:`.row_laws.contact_rhs` at its capped beta (:func:`contact_normal_beta`), formed by the rows' law
    (:func:`.row_kernels.row_bias`). A spin row
    (:data:`.contact_laws.CONTACT_SPIN_ROW`) turns about the normal: its coefficient :func:`contact_torsion_mu`, its
    target the prescribed bodies' spin (:func:`.contact_laws.prescribed_spin_target`), its rhs ``-target``. Under
    ``contact_compliance`` a contact of positive stiffness is a material contact: its normal row's rhs and compliance
    are :func:`.row_laws.contact_material_rhs`'s (``row_eps``, zero on every other contact row); it takes no restitution, and its tangents' coefficient takes its friction scale (zero meaning one).
    Any other contact of a shape that authors its material (:func:`.contact_laws.contact_authored`) is a material
    contact by its shapes' law (:func:`.row_laws.authored_contact_law`): the same rhs, and its relative compliance
    ``rho`` stored as ``row_eps = -rho`` and as its weight ``row_w = 1 / (1 + rho)`` (the row's compliance ``rho d`` on
    whichever diagonal its placement forms: every sweep steps it by that weight); it takes no restitution and keeps its
    friction coefficient.
    """

    def writer(data: ContactInput, law: PatchRowLaw, frame: ContactFrame, c: int, row: int):
        body_a = frame.body_a
        body_b = frame.body_b
        normal = frame.normal
        point = frame.point
        phi = frame.phi
        art_a = data.art0[c]
        art_b = data.art1[c]
        world = data.world[c]
        line = data.first[world]
        slot = data.slot[c]
        mu, restitution = contact_materials(data.shape0[c], data.shape1[c], data.material_mu, data.material_restitution)
        stiffness = float(0.0)
        if data.material != 0:
            stiffness = data.stiffness[c]
        authored = False
        if data.authored != 0 and stiffness <= 0.0:
            authored = contact_authored(data.shape0[c], data.shape1[c], data.shape_flags)
        if stiffness > 0.0 or authored:
            restitution = 0.0
        # A step that holds its collision pass's rows and regions holds the words the pass fixed: their kinds and ring
        # parents, friction coefficients and sides.
        fresh = True
        if wp.static(kinds):
            fresh = data.writes[0, world] == 0
        if wp.static(laws):
            direction, row_point = contact_row_frame(
                row, normal, frame.tangent0, frame.tangent1, point, frame.friction_point
            )
            target = prescribed_target(
                body_a, art_a, body_b, art_b, row_point, direction, data.prescribed, data.origin, data.body_v
            )
            if row == CONTACT_SPIN_ROW:
                target = prescribed_spin_target(body_a, art_a, body_b, art_b, normal, data.prescribed, data.body_v)
            elif row != 0 and data.surface_velocity.shape[0] > 0:
                target += surface_target(direction, data.surface_velocity[c])
        r = slot + row
        normal_beta = float(0.0)
        friction_mu = mu
        if stiffness > 0.0 and data.friction_weight[c] > 0.0:
            friction_mu *= data.friction_weight[c]
        if wp.static(not stores):
            word_phi = float(0.0)
            word_beta = float(0.0)
            word_restitution = float(0.0)
        if row == CONTACT_SPIN_ROW:
            spin_phi, spin_beta, spin_mu = patch_spin_row(law, c, friction_mu, contact_torsion_mu(data, c))
            if wp.static(kinds):
                if fresh:
                    data.row_type[line, r] = ROW_TORSION
                    data.row_parent[line, r] = slot
            if wp.static(laws):
                if fresh:
                    data.row_mu[line, r] = spin_mu
                if wp.static(stores):
                    data.row_beta[line, r] = spin_beta
                    data.phi[line, r] = spin_phi
                    data.restitution[line, r] = 0.0
                else:
                    word_phi = spin_phi
                    word_beta = spin_beta
        elif row == 0:
            if wp.static(laws):
                normal_beta = contact_normal_beta(data, c, body_a, body_b, phi)
            if wp.static(kinds):
                if fresh:
                    data.row_type[line, r] = ROW_CONTACT
                    data.row_parent[line, r] = ring_parent(
                        law.patches, data.world, data.slot, data.path, c, data.path[c]
                    )
            if wp.static(laws):
                if fresh:
                    data.row_mu[line, r] = mu
                if wp.static(stores):
                    data.row_beta[line, r] = normal_beta
                    data.phi[line, r] = phi
                    data.restitution[line, r] = restitution
                else:
                    word_phi = phi
                    word_beta = normal_beta
                    word_restitution = restitution
        else:
            tangent_phi, beta = patch_tangent_row(law, c, row)
            if wp.static(kinds):
                if fresh:
                    data.row_type[line, r] = ROW_FRICTION
                    data.row_parent[line, r] = slot
            if wp.static(laws):
                if fresh:
                    data.row_mu[line, r] = friction_mu
                if wp.static(stores):
                    data.row_beta[line, r] = beta
                    data.phi[line, r] = tangent_phi
                    data.restitution[line, r] = 0.0
                else:
                    word_phi = tangent_phi
                    word_beta = beta
        if wp.static(laws):
            if data.material != 0 or data.authored != 0:
                eps = float(0.0)
                if row == 0 and stiffness > 0.0:
                    material_rhs, eps = contact_material_rhs(phi, target, stiffness, data.damping[c], data.dt)
                    data.rhs[line, r] = material_rhs
                elif row == 0 and authored:
                    s0 = data.shape0[c]
                    s1 = data.shape1[c]
                    kappa, beta = authored_contact_law(
                        data.material_ke[s0], data.material_kd[s0], data.material_ke[s1], data.material_kd[s1], phi,
                        data.dt,
                    )  # fmt: skip
                    material_rhs, rho = contact_material_rhs(phi, target, kappa, beta, data.dt)
                    data.rhs[line, r] = material_rhs
                    data.row_w[line, r] = 1.0 / (1.0 + rho)
                    eps = -rho
                data.row_eps[line, r] = eps
            if wp.static(stores):
                data.target[line, r] = target
                if fresh:
                    data.sides[line, r] = row_sides(art_a, art_b, data.response_dofs)
        if wp.static(laws and not stores):
            return word_phi, word_beta, target, word_restitution
        if wp.static(laws and stores):
            return body_a, body_b, direction, row_point

    name = {
        (True, True, True): "write_contact_row",
        (True, False, True): "contact_row_kind",
        (False, True, True): "contact_row_law",
        (True, True, False): "member_contact_row",
        (False, True, False): "member_row_law",
    }[(kinds, laws, stores)]
    writer.__name__ = writer.__qualname__ = name
    return wp.func(writer)


write_contact_row = contact_row_writer()
contact_row_kind = contact_row_writer(laws=False)
contact_row_law = contact_row_writer(kinds=False)
member_contact_row = contact_row_writer(stores=False)
member_row_law = contact_row_writer(kinds=False, stores=False)
