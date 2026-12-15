# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The contact-row producers' input: the contacts, the bodies, the row law and the dense row records.

Declared once as fields (:mod:`.field_group`); :data:`ContactInput` is their
Warp struct and :func:`bind` fills it from the solver's live storage.

Every producer reads a contact through the same front end, :func:`contact_frame`, formed once a substep by admission,
which every reader takes: a contact's geometry, tangent basis and friction location under the friction row law
(:data:`.friction_patches.PatchRowLaw`, whose point form is the patch law with beta 0 and a disabled view). Its rows'
records come from :func:`.row_build.write_contact_row`, given that frame.
"""

import warp as wp

from . import field_group, row_records
from .contact_laws import contact_geometry, contact_tangent_basis
from .field_group import Field, FieldGroup
from .friction_patches import FrictionPatches, PatchRowLaw, patch_friction_location, region_normal
from .row_laws import CONTACT_PUSH_OUT

CONTACT_INPUT = (
    # The collision pipeline's contacts: their count and records, in its order (by body pair, then contact key), the
    # frame's. Every per-contact field here is indexed by the contact.
    Field("count", wp.int32, (1,), owner="contacts", attr="rigid_contact_count"),
    Field("point0", wp.vec3, ("contact",), owner="contacts", attr="rigid_contact_point0"),
    Field("point1", wp.vec3, ("contact",), owner="contacts", attr="rigid_contact_point1"),
    Field("normal", wp.vec3, ("contact",), owner="contacts", attr="rigid_contact_normal"),
    Field("shape0", wp.int32, ("contact",), owner="contacts", attr="rigid_contact_shape0"),
    Field("shape1", wp.int32, ("contact",), owner="contacts", attr="rigid_contact_shape1"),
    Field("margin0", wp.float32, ("contact",), owner="contacts", attr="rigid_contact_margin0"),
    Field("margin1", wp.float32, ("contact",), owner="contacts", attr="rigid_contact_margin1"),
    # Where between its two surface points each contact touches, 0 at shape 0's, 1 at shape 1's: the collision's
    # declaration from the sides' radii of curvature (Contacts.rigid_contact_point_share).
    Field("point_share", wp.float32, ("contact",), owner="contacts", attr="rigid_contact_point_share"),
    # Each contact's surface velocity, shape1's surface less shape0's [m/s] (a conveyor's belt: a mesh with
    # surface velocities), where the pipeline samples one; none (an empty array) where no shape moves its surface.
    Field("surface_velocity", wp.vec3, ("contact",), owner="contacts", attr="rigid_contact_surface_velocity"),
    # The allocator's record of each contact.
    Field("world", wp.int32, ("contact",), attr="contact_world", owner="placement"),
    Field("slot", wp.int32, ("contact",), attr="contact_slot", owner="placement"),
    Field("art0", wp.int32, ("contact",), attr="contact_art_a", owner="placement"),
    Field("art1", wp.int32, ("contact",), attr="contact_art_b", owner="placement"),
    Field("path", wp.int32, ("contact",), attr="contact_path", owner="placement"),
    Field("slots_needed", wp.int32, ("contact",), attr="contact_slots_needed", owner="placement"),
    # Each contact's front end as admission formed it this substep (row_slots.admit_world_contacts, at the poses every
    # later reader of the substep takes; contact_frame): its row point and gap, its rows' direction and the gap's
    # rounding, its bodies.
    Field("point_gap", wp.vec4, ("contact",), attr="contact_point_gap", owner="placement"),
    Field("direction_rounding", wp.vec4, ("contact",), attr="contact_direction_rounding", owner="placement"),
    Field("bodies", wp.vec2i, ("contact",), attr="contact_bodies", owner="placement"),
    # Whether the contact's rows may act at the predictor (1) or keep zero impulse there (0, or no rows): its normal's
    # verdict by the one unilateral law (row_laws.separates).
    Field("acts", wp.int32, ("contact",), attr="contact_acts", owner="placement"),
    # Whether a writer wrote each world's rows at an earlier step of the collision pass whose rows and patch regions the
    # step holds (``writes[0]``), then at this step (``writes[1]``): .placement.CONTACT_PASS. A held step's contact
    # rows keep the kinds and ring parents the pass wrote (row_build.contact_row_writer).
    Field("writes", wp.int32, (2, "world"), attr="world_writes", owner="placement"),
    # Shapes, bodies and articulations.
    Field("shape_body", wp.int32, ("shape",), owner="model"),
    Field("body_q", wp.transform, ("body",), owner="state_in"),
    Field("body_v", wp.spatial_vector, ("body",), owner="state_aug", attr="body_v_s"),
    Field("body_mask", wp.uint32, ("body",), owner="forest", attr="body_response_dof_mask"),
    Field("response_dofs", wp.int32, ("articulation",), owner="forest", attr="articulation_response_dof_count"),
    Field("dof_start", wp.int32, ("articulation",), owner="forest", attr="articulation_dof_start"),
    Field("origin", wp.vec3, ("articulation",), owner="factor", attr="articulation_origin"),
    Field("motion", wp.spatial_vector, ("dof",), owner="state_aug", attr="joint_S_s"),
    Field("prescribed", wp.int32, ("articulation",), owner="forest", attr="prescribed_articulation"),
    Field("material_mu", wp.float32, ("shape",), owner="laws", attr="shape_material_mu"),
    Field("material_restitution", wp.float32, ("shape",), owner="laws", attr="shape_material_restitution"),
    Field("material_mu_torsional", wp.float32, ("shape",), owner="laws", attr="shape_material_mu_torsional"),
    Field(
        "max_depenetration_velocity", wp.float32, ("body",), owner="laws", attr="rigid_body_max_depenetration_velocity"
    ),
    Field("incident", wp.float32, ("dof",), attr="v_hat"),
    # Each body's predicted twist, formed once a substep that holds its rows (row_build.body_twists).
    Field("twist", wp.spatial_vector, ("body",), attr="body_twist"),
    # The row law.
    Field("dt", wp.float32, owner="step"),  # the step's values, given to bind() directly
    Field("speculative_scale", wp.float32, owner="options", attr="contact_speculative_scale"),
    Field("restitution_threshold", wp.float32, owner="laws", attr="effective_restitution_velocity_threshold"),
    # The free-body contact rows' spring: push-out, relative compliance and step weight (row_laws.contact_spring at the
    # class's row_laws.contact_omega_dt); a dense row's are row_laws' constants.
    Field("free_spring", wp.vec3, owner="laws", attr="free_contact_spring"),
    # The contacts' material (contact_compliance): stiffness [N/m], damping [N s/m] and friction scale per contact,
    # each contact's; a contact of zero stiffness keeps the rigid law.
    Field("material", wp.int32, owner="options", attr="contact_compliance"),
    Field("stiffness", wp.float32, ("contact",), attr="contact_stiffness"),
    Field("damping", wp.float32, ("contact",), attr="contact_damping"),
    Field("friction_weight", wp.float32, ("contact",), attr="contact_friction_weight"),
    # Authored contact materials: 1 where a colliding shape authors one (ShapeFlags.CONTACT_MATERIAL); such a shape's
    # contacts take its and its partner's stiffness and damping by MuJoCo's rule (row_laws.authored_contact_law).
    Field("authored", wp.int32, owner="laws", attr="authored_materials"),
    Field("shape_flags", wp.int32, ("shape",), owner="laws"),
    # Each shape's tracking word (tracking_volumes): 1 where its contacts take no rows; empty where no shape tracks.
    Field("tracking", wp.int32, ("shape",), owner="laws", attr="shape_tracking"),
    Field("material_ke", wp.float32, ("shape",), owner="laws", attr="shape_material_ke"),
    Field("material_kd", wp.float32, ("shape",), owner="laws", attr="shape_material_kd"),
    # Contact torsion: 1 gives every friction contact the authored torsional coefficient, 0 none.
    Field("torsion", wp.int32, owner="laws", attr="torsion_rows"),
    # Which friction contacts carry a spin row (a fourth row), the plan's one fact (RowLaws.spin_rows): 0 none, 1 those
    # whose region has a footprint, 2 every one (contact torsion).
    Field("spin", wp.int32, owner="laws", attr="spin_rows_where"),
    # The dense row records the producers write.
    *row_records.RECORDS,
)

ContactInput = field_group.struct("ContactInput", CONTACT_INPUT, __name__)

ContactRoutes = field_group.struct(
    "ContactRoutes",
    (
        Field("count", wp.int32, (1,), owner="contacts", attr="rigid_contact_count"),
        *FieldGroup(*CONTACT_INPUT).select("normal", "world", "slot", "path"),
    ),
    __name__,
)
"""The contacts: their count and normals, and each one's world, row slot and path (0 dense, 1 matrix-free, -1
none)."""


@wp.struct
class ContactFrame:
    """A contact's front end (:func:`contact_frame`), formed once for all its rows: its bodies, normal, the one point
    its rows act at, its gap and the gap's rounding (:func:`.contact_laws.gap_rounding`), its tangent basis and its
    friction location."""

    body_a: int
    body_b: int
    normal: wp.vec3
    point: wp.vec3
    phi: float
    rounding: float
    tangent0: wp.vec3
    tangent1: wp.vec3
    friction_point: wp.vec3


@wp.func
def contact_free_bodies(art_a: int, art_b: int, response_dofs: wp.array[int], is_free_rigid: wp.array[int]) -> bool:
    """Whether a contact between articulations ``art_a`` and ``art_b`` touches free bodies only: each side a free rigid
    body (``is_free_rigid``) or without responding coordinates (the world, a prescribed or asleep tree). A contact that
    touches a multi-body tree is a tree contact: the row classes' physical split, whichever run its rows take."""
    free_a = not (art_a >= 0 and response_dofs[art_a] > 0) or is_free_rigid[art_a] != 0
    free_b = not (art_b >= 0 and response_dofs[art_b] > 0) or is_free_rigid[art_b] != 0
    return free_a and free_b


@wp.func
def contact_push_out(data: ContactInput, free: bool) -> float:
    """A contact normal row's push-out a substep by its class (:func:`.row_laws.contact_omega_dt`): a free-body row's
    (``free``: the free bodies' run) its spring's (``data.free_spring``), a dense row's
    :data:`.row_laws.CONTACT_PUSH_OUT`."""
    return wp.where(free, data.free_spring[0], CONTACT_PUSH_OUT)


@wp.func
def contact_front_end(
    at: int,
    shape0: wp.array[int],
    shape1: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    friction_point: wp.vec3,
    weight_b: float,
) -> ContactFrame:
    """Return the front end (:class:`ContactFrame`) of the contact whose collision record is ``at`` in the given arrays
    (the collision pipeline's, or a copy in another order) with the friction location ``friction_point`` and B's
    share ``weight_b`` of its row point (:func:`.contact_laws.contact_point`): the
    bodies, normal, the one point the contact's rows act at, the gap and its rounding of
    :func:`.contact_laws.contact_geometry`, and the tangent basis."""
    body_a, body_b, n, point, phi, rounding = contact_geometry(
        at, shape0, shape1, point0, point1, normal, margin0, margin1, shape_body, body_q, weight_b
    )
    tangent0, tangent1 = contact_tangent_basis(n)
    frame = ContactFrame()
    frame.body_a = body_a
    frame.body_b = body_b
    frame.normal = n
    frame.point = point
    frame.phi = phi
    frame.rounding = rounding
    frame.tangent0 = tangent0
    frame.tangent1 = tangent1
    frame.friction_point = friction_point
    return frame


@wp.func
def formed_contact_frame(data: ContactInput, patches: FrictionPatches, c: int) -> ContactFrame:
    """Return contact ``c``'s front end (:class:`ContactFrame`, :func:`contact_front_end`) formed from the collision
    pipeline's arrays at ``data``'s poses, with its region's friction location and normal
    (:func:`.friction_patches.region_normal`): its gap and point are its own, its rows act along its region's normal.
    Admission keeps it for the substep's readers (:func:`contact_frame`); a reader at other poses forms its own."""
    frame = contact_front_end(
        c,
        data.shape0,
        data.shape1,
        data.point0,
        data.point1,
        data.normal,
        data.margin0,
        data.margin1,
        data.shape_body,
        data.body_q,
        patch_friction_location(patches, c),
        data.point_share[c],
    )
    normal = region_normal(patches, c, frame.normal, data.normal)
    # A carrier's region normal is its own: only a member whose normal differs takes the region's frame.
    if normal[0] != frame.normal[0] or normal[1] != frame.normal[1] or normal[2] != frame.normal[2]:
        tangent0, tangent1 = contact_tangent_basis(normal)
        frame.normal = normal
        frame.tangent0 = tangent0
        frame.tangent1 = tangent1
    return frame


@wp.func
def keep_contact_frame(data: ContactInput, c: int, frame: ContactFrame):
    """Keep contact ``c``'s front end for the substep's readers (:func:`contact_frame`): all of it but its tangents,
    which follow its normal, and its friction location, which its region's record holds."""
    data.point_gap[c] = wp.vec4(frame.point[0], frame.point[1], frame.point[2], frame.phi)
    data.direction_rounding[c] = wp.vec4(frame.normal[0], frame.normal[1], frame.normal[2], frame.rounding)
    data.bodies[c] = wp.vec2i(frame.body_a, frame.body_b)


@wp.func
def contact_frame(data: ContactInput, law: PatchRowLaw, c: int) -> ContactFrame:
    """Return contact ``c``'s front end (:class:`ContactFrame`) as admission formed it this substep
    (:func:`formed_contact_frame`, :func:`keep_contact_frame`, at the poses every later reader of the substep takes):
    its bodies, point, gap, its rows' direction and the gap's rounding kept, its tangent basis from that direction, its
    friction location its region's record, read live."""
    point_gap = data.point_gap[c]
    direction_rounding = data.direction_rounding[c]
    bodies = data.bodies[c]
    frame = ContactFrame()
    frame.body_a = bodies[0]
    frame.body_b = bodies[1]
    frame.normal = wp.vec3(direction_rounding[0], direction_rounding[1], direction_rounding[2])
    frame.point = wp.vec3(point_gap[0], point_gap[1], point_gap[2])
    frame.phi = point_gap[3]
    frame.rounding = direction_rounding[3]
    tangent0, tangent1 = contact_tangent_basis(frame.normal)
    frame.tangent0 = tangent0
    frame.tangent1 = tangent1
    frame.friction_point = patch_friction_location(law.patches, c)
    return frame


def bind_routes(placement, contacts):
    """Bind the contacts' :data:`ContactRoutes` (the allocator's records of the last step)."""
    return field_group.bind(ContactRoutes, placement=placement, contacts=contacts)


def bind(solver, state_in, state_aug, contacts, dt, data=None):
    """Bind the solver's live storage into a :data:`ContactInput`, without allocating device memory or reading back:
    the contact records are the collision pipeline's, in its order, the frame's.

    Args:
        data: An instance to refill, or ``None`` for a new one.
    """
    return field_group.bind(
        ContactInput,
        data,
        solver=solver,
        placement=solver.placement,
        forest=solver.forest,
        factor=solver.factor,
        laws=solver.laws,
        options=solver.options,
        contacts=contacts,
        model=solver.model,
        state_in=state_in,
        state_aug=state_aug,
        dt=dt,
    )
