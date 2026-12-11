# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The forest plan: the model's articulation forest as every other primitive reads it, built once per model.

:meth:`ForestPlan.build` derives, from the model's topology alone:

- the joint forest (:func:`joint_forest`) and each articulation's tree, coordinates and world;
- one root rule (a FREE or DISTANCE joint without a parent roots a free tree), from which the free rigid bodies (a
  FREE-rooted tree whose other joints are welds), the free-rooted articulations and the free-root joints follow;
- the prescribed free bodies the matrix-free formulation elides, and so each articulation's response coordinates;
- the size groups (articulations by response coordinate count) and the world mapping;
- the body maps (each body's tree joint, articulation and response support);
- the root cut: the joint forest with the joints above every coordinate cut away, whose trees are the coordinate
  trees, the vertices of the rows' graph (a fixed-base star is as many one-coordinate trees as it has keys), each
  body's among them and each world's, and each tree's shape;
- the world classes: worlds of equal tree shapes and equal row laws present, which one plan can serve;
- per size group, the mass matrix's coordinate-to-joint map and whether every tree has one coordinate (a star);
- with the matrix-free formulation, the compact per-world response mapping.

Host arrays end in ``_host`` where a device array of the same name exists. The plan is frozen: notifications that
change the model's topology need a new solver.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import warp as wp

from ...core.host_unique import distinct, row_ids
from ...geometry.flags import ShapeFlags
from ...geometry.types import GeoType
from ...sim import Model
from ...sim.enums import JointType
from ...sim.shape_contact_pairs import (
    _shape_contact_pair_shapes,
    _shape_contact_pair_sums,
    _shape_contact_pair_touching,
)
from . import host_index
from .body_cut import BodyCut
from .body_mapping import build_body_maps
from .field_group import Field, FieldGroup, SolverArrays
from .row_laws import NO_LIMIT
from .tree_kinetic_plan import index_tables
from .tree_plan import TreePlan

BODY_MAPS = FieldGroup(
    Field("body_to_joint", wp.int32, ("body",), owner="forest"),
    Field("body_to_articulation", wp.int32, ("body",), owner="forest"),
    Field("body_has_response_dofs", wp.int32, ("body",), owner="forest"),
    Field("body_response_dof_mask", wp.uint32, ("body",), owner="forest"),
    Field("body_single_response_dof", wp.int32, ("body",), owner="forest"),
)
"""Each body's tree joint, articulation, response presence, low-32 response support and single response DOF."""


__all__ = [
    "ClassShape",
    "ForestPlan",
    "MimicRelations",
    "RowLaw",
    "WorldClass",
    "joint_forest",
]


class RowLaw(enum.IntFlag):
    """The row laws a world's data gives rows, from the model at construction (the options decide which of them run)."""

    CONTACT = 1
    """A shape pair the collision filter admits (``Model.shape_contact_pairs``) on a body a tree moves."""
    LIMIT = 2
    """A joint axis with a finite position limit."""
    MIMIC = 8
    """A mimic on a tree's joint, of either representation (:class:`MimicRelations`)."""
    LINK = 16
    """A link of the body cut."""
    SPIN = 32
    """A body pair the collision filter admits that can touch at two points or more, on a body a tree moves: a friction
    region with a footprint, whose wrench carries a spin row (:func:`.friction_patches.patch_spin_rows`)."""


_LIMITED_JOINTS = (int(JointType.PRISMATIC), int(JointType.REVOLUTE), int(JointType.D6))
"""The joints whose axes take limit rows."""
_ONE_POINT_SHAPES = (int(GeoType.SPHERE), int(GeoType.ELLIPSOID))
"""The shapes that touch a convex shape at one point."""
_MANIFOLD_SHAPES = (int(GeoType.MESH), int(GeoType.HFIELD), int(GeoType.GAUSSIAN))
"""The shapes outside the convex narrow phase: a pair with one can touch at several points whatever the other is."""


@dataclass(frozen=True, eq=False)
class WorldClass:
    """Worlds of equal tree shapes and equal row laws present: what one plan of their trees and rows serves."""

    shapes: tuple[int, ...]
    """The shape of each of a member world's trees (:attr:`ForestPlan.tree_shape`), ascending."""
    laws: RowLaw
    """The row laws present in each member world."""
    worlds: np.ndarray
    """The member worlds, ascending."""


@dataclass(frozen=True, eq=False)
class ClassShape:
    """Each world's responding articulations as blocks, a block a size group (descending), one articulation a world."""

    sizes: tuple[int, ...]
    free: tuple[bool, ...]
    """Each block: whether its articulations are all free rigid bodies."""
    arts: np.ndarray | None
    """``(world, block)``: each world's articulation, ``-1`` for none; ``None`` where a world holds two of one size."""
    groups: np.ndarray | None
    offsets: tuple[int | None, ...]
    """Each block's first world coordinate, ``None`` where its articulations differ."""
    coordinates: int

    @property
    def blocks(self) -> int:
        return len(self.sizes)

    def present(self, block: int) -> bool:
        return self.arts is not None and bool(np.all(self.arts[:, block] >= 0))


_SCALAR_JOINTS = (int(JointType.PRISMATIC), int(JointType.REVOLUTE))
"""The joints of one coordinate, the only ones a constraint mimic (one relation, not componentwise) can couple."""


@dataclass(frozen=True, eq=False)
class MimicRelations:
    """The model's mimics, both of its representations resolved into one relation a record: ``q_follower = coef0 +
    coef1 q_reference`` between coordinate ``component`` of two joints, its velocity ``coef1`` times the reference's.

    - A constraint mimic (``Model.constraint_mimic_*``, ``add_constraint_mimic``) is one record, in its order, from the
      first: ``joint0`` follows ``joint1``. It couples two one-coordinate joints (as SolverMuJoCo's ``mjEQ_JOINT``),
      else it is kept and marked unsupported.
    - A joint-owned mimic (``Model.joint_mimic_joint`` / ``joint_mimic_coeffs``, ``set_joint_mimic``, which the URDF and
      USD importers call) is one record per coordinate after them: the joint follows ``joint_mimic_joint``,
      componentwise, as every upstream solver reads it, and it is always enabled.
    - A follower that has a constraint mimic keeps that one only: no second row for one joint (SolverMuJoCo's rule).

    A record's coefficients and enable bit are the model's (:meth:`coefficients`); its joints and coordinate are
    static.
    """

    follower: np.ndarray
    """Each record's follower joint."""
    reference: np.ndarray
    """Each record's reference joint."""
    component: np.ndarray
    """Each record's coordinate within both joints."""
    supported: np.ndarray
    """Whether each record's joints admit it (a constraint mimic between joints of one coordinate)."""
    constraints: int
    """The records from constraint mimics: the first ones."""

    @property
    def count(self) -> int:
        return int(self.follower.size)

    @classmethod
    def of(cls, model: Model) -> MimicRelations:
        """The model's mimics (both representations), resolved once."""
        none = np.zeros(0, dtype=np.int32)
        constraints = int(model.constraint_mimic_count or 0)
        follower = model.constraint_mimic_joint0.numpy() if constraints else none
        reference = model.constraint_mimic_joint1.numpy() if constraints else none
        owned, owned_reference, component = none, none, none
        supported = np.zeros(constraints, dtype=bool)
        if model.joint_count:
            joint_type, references = model.joint_type.numpy(), model.joint_mimic_joint.numpy()
            valid = (follower >= 0) & (reference >= 0)
            supported[valid] = np.isin(joint_type[follower[valid]], _SCALAR_JOINTS) & np.isin(
                joint_type[reference[valid]], _SCALAR_JOINTS
            )
            owned = np.flatnonzero(references >= 0)
            owned = owned[~np.isin(owned, follower)]
            joint, component = host_index.expand(model.joint_dof_dim.numpy()[owned].sum(axis=1))
            owned = owned[joint]
            owned_reference = references[owned]
        return cls(
            follower=np.concatenate((follower, owned)).astype(np.int32),
            reference=np.concatenate((reference, owned_reference)).astype(np.int32),
            component=np.concatenate((np.zeros(constraints, dtype=np.int32), component)).astype(np.int32),
            supported=np.concatenate((supported, np.ones(owned.size, dtype=bool))),
            constraints=constraints,
        )

    def coefficients(self, model: Model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each record's ``coef0``, ``coef1`` and enable bit, as the model holds them now."""
        owned = self.follower[self.constraints :]
        coeffs = model.joint_mimic_coeffs.numpy()[owned] if owned.size else np.zeros((0, 2), dtype=np.float32)
        if self.constraints:
            coef0, coef1 = model.constraint_mimic_coef0.numpy(), model.constraint_mimic_coef1.numpy()
            enabled = model.constraint_mimic_enabled.numpy()
        else:
            coef0 = coef1 = np.zeros(0, dtype=np.float32)
            enabled = np.zeros(0, dtype=bool)
        return (
            np.concatenate((coef0, coeffs[:, 0])).astype(np.float32),
            np.concatenate((coef1, coeffs[:, 1])).astype(np.float32),
            np.concatenate((enabled, np.ones(owned.size, dtype=bool))),
        )


def joint_forest(model: Model) -> TreePlan:
    """The forest of the model's articulation joints by their ancestry (``Model.joint_ancestor``); a joint
    outside every articulation stands alone."""
    if not model.joint_count:
        return TreePlan.build(np.zeros(0, dtype=np.int32))
    member = model.joint_articulation.numpy() >= 0
    try:
        return TreePlan.build(np.where(member, model.joint_ancestor.numpy(), -1))
    except ValueError as error:
        raise ValueError(f"SolverFeatherPGS: the model's joint ancestry is not a forest ({error})") from error


@dataclass(frozen=True)
class ForestPlan:
    """The model's articulation forest: topology, groups, root kinds, world mapping and body maps (frozen)."""

    cut: BodyCut
    """The cut that made the model a forest, and its links (:mod:`.body_cut`)."""
    joint_forest: TreePlan
    """The model's joint forest (:func:`joint_forest`)."""
    world_count: int
    """Worlds that hold an articulation (the largest articulation world plus one)."""
    mimics: MimicRelations
    """The model's mimics, both representations, one relation a record (:class:`MimicRelations`)."""

    # Articulations (host).
    articulation_dof_count_host: np.ndarray
    """Each articulation's tree coordinates."""
    articulation_dof_start_host: np.ndarray
    """Each articulation's first coordinate."""
    articulation_world: np.ndarray
    """Each articulation's world (a negative model world reads as world 0)."""
    articulation_joint_end_host: np.ndarray
    """Each articulation's end of its tree joints (a joint outside every tree may follow it)."""
    is_free_rigid_host: np.ndarray
    """Each articulation that is one free rigid body: a FREE joint without a parent that holds all of its tree's
    coordinates, so its other joints are welds; the welded bodies ride on the root and the tree's pose pass places
    them."""
    response_free_rigid_body_indices: np.ndarray
    """The root bodies of the free rigid bodies that respond (not prescribed)."""
    prescribed_articulation_host: np.ndarray
    """Each free rigid body the matrix-free formulation elides: all six coordinates kinematic, not its world's only
    response (its welded bodies follow its root)."""
    response_dof_count: np.ndarray
    """Each articulation's response coordinates: its tree coordinates, none where prescribed."""
    free_body_host: np.ndarray
    """Each articulation that is a free body: a free rigid body that responds (:attr:`is_free_rigid_host`, not
    prescribed), welded composites included. Its factor is its words (:data:`.factor.walk.free_words`), its integrate
    the free class's (:mod:`.free_bodies`) or, in a world the forest takes, its forest's."""

    # Articulations (device).
    prescribed_articulation: wp.array | None
    articulation_dof_count: wp.array | None
    """Each articulation's tree coordinates (``None`` without joints)."""
    articulation_dof_start: wp.array | None
    """Each articulation's first coordinate (``None`` without joints)."""
    articulation_max_dofs: int
    articulation_joint_end: wp.array | None
    articulation_response_dof_count: wp.array
    is_free_rigid: wp.array | None
    """:attr:`is_free_rigid_host` on the device (``None`` without joints)."""
    free_rigid_body_indices: wp.array | None
    """The root body of each free rigid body that responds (:attr:`response_free_rigid_body_indices` on the device)."""

    # Roots.
    free_root_joint_count: int
    free_root_joint_indices: wp.array | None
    """Every joint that roots a free tree (FREE or DISTANCE without a parent), standalone joints included."""
    articulation_root_dof_start: wp.array | None
    has_prescribed_response: bool

    # Free bodies.
    free_rigid_body_count: int
    has_free_rigid_bodies: bool
    has_mixed_contacts: bool
    """A world holds both a free rigid body and another responding articulation."""
    has_non_free_articulations: bool
    free_rigid_per_world: np.ndarray
    """Responding free rigid bodies per world (at least one entry)."""

    # Coordinate trees (host), ascending by root joint.
    coordinate_forest: TreePlan
    """The root cut: the joint forest with every joint above all coordinates cut from its children, so each of them
    roots a tree. A tree is a root with coordinates and its subtree, which keeps the welds below its root; a joint
    above every coordinate is a root of its own without any."""
    tree_root: np.ndarray
    """Each tree's root joint."""
    tree_shape: np.ndarray
    """Each tree's shape: equal for trees of equal parents, joint types and axes in depth-first order."""
    tree_first: np.ndarray
    """Each tree's first coordinate. A tree's coordinates need not be a range: breadth-first joints interleave trees."""
    tree_size: np.ndarray
    """Each tree's coordinates."""
    tree_articulation: np.ndarray
    """Each tree's articulation."""
    world_tree_start: np.ndarray
    world_trees: np.ndarray
    """Each world's trees: ``world_trees[world_tree_start[w] : world_tree_start[w + 1]]``."""
    body_tree: np.ndarray
    """Each body's tree, ``-1`` where no solved coordinate moves it."""

    # World classes (host).
    world_laws: np.ndarray
    """The row laws present in each world (:class:`RowLaw` bits)."""
    world_class: np.ndarray
    """Each world's class among :attr:`world_classes`."""
    world_classes: tuple[WorldClass, ...]
    """The world classes, by their first world."""
    contact_hub: bool
    """Whether a contact can join a free body to a tree of its world that is not one: every contact on a free body
    touches all six of its coordinates and every row of a tree shares its tree, so such a contact joins two cliques of
    conflicting rows into one, a level whose rows all couple: the split law's. Free bodies that touch each other
    color into exact levels (the colored units)."""
    shape: ClassShape

    # Size groups.
    size_groups: list
    """Response coordinate counts, descending."""
    n_arts_by_size: dict
    group_to_art: dict
    """Each size group's articulations, by topology and ascending within one."""
    art_group_idx: wp.array | None
    group_to_art_host: dict
    """Each size group's articulations by group index, on the host."""
    rest_articulations: np.ndarray
    rest_topologies: np.ndarray
    """The articulations without coordinates, equal trees side by side, and the bounds of each run."""
    size_topologies: dict
    """Each size group's ranges of equal trees (one shape and one set of index tables, :func:`_by_topology`): bounds
    into its group indices, one range for one topology."""
    """Each articulation's index in its size group (``-1`` without response)."""
    free_body_inertia_sizes: frozenset
    """Size groups of free rigid bodies only (:attr:`ClassShape.free`)."""
    crba_dof_joint_offset_by_size: dict
    """Per topology-compatible size group, each coordinate's joint as an offset from the articulation's first."""
    diagonal_mass_sizes: frozenset
    """Size groups whose every tree has one coordinate (stars): their fill-free factor pattern is diagonal."""

    # Worlds.
    art_to_world: wp.array | None
    world_response_group_art_start: dict
    world_response_group_to_art: dict
    max_world_dofs: int
    """The widest world's response coordinates (the matrix-free formulation's world mapping)."""
    articulation_world_dof_offset: wp.array
    world_dof_count: wp.array
    world_dof_indices: wp.array

    # Bodies.
    body_to_joint: wp.array | None
    body_to_articulation: wp.array | None
    body_has_response_dofs: wp.array | None
    body_response_dof_mask: wp.array | None
    body_single_response_dof: wp.array | None

    @classmethod
    def build(cls, cut: BodyCut, joint_forest: TreePlan, kinematic_dof_mask: np.ndarray) -> ForestPlan:
        """Build the plan from the forest model's topology.

        Args:
            cut: The body cut, whose :attr:`~.body_cut.BodyCut.model` is the model.
            joint_forest: The model's joint forest (:func:`joint_forest`).
            kinematic_dof_mask: Each coordinate the body flags make kinematic, at construction.
        """
        model = cut.model
        plan = SimpleNamespace(cut=cut, joint_forest=joint_forest, mimics=MimicRelations.of(model))
        free_root = None
        if model.joint_count:
            # The one root rule: a FREE or DISTANCE joint without a parent roots a free tree.
            joint_type = model.joint_type.numpy()
            free_root = ((joint_type == JointType.FREE) | (joint_type == JointType.DISTANCE)) & (
                model.joint_parent.numpy() < 0
            )
        _articulations(plan, model, kinematic_dof_mask, free_root, cut.linked)
        plan.prescribed_articulation = wp.array(plan.prescribed_articulation_host, dtype=wp.int32, device=model.device)
        plan.has_prescribed_response = bool(np.any(plan.prescribed_articulation_host != 0))
        _coordinates(plan, model)
        _roots(plan, model, free_root)
        _size_groups(plan, model)
        _world_mapping(plan, model)
        _body_maps(plan, model)
        _free_bodies(plan, model)
        _coordinate_trees(plan, model)
        _world_classes(plan, model)
        _mass_schedules(plan, model)
        _world_size_groups(plan, model)
        _world_response_mapping(plan, model)
        _class_shape(plan)
        return cls(**vars(plan))


def _articulations(plan, model, kinematic_dof_mask, free_root, linked):
    """Each articulation's tree joints, coordinates, world, free body and prescribed response. A linked tree's rows are
    the bilateral block's, so a body on one is neither free nor prescribed: its rows and its kinematic armature stay in
    the block's reach."""
    articulation_count = model.articulation_count
    articulation_dof_count = np.zeros(articulation_count, dtype=np.int32)
    articulation_dof_start = np.zeros(articulation_count, dtype=np.int32)
    articulation_world = np.zeros(articulation_count, dtype=np.int32)
    is_free_rigid = np.zeros(articulation_count, dtype=np.int32)
    free_rigid_body_indices = np.zeros(0, dtype=np.int32)

    if articulation_count:
        if model.articulation_world is None:
            articulation_world = np.arange(articulation_count, dtype=np.int32)
        else:
            articulation_world = model.articulation_world.numpy().astype(np.int32, copy=True)
            articulation_world[articulation_world < 0] = 0

    articulation_joint_end = np.zeros(articulation_count, dtype=np.int32)
    if articulation_count and model.joint_count:
        articulation_start = model.articulation_start.numpy()
        joint_qd_start = model.joint_qd_start.numpy()
        joint_type = model.joint_type.numpy()
        joint_child = model.joint_child.numpy()

        first_joint = articulation_start[:articulation_count]
        last_joint = articulation_start[1 : articulation_count + 1]

        # An articulation's range may hold joints outside every tree behind its own, and only those: its members must
        # open it, as many preceding each one as joints do.
        joint_articulation = model.joint_articulation.numpy()
        range_art, position = host_index.expand(np.maximum(last_joint - first_joint, 0))
        member = joint_articulation[first_joint[range_art] + position] == range_art
        member_count = np.bincount(range_art[member], minlength=articulation_count)
        members_before = host_index.segmented_rank(range_art, member)
        stray = np.flatnonzero(member & (members_before != position))
        if stray.size:
            art = int(range_art[stray[0]])
            j = int(first_joint[art] + position[stray[0]])
            tree_end = int(first_joint[art] + members_before[stray[0]])
            raise ValueError(
                f"SolverFeatherPGS: articulation {art}'s joints are not contiguous (joint {j} follows a foreign joint "
                f"at {tree_end}). The ModelBuilder guarantees contiguity; this model is malformed."
            )
        articulation_joint_end[:] = first_joint + member_count

        articulation_dof_start[:] = joint_qd_start[first_joint]
        articulation_dof_count[:] = joint_qd_start[articulation_joint_end] - articulation_dof_start
        # A free rigid body: a FREE joint that roots a free tree and holds all of its coordinates, so the joints below
        # it are welds and the tree moves as one body (a one-joint articulation is the case without welds).
        whole = np.flatnonzero(articulation_dof_count == 6)
        root = first_joint[whole]
        free = whole[free_root[root] & (joint_type[root] == int(JointType.FREE)) & ~linked[whole]]
        is_free_rigid[free] = 1
        free_rigid_body_indices = joint_child[first_joint[free]]

    prescribed = np.zeros(articulation_count, dtype=np.int32)
    if articulation_count and model.joint_count:
        candidates = np.zeros(articulation_count, dtype=np.int32)
        # A free rigid body's six coordinates are its root's: all kinematic, it is prescribed and its welds follow.
        free = np.flatnonzero(is_free_rigid != 0)
        free_dofs = articulation_dof_start[free, None] + np.arange(6)
        candidates[free[np.all(kinematic_dof_mask[free_dofs] != 0, axis=1)]] = 1

        # Never elide the only response articulation in a world. Such
        # worlds retain the exact large-armature kinematic fallback.
        retained_response = np.zeros(int(np.max(articulation_world)) + 1, dtype=bool)
        retained_response[articulation_world[(articulation_dof_count > 0) & (candidates == 0)]] = True
        prescribed[(candidates != 0) & retained_response[articulation_world]] = 1

    response_dof_count = articulation_dof_count.copy()
    response_dof_count[prescribed != 0] = 0
    free_articulations = np.nonzero(is_free_rigid != 0)[0]
    free_bodies = np.asarray(free_rigid_body_indices, dtype=np.int32)
    response_free_rigid_body_indices = free_bodies[prescribed[free_articulations] == 0]

    arrays = {
        "articulation_dof_count_host": articulation_dof_count,
        "articulation_dof_start_host": articulation_dof_start,
        "articulation_world": articulation_world,
        "is_free_rigid_host": is_free_rigid,
        "response_free_rigid_body_indices": response_free_rigid_body_indices,
        "prescribed_articulation_host": prescribed,
        "response_dof_count": response_dof_count,
        "free_body_host": (is_free_rigid != 0) & (response_dof_count == 6),
        "articulation_joint_end_host": articulation_joint_end,
    }
    for name, array in arrays.items():
        array.setflags(write=False)
        setattr(plan, name, array)
    plan.world_count = int(np.max(articulation_world)) + 1 if articulation_count else 0


def _coordinates(plan, model):
    """Each articulation's tree coordinate count and start on the device, and the largest count."""
    plan.articulation_dof_count = None
    plan.articulation_dof_start = None
    plan.articulation_max_dofs = 0
    if model.joint_count:
        articulation_count = model.articulation_count
        dof_count = plan.articulation_dof_count_host
        plan.articulation_dof_count = wp.array(dof_count, dtype=wp.int32, device=model.device)
        plan.articulation_dof_start = wp.array(plan.articulation_dof_start_host, dtype=wp.int32, device=model.device)
        plan.articulation_max_dofs = int(np.max(dof_count)) if articulation_count else 0


def _roots(plan, model, free_root):
    """The free-root joints and each articulation's root (the one root rule, :meth:`ForestPlan.build`)."""
    if model.joint_count:
        free_root_joint_indices = np.flatnonzero(free_root).astype(np.int32, copy=False)
        plan.free_root_joint_count = int(free_root_joint_indices.size)
        plan.free_root_joint_indices = (
            wp.array(free_root_joint_indices, dtype=wp.int32, device=model.device)
            if plan.free_root_joint_count
            else None
        )
    else:
        plan.free_root_joint_count = 0
        plan.free_root_joint_indices = None

    if not model.articulation_count or not model.joint_count:
        plan.articulation_root_dof_start = None
        return

    root_joint = model.articulation_start.numpy()[: model.articulation_count]
    root_dof_start = model.joint_qd_start.numpy()[root_joint].astype(np.int32, copy=False)
    plan.articulation_root_dof_start = wp.array(root_dof_start, dtype=wp.int32, device=model.device)


def _equal_ids(lengths: np.ndarray, rows) -> np.ndarray:
    """Equal ids for equal items whose keys are rows of varying length: ``rows(members, length)`` gives the key rows of
    the items ``members`` of one ``length``. Ids count up by length, then by key."""
    ids = np.zeros(lengths.size, dtype=np.int64)
    found = 0
    for length in np.unique(lengths):
        members = np.flatnonzero(lengths == length)
        inverse = row_ids(rows(members, int(length)))
        ids[members] = found + inverse
        found += int(inverse.max()) + 1
    return ids


def _shapes(model, parent: np.ndarray, first, lengths: np.ndarray, order=None) -> np.ndarray:
    """Equal ids for equal trees: tree ``t`` is the joints ``order[first[t] : first[t] + lengths[t]]`` (``order`` the
    identity by default), parents first; its key is each joint's parent as a position in the tree (``-1`` for a parent
    outside it: a tree stops at its articulation), type and axes."""
    kinds, dimensions = model.joint_type.numpy(), model.joint_dof_dim.numpy()
    order = np.arange(parent.size) if order is None else order
    position = np.full(parent.size, -1, dtype=np.int64)
    tree = np.full(parent.size, -1, dtype=np.int64)

    def rows(members, length):
        table = order[first[members, None] + np.arange(length)]
        position[table], tree[table] = np.arange(length), members[:, None]
        above = np.maximum(parent[table], 0)
        local = np.where((parent[table] >= 0) & (tree[above] == members[:, None]), position[above], -1)
        return np.concatenate((local, kinds[table], dimensions[table].reshape(members.size, -1)), axis=1)

    return _equal_ids(lengths, rows)


def _by_topology(plan, model, arts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The articulations ``arts`` of a size group, ascending, with equal trees side by side (ascending among them),
    and the bounds of each run of equal trees. Equal trees have one shape (:func:`_shapes`) and one set of index tables
    (:func:`.tree_kinetic_plan.index_tables`: a held group's kernels read both from the group's one copy), so trees of
    one shape whose bodies or coordinates are laid out differently take runs of their own. A group of one topology
    keeps its order."""
    first = model.articulation_start.numpy()[arts]
    lengths = plan.articulation_joint_end_host[arts] - first

    def tables(members, length):
        return np.concatenate(list(index_tables(model, first[members, None] + np.arange(length)).values()), axis=1)

    equal = row_ids(
        np.stack((_shapes(model, model.joint_ancestor.numpy(), first, lengths), _equal_ids(lengths, tables)), axis=1)
    )
    return arts[np.argsort(equal, kind="stable")], host_index.offsets(np.bincount(equal), np.int64)


def _size_groups(plan, model):
    """Response-size groups, without modifying physical topology."""
    plan.art_group_idx = None
    plan.group_to_art = {}
    plan.group_to_art_host = {}
    plan.size_topologies = {}
    plan.rest_articulations, plan.rest_topologies = np.zeros(0, np.int32), np.zeros(1, np.int32)
    if not model.articulation_count or not model.joint_count:
        plan.size_groups = []
        plan.n_arts_by_size = {}
        plan.free_body_inertia_sizes = frozenset()
        plan.articulation_response_dof_count = wp.zeros(model.articulation_count, dtype=wp.int32, device=model.device)
        return

    response_dof_count = plan.response_dof_count
    # Each size group holds its articulations by topology, ascending within one, the groups by descending size.
    negated_sizes, group = np.unique(-response_dof_count, return_inverse=True)
    bounds, order = host_index.group_by(group, negated_sizes.size)
    art_group_idx = np.full(response_dof_count.size, -1, dtype=np.int32)
    group_to_art = {}
    for g, size in enumerate(negated_sizes):
        if size < 0:
            arts, plan.size_topologies[int(-size)] = _by_topology(plan, model, order[bounds[g] : bounds[g + 1]])
            art_group_idx[arts] = np.arange(arts.size)
            group_to_art[int(-size)] = arts.astype(np.int32)
    rest = np.flatnonzero(plan.articulation_dof_count_host == 0)
    if rest.size:
        plan.rest_articulations, plan.rest_topologies = _by_topology(plan, model, rest)
    plan.group_to_art_host = group_to_art
    solve_sizes = list(group_to_art)
    plan.size_groups = solve_sizes
    plan.n_arts_by_size = {size: int(group_to_art[size].size) for size in solve_sizes}

    plan.articulation_response_dof_count = wp.array(response_dof_count, dtype=wp.int32, device=model.device)
    plan.art_group_idx = wp.array(art_group_idx, dtype=wp.int32, device=model.device)
    plan.group_to_art = {
        size: wp.array(group_to_art[size], dtype=wp.int32, device=model.device) for size in solve_sizes
    }
    # The size groups of free rigid bodies only, whole groups (:attr:`ClassShape.free`).
    plan.free_body_inertia_sizes = frozenset(
        size for size in solve_sizes if np.all(plan.is_free_rigid_host[group_to_art[size]] != 0)
    )


def _world_mapping(plan, model):
    """Articulation-to-world mappings."""
    plan.articulation_joint_end = None
    if not model.articulation_count:
        plan.art_to_world = None
        return

    plan.art_to_world = wp.array(plan.articulation_world, dtype=wp.int32, device=model.device)
    plan.articulation_joint_end = wp.array(plan.articulation_joint_end_host, dtype=wp.int32, device=model.device)


def _body_maps(plan, model):
    """Each body's tree joint, articulation and response support (:func:`.body_mapping.build_body_maps`)."""
    maps = dict.fromkeys(field.name for field in BODY_MAPS)
    if model.body_count and model.articulation_count:
        (
            body_to_joint,
            body_to_articulation,
            body_has_response_dofs,
            body_response_dof_mask,
            body_single_response_dof,
        ) = build_body_maps(
            model.body_count,
            model.joint_child.numpy(),
            plan.joint_forest,
            model.joint_qd_start.numpy(),
            model.articulation_start.numpy(),
            plan.articulation_joint_end_host,
            plan.articulation_dof_start_host,
            plan.response_dof_count,
        )
        SolverArrays(None, model.device).upload(
            BODY_MAPS,
            owner=maps,
            body_to_joint=body_to_joint,
            body_to_articulation=body_to_articulation,
            body_has_response_dofs=body_has_response_dofs,
            body_response_dof_mask=body_response_dof_mask,
            body_single_response_dof=body_single_response_dof,
        )
    for name, array in maps.items():
        setattr(plan, name, array)


def _free_bodies(plan, model):
    """Free-rigid execution metadata."""
    # Free rigid bodies per world: they bound a world's contact units per color (sweep_units.capable_worlds).
    plan.free_rigid_per_world = np.zeros(max(int(model.world_count), 1), dtype=np.int64)
    if not model.articulation_count or not model.joint_count:
        plan.has_free_rigid_bodies = False
        plan.has_mixed_contacts = False
        plan.has_non_free_articulations = False
        plan.is_free_rigid = None
        plan.free_rigid_body_indices = None
        plan.free_rigid_body_count = 0
        return

    is_free_rigid = plan.is_free_rigid_host
    solve_mask = plan.response_dof_count > 0
    free_mask = is_free_rigid != 0
    plan.free_rigid_body_count = len(plan.response_free_rigid_body_indices)
    plan.has_free_rigid_bodies = plan.free_rigid_body_count > 0

    articulation_world = plan.articulation_world
    free_worlds = set(articulation_world[solve_mask & free_mask])
    nonfree_worlds = set(articulation_world[solve_mask & ~free_mask])
    plan.has_mixed_contacts = bool(free_worlds & nonfree_worlds)
    # Solve-mask-aware: zero-DOF (kinematic-only) articulations are excluded
    # from the solve size groups, so they must not count as non-free
    # articulations when selecting the patch routes.
    plan.has_non_free_articulations = bool(np.any(solve_mask & ~free_mask))
    free_world = articulation_world[solve_mask & free_mask]
    free_world = free_world[free_world >= 0]
    plan.free_rigid_per_world = np.bincount(free_world, minlength=plan.free_rigid_per_world.size)
    plan.is_free_rigid = wp.array(is_free_rigid, dtype=wp.int32, device=model.device)
    plan.free_rigid_body_indices = wp.array(plan.response_free_rigid_body_indices, dtype=wp.int32, device=model.device)


def _coordinate_trees(plan, model):
    """The root cut and its coordinate trees: each articulation's joints once the joints above every coordinate are cut
    away, so a root without coordinates is no node and each joint below it roots a tree (a fixed-base star becomes one
    tree a key). Only a common tree couples two coordinates in the mass matrix, so a tree is a vertex of the rows' graph
    (rows are its edges). The mass matrix stops at an articulation, and so does a tree, whatever the ancestry says. A
    prescribed articulation responds with nothing and holds none."""
    forest = plan.joint_forest
    joint_articulation = model.joint_articulation.numpy()
    joint_qd_start = model.joint_qd_start.numpy()
    member = joint_articulation >= 0
    dofs = np.zeros(forest.count, dtype=np.int32)
    dofs[member] = np.where(plan.response_dof_count[joint_articulation[member]] > 0, np.diff(joint_qd_start)[member], 0)

    def rooted_above(above, joint):
        return np.where((dofs[above] > 0) & (joint_articulation[above] == joint_articulation[joint]), above, joint)

    # Each joint's topmost ancestor with coordinates, or itself: its tree's root, or a joint above every coordinate,
    # whose children the cut makes roots.
    joints = np.arange(forest.count)
    root = forest.scan_down(joints, rooted_above)
    cut = TreePlan.build(np.where(root == joints, -1, forest.parent), dofs)
    roots = cut.roots[dofs[cut.roots] > 0]
    solved = dofs > 0
    tree_articulation = joint_articulation[roots].astype(np.int32)
    world_tree_start, world_trees = host_index.group_by(plan.articulation_world[tree_articulation], plan.world_count)
    joint_child = model.joint_child.numpy()
    plan.coordinate_forest, plan.tree_root = cut, roots
    joint_tree = _joint_tree(plan)
    body_tree = np.full(model.body_count, -1, dtype=np.int32)
    owned = member & (joint_child >= 0)
    body_tree[joint_child[owned]] = joint_tree[owned]
    arrays = {
        "tree_root": roots.astype(np.int32),
        "tree_shape": _shapes(model, cut.parent, cut.dfs_position[roots], cut.subtree_size[roots], cut.dfs_order),
        "tree_first": joint_qd_start[roots].astype(np.int32),
        "tree_size": np.bincount(joint_tree[solved], dofs[solved], roots.size).astype(np.int32),
        "tree_articulation": tree_articulation,
        "world_tree_start": world_tree_start.astype(np.int32),
        "world_trees": world_trees.astype(np.int32),
        "body_tree": body_tree,
    }
    for name, array in arrays.items():
        array.setflags(write=False)
        setattr(plan, name, array)


def _joint_tree(plan) -> np.ndarray:
    """Each joint's tree, ``-1`` for a joint above every coordinate or outside every tree."""
    cut = plan.coordinate_forest
    tree = np.full(cut.count, -1, dtype=np.int64)
    tree[plan.tree_root] = np.arange(plan.tree_root.size)
    return tree[cut.root_of]


def _world_classes(plan, model):
    """The row laws present in each world, and the world classes: worlds of equal tree shapes and equal laws."""
    laws = np.zeros(plan.world_count, dtype=np.int32)
    tree_world = plan.articulation_world[plan.tree_articulation]

    def present(law, trees):
        laws[distinct(tree_world[trees[trees >= 0]])] |= int(law)

    plan.contact_hub = _contact_laws(plan, model, laws) if model.shape_contact_pair_count else False
    if model.joint_count:
        joint_tree = _joint_tree(plan)
        limited = np.flatnonzero(np.isin(model.joint_type.numpy(), _LIMITED_JOINTS) & (joint_tree >= 0))
        joint, axis = host_index.expand(model.joint_dof_dim.numpy()[limited].sum(axis=1))
        dof = model.joint_qd_start.numpy()[limited[joint]] + axis
        trees = joint_tree[limited[joint]]
        bounded = (np.abs(model.joint_limit_lower.numpy()[dof]) < NO_LIMIT) | (
            np.abs(model.joint_limit_upper.numpy()[dof]) < NO_LIMIT
        )
        present(RowLaw.LIMIT, trees[bounded])
        for joints in (plan.mimics.follower, plan.mimics.reference):
            present(RowLaw.MIMIC, joint_tree[joints[joints >= 0]])
    if plan.cut.tree_primary.size:
        np.bitwise_or.at(laws, plan.articulation_world[plan.cut.tree_primary], int(RowLaw.LINK))

    # A world's key: its trees' shapes, ascending, then its laws.
    counts = np.diff(plan.world_tree_start)
    by_world = plan.tree_shape[plan.world_trees]
    order = np.lexsort((by_world, np.repeat(np.arange(plan.world_count), counts)))
    ordered = by_world[order]

    def rows(members, length):
        table = ordered[plan.world_tree_start[members, None] + np.arange(length)]
        return np.concatenate((table, laws[members, None]), axis=1)

    # Classes by their first world.
    _, first, inverse = np.unique(_equal_ids(counts, rows), return_index=True, return_inverse=True)
    world_class = np.argsort(np.argsort(first))[inverse.reshape(-1)].astype(np.int32)
    bounds, worlds = host_index.group_by(world_class, first.size)
    classes = []
    for c in range(first.size):
        members = worlds[bounds[c] : bounds[c + 1]].astype(np.int32)
        head = members[0]
        shape = ordered[plan.world_tree_start[head] : plan.world_tree_start[head + 1]]
        members.setflags(write=False)
        classes.append(WorldClass(tuple(int(k) for k in shape), RowLaw(int(laws[head])), members))
    laws.setflags(write=False)
    world_class.setflags(write=False)
    plan.world_laws, plan.world_class, plan.world_classes = laws, world_class, tuple(classes)


def _contact_laws(plan, model, laws: np.ndarray) -> bool:
    """Add the contact row laws to each world's ``laws`` from the model's pairs, and return whether a contact can join
    a free body to a tree of its world that is not one (:attr:`ForestPlan.contact_hub`).

    A pair with a shape on a tree touches through a contact row of its larger tree's world, and holds a footprint (a
    spin row) where its body pair can touch at two points: two shape pairs, or one pair not limited to a single point.
    The pairs are counted by their shapes' categories, not enumerated
    (:func:`~newton._src.sim.shape_contact_pairs._shape_contact_pair_sums`), except those that need their shapes
    (:func:`~newton._src.sim.shape_contact_pairs._shape_contact_pair_touching`): a shape's on a tree of another world
    than its own, those of a shape outside every world on a tree with a shape on a tree of a world but world 0 (the
    larger tree's world is theirs), and a body's with two shapes of one-point pairs, which can make two one-point
    pairs with one other body.

    The enumerated pairs are sampled one world per group of worlds equal in their shapes' kinds and their bodies'
    trees: a tree of the shape's own world counts relative to the world's first tree, any other tree keeps its world
    apart. A group's representative's laws are its worlds'.
    """
    tree_world = plan.articulation_world[plan.tree_articulation]
    free_tree = plan.is_free_rigid_host[plan.tree_articulation] != 0
    shape_body, shape_world = model.shape_body.numpy(), model.shape_world.numpy()
    kinds = model.shape_type.numpy()
    soft = (model.shape_flags.numpy() & int(ShapeFlags.HYDROELASTIC)) != 0
    shape_tree = np.where(shape_body >= 0, plan.body_tree[np.maximum(shape_body, 0)], -1)
    has_tree = shape_tree >= 0
    own_tree, free = np.zeros_like(has_tree), np.zeros_like(has_tree)
    own_tree[has_tree] = tree_world[shape_tree[has_tree]] == shape_world[has_tree]
    free[has_tree] = free_tree[shape_tree[has_tree]]
    one_point = np.isin(kinds, _ONE_POINT_SHAPES)
    # A pair of shapes off the manifold kinds and not soft, one of them round, touches at one point.
    pointlike = ~np.isin(kinds, _MANIFOLD_SHAPES) & ~soft

    # A shape's laws are its tree's world's: its own world's, or world 0 for a shape outside every world, as for an
    # articulation outside every world. Pairs of such shapes are counted by their sides' categories: one on a tree of
    # a world puts its laws on the pair's world, one on a tree outside every world on world 0, one of each on world 0
    # in world 0 (elsewhere the larger tree decides, and those pairs are enumerated below).
    outside = shape_world < 0
    home = np.zeros_like(has_tree)
    home[has_tree] = tree_world[shape_tree[has_tree]] == np.maximum(shape_world[has_tree], 0)
    counted = ~has_tree | home
    category = (
        (home & ~outside).astype(np.int64)
        | ((home & outside).astype(np.int64) << 1)
        | (one_point.astype(np.int64) << 2)
        | ((~pointlike).astype(np.int64) << 3)
    )
    either = np.bitwise_or.outer(np.arange(16), np.arange(16))
    single = ((either & 4) != 0) & ((either & 8) == 0)
    in_world, outside_worlds = (either & 1) != 0, (either & 2) != 0
    sides_on_trees = (in_world & ~outside_worlds, outside_worlds & ~in_world, in_world & outside_worlds)
    for law, weight in ((RowLaw.CONTACT, np.ones_like(single)), (RowLaw.SPIN, ~single)):
        own, world_zero, both = (
            _shape_contact_pair_sums(model, category, (weight & trees).astype(np.int64), shape_mask=counted)
            for trees in sides_on_trees
        )
        laws[: own.size - 1] |= np.where(own[1 : laws.size + 1] > 0, int(law), 0).astype(laws.dtype)
        if world_zero.any() or both[1:2].any():
            laws[0] |= int(law)
    # A contact joins a free tree to one that is not free.
    side = np.where(has_tree, 1 + free, 0)
    hub = bool(_shape_contact_pair_sums(model, side, np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]])).any())

    # A body with two shapes that can touch at one point can hold two such pairs with one other body.
    shapes = _shape_contact_pair_shapes(model) & pointlike
    multiple = np.bincount(shape_body[shapes] + 1, minlength=int(shape_body.max(initial=-1)) + 2) > 1
    paired = shapes & multiple[shape_body + 1]
    first_tree = np.full(max(model.world_count, 1), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first_tree, shape_world[own_tree], shape_tree[own_tree])
    tree_code = np.where(
        own_tree, shape_tree - first_tree[np.maximum(shape_world, 0)], np.where(has_tree, -2 - shape_world, -1)
    )
    every = np.ones_like(counted)
    sides = (
        (~counted, every),
        (home & outside, home & ~outside & (shape_world != 0)),
        (paired & one_point, shapes),
        (paired, shapes & one_point),
    )
    sample = _shape_contact_pair_touching(model, sides, kinds, soft, tree_code, free)
    pairs = sample.pairs
    bodies = np.sort(shape_body[pairs], axis=1)
    pair_trees = np.where(bodies >= 0, plan.body_tree[np.maximum(bodies, 0)], -1)
    trees = pair_trees.max(axis=1)
    single = one_point[pairs].any(axis=1) & pointlike[pairs].all(axis=1)
    # A body pair's shape pairs: those of its world, or of every world when no body is the world's own.
    pair_body = row_ids(bodies)
    shared = np.bincount(pair_body, weights=np.where(sample.shared_bodies(bodies), sample.weights(), 1))[pair_body]
    bits = np.where(trees >= 0, int(RowLaw.CONTACT) | np.where((shared > 1) | ~single, int(RowLaw.SPIN), 0), 0)
    target = np.full(trees.size, -1, dtype=np.int64)
    target[trees >= 0] = tree_world[trees[trees >= 0]]
    # Laws on the representative's own trees are every world's of its group; others are their tree's world's.
    representative = np.full(trees.size, -2, dtype=np.int64)
    representative[sample.group >= 0] = sample.first[sample.group[sample.group >= 0]]
    replicated = (target == representative) & (bits != 0)
    group_bits = np.zeros(sample.first.size, dtype=laws.dtype)
    np.bitwise_or.at(group_bits, sample.group[replicated], bits[replicated].astype(laws.dtype))
    laws |= group_bits[sample.world_group[: laws.size]]
    direct = ~replicated & (bits != 0)
    np.bitwise_or.at(laws, target[direct], bits[direct].astype(laws.dtype))
    return hub


def _mass_schedules(plan, model):
    """Per topology-homogeneous size group: the coordinate-to-joint map and the star test."""
    plan.crba_dof_joint_offset_by_size = {}
    diagonal_mass_sizes: set[int] = set()
    plan.diagonal_mass_sizes = frozenset()
    if not model.articulation_count or not model.joint_count:
        return

    articulation_start = model.articulation_start.numpy()
    articulation_dof_start = plan.articulation_dof_start_host
    response_dof_count = plan.response_dof_count
    joint_qd_start = model.joint_qd_start.numpy()
    joint_ancestor = model.joint_ancestor.numpy()

    for size in plan.size_groups:
        arts = np.flatnonzero(response_dof_count == size)
        joint_start = articulation_start[arts]
        joint_count = np.maximum(articulation_start[arts + 1] - joint_start, 0)
        dof_start = articulation_dof_start[arts]
        # Each DOF's joint, as an offset from the articulation's first joint;
        # a later joint wins a DOF that an earlier one also spans.
        art, position = host_index.expand(joint_count)
        joint = joint_start[art] + position
        local_start = np.maximum(0, joint_qd_start[joint] - dof_start[art])
        local_end = np.minimum(size, joint_qd_start[joint + 1] - dof_start[art])
        entry, local_dof = host_index.expand(np.maximum(local_end - local_start, 0))
        offsets = np.full((arts.size, size), -1, dtype=np.int32)
        np.maximum.at(offsets, (art[entry], local_start[entry] + local_dof), position[entry].astype(np.int32))
        # One schedule serves the group only if every articulation has the first one's topology.
        compatible = bool(
            not np.any(offsets < 0) and np.all(offsets == offsets[0]) and np.all(joint_count == joint_count[0])
        )
        if compatible:
            parents = joint_ancestor[joint_start[:, None] + np.arange(joint_count[0])]
            parents = np.where(parents >= joint_start[:, None], parents - joint_start[:, None], -1).astype(np.int32)
            compatible = bool(np.all(parents == parents[0]))

        if compatible:
            reference_offsets = offsets[0]
            # A star: every tree of the group has one coordinate, so each entry of the mass matrix is a coordinate's own.
            if np.all(plan.tree_size[response_dof_count[plan.tree_articulation] == size] == 1):
                diagonal_mass_sizes.add(int(size))
            plan.crba_dof_joint_offset_by_size[int(size)] = wp.array(
                reference_offsets, dtype=wp.int32, device=model.device
            )

    plan.diagonal_mass_sizes = frozenset(diagonal_mass_sizes)


def _world_size_groups(plan, model):
    """Each size group's responding articulations by world (the fused diagonal accumulation's order)."""
    plan.world_response_group_art_start = {}
    plan.world_response_group_to_art = {}
    if not model.articulation_count or plan.art_to_world is None or plan.is_free_rigid is None:
        return

    device = model.device
    art_to_world_np = plan.art_to_world.numpy().astype(np.int32, copy=False)
    art_size_np = plan.response_dof_count.astype(np.int32, copy=False)
    world_count = max(int(plan.world_count), 0)
    for size in plan.size_groups:
        # The fused diagonal accumulator must retain every solved articulation:
        # each world's, in ascending order, one world after another.
        arts = np.flatnonzero(art_size_np == int(size))
        worlds = art_to_world_np[arts]
        in_range = (worlds >= 0) & (worlds < world_count)
        arts, worlds = arts[in_range], worlds[in_range]
        response_starts, order = host_index.group_by(worlds, world_count)
        response_flat_np = arts[order].astype(np.int32)
        plan.world_response_group_art_start[int(size)] = wp.array(response_starts, dtype=wp.int32, device=device)
        plan.world_response_group_to_art[int(size)] = wp.array(response_flat_np, dtype=wp.int32, device=device)


def _world_response_mapping(plan, model):
    """Compact per-world response offsets and global-DOF indices (the matrix-free formulation's)."""
    articulation_world = plan.articulation_world
    response_dof_count = plan.response_dof_count
    articulation_dof_start = plan.articulation_dof_start_host
    articulation_world_dof_offset = np.full(model.articulation_count, -1, dtype=np.int32)

    # Each world lists its response articulations' DOFs by ascending DOF start, ties by articulation.
    articulations = np.flatnonzero(response_dof_count > 0)
    articulations = articulations[
        np.lexsort((articulation_dof_start[articulations], articulation_world[articulations]))
    ]
    worlds = articulation_world[articulations]
    counts = response_dof_count[articulations].astype(np.int64)
    world_dof_count = np.zeros(plan.world_count, dtype=np.int64)
    np.add.at(world_dof_count, worlds, counts)
    world_offset = host_index.segmented_rank(worlds, counts)
    articulation_world_dof_offset[articulations] = world_offset

    world_dof_count = world_dof_count.astype(np.int32)
    plan.max_world_dofs = int(np.max(world_dof_count)) if len(world_dof_count) else 0
    padded_indices = np.full((plan.world_count, plan.max_world_dofs), -1, dtype=np.int32)
    entry, local_dof = host_index.expand(counts)
    padded_indices[worlds[entry], world_offset[entry] + local_dof] = (
        articulation_dof_start[articulations][entry] + local_dof
    )

    plan.articulation_world_dof_offset = wp.array(articulation_world_dof_offset, dtype=wp.int32, device=model.device)
    plan.world_dof_count = wp.array(world_dof_count, dtype=wp.int32, device=model.device)
    plan.world_dof_indices = wp.array(padded_indices, dtype=wp.int32, device=model.device)


def _class_shape(plan):
    sizes = tuple(int(size) for size in plan.size_groups)
    arts = np.full((plan.world_count, len(sizes)), -1, dtype=np.int32)
    groups, offsets, world_offset = arts.copy(), [], plan.articulation_world_dof_offset.numpy()
    for block, size in enumerate(sizes):
        members = plan.group_to_art_host[size]
        worlds, offset = plan.articulation_world[members], world_offset[members]
        if np.unique(worlds).size != worlds.size:
            arts = groups = None
        if arts is not None:
            arts[worlds, block], groups[worlds, block] = members, np.arange(members.size)
        offsets.append(int(offset[0]) if np.all(offset == offset[0]) else None)
    free = tuple(size in plan.free_body_inertia_sizes for size in sizes)
    plan.shape = ClassShape(sizes, free, arts, groups, tuple(offsets), int(plan.max_world_dofs))
