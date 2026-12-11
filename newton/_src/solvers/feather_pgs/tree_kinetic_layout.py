# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compile-time storage and coordinate contracts for cached tree dynamics."""

from dataclasses import dataclass

from .device_preludes import dual_native, lane_group, substitute


@dataclass(frozen=True)
class TreeLayout:
    bodies: int
    dofs: int
    entries: int
    inverse_width: int
    max_depth: int
    root_dofs: int
    permutation: tuple[int, ...]
    # Threads per tree. Small trees share a 32-thread block (two 16-lane
    # trees, eight 4-lane trees, ..., 32 one-lane trees) with warp-level
    # barriers; 64 gives a tree
    # two warps (more than 32 bodies, or heavy chains packed into two warps);
    # 0 selects one tree per block of the warps its bodies need. A tree of more
    # than 64 bodies takes 64: every stage strides its bodies over the lanes,
    # and only the depth-level scans fit it (tree_scan.choose_schedule).
    lanes: int = 0
    # A forest: local body index of every root (one tree: (0,)), each root's
    # coordinate count (0 fixed, 6 free, or a joint's), its coordinate offset
    # within the group, its factor family size (0 for a prescribed root) and
    # whether the whole group is one articulation.
    roots: tuple[int, ...] = (0,)
    root_coordinates: tuple[int, ...] = ()
    root_offsets: tuple[int, ...] = (0,)
    root_families: tuple[int, ...] = ()
    # Per root, whether it stands on a free joint. Any other root's coordinates
    # are a joint's, which the stages treat as a descendant's.
    free_roots: tuple[bool, ...] = ()
    # Per root, whether it is a free body on its words (a one-body free rigid body, forest_plan's free_body_host):
    # no walk holds it; the predictor answers its force by its words, the finish
    # leaves its change by them, the publication forms them.
    words_roots: tuple[bool, ...] = ()
    # A joint with its own bias acceleration: a D6 whose axes form a chain
    # (linear and angular axes, or several angular ones). The motion scan
    # then reads each joint's own bias instead of taking it as zero.
    own_bias: bool = False
    # Whether a block's state lies in shared memory, as the stage keeps it on
    # the group's launch (:func:`.tree_kinetic_state.held_stage`), else in the
    # plan's global scratch.
    staged: bool = True
    # Whether a tree of the group can rest (a slot of the rest law, :mod:`.sleep`): its held kernels then pass a
    # tree asleep for :data:`.sleep.HELD_SUBSTEPS` substeps (the group's ``rest_slot``, :data:`.tree_kinetic_state.GROUP_TREES`).
    rests: bool = False

    def __post_init__(self):
        if not (self.bodies >= 1 and self.dofs >= 0 and 0 <= self.max_depth < self.bodies):
            raise ValueError("Cached trees require bodies, coordinates and a depth below the bodies")
        if not self.root_coordinates:
            object.__setattr__(self, "root_coordinates", (self.root_dofs,))
        if not self.root_families:
            object.__setattr__(self, "root_families", (self.dofs,))
        if not self.free_roots:
            object.__setattr__(self, "free_roots", tuple(c == 6 for c in self.root_coordinates))
        if not (
            len(self.roots)
            == len(self.root_coordinates)
            == len(self.root_offsets)
            == len(self.root_families)
            == len(self.free_roots)
        ):
            raise ValueError("Cached forest roots need one coordinate count, offset, family and kind each")
        if self.roots[0] != 0 or any(
            c != 6 if free else not 0 <= c <= self.dofs
            for c, free in zip(self.root_coordinates, self.free_roots, strict=True)
        ):
            raise ValueError("Cached forest roots start at body 0 and are fixed, free or a joint's coordinates")
        if self.lanes == 0:
            object.__setattr__(self, "lanes", 64 if self.bodies > 32 else 32)
        if self.lanes not in (1, 2, 4, 8, 16, 32, 64) or self.lanes < min(self.bodies, 64):
            raise ValueError("Cached tree lanes must be a power of two covering every body, or 64")
        if self.root_dofs != self.root_coordinates[0] or self.root_dofs > self.dofs:
            raise ValueError("Cached trees require their root's coordinate count")
        if sorted(self.permutation) != list(range(self.dofs)):
            raise ValueError("Cached trees require a complete factor-coordinate permutation")
        if not (self.dofs <= self.entries <= self.dofs * (self.dofs + 1) // 2):
            raise ValueError("Invalid packed lower operator size")
        if not min(1, self.dofs) <= self.inverse_width <= self.dofs:
            raise ValueError("Invalid inverse-column support width")

    # A tree's block of words (the state kernels', tree_kinetic_state.get_state_kernel): each body's pose (7 words)
    # and bias acceleration (6) together, BODY_WORDS a body from word 0; each body's twist (6) from motion_offset; the
    # axes (6 a coordinate) from axis_offset; each root's origin and shift (3 each) from origin_offset. The
    # publication's outputs take the words its inputs leave, so a block holds them once: a body's inertia record (13
    # words) lies on its own pose and bias acceleration, its bias wrench (6) on its own twist. A body's lane loads the
    # three before it stores the two, and no other lane reads them after the motion scan. The block is the launch's
    # on-chip memory a tree, which bounds the trees a multiprocessor keeps in flight.
    BODY_WORDS = 13
    ACCELERATION_WORD = 7

    @property
    def motion_offset(self):
        return self.BODY_WORDS * self.bodies

    @property
    def axis_offset(self):
        # A root-only free body has more coordinates than bodies.
        return max(19 * self.bodies, 6 * self.dofs)

    @property
    def wrench_offset(self):
        return self.motion_offset

    @property
    def moment_offset(self):
        return 0

    @property
    def origin_offset(self):
        return self.axis_offset + 6 * self.dofs

    @property
    def total(self):
        """Words of a tree's state block."""
        return self.origin_offset + 6 * len(self.roots)

    @property
    def rounds(self):
        return max(1, self.max_depth.bit_length())

    @property
    def forest(self):
        return len(self.roots) > 1

    @property
    def free_root_count(self):
        return sum(self.free_roots)

    @property
    def free_root(self):
        """Whether the first root stands on a free joint."""
        return self.free_roots[0]

    @property
    def pack(self):
        """Trees per 32-thread block."""
        return 32 // self.lanes if self.lanes < 32 else 1

    @property
    def block(self):
        """Threads per block."""
        return 64 if self.lanes == 64 else 32

    def sizes(self):
        """Every size a native template names, by its ``$NAME``."""
        return {
            "LANES": self.lanes,
            # Window sums of 1, 2, 4, ... lanes a lane group can hold (interval reductions).
            "WINDOWS": self.lanes.bit_length() if self.lanes <= 32 else 6,
            "PACK": self.pack,
            "BODIES": self.bodies,
            "DOFS": self.dofs,
            "NNZ": self.entries,
            "INVERSE_WIDTH": self.inverse_width,
            "ROOT_DOFS": self.root_dofs,
            "ROUNDS": self.rounds,
            "LAST_PARENT": self.max_depth - 1,
            "MOTION": self.motion_offset,
            "BODY_WORDS": self.BODY_WORDS,
            "ACCELERATION_WORD": self.ACCELERATION_WORD,
            "SIX_BODIES": 6 * self.bodies,
            "SIX_BODIES_PLUS3": 6 * self.bodies + 3,
            "AXIS": self.axis_offset,
            "WRENCH": self.wrench_offset,
            "MOMENT": self.moment_offset,
            "ORIGIN": self.origin_offset,
            "TOTAL": self.total,
            "ROOT_COUNT": len(self.roots),
            "FREE_ROOTS": self.free_root_count,
            "WHITE": 6 * self.bodies + self.dofs,
            "PRED_SCRATCH": 6 * self.bodies + 2 * self.dofs,
        }

    def render(self, source, **fragments):
        """Fill a native template with the layout's sizes and the caller's code fragments.

        The layout supplies sizes only. Each fragment is code its owner
        composed, placed at the template's ``$NAME`` slot of the same name
        after its own sizes are filled; one substitution pass places them all,
        so no fragment is searched for, reordered or rewritten afterwards.
        """
        sizes = self.sizes()
        clashes = sizes.keys() & fragments.keys()
        if clashes:
            raise ValueError(f"Native fragments shadow layout sizes: {sorted(clashes)}")
        return substitute(source, sizes, **{name: substitute(text, sizes) for name, text in fragments.items()})

    def native(self, source, *, preludes=(), **fragments):
        """Render a native template (see :meth:`render`) after the tree's lane group of :attr:`lanes` threads and
        the ``preludes`` its fragments call.

        A tree of fewer than 32 lanes shares a warp with others (one per ``SUB``); a tree of 32 lanes owns its
        warp and a tree of 64 its block (:func:`~.device_preludes.lane_group`).
        """
        return dual_native(self.render(source, **fragments), preludes=(lane_group(self.lanes), *preludes))


# The 44-body, 43-coordinate free-root chain the kernels were first written for;
# the default layout argument and the unpacked helpers' reference.
REFERENCE_LAYOUT = TreeLayout(44, 43, 434, 18, 10, 6, tuple(range(42, -1, -1)))
