# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tree broad phase for large worlds.

The colliding shapes split into bounded ones, the leaves of a tree over their swept boxes, and unbounded ones (planes),
paired with every other shape directly. Every candidate pair goes through the pair test every broad phase of boxes runs
(:func:`~newton._src.geometry.broad_phase_common.process_candidate_pair`).

The tree is implicit in its node indices: the leaves, sorted along a Morton curve of their boxes'
centers, fill the last level of a complete binary tree, node 1 is the root and node ``i``'s children are ``2 i`` and
``2 i + 1``. Each pass sorts the leaves anew and refits the nodes bottom up in one launch, inside a captured graph too.
Each leaf then visits the sibling subtrees along its path to the root, which hold every other leaf once, without a
stack, and a pair is found once: by the leaf of the smaller span.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from ..core.types import Devicelike
from .broad_phase_common import (
    NO_FORECAST,
    ShapeForecast,
    forecast_flush,
    forecasting,
    process_candidate_pair,
    test_world_and_group_pair,
)
from .flags import ShapeFlags
from .types import GeoType
from .utils import thread_fence

wp.set_module_options({"enable_backward": False})


TREE_SHAPES = 22_000
"""The colliding shapes of a world (its own and the global ones) from which the tree serves it instead of the sweep and
prune (:meth:`BroadPhaseTree.serves`): the measured crossover, where the two cost the same on the GPU that favors the
tree least. Method: scenes of 4,097 to 24,577 shapes, each timed in the frame with the sweep and prune and with the
tree in one hold, two rounds, the states bit for bit. Tree against sweep and prune, ms a frame, RTX PRO 6000: a pile of
4,096 cubes (4,097 shapes) 2.80 against 2.60, 128 robots in a warehouse (8,862) 1.91 against 1.85, piles of 2,048 and
4,096 ragdolls (six shapes a figure and a ground plane: 12,289 and 24,577) 6.55 against 6.39 and 7.63 against 8.05
(level at about 15,600 shapes); GB300: 3.43 against 3.17, 2.26 against 2.18, 7.67 against 7.43 and 8.96 against 9.02
(level at about 22,000). Above it the tree takes less time (the 1,024-robot warehouse, 65,233 shapes; the
32,000-figure pile, 192,001 shapes); below it the sweep and prune is cheap and the tree's sort and refit a pass are
not."""

MORTON_CELL = 0.02
"""The Morton curve's cell [m]: 16 bits an axis cover 1,310 m around the origin; a center outside sorts at the edge."""


@wp.func_native("""
const float4* p = reinterpret_cast<const float4*>(nodes.data) + index;
#if defined(__CUDA_ARCH__)
const float4 v = coherent ? __ldcg(p) : __ldg(p);
#else
const float4 v = *p;
#endif
return wp::vec4(v.x, v.y, v.z, v.w);
""")
def _half(nodes: wp.array[wp.vec4], index: int, coherent: int) -> wp.vec4:
    """One 16-byte half of a node record in one load: ``(lower, span)`` at ``2 node``, ``(upper, last)`` at
    ``2 node + 1``; ``coherent`` reads past L1 the records other blocks wrote in this launch."""
    ...


@wp.func
def _spread(v: float) -> wp.uint64:
    """A center coordinate's 16-bit cell, its bits spread three apart."""
    x = wp.uint64(wp.int32(wp.clamp(wp.floor(v / MORTON_CELL) + 32768.0, 0.0, 65535.0)))
    x = (x | (x << wp.uint64(32))) & wp.uint64(0x001F00000000FFFF)
    x = (x | (x << wp.uint64(16))) & wp.uint64(0x001F0000FF0000FF)
    x = (x | (x << wp.uint64(8))) & wp.uint64(0x100F00F00F00F00F)
    x = (x | (x << wp.uint64(4))) & wp.uint64(0x10C30C30C30C30C3)
    return (x | (x << wp.uint64(2))) & wp.uint64(0x1249249249249249)


@wp.func
def _next_subtree(node: int) -> int:
    """The depth-first successor of ``node``'s subtree: past its trailing right children, the next node (0: none)."""
    n = node
    while (n & 1) == 1:
        n = n >> 1
    return wp.where(n > 0, n + 1, 0)


@wp.kernel(enable_backward=False)
def _tree_boxes(
    bounded: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    forecast: ShapeForecast,
    box_lower: wp.array[wp.vec3],
    box_upper: wp.array[wp.vec3],
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
):
    """Each bounded shape's leaf box: its box swept by its displacement; on a forecasting pass grown by its reach and
    one fall of gravity over the horizon, so the tree visits every pair the forecast counts. And its Morton key."""
    k = wp.tid()
    i = bounded[k]
    lo = lower[i]
    hi = upper[i]
    if displacement.shape[0] > 0:
        d = displacement[i]
        lo = lo + wp.min(d, wp.vec3(0.0))
        hi = hi + wp.max(d, wp.vec3(0.0))
    if forecasting(forecast):
        r = forecast.reach[i] + forecast.horizon[0][1]
        lo = lo - wp.vec3(r)
        hi = hi + wp.vec3(r)
    box_lower[k] = lo
    box_upper[k] = hi
    c = (lo + hi) * 0.5
    keys[k] = (_spread(c[0]) << wp.uint64(2)) | (_spread(c[1]) << wp.uint64(1)) | _spread(c[2])
    order[k] = k


@wp.kernel(enable_backward=False)
def _tree_refit(
    bounded: wp.array[int],
    order: wp.array[wp.int32],
    box_lower: wp.array[wp.vec3],
    box_upper: wp.array[wp.vec3],
    count: int,
    nodes: wp.array[wp.vec4],
    leaf_shape: wp.array[int],
    arrived: wp.array[wp.int32],
):
    """Leaf slot ``slot``'s record (its sorted shape's box, grown by a few ulps of rounding, its span and slot; an
    empty box past the shapes), then its ancestors': of two children, the first to arrive stops, the second writes
    their parent and climbs on."""
    slot = wp.tid()
    lo = wp.vec3(1.0e30)
    hi = wp.vec3(-1.0e30)
    span = float(-1.0)
    last = float(-1.0)
    shape = int(-1)
    if slot < count:
        k = int(order[slot])
        shape = bounded[k]
        lo = box_lower[k]
        hi = box_upper[k]
        rounding = wp.max(wp.abs(lo), wp.abs(hi)) * 4.76837158e-7 + wp.vec3(1.0e-6)
        lo = lo - rounding
        hi = hi + rounding
        span = wp.max(hi - lo)
        last = float(slot)
    leaf_shape[slot] = shape
    node = leaf_shape.shape[0] + slot
    nodes[2 * node] = wp.vec4(lo[0], lo[1], lo[2], span)
    nodes[2 * node + 1] = wp.vec4(hi[0], hi[1], hi[2], last)
    while node > 1:
        thread_fence()
        parent = node >> 1
        if wp.atomic_add(arrived, parent, 1) == 0:
            return
        arrived[parent] = 0
        a = _half(nodes, 2 * (node ^ 1), 1)
        b = _half(nodes, 2 * (node ^ 1) + 1, 1)
        lo = wp.min(lo, wp.vec3(a[0], a[1], a[2]))
        hi = wp.max(hi, wp.vec3(b[0], b[1], b[2]))
        span = wp.max(span, a[3])
        last = wp.max(last, b[3])
        node = parent
        nodes[2 * node] = wp.vec4(lo[0], lo[1], lo[2], span)
        nodes[2 * node + 1] = wp.vec4(hi[0], hi[1], hi[2], last)


@wp.kernel(enable_backward=False)
def _tree_pairs(
    nodes: wp.array[wp.vec4],
    leaf_shape: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    gap: wp.array[float],
    displacement: wp.array[wp.vec3],
    group: wp.array[int],
    world: wp.array[int],
    filter_pairs: wp.array[wp.vec2i],
    num_filter_pairs: int,
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
    pairs: wp.array[wp.vec2i],
    count: wp.array[int],
    max_pairs: int,
    forecast: ShapeForecast,
):
    """Leaf slot ``slot``'s pairs: it walks the sibling subtree of each node on its path to the root, skipping a
    subtree whose box misses its own or whose leaves all come before it (a smaller span, or its span and an earlier
    slot), so each overlapping pair is tested once, by the leaf of the smaller span."""
    slot = wp.tid()
    leaves = leaf_shape.shape[0]
    a = _half(nodes, 2 * (leaves + slot), 0)
    b = _half(nodes, 2 * (leaves + slot) + 1, 0)
    q_lo = wp.vec3(a[0], a[1], a[2])
    q_hi = wp.vec3(b[0], b[1], b[2])
    i = leaf_shape[slot]
    contacts = wp.vec2l()
    ancestor = leaves + slot
    node = ancestor ^ 1
    stop = _next_subtree(node)
    while ancestor > 1:
        if node == stop:
            ancestor = ancestor >> 1
            node = ancestor ^ 1
            stop = _next_subtree(node)
            continue
        n_lo = _half(nodes, 2 * node, 0)
        n_hi = _half(nodes, 2 * node + 1, 0)
        if (
            n_lo[3] < a[3]
            or (n_lo[3] == a[3] and n_hi[3] <= float(slot))
            or n_lo[0] > q_hi[0]
            or n_lo[1] > q_hi[1]
            or n_lo[2] > q_hi[2]
            or q_lo[0] > n_hi[0]
            or q_lo[1] > n_hi[1]
            or q_lo[2] > n_hi[2]
        ):
            node = _next_subtree(node)
        elif node < leaves:
            node = 2 * node
        else:
            j = leaf_shape[node - leaves]
            if test_world_and_group_pair(world[i], world[j], group[i], group[j]):
                contacts += process_candidate_pair(
                    wp.vec2i(wp.min(i, j), wp.max(i, j)),
                    lower,
                    upper,
                    gap,
                    displacement,
                    pairs,
                    count,
                    max_pairs,
                    filter_pairs,
                    num_filter_pairs,
                    shape_body,
                    body_flags,
                    include_static_kinematic_pairs,
                    forecast,
                )
            node = _next_subtree(node)
    forecast_flush(forecast, slot, contacts)


@wp.kernel(enable_backward=False)
def _unbounded_pairs(
    unbounded: wp.array[int],
    others: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    gap: wp.array[float],
    displacement: wp.array[wp.vec3],
    group: wp.array[int],
    world: wp.array[int],
    filter_pairs: wp.array[wp.vec2i],
    num_filter_pairs: int,
    shape_body: wp.array[int],
    body_flags: wp.array[int],
    include_static_kinematic_pairs: bool,
    pairs: wp.array[wp.vec2i],
    count: wp.array[int],
    max_pairs: int,
    forecast: ShapeForecast,
):
    """An unbounded shape's pair with each other colliding shape (``others``: the bounded, then the unbounded); a pair
    of two unbounded shapes is taken once, from its lower index."""
    a, b = wp.tid()
    u = unbounded[a]
    j = others[b]
    contacts = wp.vec2l()
    if j != u and not (j < u and b >= others.shape[0] - unbounded.shape[0]):
        if test_world_and_group_pair(world[u], world[j], group[u], group[j]):
            contacts = process_candidate_pair(
                wp.vec2i(wp.min(u, j), wp.max(u, j)),
                lower,
                upper,
                gap,
                displacement,
                pairs,
                count,
                max_pairs,
                filter_pairs,
                num_filter_pairs,
                shape_body,
                body_flags,
                include_static_kinematic_pairs,
                forecast,
            )
    forecast_flush(forecast, a * others.shape[0] + b, contacts)


class BroadPhaseTree:
    """Tree broad phase: the bounded colliding shapes the leaves of an implicit tree of their swept boxes, sorted and
    refit every pass; the unbounded ones (planes) paired with every other directly. It finds every pair whose swept
    boxes overlap, as the all-pairs test does: the sweep and prune's pairs, plus those its search on its sort axis
    misses (a box swept along its displacement projects narrower there than its swept box, and the displacement's cap
    narrows it more)."""

    def __init__(
        self,
        shape_type: wp.array[wp.int32] | np.ndarray,
        shape_flags: wp.array[wp.int32] | np.ndarray,
        device: Devicelike | None = None,
    ) -> None:
        """Split the colliding shapes (``COLLIDE_SHAPES``) by ``shape_type`` into bounded and unbounded ones and hold
        the tree's buffers on ``device``: the leaf boxes and their sort, and the nodes of a complete tree with a leaf
        slot for each bounded shape (a power of two)."""
        types = shape_type.numpy() if isinstance(shape_type, wp.array) else np.asarray(shape_type)
        flags = shape_flags.numpy() if isinstance(shape_flags, wp.array) else np.asarray(shape_flags)
        colliding = np.flatnonzero((flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0).astype(np.int32)
        planes = colliding[types[colliding] == int(GeoType.PLANE)]
        boxes = colliding[types[colliding] != int(GeoType.PLANE)]
        self.device = wp.get_device(device)
        self.bounded = wp.array(boxes, dtype=wp.int32, device=self.device)
        self.unbounded = wp.array(planes, dtype=wp.int32, device=self.device)
        self.others = wp.array(np.concatenate([boxes, planes]), dtype=wp.int32, device=self.device)
        n = max(len(boxes), 1)
        leaves = 1 << max(n - 1, 1).bit_length()
        # A leaf's slot rides in its record as a float: exact below 2^24.
        assert leaves <= 1 << 24
        self.box_lower = wp.empty(n, dtype=wp.vec3, device=self.device)
        self.box_upper = wp.empty(n, dtype=wp.vec3, device=self.device)
        self.keys = wp.empty(2 * n, dtype=wp.uint64, device=self.device)
        self.order = wp.empty(2 * n, dtype=wp.int32, device=self.device)
        self.nodes = wp.empty(4 * leaves, dtype=wp.vec4, device=self.device)
        self.leaf_shape = wp.empty(leaves, dtype=wp.int32, device=self.device)
        self.arrived = wp.zeros(leaves, dtype=wp.int32, device=self.device)

    @staticmethod
    def serves(
        shape_world: wp.array[wp.int32] | np.ndarray, shape_flags: wp.array[wp.int32] | np.ndarray | None
    ) -> bool:
        """Whether the tree serves a model's worlds instead of the sweep and prune: its largest world's colliding
        shapes, its own and the global ones (world -1), reach :data:`TREE_SHAPES`."""
        world = shape_world.numpy() if isinstance(shape_world, wp.array) else np.asarray(shape_world)
        if shape_flags is not None:
            flags = shape_flags.numpy() if isinstance(shape_flags, wp.array) else np.asarray(shape_flags)
            world = world[(flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0]
        own = np.bincount(world[world >= 0]).max(initial=0)
        return int(own + np.count_nonzero(world < 0)) >= TREE_SHAPES

    def launch(
        self,
        shape_lower: wp.array[wp.vec3],
        shape_upper: wp.array[wp.vec3],
        shape_gap: wp.array[float] | None,
        shape_collision_group: wp.array[int],
        shape_world: wp.array[int],
        shape_count: int,
        candidate_pair: wp.array[wp.vec2i],
        candidate_pair_count: wp.array[int],
        device: Devicelike | None = None,
        filter_pairs: wp.array[wp.vec2i] | None = None,
        num_filter_pairs: int | None = None,
        skip_count_zero: bool = False,
        *,
        shape_body: wp.array[int] | None = None,
        body_flags: wp.array[int] | None = None,
        include_static_kinematic_pairs: bool = True,
        shape_displacement: wp.array[wp.vec3] | None = None,
        sort_axis_displacement_limit: float | None = None,
        forecast: ShapeForecast | None = None,
    ) -> None:
        """Find the candidate pairs as :meth:`.BroadPhaseSAP.launch` does, with the same arguments. The tree has no
        sort axis: ``sort_axis_displacement_limit`` caps nothing, and every pair whose swept boxes overlap is found."""
        if not skip_count_zero:
            candidate_pair_count.zero_()
        n_filter = 0
        if filter_pairs is not None and filter_pairs.shape[0] > 0:
            n_filter = int(num_filter_pairs if num_filter_pairs is not None else filter_pairs.shape[0])
        tested = [
            shape_lower,
            shape_upper,
            shape_gap,
            shape_displacement,
            shape_collision_group,
            shape_world,
            filter_pairs if n_filter else None,
            n_filter,
            shape_body,
            body_flags,
            include_static_kinematic_pairs,
            candidate_pair,
            candidate_pair_count,
            candidate_pair.shape[0],
            NO_FORECAST if forecast is None else forecast,
        ]
        bounded = int(self.bounded.shape[0])
        if bounded:
            launch = {"device": self.device, "record_tape": False}
            wp.launch(
                _tree_boxes,
                bounded,
                inputs=[self.bounded, shape_lower, shape_upper, shape_displacement, tested[-1]],
                outputs=[self.box_lower, self.box_upper, self.keys, self.order],
                **launch,
            )
            wp.utils.radix_sort_pairs(self.keys, self.order, bounded, end_bit=48)
            wp.launch(
                _tree_refit,
                self.leaf_shape.shape[0],
                inputs=[self.bounded, self.order, self.box_lower, self.box_upper, bounded],
                outputs=[self.nodes, self.leaf_shape, self.arrived],
                **launch,
            )
            wp.launch(_tree_pairs, bounded, inputs=[self.nodes, self.leaf_shape, *tested], **launch)
        if self.unbounded.shape[0]:
            wp.launch(
                _unbounded_pairs,
                (int(self.unbounded.shape[0]), int(self.others.shape[0])),
                inputs=[self.unbounded, self.others, *tested],
                device=self.device,
                record_tape=False,
            )
