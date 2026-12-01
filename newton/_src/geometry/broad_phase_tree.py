# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tree broad phase for large worlds.

The colliding shapes split into bounded ones, held in Warp's tree (a linear bounding volume hierarchy) over their swept
boxes, and unbounded ones (planes), paired with every other shape directly. Every candidate pair goes through the pair
test every broad phase of boxes runs (:func:`~newton._src.geometry.broad_phase_common.process_candidate_pair`). The
tree is built once at construction and rebuilt in place on every pass, inside a captured graph too, so it never holds
a stale hierarchy.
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

wp.set_module_options({"enable_backward": False})


TREE_SHAPES = 30_000
"""The colliding shapes of a world (its own and the global ones) from which the tree serves it instead of the sweep and
prune (:meth:`BroadPhaseTree.serves`): the measured crossover, where the two cost the same on the GPU that favors the
tree least. Method: PhoenX's ragdoll pile (six shapes a figure and a ground plane) at 2,048, 4,096 and 8,000 figures
(12,289, 24,577 and 48,001 shapes), each timed alone with the sweep and prune and with the tree in one hold, two rounds,
the states bit for bit. RTX PRO 6000, ms a frame: 8.73 against 9.24, 12.39 against 12.31, 21.93 against 18.90 (level
at about 23,100 shapes); GB300: 10.73 against 11.25, 15.46 against 15.66, 25.46 against 24.84 (level at about 30,300).
Above it the tree takes less time (the 1,024-robot warehouse, 65,233 shapes, 8% less on the PRO; the 32,000-figure
pile, 192,001 shapes, 37% less); below it the sweep and prune is cheap and the tree's fixed cost a pass is not (the
128-robot warehouse 7%, 64 falling ragdolls 13%, the conveyor 16% more time)."""


@wp.kernel(enable_backward=False)
def _tree_boxes(
    bounded: wp.array[int],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    forecast: ShapeForecast,
    box_lower: wp.array[wp.vec3],
    box_upper: wp.array[wp.vec3],
):
    """Each bounded shape's box in the tree: its box swept by its displacement; on a forecasting pass grown by its
    reach and one fall of gravity over the horizon, so the tree visits every pair the forecast counts."""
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


@wp.kernel(enable_backward=False)
def _tree_pairs(
    tree: wp.uint64,
    bounded: wp.array[int],
    box_lower: wp.array[wp.vec3],
    box_upper: wp.array[wp.vec3],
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
    """A bounded shape's pairs with the bounded shapes of higher index whose tree boxes overlap its own."""
    k = wp.tid()
    i = bounded[k]
    contacts = wp.vec2l()
    query = wp.bvh_query_aabb(tree, box_lower[k], box_upper[k])
    leaf = int(0)
    while wp.bvh_query_next(query, leaf):
        j = bounded[leaf]
        if j > i and test_world_and_group_pair(world[i], world[j], group[i], group[j]):
            contacts += process_candidate_pair(
                wp.vec2i(i, j),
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
    forecast_flush(forecast, k, contacts)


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
    """Tree broad phase: the bounded colliding shapes in Warp's tree of their swept boxes, rebuilt in place every pass;
    the unbounded ones (planes) paired with every other directly. It finds every pair whose swept boxes overlap, as
    the all-pairs test does: the sweep and prune's pairs, plus those its search on its sort axis misses (a box swept
    along its displacement projects narrower there than its swept box, and the displacement's cap narrows it more)."""

    def __init__(
        self,
        shape_type: wp.array[wp.int32] | np.ndarray,
        shape_flags: wp.array[wp.int32] | np.ndarray,
        device: Devicelike | None = None,
    ) -> None:
        """Split the colliding shapes (``COLLIDE_SHAPES``) by ``shape_type`` into bounded and unbounded ones and build
        the tree's buffers and hierarchy on ``device``."""
        types = shape_type.numpy() if isinstance(shape_type, wp.array) else np.asarray(shape_type)
        flags = shape_flags.numpy() if isinstance(shape_flags, wp.array) else np.asarray(shape_flags)
        colliding = np.flatnonzero((flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0).astype(np.int32)
        planes = colliding[types[colliding] == int(GeoType.PLANE)]
        boxes = colliding[types[colliding] != int(GeoType.PLANE)]
        self.device = wp.get_device(device)
        self.bounded = wp.array(boxes, dtype=wp.int32, device=self.device)
        self.unbounded = wp.array(planes, dtype=wp.int32, device=self.device)
        self.others = wp.array(np.concatenate([boxes, planes]), dtype=wp.int32, device=self.device)
        self.box_lower = wp.zeros(max(len(boxes), 1), dtype=wp.vec3, device=self.device)
        self.box_upper = wp.zeros(max(len(boxes), 1), dtype=wp.vec3, device=self.device)
        # Any boxes build it: every pass rebuilds the hierarchy in place from its own, so the first capture takes it
        # (on CUDA by the linear construction, which a graph captures; Warp builds a CPU tree by its surface heuristic).
        constructor = "lbvh" if self.device.is_cuda else "sah"
        self.tree = wp.Bvh(self.box_lower, self.box_upper, constructor=constructor) if len(boxes) else None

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
        if self.tree is not None:
            bounded = int(self.bounded.shape[0])
            wp.launch(
                _tree_boxes,
                bounded,
                inputs=[self.bounded, shape_lower, shape_upper, shape_displacement, tested[-1]],
                outputs=[self.box_lower, self.box_upper],
                device=self.device,
                record_tape=False,
            )
            self.tree.rebuild()
            wp.launch(
                _tree_pairs,
                bounded,
                inputs=[self.tree.id, self.bounded, self.box_lower, self.box_upper, *tested],
                device=self.device,
                record_tape=False,
            )
        if self.unbounded.shape[0]:
            wp.launch(
                _unbounded_pairs,
                (int(self.unbounded.shape[0]), int(self.others.shape[0])),
                inputs=[self.unbounded, self.others, *tested],
                device=self.device,
                record_tape=False,
            )
