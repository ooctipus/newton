# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The sleep filter of a collision pass: which resting trees the pass holds, decided from its candidate pairs.

A solver that holds resting trees (sleeping) shares two arrays with the collision pipeline
(:meth:`~newton.CollisionPipeline.configure_sleep_filter`, the contract ``SolverMuJoCo.collision_sleep_filter``
names):

- ``shape_sleep_index[shape]``: ``(world, tree)`` for a shape on a tree of the solver, ``(world, -1)`` for a static
  shape and ``(world, -2)`` for a shape on a body the solver never holds (a kinematic body);
- ``tree_asleep[world, tree]``: the solver's live state of each tree. A value ``>= 0`` is an asleep tree (the next
  tree of its island's ring, its own index for an island of one); ``-1`` is an awake tree that is ready to sleep; a
  value below ``-1`` is an awake tree that is not (its count of quiet steps still running). :data:`ACTED` marks a tree
  a joint force or a wrench acts on (it never rests while one does); the filter writes :data:`LOADED` to every
  other tree of an island that holds an acted-on tree (it counts no quiet step: the island sleeps as a whole, and an
  acted-on member never rests), and :data:`RELEASED` to a loaded tree whose island no longer holds one (its count
  starts again). :data:`AGENT` and :data:`STILL` mark a tree that never rests (a robot), while it is commanded or
  moves and while it is not: it joins no island; an agent holds back every tree it reaches, a still one is resting
  load, as a static body is.

At every pass, after the broad phase and before the narrow phase, :meth:`SleepFilter.apply`:

1. joins two trees whose shapes are a candidate pair with overlapping boxes into one island, unless one never rests.
   The boxes are grown by the contact gap and the speculative margin and swept by the pass's displacement (the broad
   phase's own test), so they hold every contact that can arise before the next pass;
2. marks an island *held back* when one of its trees is awake and not ready, or reaches an agent: a tree that never
   rests while it is commanded or moves (:data:`AGENT`), or a moving body the solver never holds (a kinematic body
   with a velocity);
3. puts every tree of a ready island to sleep, and wakes every asleep tree of a held-back island (its quiet count
   kept: it was held at rest), so a woken tree is awake in the pass that makes its first contact, with the contacts
   of its supports; every tree of an island that holds an acted-on tree is loaded;
4. drops every candidate pair whose two sides are each static, never held or asleep: no contact is made for them. A
   pair of an asleep tree and a still tree that never rests is made: the asleep side is a static side in it.

The islands are connected components of the overlap graph (:mod:`~newton._src.core.union_find`: hooked lock-free
in one launch, each tree labelled by its island's lowest tree in the next), so the decision holds at any island size,
in a fixed launch list that a CUDA graph replays.
"""

from __future__ import annotations

import warp as wp

from ..core import union_find
from .broad_phase_common import check_aabb_overlap_moving
from .contact_data import SHAPE_PAIR_INDEX_MASK

wp.set_module_options({"enable_backward": False})

STATIC = wp.constant(-1)
"""A static shape's tree in ``shape_sleep_index``."""
UNHELD = wp.constant(-2)
"""The tree of a shape on a body the solver never holds (a kinematic body) in ``shape_sleep_index``."""
READY = wp.constant(-1)
"""An awake tree ready to sleep in ``tree_asleep``."""
ACTED = wp.constant(-(1 << 30))
"""A tree a drive, a control or a wrench acts on, in ``tree_asleep`` (the solver writes it)."""
LOADED = wp.constant(-(1 << 29))
"""A tree whose island held an acted-on tree at the last pass, in ``tree_asleep`` (the filter writes it)."""
RELEASED = wp.constant(-(1 << 28))
"""A loaded tree whose island no longer holds an acted-on tree, in ``tree_asleep`` (the filter writes it)."""
AGENT = wp.constant(-(1 << 27))
"""A tree that never rests and was commanded or moved since the last pass, in ``tree_asleep`` (the solver writes it):
it joins no island and holds back every tree it reaches; the pass then writes :data:`STILL`."""
STILL = wp.constant(-(1 << 27) - 1)
"""A tree that never rests and was neither commanded nor moving since the last pass, in ``tree_asleep``: it joins no
island and holds nothing back, so what rests on it may sleep."""


@wp.func
def _moving(shape: int, shape_body: wp.array[wp.int32], body_qd: wp.array[wp.spatial_vector]) -> bool:
    body = shape_body[shape]
    if body < 0:
        return False
    v = body_qd[body]
    return v[0] != 0.0 or v[1] != 0.0 or v[2] != 0.0 or v[3] != 0.0 or v[4] != 0.0 or v[5] != 0.0


@wp.kernel
def _identity(parent: wp.array[wp.int32]):
    i = wp.tid()
    parent[i] = i


@wp.kernel
def _join(
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    shape_sleep_index: wp.array[wp.vec2i],
    shape_body: wp.array[wp.int32],
    body_qd: wp.array[wp.spatial_vector],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    tree_asleep: wp.array2d[wp.int32],
    trees: int,
    threads: int,
    parent: wp.array[wp.int32],
    held_back: wp.array[wp.int32],
):
    """Join the trees of every candidate pair whose boxes overlap over the pass (swept by ``displacement``, empty
    without speculation), but a tree that never rests, which joins none; hold back a tree an agent (an acting tree
    that never rests, a moving unheld body) reaches."""
    n = wp.min(pair_count[0], pairs.shape[0])
    for k in range(wp.tid(), n, threads):
        pair = pairs[k]
        if pair[0] < 0 or pair[1] < 0:
            continue
        sa = pair[0] & SHAPE_PAIR_INDEX_MASK
        sb = pair[1] & SHAPE_PAIR_INDEX_MASK
        ia = shape_sleep_index[sa]
        ib = shape_sleep_index[sb]
        if ia[1] < 0 and ib[1] < 0:
            continue
        a = ia[0] * trees + ia[1]
        b = ib[0] * trees + ib[1]
        if a == b and ia[1] >= 0:
            # Two shapes of one tree join nothing.
            continue
        if not check_aabb_overlap_moving(sa, sb, lower, upper, 0.0, 0.0, displacement):
            continue
        if ia[1] >= 0 and ib[1] >= 0:
            state_a = tree_asleep[ia[0], ia[1]]
            state_b = tree_asleep[ib[0], ib[1]]
            if state_a == AGENT:
                held_back[b] = 1
            if state_b == AGENT:
                held_back[a] = 1
            if state_a != AGENT and state_a != STILL and state_b != AGENT and state_b != STILL:
                union_find.union(parent, a, b)
        elif ia[1] >= 0:
            if ib[1] == UNHELD and _moving(sb, shape_body, body_qd):
                held_back[ia[0] * trees + ia[1]] = 1
        elif ia[1] == UNHELD and _moving(sa, shape_body, body_qd):
            held_back[ib[0] * trees + ib[1]] = 1


@wp.kernel
def _close(
    tree_asleep: wp.array2d[wp.int32],
    trees: int,
    parent: wp.array[wp.int32],
    root: wp.array[wp.int32],
    held_back: wp.array[wp.int32],
    acted: wp.array[wp.int32],
):
    """Each tree's island root; a tree awake and not ready (or one a moving unheld body reaches) holds back its
    island, an acted-on tree loads it."""
    i = wp.tid()
    # Its threads halve paths as they read (a chain of trees is walked once, not once a tree): the labels go to
    # ``root``, never into ``parent``, so a halving store meets no final parent.
    r = union_find.find(parent, i)
    root[i] = r
    state = tree_asleep[i // trees, i % trees]
    if held_back[i] != 0 or state < READY:
        held_back[r] = 1
    if state == ACTED:
        acted[r] = 1


@wp.kernel
def _decide(
    root: wp.array[wp.int32],
    held_back: wp.array[wp.int32],
    acted: wp.array[wp.int32],
    trees: int,
    tree_asleep: wp.array2d[wp.int32],
):
    """A ready island sleeps (each tree a ring of one); an asleep tree of a held-back island wakes, ready; the other
    trees of an island that holds an acted-on tree are loaded, and released when it no longer does. An agent the pass
    read is still until the solver finds it acting again."""
    i = wp.tid()
    w = i // trees
    t = i % trees
    state = tree_asleep[w, t]
    if state == AGENT:
        tree_asleep[w, t] = STILL
    if state == ACTED or state == AGENT:
        return
    back = held_back[root[i]] != 0
    if acted[root[i]] != 0:
        tree_asleep[w, t] = LOADED
    elif state == LOADED:
        tree_asleep[w, t] = RELEASED
    elif state >= 0 and back:
        tree_asleep[w, t] = READY
    elif state == READY and not back:
        tree_asleep[w, t] = t


@wp.func
def _held(index: wp.vec2i, tree_asleep: wp.array2d[wp.int32]) -> bool:
    if index[1] < 0:
        return True
    return tree_asleep[index[0], index[1]] >= 0


@wp.kernel
def _mask(
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    shape_sleep_index: wp.array[wp.vec2i],
    tree_asleep: wp.array2d[wp.int32],
    threads: int,
    parent: wp.array[wp.int32],
    held_back: wp.array[wp.int32],
    acted: wp.array[wp.int32],
):
    """Drop a candidate pair whose two sides are each static, unheld or asleep: no contact is made for it (a moving
    unheld body woke its asleep partner in :func:`_decide`). Then seed the next pass, whose islands start as single
    trees (:func:`_decide` was this pass's last reader of the island arrays)."""
    for i in range(wp.tid(), parent.shape[0], threads):
        parent[i] = i
        held_back[i] = 0
        acted[i] = 0
    n = wp.min(pair_count[0], pairs.shape[0])
    for k in range(wp.tid(), n, threads):
        pair = pairs[k]
        if pair[0] < 0 or pair[1] < 0:
            continue
        ia = shape_sleep_index[pair[0] & SHAPE_PAIR_INDEX_MASK]
        ib = shape_sleep_index[pair[1] & SHAPE_PAIR_INDEX_MASK]
        if ia[1] < 0 and ib[1] < 0:
            continue
        if _held(ia, tree_asleep) and _held(ib, tree_asleep):
            pairs[k] = wp.vec2i(-1, -1)


class SleepFilter:
    """A collision pipeline's sleep filter over one solver's sleep state (see the module docstring).

    Args:
        shape_sleep_index: Each shape's ``(world, tree)``, ``(world, -1)`` static or ``(world, -2)`` unheld.
        tree_asleep: The solver's live sleep state of each tree, shape ``(world_count, trees)``.
        shape_body: Each shape's body (the model's).
        device: The pipeline's device.
    """

    def __init__(self, shape_sleep_index: wp.array, tree_asleep: wp.array, shape_body: wp.array, device):
        self.shape_sleep_index = shape_sleep_index
        self.tree_asleep = tree_asleep
        self.shape_body = shape_body
        self.device = device
        self.trees = int(tree_asleep.shape[1])
        count = max(1, int(tree_asleep.shape[0]) * self.trees)
        # Each tree its own island: the first pass's seed (a launch, so a binding inside a graph capture records no
        # host copy), which every pass's mask writes again for the next.
        self.parent = wp.empty(count, dtype=wp.int32, device=device)
        wp.launch(_identity, dim=count, outputs=[self.parent], device=device, record_tape=False)
        self.root = wp.zeros(count, dtype=wp.int32, device=device)
        self.held_back = wp.zeros(count, dtype=wp.int32, device=device)
        self.acted = wp.zeros(count, dtype=wp.int32, device=device)
        # The pair loops wait on their reads (the boxes, a union-find hop): a thread a candidate pair, up to the
        # device's full residency.
        cuda = wp.get_device(device)
        self.pair_threads = cuda.sm_count * 2048 if cuda.is_cuda else 1 << 16

    def apply(
        self,
        pairs: wp.array,
        pair_count: wp.array,
        lower: wp.array,
        upper: wp.array,
        displacement: wp.array,
        body_qd: wp.array,
    ):
        """Decide the pass's sleep and wake from the broad phase's candidate ``pairs``, the grown boxes (``lower``,
        ``upper``) and the shapes' displacement over the pass the broad phase swept them by (empty without
        speculation), then drop the pairs of held sides (:func:`_mask`); ``body_qd`` tells a moving unheld body."""
        islands = int(self.tree_asleep.shape[0]) * self.trees
        if islands == 0:
            return
        threads = max(1, min(max(int(pairs.shape[0]), islands), self.pair_threads))
        device = self.device
        wp.launch(
            _join,
            dim=threads,
            inputs=[
                pairs,
                pair_count,
                self.shape_sleep_index,
                self.shape_body,
                body_qd,
                lower,
                upper,
                displacement,
                self.tree_asleep,
                self.trees,
                threads,
            ],
            outputs=[self.parent, self.held_back],
            device=device,
            record_tape=False,
        )
        wp.launch(
            _close,
            dim=islands,
            inputs=[self.tree_asleep, self.trees, self.parent],
            outputs=[self.root, self.held_back, self.acted],
            device=device,
            record_tape=False,
        )
        wp.launch(
            _decide,
            dim=islands,
            inputs=[self.root, self.held_back, self.acted, self.trees],
            outputs=[self.tree_asleep],
            device=device,
            record_tape=False,
        )
        wp.launch(
            _mask,
            dim=threads,
            inputs=[pairs, pair_count, self.shape_sleep_index, self.tree_asleep, threads],
            outputs=[self.parent, self.held_back, self.acted],
            device=device,
            record_tape=False,
        )
