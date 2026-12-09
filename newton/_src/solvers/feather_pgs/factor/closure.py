# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The bilateral closure: the exact Schur transform of the packed rows (:func:`close_world`,
:func:`seed_blocks_kernel`), which the one writer's block phase applies to fold a world's bilateral blocks into the
responses of its other rows."""

from __future__ import annotations

from functools import cache

import warp as wp

from ....core.memory import Buffer, Place, Staging
from ..device_preludes import CPU_MATH, SHARED_STORAGE, dual_native, lane_group, substitute
from ..row_laws import LINK_ROWS
from ..row_metadata import keep_verdict
from ..row_records import UNIT_CONTACT, UNIT_LINK, UNIT_MIMIC, UNIT_SHIFT
from .fields import Preelim

# The bilateral rows of a linked component of trees (:mod:`.body_cut`), its mimics and its links, form a block ``B``:
# the block primitive's second phase, the closure, after the slips' release (FL3_design §1.4), in the one writer's
# block phase (:mod:`.walk_rows`). On the packed rows (:mod:`.packed_rows`, ``Z_i = L^-1 P J_i^T`` on each side), wide
# over the world's coordinates, the transform factors the block's Gram matrix regularized by the rows' ``cfm``,
# ``B B^T + cfm I`` (the diagonal every other row carries), by modified Gram-Schmidt in place, the right-hand sides
# following: each row carries ``sqrt(cfm)`` on a coordinate of its own (its augmented part), the rows made orthonormal
# with it, ``Q`` their part on the world's coordinates and ``Q Q^T + A A^T = I``. No row's remainder vanishes, so the
# block makes no rank decision: a row the rows before it span (a planar loop's out-of-plane axis, a mimic a closure
# fixes) or one no coordinate moves (a planar loop's rotation about its plane's normal, whose norm is only its hinges'
# float rounding) keeps its augmented part, and its ``Q`` stays at its remainder over ``sqrt(cfm)``. With
# ``Pi = I - Q^T Q`` the regularized projector onto the closures:
#
# - correct: every other row touching the block becomes ``Pi Z_i = Z_i - Q^T Q Z_i``, which reaches every tree of the
#   block, its diagonal ``|Pi Z_i|^2 + cfm`` (the closed-loop effective mass); its right-hand side takes back
#   ``(Q Z_i)^T r_Q``, ``r_Q`` being the block rows' residual at zero change ``J_Q v_hat + b_Q`` carried through the
#   factor;
# - project: the velocity change starts at ``du = -Q^T r_Q``, the block rows' impulses at ``-r_Q`` (the sweeps' seed,
#   :func:`.sweep.impulse_seed`): ``du = -B^T (B B^T + cfm I)^-1 (J_B v_hat + b_B)``.
#
# A corrected row's residual at zero change is ``(Pi Z_i)^T u_hat`` and its right-hand side, which the transform
# folds: its ``J_i v_hat + b_i`` less ``(Q Z_i)^T r_Q``. The contacts solve on the closed-loop Delassus
# ``Z^T Pi Z``, the block's constraints held to the rows' ``cfm`` (a row the block's coordinates move holds within
# ``cfm`` over its squared norm). The block's rows stay in the sweep: they hold to that, and their visits absorb the
# corrected rows' float32 leakage, without which collinear contact rows of a jammed loop drift in their null space and
# never meet the exit law. Orthonormal with their augmented parts, each absorbs its share in one visit, where rows that
# couple would pass it among themselves at their Gauss-Seidel rate.


def closure_lanes(entries: int) -> int:
    """The lanes a world's closure holds a block's rows over: a lane an entry of the widest block's span (``entries``,
    :attr:`.tree_factor.TreeFactor.block_entries`), the smallest power of two at or above them, at most a warp
    (:func:`close_world`)."""
    return 1 << (max(min(int(entries), 32), 1) - 1).bit_length()


CLOSURE_ROWS = "closure_rows"
"""The closure's staged rows: a block's rows over its span, a lane group's (:func:`closure_staging`)."""


def closure_staging(capacity: int, entries: int, block: int) -> Staging:
    """The closure's working set in a block of ``block`` threads: each lane group's staged rows, ``capacity`` rows of
    the widest span's ``entries`` (:data:`CLOSURE_ROWS`), a group for each the block holds at :func:`closure_lanes`.
    Where the writer's stage declines them (:meth:`.walk_rows.WriterShape.stage`) they live at their alternative place,
    a line of global memory a world (:attr:`.tree_factor.TreeFactor.closure_lines`), read and written as the stage's."""
    groups = max(int(block) // closure_lanes(entries), 1)
    rows = Buffer(CLOSURE_ROWS, "float", int(capacity) * int(entries), alternative=Place.GLOBAL)
    return Staging((rows,), groups=groups, **({"layout": "arrays"} if groups > 1 else {}))


# A world's blocks, one after another, by the world's lanes. A block's rows are staged once over its span (the world
# coordinates of its trees, which hold every entry of its rows), each lane holding the entries it strides over (the
# stage, closure_staging, or the world's line where the writer's stage declines it), closed there by modified Gram-Schmidt, each
# dot product a lane sum, and written back once; a lane a row then corrects every other row whose sides touch the
# block against the staged kept rows over the span, its own sums in entry order (its norm over every entry).
_CLOSE = """    const int M = $capacity, W = $entries, S = Z.shape[2];
#if defined(__CUDA_ARCH__)
    // A lane's share of a row's augmented part: the coordinates it strides over, at least closure_lanes apart.
    const int AJ = (M + $least - 1) / $least;
#else
    const int AJ = M;
#endif
$stage
    float* const stage = $rows;
    float* const z = Z.data + (size_t)line * (Z.strides[0] / (int)sizeof(*Z.data));
    float* const r = rhs.data + (size_t)line * (rhs.strides[0] / (int)sizeof(*rhs.data));
    float* const v = incident.data + (size_t)line * (incident.strides[0] / (int)sizeof(*incident.data));
    float* const d = diag.data + (size_t)line * (diag.strides[0] / (int)sizeof(*diag.data));
    const int* const source = units.data + (size_t)line * (units.strides[0] / (int)sizeof(*units.data));
    const auto* const side = sides.data + (size_t)line * (sides.strides[0] / (int)sizeof(*sides.data));
    for (int pe = preelim.world_start.data[world]; pe < preelim.world_start.data[world + 1]; ++pe) {
        // The block's reserved rows in its constraints' order: a mimic's, a link's six.
        int row[M], m = 0;
        for (int i = preelim.start.data[pe]; i < preelim.start.data[pe + 1]; ++i) {
            const int entry = preelim.entry.data[i];
            if (entry >= 0) {
                if (mimic_slot.data[entry] >= 0) row[m++] = mimic_slot.data[entry];
            } else if (link_slot.data[-entry - 1] >= 0) {
                for (int a = 0; a < $link_rows; ++a) row[m++] = link_slot.data[-entry - 1] + a;
            }
        }
        const int first = preelim.span.data[pe][0], n = preelim.span.data[pe][1] - first;
        for (int p = 0; p < m; ++p)
            for (int e = LANE; e < n; e += STRIDE) stage[p * W + e] = z[(size_t)row[p] * S + first + e];
        // Each row takes out the rows kept before it, then joins them unit with its augmented part (sqrt(cfm) on its
        // own coordinate, zero past its own place): the lanes stride over its coordinates as over the span, each
        // holding its own (aug: a row's coordinates LANE, LANE + STRIDE, ... at 0, 1, ...). A row whose remainder is
        // nothing at all (no coordinate, and cfm zero) leaves the block inert. Its right-hand side follows, its incident
        // velocity joined to it first, and its diagonal is |Q_i|^2 + |A_i|^2 + cfm. Every lane holds the same sums, so
        // the same rows.
        float aug[M * AJ];
        const float root = wp::sqrt(cfm);
        int keep[M], kept = 0;
        float q[M];
        for (int p = 0; p < m; ++p) {
            float* const zp = stage + p * W;
            float* const ap = aug + p * AJ;
            for (int j = LANE, h = 0; j <= p; j += STRIDE, ++h) ap[h] = j == p ? root : 0.0f;
            float rp = r[row[p]] + v[row[p]];
            for (int k = 0; k < kept; ++k) {
                const float* const zk = stage + keep[k] * W;
                const float* const ak = aug + keep[k] * AJ;
                float along = 0.0f;
                for (int e = LANE; e < n; e += STRIDE) along += zk[e] * zp[e];
                for (int j = LANE, h = 0; j <= keep[k]; j += STRIDE, ++h) along += ak[h] * ap[h];
                SUM(along);
                for (int e = LANE; e < n; e += STRIDE) zp[e] -= along * zk[e];
                for (int j = LANE, h = 0; j <= keep[k]; j += STRIDE, ++h) ap[h] -= along * ak[h];
                rp -= along * q[keep[k]];
            }
            float rest = 0.0f;
            for (int e = LANE; e < n; e += STRIDE) rest += zp[e] * zp[e];
            for (int j = LANE, h = 0; j <= p; j += STRIDE, ++h) rest += ap[h] * ap[h];
            SUM(rest);
            float scale = 0.0f;
            if (rest > 0.0f) {
                scale = 1.0f / wp::sqrt(rest);
                keep[kept++] = p;
            }
            for (int e = LANE; e < n; e += STRIDE) zp[e] *= scale;
            for (int j = LANE, h = 0; j <= p; j += STRIDE, ++h) ap[h] *= scale;
            q[p] = rp * scale;
            if (LANE == 0) {
                r[row[p]] = q[p];
                d[row[p]] = scale * scale * rest + cfm;
            }
        }
        // The seed starts the block's impulses at -q (from the right-hand sides), so du = -Q^T q. The sweeps read a
        // block row's residual as Q_i . du + r_i + v_i: its incident velocity takes -(A A^T q)_i, so the seeded state
        // is its fixed point (Q Q^T + A A^T = I), the regularized closure's rather than the unregularized one, which a
        // row no coordinate moves could only approach without bound. A^T q, a lane's own coordinates of it, then each
        // row's dot with it.
        float aq[AJ];
        for (int j = LANE, h = 0; j < m; j += STRIDE, ++h) {
            float sum = 0.0f;
            for (int k = 0; k < kept; ++k)
                if (keep[k] >= j) sum += aug[keep[k] * AJ + h] * q[keep[k]];
            aq[h] = sum;
        }
        for (int p = 0; p < m; ++p) {
            const float* const ap = aug + p * AJ;
            float held = 0.0f;
            for (int j = LANE, h = 0; j <= p; j += STRIDE, ++h) held += ap[h] * aq[h];
            SUM(held);
            if (LANE == 0) v[row[p]] = -held;
        }
        for (int p = 0; p < m; ++p)
            for (int e = LANE; e < n; e += STRIDE) z[(size_t)row[p] * S + first + e] = stage[p * W + e];
        if (LANE == 0) {
            for (int k = 0; k < M; ++k) preelim.slots.data[pe * M + k] = k < kept ? row[keep[k]] : -1;
            preelim.nB.data[pe] = kept;
        }
        SYNC();
        // Every other row whose sides touch the block: Pi Z_i = Z_i - Q Q^T Z_i, its right-hand side taking back
        // (Q^T Z_i) . r_Q, its diagonal |Pi Z_i|^2 + cfm (the squares summed in entry order, the padding's zeros
        // included). Q is zero past the block's span, so the products there are zeros and the span holds the rest. A
        // row the block does not see (Q^T Z_i exactly zero) keeps its entries. Blocks hold different trees, so their
        // projectors commute: a row touching two takes them in the world's block order.
        for (int i = LANE; i < count; i += STRIDE) {
            const int kind = source[i] >> $shift;
            if (kind == $link || ($mimics && kind == $mimic)) continue;
            const int a = side[i][0], b = side[i][1];
            if ((a < 0 || preelim.art_to_preelim.data[a] != pe) && (b < 0 || preelim.art_to_preelim.data[b] != pe))
                continue;
            float* const zi = z + (size_t)i * S;
            float* const span = zi + first;
            float ri = r[i];
            for (int k = 0; k < kept; ++k) {
                const float* const zk = stage + keep[k] * W;
                float along = 0.0f;
                for (int e = 0; e < n; ++e) along += zk[e] * span[e];
                if (along != 0.0f) {
                    for (int e = 0; e < n; ++e) span[e] -= along * zk[e];
                    ri -= along * q[keep[k]];
                }
            }
            // A contact row's corrected rhs keeps its law's verdict (row_metadata.rhs_tag).
            r[i] = kind == $contact ? $retag : ri;
            float norm = 0.0f;
            for (int e = 0; e < S; ++e) norm += zi[e] * zi[e];
            d[i] = norm + cfm;
        }
        // The stage is the next block's.
        SYNC();
    }
"""


@cache
def close_world(
    capacity: int, entries: int, mimic_blocks: bool, block: int, place: Place = Place.SHARED
) -> wp.Function:
    """A world's closure, the one writer's block phase once every row of the world is written (``lanes`` lanes, at
    least :func:`closure_lanes` of ``entries``, of a block of ``block`` threads): each of the world's blocks in turn,
    modified Gram-Schmidt over its rows (at most ``capacity``; the links', and the mimics' with ``mimic_blocks``) in its
    constraints' order on line ``line``, in place on the packed rows, then every other of the world's ``count`` rows
    corrected on it. ``preelim.slots`` ends with each block's kept rows (``preelim.nB`` of them).

    The block's rows are staged once over its span (at most ``entries`` coordinates; the world's lanes over them, each
    dot product a lane sum) and written back once; the corrections read the kept rows from the stage, a lane a row.
    The stage (:func:`closure_staging`) is at ``place``: the block's shared memory, a stage for each lane group it
    holds (on the CPU, where one thread runs the world, its stack), or where the writer's stage declines it the world's
    line of global memory in ``lines``, with the same arithmetic in the same order."""
    staging = closure_staging(capacity, entries, block)
    if place is Place.SHARED:
        stage, preludes = staging.declarations(), (lane_group("lanes"), SHARED_STORAGE, CPU_MATH)
    else:
        stage = f"    float* const {CLOSURE_ROWS} = lines.data + (size_t)world * lines.shape[1];"
        preludes = (lane_group("lanes"), CPU_MATH)
    source = substitute(
        _CLOSE,
        capacity=int(capacity),
        entries=int(entries),
        stage=stage,
        rows=CLOSURE_ROWS,
        link_rows=int(LINK_ROWS),
        shift=int(UNIT_SHIFT),
        link=int(UNIT_LINK),
        mimic=int(UNIT_MIMIC),
        contact=int(UNIT_CONTACT),
        retag=keep_verdict("ri", "r[i]"),
        mimics=int(bool(mimic_blocks)),
        least=int(closure_lanes(entries)),
    )

    def close(
        world: int,
        line: int,
        count: int,
        lanes: int,
        preelim: Preelim,
        mimic_slot: wp.array[int],
        link_slot: wp.array[int],
        units: wp.array2d[int],
        sides: wp.array2d[wp.vec2i],
        cfm: float,
        Z: wp.array3d[float],
        rhs: wp.array2d[float],
        incident: wp.array2d[float],
        diag: wp.array2d[float],
        lines: wp.array2d[float],
    ): ...

    name = f"close_world_{capacity}_{entries}_{staging.groups}" + ("_mimics" * mimic_blocks)
    close.__name__ = close.__qualname__ = name + ("" if place is Place.SHARED else "_global")
    return wp.func_native(dual_native(source, preludes=preludes))(close)


# The closure's seed of block pe, a lane group a block. Where the warm start carried its seed (the walk's du,
# factor.walk.walk_seed_kernel: the carried contacts' response sum_i Z_i lambda_i on the open trees), the block first
# closes it, du <- du - Q^T Q du (Q: its kept rows' packed rows over its span; every product Q du from the open du):
# each lane holds the span's coordinates it strides over (at most AJ, closure_lanes apart), forms its share of every
# kept row's product, the shares meet in the group's fixed order (SUM, every lane holding each q), and each lane takes
# the kept rows off its coordinates in their order. The kept rows' impulses take -r_Q, their residual at zero change
# (the sweeps' sweep.impulse_seed installs them). Every load is issued before any store, so the seed is a few memory
# latencies, not a chain of them.
_SEED_BLOCKS = """    const int M = $capacity;
#if defined(__CUDA_ARCH__)
    const int AJ = ($entries + $least - 1) / $least;
#else
    const int AJ = $entries;
#endif
    const int pe = tid / LANES;
    if (pe >= blocks) return;
    const int world = preelim.world.data[pe], line = dense_first.data[world], count = preelim.nB.data[pe];
    const int* const slots = preelim.slots.data + (size_t)pe * M;
    float* const impulses =
        world_impulses.data + (size_t)line * (world_impulses.strides[0] / (int)sizeof(*world_impulses.data));
    const float* const r = world_rhs.data + (size_t)line * (world_rhs.strides[0] / (int)sizeof(*world_rhs.data));
    // This lane's kept rows' seeds (rows LANE, LANE + STRIDE, ...), loaded before any store.
    float seed[M];
    for (int k = 0, p = LANE; k < M; ++k, p += STRIDE) seed[k] = p < count ? -r[slots[p]] : 0.0f;
    if (carried != 0) {
        const int first = preelim.span.data[pe][0], end = preelim.span.data[pe][1], S = packed_Z.shape[2];
        const float* const z = packed_Z.data + (size_t)line * (packed_Z.strides[0] / (int)sizeof(*packed_Z.data));
        const int* const dofs = world_dof_indices.data
            + (size_t)world * (world_dof_indices.strides[0] / (int)sizeof(*world_dof_indices.data));
        int dof[AJ];
        float u[AJ];
        for (int h = 0, e = first + LANE; h < AJ; ++h, e += STRIDE) {
            dof[h] = e < end ? dofs[e] : -1;
            u[h] = dof[h] >= 0 ? du.data[dof[h]] : 0.0f;
        }
        float q[M];
        for (int p = 0; p < M; ++p) {
            q[p] = 0.0f;
            if (p >= count) continue;
            const float* const zp = z + (size_t)slots[p] * S;
            for (int h = 0, e = first + LANE; h < AJ; ++h, e += STRIDE)
                if (dof[h] >= 0) q[p] += zp[e] * u[h];
        }
        for (int p = 0; p < M; ++p) SUM(q[p]);
        for (int h = 0, e = first + LANE; h < AJ; ++h, e += STRIDE) {
            if (dof[h] < 0) continue;
            float v = u[h];
            for (int p = 0; p < count; ++p) v -= z[(size_t)slots[p] * S + e] * q[p];
            du.data[dof[h]] = v;
        }
    }
    for (int k = 0, p = LANE; k < M && p < count; ++k, p += STRIDE) impulses[slots[p]] = seed[k];"""


@cache
def seed_blocks_kernel(capacity: int, entries: int) -> wp.Kernel:
    """The closure's seed of blocks of at most ``capacity`` kept rows over spans of at most ``entries`` coordinates,
    after the warm start's gather (``blocks`` blocks, a group of ``lanes`` lanes a block: where carried,
    :func:`closure_lanes` of ``entries``, a lane a coordinate of the carried close; otherwise one): the kept rows'
    impulses ``-r_Q``, their residual at zero change. Where the warm start ``carried`` its seed, the block first closes
    the walk's ``du``, ``du <- du - Q^T Q du``: the corrected rows' ``sum_i Pi Z_i lambda_i``. A block's rows reach only
    its own trees (its span), so the blocks' groups write apart."""
    from ..kernel_template import KernelTemplate, items  # noqa: PLC0415

    capacity, entries = max(int(capacity), 1), max(int(entries), 1)
    source = substitute(_SEED_BLOCKS, capacity=capacity, entries=entries, least=closure_lanes(entries))
    return KernelTemplate(
        f"seed_blocks_{capacity}_{entries}",
        (
            ("blocks", int),
            ("lanes", int),
            ("dense_first", wp.array[int]),
            ("preelim", Preelim),
            ("world_rhs", wp.array2d[float]),
            ("carried", int),
            ("world_dof_indices", wp.array2d[int]),
            ("packed_Z", wp.array3d[float]),
            ("du", wp.array[float]),
            ("world_impulses", wp.array2d[float]),
        ),
        source,
        items("tid", flat=True),
        preludes=(lane_group("lanes"),),
        dual=True,
        native_name="seed_blocks_native",
    ).kernel()
