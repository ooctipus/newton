# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read a FeatherPGS solver's free-body rows back in physical coordinates, and sweep given free-body rows.

The rows' build whitens each side by the walk (:mod:`.walk_rows`): a side is the walk of the body's seed,
``z_c = (J_c - sum_{k > c} (s_c . ut_k) z_k) / ell_c`` over its six coordinates from the last, so a test that checks a
row against physical velocities recovers ``J_c = ell_c z_c + sum_{k > c} (s_c . ut_k) z_k`` from the walk's data.
:func:`sweep_free_body_rows` runs rows a test writes through the general sweep. The module defines no tests.
"""

import inspect

import numpy as np
import warp as wp

from newton._src.core.memory import Place
from newton._src.solvers.feather_pgs import sweep_routes
from newton._src.solvers.feather_pgs.factor.walk import unpack_walk_records
from newton._src.solvers.feather_pgs.row_laws import ROW_CONTACT
from newton._src.solvers.feather_pgs.row_metadata import HEADER_WORDS, record_layout
from newton._src.solvers.feather_pgs.sweep import sweep_kernel
from newton.tests.feather_pgs_law_harness import chain_walk, free_body_Z, free_rows, one_world


def free_body_jacobians(solver, Z_a=None, Z_b=None):
    """The physical Jacobians ``(J_a, J_b)`` of every world's free-body rows, ``[world, row, 6]`` (float64).

    ``Z_a``, ``Z_b`` default to the solver's whitened rows; pass a snapshot of them (and the factors must be the
    ones that whitened it, the step's).
    """
    # Each row's packed twelve: side a's six, then side b's.
    Z = free_body_Z(solver)
    Z_a = Z[..., :6] if Z_a is None else np.asarray(Z_a)
    Z_b = Z[..., 6:] if Z_b is None else np.asarray(Z_b)
    sides = free_rows(solver.placement, solver.placement.row_sides.numpy())
    records = solver.factor.walk_view().data.numpy()
    data = unpack_walk_records(records, records.shape[0]).astype(np.float64)
    starts = solver.forest.articulation_dof_start.numpy()

    def physical(art, z):
        d = data[starts[art] : starts[art] + 6]
        return np.array(
            [z[c] / d[c, 12] + sum(d[c, :6] @ d[k, 6:12] * z[k] for k in range(c + 1, 6)) for c in range(6)]
        )

    jacobians = []
    for Z, arts in ((Z_a, sides[..., 0]), (Z_b, sides[..., 1])):
        J = Z.astype(np.float64).copy()
        worlds, rows = np.nonzero(arts[:, : Z.shape[1]] >= 0)
        for world, row in zip(worlds, rows, strict=True):
            J[world, row] = physical(arts[world, row], J[world, row])
        jacobians.append(J)
    return tuple(jacobians)


def _pack(dof_a: int, inverse: float, rhs: float, kind: int, parent: int) -> tuple[int, ...]:
    """A free-body row's record (:func:`.row_metadata.pack_row_header`): its body's first coordinate (``dof_b`` none), the
    bits of its stored inverse diagonal and right-hand side, its type and its parent (0xFFFF for none)."""
    word = np.uint32(((int(parent) & 0xFFFF) << 16) | int(kind)).view(np.int32)
    as_int = np.array((inverse, rhs), np.float32).view(np.int32)
    return (dof_a << 16) | 0xFFFF, int(as_int[0]), int(as_int[1]), int(word)


def sweep_free_body_rows(device, Z, rhs, types, parents, mu, *, impulses=None, soft=None, iterations=300):
    """Sweep one world's free-body rows on one free body through the general sweep and return their impulses.

    The body has a unit mass factor, so its rows' whitened entries ``Z`` (``[row, 6]``) act on its velocity directly
    and the rows' Delassus block is ``Z Z^T``; each row stores the inverse of its diagonal ``|Z_i|^2`` (zero for an
    empty row). The sweep starts from ``impulses`` (zero by default) and their velocity change ``Z^T impulses`` in the
    walk's ``du``, as the warm start's seed pass leaves it (``carried``), so a row's residual is ``(Z Z^T impulses)_i + rhs_i``. A contact row's rhs word carries its verdict
    (:func:`.row_metadata.rhs_tag`): ``soft`` (rigid by default) steps it by the soft law's weight. Contact rows have no parent; a friction row's parent is its normal row.
    """
    Z = np.asarray(Z, np.float32)
    # The row store's line: 8 dense rows (none live), then the free bodies' from row 8.
    rows, capacity, dense = len(Z), 8, 8
    impulses = np.zeros(rows, np.float32) if impulses is None else np.asarray(impulses, np.float32)
    diag = np.sum(Z.astype(np.float64) ** 2, axis=1)
    # Each contact row's rhs word tagged with its verdict (its lowest bit: 1 soft).
    bits = np.asarray(rhs, np.float32).view(np.int32).copy()
    verdict = np.zeros(rows, bool) if soft is None else np.asarray(soft, bool)
    contact = np.asarray(types) == ROW_CONTACT
    bits[contact] = (bits[contact] & ~1) | verdict[contact].astype(np.int32)
    rhs = bits.view(np.float32)
    inverse = np.where(diag > 0.0, 1.0 / np.where(diag > 0.0, diag, 1.0), 0.0)
    # The line's records from row 0 (the dense rows' metadata streams), the free bodies' from the dense capacity.
    free, words = record_layout(0, dense, dense + capacity)
    records = np.zeros((1, words), np.int32)
    for row in range(rows):
        at = free + row * HEADER_WORDS
        records[0, at : at + HEADER_WORDS] = _pack(0, inverse[row], rhs[row], types[row], parents[row])
    # The line's packed rows (six entries: the body's coordinates), the free bodies' from the dense capacity.
    packed = np.zeros((1, dense + capacity, 6), np.float32)
    packed[0, dense : dense + rows] = Z

    def per_row(values, dtype=np.float32):
        out = np.zeros((1, dense + capacity), dtype)
        out[0, dense : dense + rows] = values
        return wp.array(out, device=device)

    walk = chain_walk(device, [np.eye(6)])
    walk.du = wp.array((Z.T.astype(np.float64) @ impulses).astype(np.float32), device=device)
    values = {
        "general_claims": one_world(device),
        "general_world_grid_stride": 1,
        "world_constraint_count": wp.zeros(1, dtype=wp.int32, device=device),
        "world_dof_indices": wp.array(np.arange(6, dtype=np.int32)[None], device=device),
        "mf_constraint_count": wp.array((rows,), dtype=wp.int32, device=device),
        "mf_contact_rows_end": wp.array((rows,), dtype=wp.int32, device=device),
        "row_record": wp.array(records, device=device),
        "world_impulses": per_row(impulses),
        "body_base": wp.array((dense,), dtype=wp.int32, device=device),
        "packed_Z": wp.array(packed, device=device),
        "world_row_mu": per_row(mu),
        # The body's unit factor as a walk: the sweep starts from walk.du, the impulses' change, and adds its own.
        "walk": walk,
        "iterations": int(iterations),
        "omega": 1.0,
        # The rows' diagonals are |Z|^2 alone: no step regularization.
        "cfm": 0.0,
    }
    kernel = sweep_kernel(
        sweep_routes.GeneralSweep(
            dense,
            capacity,
            6,
            str(wp.get_device(device).arch),
            places=sweep_routes.RowPlaces(Place.STREAMED),
            carried=True,
        )
    )
    arguments = {arg.label: arg for arg in kernel.adj.args}
    inputs = []
    for name in inspect.signature(kernel.func).parameters:
        if name in values:
            inputs.append(values[name])
        elif wp.types.is_array(arguments[name].type):
            inputs.append(wp.zeros((1,) * arguments[name].type.ndim, dtype=arguments[name].type.dtype, device=device))
        elif wp.types.type_is_struct(arguments[name].type):
            inputs.append(arguments[name].type())
        else:
            inputs.append(arguments[name].type(0))
    wp.launch_tiled(kernel, dim=[1], inputs=inputs, block_dim=32, device=device)
    return values["world_impulses"].numpy()[0, dense : dense + rows].astype(np.float64)
