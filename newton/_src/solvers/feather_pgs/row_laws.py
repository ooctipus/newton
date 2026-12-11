# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The row laws: each row's right-hand side, and the candidates of the prefix row families.

A row solves ``J v + rhs = 0`` (or projects it), so ``rhs`` carries the row's
target and its stabilization. Every row builder and sweep that forms a row's
``rhs`` takes it from these laws, in Warp or in native CUDA (:mod:`.law_source`):

* :func:`row_rhs` is the position-level law of every row type, the canonical
  form of :func:`.row_kernels.row_bias`: ``x * inv_dt`` with
  ``inv_dt = 1 / dt``, the bias scaled by ``bias_scale``, and a contact row's verdict, soft or rigid;
* :func:`contact_rhs` is a contact normal row's law, PhoenX's soft contact (:func:`contact_spring`, by row class
  :func:`contact_omega_dt`): a closed gap pushed out by ``beta phi / dt`` and stepped soft, a separated row's
  speculative bias rigid, at a ``beta`` :func:`contact_capped_beta` holds to its bodies' depenetration speed;
* :func:`contact_material_rhs` is a material (compliant) contact normal's law:
  its spring-dashpot bias and its compliance ``eps``; :func:`authored_contact_law`
  gives an authored material's spring and dashpot per unit mass (MuJoCo's rule);
* :func:`contact_restitution_rhs` replaces a closing row's bias by the
  restitution target ``-target + e u`` where :func:`contact_restitution_fires`;
* :func:`joint_limit_side` and :func:`mimic_phi` are the candidates of the prefix families.

The row kinds are the solver's constraint types (:data:`ROW_CONTACT` ...).
"""

import math

import numpy as np
import warp as wp

from ...core.types import MAXVAL
from .law_source import LawFamily

ROW_LAW = LawFamily("RowLaw")
"""The row laws' family; native code calls ``RowLaw::row_rhs(...)``."""

# Row kinds (the solver's constraint types).
ROW_CONTACT = wp.constant(0)
# Kinds 1 and 4 are retired (a free body's speed row and a joint velocity-limit row: a speed limit is the drive's
# motor law, not a constraint).
ROW_FRICTION = wp.constant(2)
ROW_JOINT_LIMIT = wp.constant(3)
# Mimic (joint coupling) row: the bilateral equality ``q_follower - coef1 * q_leader - coef0 = 0`` between two
# coordinates of one articulation, from either of the model's mimic representations
# (:class:`.forest_plan.MimicRelations`); lambda unbounded, Baumgarte drift correction.
ROW_MIMIC = wp.constant(5)
# Link row: one of the six bilateral rows that tie a body's shadow to its primary piece (:mod:`.body_cut`), unbounded
# lambda, Baumgarte drift correction.
ROW_LINK = wp.constant(6)
ROW_TORSION = wp.constant(7)
ROW_KINDS = 8

TOPOLOGY_KINDS = (ROW_JOINT_LIMIT, ROW_MIMIC, ROW_LINK)
"""The topology rows' kinds: a world's rows before its contacts'."""

NO_LIMIT = wp.constant(MAXVAL)
"""Newton's "no limit" (:data:`newton.MAXVAL`): a coordinate's bound at or past it in magnitude bounds nothing
(:attr:`newton.Model.joint_limit_lower`), and takes no row."""

LINK_ROWS = wp.constant(6)
"""A link's rows: three linear and three angular, whatever joint made it."""

CONTACT_END_GAP_SLOP = wp.constant(1.0e-6)
"""Gap within which a contact counts as reached: absorbs float32 residuals of rows that land exactly at contact."""

# The contact law: Box2D v3's soft contact (PhoenX's), critically damped. A spring of angular frequency w / dt and
# damping ratio 1 integrated implicitly over the substep dt gives the bias rate w / (2 zeta + w) / dt and the mass scale
# w (2 zeta + w) / (1 + w (2 zeta + w)): a closed gap is pushed out by w / (w + 2) of itself a substep and its row
# steps by the weight 1 / (1 + g), g = 1 / (w (w + 2)), toward the hard law (the regularized step,
# :func:`.projection_laws.regularized_delta`). A speculative row (an open gap) and a firing rebound stay rigid: the row
# law's verdict, carried in the contact row's rhs word (:func:`.row_metadata.rhs_tag`). The spring's ``w`` is declared
# once by row class, as the reference solver applies its law (:func:`contact_omega_dt`).


CONTACT_OMEGA_DT = math.pi
"""A dense contact row's spring ``w``: the substep's Nyquist frequency times the substep."""


def contact_omega_dt(free: bool, substeps: int, sweeps: int) -> float:
    """A contact row class's spring ``w`` (its angular frequency times the substep): a dense row's (a contact that
    touches a multi-body tree, the reference solver's reduced-coordinate contact) the substep's Nyquist ``pi``; a
    free-body row's (its maximal-coordinate contact) the least of ``pi``, twice the rate its gaps are measured (one
    collision pass a step of ``substeps``: ``4 pi / substeps``) and the stiffest spring ``sweeps`` Gauss-Seidel
    sweeps a substep keep stable under the warm start. A free body's push-out past the pass's rate would act on a gap
    the substeps only extrapolate, and pumps the impulses of a chain's contradicting link contacts.

    The sweeps' bound (the reference solver's ``contact_spring_omega_dt``, without relax sweeps): a warm-started row
    keeps ``r = (1 / (1 + g))^sweeps`` of its carried impulse over a substep's sweeps and pushes ``beta`` of its gap
    out (:func:`contact_spring`); along a structure's slowest modes the substep grows the motion unless
    ``beta r <= 1 - r`` (:func:`.warm_start.carry_share`). It binds below 8 sweeps (4 sweeps ``0.691 pi``, 6
    ``0.861 pi``). Measured on a 26-card house at 4 sweeps: past the bound it falls in 2 of 8 runs with cold
    friction and rings at ~58 Hz with carried friction; at the bound it falls in none of 8 with either.

    Dense rows keep ``pi`` at any sweep count, although their sweeps have slow modes too (a tree stance's four-foot
    load split settles slowly at 2 sweeps with carried friction): the ragdoll piles' contacts are dense rows, and
    the soft law's rest depth goes as ``g / beta`` (``pi`` 0.101, ``0.691 pi`` 0.212, ``0.471 pi`` 0.457). Measured
    under the bound: the 4k ragdoll pile's depth p99 0.483 against 0.230 mm at 4 sweeps and 0.987 against 0.227 at 2,
    and the 64-ragdoll fall's impact speed p99 6.51 m/s against 5.95 (the 16-sweep solve's 5.90)."""
    if not free:
        return CONTACT_OMEGA_DT
    sweeps = max(int(sweeps), 1)

    def stable(w: float) -> bool:
        beta, _, weight = contact_spring(w)
        return weight**sweeps * (1.0 + beta) <= 1.0

    w = min(CONTACT_OMEGA_DT, 4.0 * math.pi / max(int(substeps), 1))
    if stable(w):
        return w
    lo, hi = 0.0, w
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return lo


def contact_spring(omega_dt: float) -> tuple[float, float, float]:
    """The soft contact law at spring ``w = omega_dt``, each a float32: the closed gap's push-out a substep
    ``w / (w + 2)`` (the normal row's Baumgarte ``beta``), the row's relative compliance ``g = 1 / (w (w + 2))`` (its
    compliance ``g d`` on its diagonal ``d``) and its step weight ``1 / (1 + g)``."""
    w = float(omega_dt)
    stiffness = w * (w + 2.0)
    return (
        float(np.float32(w / (w + 2.0))),
        float(np.float32(1.0 / stiffness)),
        float(np.float32(1.0 / (1.0 + 1.0 / stiffness))),
    )


_DENSE_SPRING = contact_spring(CONTACT_OMEGA_DT)
CONTACT_PUSH_OUT = wp.constant(_DENSE_SPRING[0])
"""A closed contact gap's push-out a substep on a dense row (:func:`contact_spring` at Nyquist): its Baumgarte ``beta``."""
CONTACT_SOFT_G = wp.constant(_DENSE_SPRING[1])
"""A soft dense contact row's relative compliance ``g``: its compliance ``g d`` on its diagonal ``d``."""
CONTACT_SOFT_W = wp.constant(_DENSE_SPRING[2])
"""A soft dense contact row's step weight ``1 / (1 + g)``."""
CONTACT_MAX_PUSH_SPEED = 2.0
"""A body's depenetration speed cap [m/s] where it declares none (PhoenX's): the default of
``rigid_body_max_depenetration_velocity``."""

SEPARATION_MARGIN = wp.constant(1.0e-5)
SEPARATION_SCALE = wp.constant(2.0**-20)


@ROW_LAW.law
def separates(residual: float, magnitude: float) -> bool:
    """Whether a unilateral row keeps its zero impulse at a motion: its residual there (at the predictor,
    ``J v_hat + b``) stays above ``SEPARATION_MARGIN`` [m/s] plus ``SEPARATION_SCALE`` of its terms' ``magnitude``, so
    the complete path's own rounding of it is positive too. The one verdict of every unilateral row: a contact normal
    (:func:`.row_slots._admit_contact`) and a joint position-limit side (:func:`.prefix_rows.limits`); a row that
    does not separate is marked (it may act), and a world none of whose rows is marked keeps zero impulse (P4)."""
    margin = SEPARATION_MARGIN + SEPARATION_SCALE * magnitude
    return wp.isfinite(residual) and wp.isfinite(margin) and residual >= margin


@ROW_LAW.law
def contact_restitution_fires(phi: float, relative_incident: float, dt: float, threshold: float) -> bool:
    """Return whether a frozen incident impact qualifies for a rebound target.

    Fires only for a closing contact faster than ``threshold`` that is already at
    the surface or reaches it during the step; the end-gap slop absorbs float32
    residuals on rows that land exactly at contact.
    """
    if relative_incident >= -threshold:
        return False
    if phi <= CONTACT_END_GAP_SLOP:
        return True
    return phi + dt * relative_incident <= CONTACT_END_GAP_SLOP


@ROW_LAW.law
def contact_restitution_rhs(
    phi: float, relative_incident: float, target: float, restitution: float, dt: float, threshold: float
) -> tuple[bool, float]:
    """Return whether restitution replaces a contact normal row's bias, and the rebound ``rhs``.

    ``relative_incident`` is the row's frozen incident velocity less its target. A
    firing row solves ``J v = -e u``: its ``rhs`` is ``-target + e u`` and its
    verdict rigid (an impact is impulsive, not a spring).
    """
    fires = restitution > 0.0 and contact_restitution_fires(phi, relative_incident, dt, threshold)
    return fires, -target + restitution * relative_incident


@ROW_LAW.law
def contact_rhs(
    phi: float,
    beta: float,
    target: float,
    inv_dt: float,
    bias_scale: float,
    speculative_scale: float,
) -> tuple[float, bool]:
    """Return a contact normal row's ``rhs`` and its verdict, whether it is soft.

    A closed gap (``phi <= 0``) takes the Baumgarte bias ``bias_scale * beta * phi / dt`` and is soft: it steps by
    :data:`CONTACT_SOFT_W`. A separated row may close its gap during the step: it takes ``speculative_scale * phi /
    dt`` and stays rigid.
    """
    rhs = -target
    soft = phi <= 0.0
    if soft:
        rhs += bias_scale * beta * phi * inv_dt
    else:
        rhs += speculative_scale * phi * inv_dt
    return rhs, soft


@ROW_LAW.law
def contact_rhs_rate(phi: float, beta: float, inv_dt: float, bias_scale: float, speculative_scale: float) -> float:
    """Return ``|d rhs / d phi|`` [1/s] of :func:`contact_rhs`: the rate at which the row's law turns an error of its gap
    into one of its right-hand side, ``bias_scale beta / dt`` in penetration and ``speculative_scale / dt`` across an
    open gap."""
    rate = speculative_scale * inv_dt
    if phi <= 0.0:
        rate = bias_scale * beta * inv_dt
    return wp.abs(rate)


@ROW_LAW.law
def contact_material_rhs(phi: float, target: float, stiffness: float, damping: float, dt: float) -> tuple[float, float]:
    """Return a material contact normal row's ``rhs`` and its compliance ``eps`` [1/kg].

    The contact pushes with ``F = max(0, -k phi' - c u')`` at the step's end, backward Euler in the force: the row
    ``J v + rhs + eps lambda`` with ``eps = 1 / (dt (dt k + c'))``, ``rhs = k phi / (dt k + c') - target`` and
    ``c' = c`` while ``phi <= 0``; a dashpot does not act across an open gap (``c' = 0``). The row takes neither
    restitution nor the relative regularization: its dashpot is its rebound law, its ``eps`` physical.
    """
    denominator = dt * stiffness + wp.where(phi <= 0.0, damping, 0.0)
    return stiffness * phi / denominator - target, 1.0 / (dt * denominator)


@ROW_LAW.law
def contact_material_rate(phi: float, stiffness: float, damping: float, dt: float) -> float:
    """Return ``|d rhs / d phi|`` [1/s] of :func:`contact_material_rhs`: ``k / (dt k + c')``."""
    denominator = dt * stiffness + wp.where(phi <= 0.0, damping, 0.0)
    return wp.abs(stiffness / denominator)


MATERIAL_TIMECONST = wp.constant(0.02)
MATERIAL_DAMPRATIO = wp.constant(1.0)
"""MuJoCo's default solref ``(timeconst [s], dampratio)``: a shape's whose stiffness or damping is not positive."""
MATERIAL_IMP_MIN = wp.constant(0.9)
MATERIAL_IMP_MAX = wp.constant(0.95)
MATERIAL_IMP_WIDTH = wp.constant(0.001)
MATERIAL_IMP_MID = wp.constant(0.5)
"""MuJoCo's default solimp ``(dmin, dmax, width [m], midpoint, power 2)``: the impedance over a contact's depth."""


@ROW_LAW.law(cuda=False)
def material_solref(stiffness: float, damping: float) -> wp.vec2:
    """Return a shape's MuJoCo ``solref`` from its material: ``(2 / kd, kd / (2 sqrt(ke)))``, Newton's conversion for
    MJWarp (``convert_solref(ke, kd, 1, 1)``), and MuJoCo's default where either value is not positive."""
    if stiffness > 0.0 and damping > 0.0:
        return wp.vec2(2.0 / damping, 0.5 * damping / wp.sqrt(stiffness))
    return wp.vec2(MATERIAL_TIMECONST, MATERIAL_DAMPRATIO)


@ROW_LAW.law(cuda=False)
def material_impedance(phi: float) -> float:
    """Return MuJoCo's impedance at gap ``phi`` [m] on the default solimp curve: ``dmin`` at contact rising to
    ``dmax`` at a depth of ``width``, a power-2 sigmoid through the midpoint (``_contact_kbimp``)."""
    x = wp.min(wp.abs(phi) / MATERIAL_IMP_WIDTH, 1.0)
    y = 2.0 * x * x
    if x > MATERIAL_IMP_MID:
        y = 1.0 - 2.0 * (1.0 - x) * (1.0 - x)
    return MATERIAL_IMP_MIN + y * (MATERIAL_IMP_MAX - MATERIAL_IMP_MIN)


@ROW_LAW.law(cuda=False)
def authored_contact_law(
    stiffness_a: float, damping_a: float, stiffness_b: float, damping_b: float, phi: float, dt: float
) -> tuple[float, float]:
    """Return an authored material contact's spring ``kappa`` [1/s^2] and dashpot ``beta`` [1/s] per unit effective
    mass, MuJoCo's soft contact at rest (DECISIONS 11-16, "Authored materials only").

    MuJoCo's pair rule: the mean of the two shapes' :func:`material_solref` (equal solmix, no priority), its time
    constant at least ``2 dt`` (refsafe). Its row ``k = 1 / (dmax^2 tc^2 dr^2)``, ``b = 2 / (dmax tc)`` with the
    impedance ``imp`` (:func:`material_impedance`) and regularization ``R = (1 - imp) / imp w`` holds a resting
    contact at ``f = -(k imp pos + b v) / R``: the spring ``kappa = k imp^2 / (1 - imp)`` and dashpot
    ``beta = b imp / (1 - imp)`` times the contact's effective mass. The law is the material's normal stiffness,
    independent of the cone (no pyramid factor). :func:`contact_material_rhs` given ``kappa`` and ``beta`` returns
    the row's rhs and its relative compliance ``rho``: ``eps = rho d`` on the row's diagonal ``d``.
    """
    solref = 0.5 * (material_solref(stiffness_a, damping_a) + material_solref(stiffness_b, damping_b))
    timeconst = wp.max(solref[0], 2.0 * dt)
    dampratio = solref[1]
    k = 1.0 / (MATERIAL_IMP_MAX * MATERIAL_IMP_MAX * timeconst * timeconst * dampratio * dampratio)
    b = 2.0 / (MATERIAL_IMP_MAX * timeconst)
    imp = material_impedance(phi)
    share = imp / (1.0 - imp)
    return k * imp * share, b * share


@ROW_LAW.law
def contact_capped_beta(phi: float, beta: float, cap: float, dt: float) -> float:
    """Return a contact normal row's ``beta`` under the depenetration speed ``cap`` [m/s]: the largest value up to
    ``beta`` whose Baumgarte speed ``beta |phi| / dt`` stays within ``cap``. The cap lives in the row's ``beta``, so
    every row store's rhs reads it. A separated row, and a cap that is not positive and finite, keep ``beta``.
    """
    if phi < 0.0 and cap > 0.0 and wp.isfinite(cap):
        return wp.min(beta, -cap * dt / phi)
    return beta


@ROW_LAW.law
def contact_depenetration_cap(body_a: int, body_b: int, max_depenetration_velocity: wp.array[float]) -> float:
    """Return the depenetration speed cap of a contact from its responding bodies (-1: none on that side).

    Body A's cap stands unless body B's is positive, finite and smaller; a cap that
    is not positive and finite applies none (:func:`contact_capped_beta`). Without a
    responding body the cap is ``1e20``.
    """
    cap = float(1.0e20)
    if body_a >= 0:
        cap = max_depenetration_velocity[body_a]
    if body_b >= 0:
        cap_b = max_depenetration_velocity[body_b]
        if cap_b > 0.0 and wp.isfinite(cap_b):
            if cap_b < cap:
                cap = cap_b
    return cap


@ROW_LAW.law
def limit_rhs(
    phi: float, beta: float, target: float, inv_dt: float, bias_scale: float, speculative_scale: float
) -> float:
    """Return a joint-limit row's ``rhs``: Baumgarte on a violated limit, else motion up to the bound.

    A row inside its bound (``phi >= 0``) allows closing it during the step, PhysX's
    ``nextErr`` limit branch, scaled by ``speculative_scale``.
    """
    rhs = -target
    if phi < 0.0:
        rhs += bias_scale * beta * phi * inv_dt
    else:
        rhs += speculative_scale * phi * inv_dt
    return rhs


@ROW_LAW.law
def row_rhs(
    kind: int,
    phi: float,
    beta: float,
    target: float,
    inv_dt: float,
    bias_scale: float,
    contact_speculative_scale: float,
    limit_speculative_scale: float,
) -> tuple[float, bool]:
    """Return a row's position-level ``rhs`` and whether it is soft (a contact's verdict), by row kind.

    * contact: :func:`contact_rhs`, its ``beta`` already capped (:func:`contact_capped_beta`);
    * friction (the anchor's tangential displacement), a contact's spin row (its twist displacement), mimic and link
      (bilateral equalities): Baumgarte from both sides, ``bias_scale * beta * phi / dt``;
    * joint limit: :func:`limit_rhs`;
    * other rows: ``-target`` only.
    """
    rhs = -target
    soft = False
    if kind == ROW_CONTACT:
        rhs, soft = contact_rhs(phi, beta, target, inv_dt, bias_scale, contact_speculative_scale)
    elif kind == ROW_FRICTION or kind == ROW_TORSION or kind == ROW_MIMIC or kind == ROW_LINK:
        rhs += bias_scale * beta * phi * inv_dt
    elif kind == ROW_JOINT_LIMIT:
        rhs = limit_rhs(phi, beta, target, inv_dt, bias_scale, limit_speculative_scale)
    return rhs, soft


@ROW_LAW.law
def joint_limit_side(
    q: float, lower: float, upper: float, side: int, activation_gap: float
) -> tuple[bool, float, float]:
    """Return one side of a coordinate's position limit as a row candidate: ``(active, phi, sign)``.

    Side 0 bounds from below (``phi = q - lower``, ``J = +1``), side 1 from above
    (``phi = upper - q``, ``J = -1``). A side is active when its bound limits (inside :data:`NO_LIMIT`) and
    ``q`` lies within ``activation_gap`` of it, violated or not.
    """
    if side == 0:
        return wp.abs(lower) < NO_LIMIT and q <= lower + activation_gap, q - lower, 1.0
    return wp.abs(upper) < NO_LIMIT and q >= upper - activation_gap, upper - q, -1.0


@ROW_LAW.law
def mimic_phi(q_follower: float, q_leader: float, coef0: float, coef1: float) -> float:
    """Return a mimic row's violation ``q_follower - coef1 q_leader - coef0`` (row ``J = e_f - coef1 e_l``)."""
    return q_follower - coef1 * q_leader - coef0
