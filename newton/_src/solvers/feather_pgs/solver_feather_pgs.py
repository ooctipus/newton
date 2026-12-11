# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import dataclasses
import sys
import warnings
from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import warp as wp

from ...core import execution
from ...core.contact_pool import FORECAST_QUEUE, capturing
from ...core.types import override
from ...exceptions import NewtonWarning
from ...sim import Contacts, Control, Model, ModelBuilder, ModelFlags, State, StateFlags
from ..semi_implicit.kernels_contact import (
    eval_particle_body_contact_forces,
    eval_particle_contact_forces,
)
from ..semi_implicit.kernels_particle import (
    eval_bending_forces,
    eval_spring_forces,
    eval_tetrahedra_forces,
    eval_triangle_forces,
)
from ..solver import SolverBase
from . import environment_flags as _environment_flags
from .audit import Audit
from .body_cut import BodyCut
from .class_plan import ClassInputs, general_reason, plan_class
from .configuration import Diagnostics, check_options
from .field_group import Field, FieldGroup, SolverArrays
from .forest_plan import ForestPlan, joint_forest
from .joint_wrenches import parent_wrenches
from .path_selection import applied_options, measurement_selection, route_selection
from .placement import Placement, RowsDropped
from .route_table import Pins, RouteRow
from .row_laws import CONTACT_MAX_PUSH_SPEED
from .rows import RowLaws
from .sleep import Sleep
from .step_plan import Capacities, Step, StepPlan, StepSpec
from .sweep_plan import Sweep
from .tree_factor import TreeFactor

DOF_WORK = FieldGroup(
    Field("v_hat", wp.float32, ("dof",)),
    Field("v_out", wp.float32, ("dof",)),
)
"""Per-DOF velocity work vectors."""

BODY_WORK = FieldGroup(Field("body_twist", wp.spatial_vector, ("body",)))
"""Each body's predicted twist (``v_hat``'s), formed once a substep that holds its rows (:func:`.row_build.body_twists`)."""

STAGE3_SNAPSHOTS = FieldGroup(
    Field("_debug_stage3_qd_work", wp.float32, ("dof",)),
    Field("_debug_stage3_joint_qdd", wp.float32, ("dof",)),
    Field("_debug_stage3_v_hat", wp.float32, ("dof",)),
)
"""Stage-3 snapshots for external NaN dumpers (opt-in)."""


class SolverFeatherPGS(SolverBase):
    """A semi-implicit integrator using symplectic Euler that operates
    on reduced (also called generalized) coordinates to simulate articulated rigid body dynamics
    based on Featherstone's composite rigid body algorithm (CRBA).

    See: Featherstone, Roy. Rigid Body Dynamics Algorithms. Springer US, 2014.

    Instead of maximal coordinates :attr:`~newton.State.body_q` (rigid body positions) and :attr:`~newton.State.body_qd`
    (rigid body velocities) as is the case in :class:`~newton.solvers.SolverSemiImplicit` and :class:`~newton.solvers.SolverXPBD`,
    :class:`~newton.solvers.SolverFeatherPGS` uses :attr:`~newton.State.joint_q` and :attr:`~newton.State.joint_qd` to represent
    the positions and velocities of joints without allowing any redundant degrees of freedom.

    After constructing :class:`~newton.Model` and :class:`~newton.State` objects this time-integrator
    may be used to advance the simulation state forward in time.

    Note:
        Unlike :class:`~newton.solvers.SolverSemiImplicit` and :class:`~newton.solvers.SolverXPBD`, :class:`~newton.solvers.SolverFeatherPGS`
        does not simulate rigid bodies with nonzero mass as floating bodies if they are not connected through any joints.
        Floating-base systems require an explicit free joint with which the body is connected to the world,
        see :meth:`newton.ModelBuilder.add_joint_free`. Bodies that joints join outside every articulation
        (``add_link`` and ``add_joint_*`` without ``add_articulation``, as maximal-coordinate scenes build ragdolls and
        bridges) are simulated: each group of them is rooted at its joint to the world, else at a free root the solver
        adds on its first body, and its state is its bodies' (``body_q``, ``body_qd``); see :mod:`.body_cut`.

    Semi-implicit integration is not unconditionally stable. Accuracy and
    stability depend on the timestep, inertia conditioning and constraint
    convergence; contact and friction also exchange and dissipate energy.

    See: https://en.wikipedia.org/wiki/Semi-implicit_Euler_method

    This solver uses the routines from :class:`~newton.solvers.SolverSemiImplicit` to simulate particles, cloth, and soft bodies.

    Example
    -------

    .. code-block:: python

        solver = newton.solvers.SolverFeatherPGS(model)

        # simulation loop
        for i in range(100):
            solver.step(state_in, state_out, control, contacts, dt)
            state_in, state_out = state_out, state_in

    Rigid-contact restitution is part of the ordinary normal contact row in
    ``"split"`` and ``"matrix_free"`` modes. It uses the
    arithmetic mean of the two shape coefficients and freezes the incident
    relative normal velocity before contact impulses are applied. A sufficiently
    fast contact predicted to reach the surface during the step replaces its
    geometric/speculative bias with Newton's rebound target. As in a conventional discrete PGS solver, the qualifying
    rebound velocity is used for the whole step; this gives the intended
    post-impact velocity but a first-order, impact-phase-dependent position
    offset. Reduce the timestep when substep impact position matters.

    A kinematic body (:attr:`~newton.BodyFlags.KINEMATIC`, a root joint's child) moves only as its user prescribes:
    by its joint state (``joint_q``/``joint_qd``, with :meth:`notify_state_changed`, or :func:`newton.eval_fk` and
    :meth:`reset`) or by its body state (``body_q``/``body_qd``, as the collision pipeline reads it). At each step's
    entry a kinematic root whose body state differs from what the solver last published takes its joint coordinates
    from it (Newton's inverse kinematics of its joint) and invalidates its cached kinematics; otherwise its joint state
    stands. The pose holds for the step and the twist is what contacts and joints see. This holds for roots that are
    kinematic when the solver is built.

    Moving surfaces (a conveyor's belt: a mesh built with ``enable_surface_velocity=True``, whose
    ``Contacts.rigid_contact_surface_velocity`` the collision pipeline samples) move their material past their
    bodies: a contact's friction holds its surfaces, not its bodies, together. Its friction rows' target is the
    surfaces' tangential relative velocity and its friction anchor travels with them, so a box on a belt slides at
    Coulomb's rate until it rides at the belt's speed.

    ``placement.constraint_overflow`` is a device boolean array with one entry per solver
    world. It records contact-buffer overflow or dropped constraint rows even
    when detailed row watermarks are disabled, and persists until :meth:`reset`.
    Global mesh-reducer table/buffer losses conservatively mark every world
    invalid because that producer does not attribute losses to individual worlds.
    Other broad/narrow-phase pair-buffer failures are outside this status contract.
    Read it in an RL observation/termination kernel, or call
    :meth:`check_constraint_capacity` outside capture at an observation boundary
    to reject incomplete physics. Ordinary stepping does not synchronize it.

    A joint of two or more turns (free, ball, universal, D6) takes its own
    gyroscopic motion by an energy-keeping implicit midpoint (bounded
    microsteps at fast spin) instead of the explicit ``w x (I w)``, about the
    point the joint pins: a free body or a fast link on a still parent keeps
    its rotational energy at any step. Hinges and slides keep the explicit
    form (a hinge's own gyroscopic power is zero). Pose integration remains
    first-order; accurate rotational trajectories still require a suitable
    simulation timestep.

    Where the collision pipeline gives contacts identity (``contact_matching="latest"`` or ``"sticky"``: each contact
    matched to one of its last pass), each contact's normal row starts the step from the share of its last normal
    impulse its row law keeps stable, ``1 / (1 + dt rho)`` with ``rho`` the rate its law undoes it at (the whole
    impulse, a material contact's its spring's share; :func:`.warm_start.carry_share`); fresh contacts, friction rows and every other row start cold, and contacts without identity
    start every step cold. The solver takes the identity from the model's collision pipeline at construction, and a
    step whose contacts differ in it plans the step anew (outside graph capture; under capture it raises).

    Construction chooses each world's owners, factors, rows and sweeps from the
    model's topology, the options and the device's resources (never by timing);
    :meth:`get_path_selection` records every choice with its reason. The
    ``FEATHER_PGS_*`` environment switches it reads are declared, each with its
    meaning, in ``environment_flags.FLAGS`` of this package, and the record lists
    those present at construction (``environment``).

    """

    Diagnostics = Diagnostics
    """The record of the ``diagnostics`` option: what the solver reads out beside the step (:class:`.Diagnostics`)."""

    # Conformance-tested against body-pair-reduced contact buffers (test_contact_reduction_body_pairs); the warm start
    # carries by the contacts' identity, which matching gives on the written (retained) contacts.
    supports_body_pair_reduced_contacts: bool = True
    SUPPORTED_OBSERVABLES = frozenset({SolverBase.ObservableKind.CONTACT_F, SolverBase.ObservableKind.BODY_PARENT_F})

    joint_qd_public_convention: bool = True
    """Whether free-joint ``joint_qd`` uses Newton's public twist convention.

    FeatherPGS stores free-joint ``joint_qd`` as ``(v_com_world, omega_world)`` [m/s, rad/s],
    matching :func:`newton.eval_fk`. The vanilla Featherstone solver instead uses an internal
    world-origin-referenced spatial twist, which requires
    ``eval_fk_with_velocity_conversion``.

    Integration layers that refresh maximal body state from joint state (for example after
    reset writes) must dispatch on this attribute. Applying the Featherstone-internal helper
    to public-convention ``joint_qd`` re-references the free-joint twist to the world origin,
    adding ``omega x x_com_world`` of phantom linear velocity to :attr:`newton.State.body_qd`
    that grows with the body's distance from the world origin.
    """

    Pins = Pins
    """The test-only route pins a test passes as ``pins`` (:class:`.route_table.Pins`)."""

    @classmethod
    def register_custom_attributes(cls, builder: ModelBuilder) -> None:
        """Register the rigid-body attributes consumed by FeatherPGS.

        ``rigid_body_max_depenetration_velocity`` [m/s] bounds a body's contact correction velocity
        (``physxRigidBody:maxDepenetrationVelocity``, default :data:`.row_laws.CONTACT_MAX_PUSH_SPEED`, 2 m/s).
        ``body_gravity_compensation`` is the fraction of a body's weight that is cancelled
        (``mjc:gravcomp``, MJCF ``gravcomp``, default 0): the body's weight is
        ``(1 - c) m g`` and its inertia is unchanged, so ``1`` makes it weightless. A write
        to it is an inertial change: announce it with
        :attr:`~newton.ModelFlags.BODY_INERTIAL_PROPERTIES` (:meth:`notify_model_changed`).
        """

        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="rigid_body_max_depenetration_velocity",
                frequency=Model.AttributeFrequency.BODY,
                dtype=wp.float32,
                default=CONTACT_MAX_PUSH_SPEED,
                usd_attribute_name="physxRigidBody:maxDepenetrationVelocity",
            )
        )
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name="body_gravity_compensation",
                frequency=Model.AttributeFrequency.BODY,
                dtype=wp.float32,
                default=0.0,
                usd_attribute_name="mjc:gravcomp",
                mjcf_attribute_name="gravcomp",
            )
        )

    def __init__(
        self,
        model: Model,
        *,
        substeps: int = 1,
        contact_row_life: int = 1,
        contact_row_turn: float = 0.05,
        angular_damping: float = 0.0,
        update_mass_matrix_interval: int = 1,
        enable_contact_friction: bool = True,
        contact_friction_gap_threshold: float = float("inf"),
        enable_joint_limits: bool = False,
        enable_bilateral_preelimination: bool = False,
        joint_limit_activation_gap: float = float("inf"),
        pgs_iterations: int = 12,
        pgs_beta: float = 0.2,
        pgs_cfm: float = 1.0e-6,
        pgs_omega: float = 1.0,
        dense_max_constraints: int = 32,
        mf_max_constraints: int = 512,
        restitution_velocity_threshold: float = 0.5,
        sleep_velocity_threshold: float = 3.0e-3,
        contact_speculative_scale: float = 1.0,
        contact_gap_gate: float = 0.0,
        enable_restitution: bool = True,
        same_articulation_contact_gap_gate: float = 0.0,
        articulation_pair_contact_gap_gate: float = 0.0,
        friction_anchor_beta: float | None = None,
        contact_torsion: bool = False,
        contact_compliance: bool = False,
        tracking_volumes: Sequence[int] | None = None,
        diagnostics: Diagnostics | None = None,
        pins: Pins | None = None,
    ):
        """Create the solver for ``model``.

        Every option after ``model`` is keyword-only.

        Args:
            model (Model): the model to be simulated.
            substeps (int, optional): The substeps one :meth:`step` runs, each of ``dt / substeps``, against the
                step's contacts: one collision pass. What the pass decides (the contacts' friction regions) is decided
                once; each substep integrates from the last one's state, under the step's control and applied wrenches
                (``state_in.body_f``). A step that collides each time takes 1. The free-body contact rows' spring is at
                most twice the pass's rate, ``min(pi, 4 pi / substeps)`` times the substep
                (:func:`.row_laws.contact_omega_dt`). Must be positive. Defaults to 1.
            contact_row_life (int, optional): The substeps a contact row lives. Substep ``k`` of a step with
                ``k % contact_row_life == 0`` forms the contact rows; the substeps between hold them: each row keeps
                its entries, diagonal, record and friction record from the substep that formed it and re-forms its
                right-hand side alone at the bodies' current poses and predicted velocities (the Jacobian at the
                row's held normal, tangents and point is current; its effective mass lags by up to
                ``contact_row_life - 1`` substeps), a free body's row and a tree's alike; a tree's row only while its
                bodies turn within ``contact_row_turn``. A world that reserves its contacts' rows anew forms them, a
                world with bilateral blocks (whose closure reads every row) writes its rows every substep, and the
                free bodies' friction regions (a plan without contact identity) form their rows every substep. 1 forms
                every row every substep. Must be positive. Defaults to 1.
            contact_row_turn (float, optional): The turn [rad] a held tree contact row's bodies may make over the
                hold. A tree's row holds its whole walked response (its tree's coordinates), exact only at the
                configuration that formed it: on a substep that holds the rows, a row whose bodies' predicted angular
                speed times the hold (``(contact_row_life - 1)`` substeps) exceeds this bound is formed again, the
                others hold. Measured on the 32,000-ragdoll pile at ``contact_row_life=3`` (2.08 ms substeps): with
                every tree row held, one limb's contact pumped its spin from about 100 to 1,345 rad/s and went
                non-finite; at 0.05 rad (12 rad/s) every perturbed run stays finite, the fall's fast-spinning bodies
                are as few as with rows formed every substep, and the resting piles keep the held rows' shallower
                depth; 0.02 rad reads the same physics at a higher cost. Must be finite and non-negative. Defaults
                to 0.05.
            contact_torsion: Resist spin about each contact's normal: a friction contact takes a spin row beside its
                friction pair, and the pair and the spin row share the elliptic cone
                ``|(t1 / mu, t2 / mu, s / mu_t)| <= lambda_n`` (the soft-finger contact). ``mu_t`` [m] is the
                contact's torsional coefficient, the mean of its shapes' ``Model.shape_material_mu_torsional``
                (as ``mu`` is the mean of their ``shape_material_mu``); a zero coefficient pins the spin. Under
                persistent friction patches each anchor's spin row shares the region's capacity as its pair shares
                the region's friction. Point contacts (spheres, fingertips) are its use: a flat contact's several
                points already resist spin through their friction's lever arms. Off by default.
            contact_compliance: Contacts of positive ``Contacts.rigid_contact_stiffness`` [N/m] are material
                contacts: each pushes with ``F = max(0, -k phi - c u)`` at the step's end (backward Euler), with the
                contact's ``rigid_contact_damping`` [N s/m] (no dashpot across an open gap), and its tangents take
                the contact's ``rigid_contact_friction`` scale (zero meaning one). Zero stiffness keeps the rigid
                law. The law is the row law's compliance ``eps = 1 / (dt (dt k + c))``: a material normal takes
                neither restitution nor the soft contact law's weight. The contacts must carry the three
                per-contact arrays. Every placement takes it: each sweep steps a material normal by the weight
                ``d / (d + eps)`` of the diagonal it forms. Defaults to False. Independently of this option, a
                contact of a shape that authors its stiffness or damping (:attr:`~newton.ShapeFlags.CONTACT_MATERIAL`)
                is a material contact by MuJoCo's soft contact at rest: the mean of the two shapes' ``solref``
                ``(2 / kd, kd / (2 sqrt(ke)))`` (an unauthored side its stored default), a time constant of at least
                ``2 dt``, MuJoCo's default ``solimp``, a spring and dashpot per unit effective mass, so its compliance
                is relative to the row's diagonal; it takes no restitution. A model without such a shape keeps the
                rigid law.
            angular_damping (float, optional): Angular damping rate [1/s] of free root bodies' spin, a numerical
                damper, not a contact law: it slows a body's spin every substep, in flight and in contact alike.
                Defaults to 0: none.
            update_mass_matrix_interval (int, optional): How often to update the mass matrix (every n-th time the
                :meth:`step` function gets called). The cadence flag is evaluated on the host each step, so under
                CUDA graph capture the 0/1 pattern is baked at capture time: with K steps captured per graph,
                replays repeat the captured K-step pattern, so only intervals whose pattern fits the capture are
                honored (a 2-step graph captured at step 0 bakes [1, 0]; interval=2 is exact while interval>=3
                silently degrades to an effective interval of 2). Intervals must divide or equal the captured
                step pattern to behave as requested. Per-articulation limit-count changes still trigger a
                device-side mass refresh on skipped steps. Defaults to 1.
            enable_contact_friction (bool, optional): Enables Coulomb friction contacts inside the PGS solve. Defaults to True.
            contact_friction_gap_threshold (float, optional): Only build friction rows for contacts with
                ``phi <= contact_friction_gap_threshold``. This mirrors PhysX's separate friction-anchor
                distance threshold while leaving speculative normal rows intact. Defaults to ``inf`` to
                preserve legacy FeatherPGS behavior.
            friction_anchor_beta (float | None, optional): The stick's gain: the positional correction strength of
                the friction law, finite and positive; ``None`` takes 0.2. The law
                groups compatible contacts on a body pair into regions,
                select up to two friction locations per region, and share the total
                normal impulse equally between those anchors. Normal contacts are preserved.
                Twisting resistance comes only from the separation between the anchors;
                a single-anchor region has no independent torsional stiction constraint
                unless ``contact_torsion`` gives each anchor a spin row.
                For uniform pad-friction randomization, sample one coefficient per pad
                and assign it to all constituent convex shapes. Different coefficients
                define separate regions and are not pooled across material boundaries.
                Anchor history is independent of collision contact matching, including across
                convex shapes on the same body. Geometry-scaled correlation and detected
                sliding determine when anchors are replaced; they do not require user tuning.
                Friction locations follow the current contact region while tangential displacement
                and impulses persist. The displacement follows pose increments at the current row points,
                including externally imposed motion and position-only solver passes; it does not tether rolling objects to
                an old footprint. This applies equally to analytic shapes, convex hulls, and meshes.
                After teleporting a body, call ``reset(state)`` (optionally with ``world_mask``)
                to discard history, since jumps within the correlation limits contribute to
                displacement correction instead of automatically re-anchoring.
                The tangent RHS includes ``friction_anchor_beta * displacement / dt``. Unloaded
                regions discard history. Regions with no friction rows for a step (gap filters or
                row capacity) retain supported history. Patch reduction approximates the friction
                wrench with two locations; faceted wheels still experience facet-impact losses.
                A gain that is zero, negative or not finite raises ``ValueError``.
                A step sorts its patch contact pairs unless the previous step left this contact
                frame's pairs sorted: the same contact stream (the same ``contact_generation``
                array, which every object wrapping the arrays of one :class:`~newton.Contacts`
                shares) at the same ``contact_generation`` value and contact count, as on every
                substep that shares a collision pass. The device decides it, in eager and captured
                steps alike. Code that rewrites contact arrays itself, including passing other
                contact arrays with the same ``contact_generation`` array, calls
                :meth:`~newton.Contacts.clear` first, which advances the generation. A rewrite that
                keeps the generation and the count but changes which shapes a contact slot pairs,
                or reorders contacts, is not detected: that step groups its contacts by the
                previous step's sorted pairs. Rewriting only contact points, normals or margins is
                exact, since pairs depend on the shapes alone and every step recomputes the rest.
                Defaults to None.
            contact_speculative_scale (float, optional): Multiplies the positive-gap position RHS
                for normal contact rows on the dense and matrix-free free-rigid paths. A value of
                0.0 removes speculative closing allowance without changing
                penetrating-contact stabilization. Must be finite
                and non-negative. Defaults to 1.0.
            contact_gap_gate (float, optional): If positive, skip normal contacts whose
                world-space gap exceeds this distance before allocating any dense or matrix-free
                rows. A value of 0.0 disables the gate and preserves all
                collision-generated contacts. Must be finite and non-negative. Defaults to 0.0.
                The gates and the friction gap threshold are read on the first step after a
                collision pass: the contact set is the pass's, so a contact it admits keeps its
                rows (inert once it separates) on every step that shares the pass, and one it
                gates out waits for the next pass.
            same_articulation_contact_gap_gate (float, optional): If positive, skip only
                contacts between two links of the same non-free articulation whose world-space
                gap exceeds this distance. This can retain a long predictive horizon for fast
                free bodies while bounding speculative self-contact row demand. A value of 0.0
                disables the scoped gate. Must be finite and non-negative. Defaults to 0.0.
            articulation_pair_contact_gap_gate (float, optional): If positive, skip contacts
                between two non-free articulated bodies whose world-space gap exceeds this
                distance. Contacts involving ground or a free rigid body retain the full
                predictive horizon. A value of 0.0 disables the scoped gate. Must be finite
                and non-negative. Defaults to 0.0.
            enable_joint_limits (bool, optional): Enforce joint position limits as unilateral PGS
                constraints. Each active limit side adds one constraint row. Defaults to False.
            enable_bilateral_preelimination (bool, optional): Eliminate mimic rows exactly, as a loop joint's rows
                always are (:func:`.factor.closure.close_world`): every other row (contacts especially) takes
                the closed-loop response, ``Z' = (I - Q Q^T) Z``, and the predictor velocity is projected onto the
                closures once per step. Blocks are sized from the model; a row that depends on the others leaves
                its block. Defaults to False.
            joint_limit_activation_gap (float, optional): Distance from a lower or upper position
                limit at which a joint-limit PGS row becomes active; a bound at ``newton.MAXVAL`` or past
                it in magnitude is no limit and takes no row. A lower row is allocated when
                ``q <= lower + gap``; an upper row is allocated when ``q >= upper - gap``. ``inf``
                preserves the historical behavior of allocating every limit row every step. Must be
                non-negative and not NaN. Defaults to ``inf``.
            pgs_iterations (int, optional): Number of Gauss-Seidel iterations to apply per frame. Defaults to 12.
            pgs_beta (float, optional): ERP style position correction factor for joint-limit, mimic and
                loop-closing rows. Contact normals follow the soft contact law: a closed gap is pushed out by
                ``pi / (pi + 2)`` of itself a substep, at most at ``rigid_body_max_depenetration_velocity``, and steps
                by the weight ``1 / (1 + g)``, ``g = 1 / (pi (pi + 2))`` (Box2D v3's soft contact at the substep's
                Nyquist frequency, critically damped, as PhoenX solves it); speculative rows and rows whose rebound
                target fires are solved rigid. Defaults to 0.2.
            pgs_cfm (float, optional): Compliance/regularization added to the Delassus diagonal. Defaults to 1.0e-6.
            pgs_omega (float, optional): Successive over-relaxation factor for the PGS sweep. Defaults to 1.0.
            dense_max_constraints (int, optional): The dense (articulation) contact constraint rows a world
                starts with. Free rigid body contacts are held by mf_max_constraints. A step outside capture whose
                world asks for more grows it and repeats, dropping nothing; under capture it grows at the next service
                (:meth:`serve_rows`) where the forecast of the worlds' next ask passes it, before a replay drops, or
                where a replay's ask jumped past the forecast and dropped rows. Defaults to 32.
            mf_max_constraints (int, optional): The free rigid body contact rows a world starts with, at least 1.
                A free body is a one-node tree: its contact rows join the world's row capacity, except in models whose
                worlds hold enough free bodies for the colored sweep, where they keep a run of their own. It grows as
                ``dense_max_constraints`` does. Defaults to 512.
            enable_restitution: Whether rigid contacts apply their authored restitution coefficients. Defaults to
                ``True`` to preserve FeatherPGS behavior before this option was exposed.
            restitution_velocity_threshold (float, optional): Minimum magnitude of the frozen pre-contact
                relative normal velocity required to apply restitution. The contact must also be at the surface or
                be predicted to reach it during the timestep. Slower contacts retain the existing speculative or
                Baumgarte contact law, preventing resting contacts from repeatedly bouncing under small
                accelerations.
                Restitution coefficients are averaged across the two shapes after clamping finite values to
                ``[0, 1]``; non-finite values are treated as zero. Set the threshold to zero to apply restitution
                to every closing impact. Defaults to 0.5 m/s.
            sleep_velocity_threshold: The rest speed ``V`` of the rest law [m/s]: a tree whose mass-weighted RMS
                material speed stays under it, its contacts sticking, sleeps (``solvers/feather_pgs/sleep.py``). The
                default, 3 mm/s, is under one 1.25 ms substep of free fall, so a body that loses its support leaves
                rest within a substep; a scene may ask for its own. Zero sleeps nothing.
            tracking_volumes: Shapes that detect overlaps without a contact response, such as trigger or scanner
                volumes. The collision pipeline makes their contacts as usual and the solver builds no row from them:
                read the overlaps from the :class:`~newton.Contacts` buffer (their solved force is zero). A contact on
                a volume overlaps where its separation, the distance between its world points along the normal less
                both margins, is at most zero. ``None`` names none.
            diagnostics: What the solver reads out beside the step (:class:`Diagnostics`): NVTX ranges, stage-3
                snapshots, row watermarks, the overflow warning, the sweep readout, the audit and synchronized
                timings. None changes a computed value. ``None`` takes the defaults (only the
                overflow warning on).
            pins: Test-only route pins (:class:`Pins`): axis values a test fixes where the rules would choose
                others. ``None`` (production) fixes none.

        Raises:
            ValueError: For a model that records gradients (``requires_grad``): FeatherPGS has no gradients.
        """
        if model.requires_grad:
            raise ValueError("FeatherPGS has no gradients: build the model with requires_grad=False.")
        # Every option as requested, before any default resolution; get_path_selection() reports it.
        requested_options = dict(locals())
        # Read the FEATHER_PGS_* environment once; undeclared names are recorded, not rejected.
        self._environment_record = _environment_flags.record()
        # The contacts' identity, from the model's collision pipeline (the one Model.collide keeps): the warm start
        # carries where the pipeline matches contacts; a step whose contacts differ plans anew.
        pipeline = getattr(model, "_collision_pipeline", None)
        identity = pipeline is not None and pipeline.contact_matching != "disabled"
        # The solver's own model, a pure forest (:mod:`.body_cut`): everything below reads it.
        self.cut = BodyCut.of(model)
        model = self.cut.model
        super().__init__(model)
        # Every scalar option coerced and checked once (configuration.OPTION_RULES).
        self.options = options = check_options(SolverFeatherPGS.__init__, requested_options, contact_identity=identity)
        if options.substeps > 1 and model.particle_count:
            # The particles' forces are evaluated into the step's input state, which a step's substeps share.
            raise ValueError("substeps above 1 step models without particles")

        # The solver's device fields (the primitives' field groups), on the model's device.
        self._arrays = SolverArrays(self, model.device)

        self._step = 0
        # The states between a step's substeps (:meth:`_between`): two of the caller's model, made here, outside any
        # capture (a cut model mirrors each state it steps where the state is made).
        self._substates = (self.cut.source.state(), self.cut.source.state()) if options.substeps > 1 else ()
        # The tree factor: the augmented state, the mass-update cadence and the FK/ID cache now; its masks, drives,
        # factors and evaluator as construction reaches them.
        self.factor = TreeFactor(model, options)

        # The model's joint forest (Model.joint_ancestor): body maps, CRBA's ancestor test.
        forest = joint_forest(model)
        self.factor.apply_kinematic_state(self.factor.kinematic_state())
        # The forest plan: topology, groups, root kinds, world mapping, body maps. The matrix-free formulation
        # elides fully-kinematic free bases from the compact response mapping of its rows.
        self.forest = ForestPlan.build(self.cut, forest, self.factor.kinematic_dof_mask_host)
        # The row laws' tables: the contact law, the depenetration caps, the joint-limit tables, the mimic and link plans,
        # contact torsion and the materials.
        self.laws = RowLaws.build(model, self.forest, options)
        pins = Pins() if pins is None else pins
        # The closure's bilateral blocks, which decide the pre-elimination.
        self.factor.plan_blocks(self.forest, self.laws, pins)
        # Axis 2 of the route table, the row laws (route_table.Laws).
        self.laws.decide(preelimination=self.factor.eliminates)
        laws = self.laws.set
        # The passive joint forces and the per-coordinate drive rows the class rules read (the held tree's admission).
        self.factor.plan(self.forest, self.laws)
        # The rest law (sleep.py), where a tree can rest: its stages hold the asleep trees and count the quiet ones. It
        # reads no row capacity, so a re-plan keeps it, and the collision pipeline's filter on it.
        self.sleep = Sleep.build(self)
        self.no_sleep_sides = (
            wp.zeros(0, dtype=wp.vec2i, device=model.device),
            wp.zeros((0, 0), dtype=wp.int32, device=model.device),
        )
        self._contact_material_placeholder = self._arrays.placeholder(wp.float32, (1,))
        self._bind_contact_material(None)
        self._allocate_common_buffers(model)
        self._pins, self._requested_options, self._replanned, self._walking = pins, requested_options, False, None
        # The plan a growth retired, its placement and the passes it had dropped (serve_rows), until the next step.
        self._retired = None
        # The rows any world asked for at the last service and their largest rise from one service to the next, a
        # class: the next ask is predicted as the one plus the other (serve_rows).
        self._rows_seen, self._rows_rise = [0, 0], [0, 0]
        self._plan_rows(Capacities.build(options, self.forest, self.laws.link_rows_per_world))
        # A world near a row capacity grows it at the contact pool's service, outside capture (serve_rows); a model
        # without worlds holds no pool.
        pool = getattr(self.placement, "contact_pool", None)
        if pool is not None:
            pool.serve(self.serve_rows)

    def _plan_rows(self, capacities: Capacities) -> None:
        """Plan the step at the row capacities ``capacities``: the class plan, the spec, the placement, the sweep, the
        held dynamics and the step plan are each built from them, at construction and at a capacity's growth
        (:meth:`serve_rows`). The cut, the forest, the row laws (the friction anchors among them), the tree factor's
        plan and the rest law read no capacity and stay."""
        model, options, pins = self.model, self.options, self._pins
        laws = self.laws.set
        # The class plan, axis 3 of the route table: the placement case, decided by rules over the data above before
        # any owner of the class (class_plan.RULES, in precedence order).
        classes = plan_class(
            ClassInputs(
                model=model,
                options=options,
                forest=self.forest,
                laws=self.laws,
                factor=self.factor,
                pins=pins,
                dense_rows=capacities.dense_rows,
            ),
            general=general_reason(pins),
        )
        # The step's spec: every unknown that decides its path, gathered before any owner of the step, which each
        # owner below reads and builds its part of the class plan from.
        self.spec = StepSpec.build(model, options, self.cut, self.forest, laws, pins, capacities, classes)
        # The placement: where the rows live, their capacities and status.
        self.placement = Placement(self.spec, model, options, self.laws, self.factor)
        support = classes.support
        # The sweep: its owners build the class's choice.
        self.sweep = Sweep(model, options, self.forest, self.laws, self.placement, self.factor, classes, pins)
        self.sweep.place_diagonal(classes.diagonal)
        self.placement.dense_internal_max_rows = self.placement.internal_rows_per_world(model)
        self.placement.dense_internal_rows_at_once = self.placement.internal_rows_per_world(model, at_once=True)
        diagonal = classes.diagonal
        self.placement.fused_diagonal_limit_dof_mask = (
            wp.array(diagonal.fused_mask, dtype=wp.int32, device=model.device)
            if diagonal is not None and diagonal.fused_sizes
            else self._arrays.placeholder(wp.int32)
        )
        self.sweep.place_packed(classes.packed)
        # The dense rows live packed (packed_rows) in every class but the sparse diagonal (case K2): the matrix-free
        # sweeps and native sparse factors (case K1) read them there. Decided before the buffers, since that placement
        # allocates no size group's Jacobian.
        self.placement.allocate_size_groups()
        if model.articulation_count:
            self.placement.allocate_contact_rows(model)
        self.placement.allocate_world_rows(model)
        self.placement.allocate_sparse_diagonal_rows()
        self.factor.scatter_armature()
        self.sweep.place_tiers(classes.tiers)
        # The walk is the responding trees' factor (Z4): the predictor solves every responding root of its groups by
        # it, the placements that walk read it for their rows and leave, and the border decides a slipping tree's step
        # on it. The held plan names its trees (held_tree.HeldPlan.walking): a prescribed tree answers its predictor
        # with zero and is no row's side, so it takes no walk; the compact diagonal's walk is its inverse (one division
        # a coordinate, which the star's rows and the sparse diagonal's leave already take), so it takes none either,
        # in a held tree group or in the one-coordinate class (coordinate_trees.py). The packed rows' classes read it.
        walking = classes.held.walking
        # A re-plan that walks the same trees keeps the walk's data, which the last step's finish published.
        if walking.size and not np.array_equal(walking, self._walking):
            self.factor.plan_walk(walking)
        self._walking = walking
        self.placement.allocate_packed_rows()
        # The general placement (case K6) whitens and leaves its rows by the walk (FL3.3): the factor holds the walk's
        # data for every responding tree, a free rigid body's six coordinates included, and the one writer, the free
        # bodies' writer and the sweeps' leaves read it. The Jacobi tiers (case K4, FL3.7) read the one writer's rows,
        # or walk the seeds its EMIT sink keeps in their prologue, and leave by the walk.
        # The support placement (case K1, FL3.4) whitens and leaves its rows by the walk too, into the packed rows.
        general = support == "factor" or bool(
            support == "dense" and self.spec.classes.mf_sweeps and np.any(self.forest.response_dof_count > 0)
        )
        # The sparse diagonal (case K2, FL3.5) walks each world's dense arm into its rows' dense parts and leaves it
        # by the walk; a key of the star is one step to the world (walk_rows.star_step) and holds no walk data.
        self.placement.walks = general or support == "diagonal"
        # Free bodies' rows are written by the walk only (walk_rows.write_free_body_rows). A responding free body gives
        # every case a walking class: K1 and K2 never hold free bodies, and K4-K6 sweep matrix-free (a world with the
        # body's six coordinates).
        if self.forest.has_free_rigid_bodies and not self.placement.walks:
            raise RuntimeError(f"Free bodies' rows are written by the walk: the {support} placement must walk.")
        if self.factor.eliminates and not self.placement.walks:
            raise RuntimeError(
                "Bilateral blocks are closed in the one writer's block phase (walk_rows): their class must walk, "
                f"not the {support} placement."
            )
        if self.placement.walks:
            self.placement.hold_units()
            if support == "factor":
                self.sweep.plan_support_walk()
        self.sweep.build()
        self.sweep.open_streams(overlap=self.options.diagnostics.sync_timings is None)
        self.placement.allocate_placeholders()

        self._audit = Audit(self) if self.options.diagnostics.audit else None
        self.placement.allocate_status()

        # The tree factor's evaluator: the held tree.
        self.factor.install(self)

        # A world none of whose rows can act at the predictor solves to zero impulse: its allocators say which
        # (Placement.hold_acts).
        self.placement.hold_acts(self)

        self.placement.place_dense_response()
        # The route: the row of the route table the class takes. The step plan and the route record read it. Its
        # producer writes every contact row: the one writer where the class walks its rows, else none (no responding
        # coordinate: no contact is admitted).
        route = RouteRow(
            laws=self.laws.set,
            support=support,
            reasons=dict(self.spec.classes.reasons),
            producer="walk" if self.placement.walks else "none",
            packed=self.placement.packed_response,
            tier_rows=self.spec.classes.tier_rows,
            sizes={
                "packed": self.spec.classes.packed_size,
                "diagonal": self.spec.classes.diagonal_size,
                "dense": self.spec.classes.dense_size if support == "diagonal" else None,
            },
        )
        # The step: its stages bound to the owners above from the spec and the route, the sweep's kernels and streams,
        # and its per-stage dispatch tables, which the route record reads.
        self._plan = StepPlan.build(self.spec, route, self)
        # The step's largest kernels compile now, side by side, instead of one at a time at their first launch: the tree
        # factor's, the sweep's and, where the class walks its rows, the one writer's.
        writers = RowLaws.writer_launches(self) if route.producer == "walk" else ()
        execution.compile_ahead((*self.factor.launch_variants(), *self.sweep.launch_variants(), *writers), model.device)
        # The held groups that end their substep in one launch, read from the compiled kernels: the step's one leave and
        # the rest law's hold pass their trees. Only where the step leaves: a group's launch leaves as the step does.
        self.factor.plan_ends(self.sleep, self.sweep.leaves and self.sweep.sweeps())
        # The row store's fields are laid out: the table a run's move copies is built here, outside any capture.
        self.placement.hold_runs()
        # The options as construction applied them: the row laws' friction beta, the closure's pre-elimination, and a
        # readout only where a sweep kernel carries its counters. Recorded once; get_path_selection() returns copies.
        readout = options.diagnostics.solve_readout if self.sweep.readout.kernels else "off"
        applied = dataclasses.replace(
            options,
            friction_anchor_beta=self.laws.friction_anchor_beta,
            enable_bilateral_preelimination=self.factor.eliminates,
            diagnostics=dataclasses.replace(options.diagnostics, solve_readout=readout),
        )
        self._applied_options = applied_options(SolverFeatherPGS.__init__, self._requested_options, applied)

    def serve_rows(self) -> bool:
        """Grow the row capacities a graph replay's world asked to pass, outside capture, between collision passes: the
        contact pool's service (:meth:`.ContactPool.serve`, from :meth:`newton.CollisionPipeline.service_capacity` of a
        pipeline with growable contacts, which an application calls once a frame); an application whose contacts are
        fixed calls it once a frame itself. Returns whether graphs that captured the step must be recaptured: a
        capacity grew since the last service.

        Inside capture no step can stop: a replay whose world asked past a capacity dropped the rows past it, latched
        the world's status and counted the pass in pinned memory the host reads without synchronizing (so it lags the
        replays in flight), beside the most rows any world asked for of each class. The forecast of the next ask is
        that ask plus its largest rise from one service to the next seen so far (between services that both saw rows
        asked) over the replays the host runs ahead of the device
        (:data:`~newton._src.core.contact_pool.FORECAST_QUEUE`) and the next. Where it passes a class's capacity, the
        class grows to it (:meth:`.step_plan.Capacities.grown`) and the step is planned anew at the grown capacities:
        one re-specialisation of the kernels the capacities size, after the device finishes the replays in flight. So a
        steady rise grows before any replay drops a row; a jump past the forecast (the first rows a spawn asks for)
        still drops one replay's rows, latches and grows. The new plan keeps what a step keeps for the next (the
        friction anchors, the warm start's carry, the status) and takes the next step's contacts as a new frame. A
        world's latch and the capacity status stay set until reset (:meth:`check_constraint_capacity`), and the service
        warns of the drop. A world whose forecast fits its capacity never grows it: its steps stay the same, bit for
        bit.
        """
        if capturing(self.model.device):
            return False
        if self._retired is not None:
            # No step since a growth: a graph the application kept replays the retired plan. Its drops are reported
            # every service and latch the worlds' status until it recaptures.
            plan, retired, dropped = self._retired
            passes = retired.rows_asked()[0]
            if passes > dropped:
                self._retired = (plan, retired, passes)
                for name in ("constraint_capacity_status", "constraint_overflow"):
                    getattr(self.placement, name).assign(getattr(retired, name))
                warnings.warn(
                    f"FeatherPGS: a graph captured before the row capacities grew still replays the old plan, which "
                    f"dropped rows in {passes - dropped} more pass(es); recapture it (serve_rows returned True)",
                    NewtonWarning,
                    stacklevel=2,
                )
        self._grow_rows()
        replanned, self._replanned = self._replanned, False
        return replanned

    def _grow_rows(self, asked: tuple[int, int] = (0, 0)) -> bool:
        """Plan the step anew at the row capacities the forecast of the asks needs, where it passes them: the asks the
        replays recorded (:meth:`serve_rows`) or a step outside capture saw (``asked``, :class:`.placement.RowsDropped`);
        return whether it did."""
        placement = self.placement
        dropped, *recorded = placement.rows_asked()
        asked = [max(int(rows), int(seen)) for rows, seen in zip(recorded, asked, strict=True)]
        for row_class, rows in enumerate(asked):
            # A rise between two services that both saw rows asked: the first asks arrive from none (a spawn), which
            # is no rate the next service sees.
            if self._rows_seen[row_class] > 0:
                self._rows_rise[row_class] = max(self._rows_rise[row_class], rows - self._rows_seen[row_class])
            self._rows_seen[row_class] = max(self._rows_seen[row_class], rows)
        # The grown plan reaches the replay after the ones the host already runs ahead of the device: the asks rise
        # over every one of them before it.
        ahead = FORECAST_QUEUE + 1
        need = tuple(rows + ahead * rise for rows, rise in zip(asked, self._rows_rise, strict=True))
        options = self.spec.capacities.grown(self.options, need)
        if options is None:
            return False
        if dropped:
            warnings.warn(
                f"FeatherPGS: {dropped} world pass(es) asked for more rows than a capacity held and dropped them (up to "
                f"{asked[0]} dense and {asked[1]} free-body rows a world against {placement.dense_max_constraints} and "
                f"{placement.mf_max_constraints}); the capacities grow to {options.dense_max_constraints} dense and "
                f"{options.mf_max_constraints} free-body contact rows a world from the next step",
                NewtonWarning,
                stacklevel=3,
            )
        self._plan_anew(options)
        return True

    def _plan_anew(self, options) -> None:
        """Plan the step anew under ``options``: grown row capacities (:meth:`_grow_rows`) or the contacts' identity
        (:meth:`step`). The new plan keeps what a step keeps for the next (:meth:`.placement.Placement.carry`)."""
        placement = self.placement
        # The replays in flight read the old plan: it is planned anew once they finish. Retired, the old placement no
        # longer answers the contact pool (its patch phi, its arena), and the old plan stays alive until the next step
        # (a graph an application kept replays it, dropping as before, which the service reports until it recaptures).
        wp.synchronize_device(self.model.device)
        placement.retired = True
        self._retired = (self._plan, placement, placement.rows_asked()[0])
        self.options = self.laws.options = options
        # The laws axis reads the options' warm start (the contacts' identity).
        self.laws.decide(preelimination=self.factor.eliminates)
        self._plan_rows(Capacities.build(options, self.forest, self.laws.link_rows_per_world))
        self.placement.carry(placement)
        # The new plan reserves the next step's rows anew: its contacts are a new frame to it, whatever pass they are.
        if self.laws.friction_patches is not None:
            self.laws.friction_patches.forget_frame()
        # The arena's lines cover the contact pool's ready rows before the next replay (the pool serves the new
        # placement from its next service on).
        self.placement.serve_lines()
        # The new plan's walk and held dynamics are derived anew: every tree's factor refreshes on the next step.
        self.factor.mass_update_requested.fill_(1)
        self._replanned = True

    def get_path_selection(self) -> dict:
        """Return the active plans and selection reasons.

        The record is read on the host without device synchronization, except
        under ``Diagnostics.solve_readout``: reading its counters synchronizes once.

        Automatic choices use topology and resource rules, never timing.
        Recreate the solver to change them. The ``reasons`` mapping explains construction-time admission and
        fallbacks; it does not predict dynamic per-world branches.

        ``routes`` records every construction-time owner and variant that decides
        which kernels run: ``routes.row`` the route, the route table's row the
        step plan and the owners' entries read (evaluator, placement case,
        contact-row producer, packed rows, tier rows, the case owners' sizes and
        each case's reason), ``routes.stages`` the step plan's per-size stage routes
        (factor, predictor solve, response) that ``step()`` launches,
        each with its reason (the kernel choice, the size's resource rule), the
        held-tree owner and its lane layouts, the contact-row
        producer with each DOF size's row-builder kernels and friction law (from
        the plan the row build dispatches on), the sparse responses,
        the sweep kernels per route and tier, what drives them and the matrix-free
        sweep's shared-memory storage (``sweep.mf_gs_storage``), separated worlds,
        publication, free bodies and the friction law, each with a reason; ``routes.sweep.readout`` names the
        sweep kernels that count their sweeps, the passes that count the solves
        of worlds without rows as skipped and the owners of the worlds no counter
        counts, and ``routes.sweep.exit_law`` the law every sweep stops under. The
        row builders (``contact_rows.builder_by_dof``) are those of the dense
        contact rows built outside the sweep: the free-body matrix-free rows
        follow ``free_rigid_bodies``.
        ``contact_consumers.max_blocks`` is the block cap of the launches over the
        contact capacity (0: uncapped). ``measurements`` holds, under
        ``Diagnostics.solve_readout``, the cumulative sweep counts
        (``solve_readout``), kept out of ``routes`` so that two runs of one
        configuration compare equal. ``options`` records every constructor
        option's requested, declared-default and applied value, captured once at
        construction; the applied value is the one in effect after construction's
        gates and clamps, off (``False``, ``0`` or ``"off"``) when the owner, tier
        or stream an option requests was not built.
        ``routes.held_tree.coordinate_trees`` states whether the compact
        diagonal family takes the one-coordinate class, and why.
        ``environment`` records the ``FEATHER_PGS_*`` and
        ``IL_NEWTON_FPGS_*`` variables present at construction: ``applied`` maps
        declared names to their values, ``unknown`` lists undeclared names
        (recorded, not rejected; removed switches among them), and ``retired`` and
        ``isaac_lab`` are empty for this family.
        ``routes.diagnostics.stage3_snapshots`` records whether
        ``Diagnostics.snapshots`` allocated the stage-3
        snapshots, which every substep then copies.
        Switches read at import keep the values present at import. The record is
        host-only, detached from solver state and JSON-compliant (non-finite
        floats are strings).
        """
        selection = {
            "sparse_mass_matrix": "on" if self._plan.route.support == "factor" else "off",
            "cached_dynamics": "on",
            "publication": "cached",
            "cached_prediction": "tree",
            "reasons": {
                "sparse_mass_matrix": self._plan.route.reasons["packed"],
                "publication": "Paired cache owns next-state publication.",
            },
        }
        selection["routes"] = route_selection(self)
        selection["measurements"] = measurement_selection(self)
        selection["options"] = copy.deepcopy(self._applied_options)
        selection["environment"] = copy.deepcopy(self._environment_record)
        return selection

    @override
    def notify_model_changed(self, flags: ModelFlags | int) -> None:
        """Refresh cached solver data after supported model changes and invalidate affected impulse history.

        With patch friction enabled, shape-property notifications copy geometry
        to the host and synchronize with the device; issue them outside CUDA graph
        capture. Ordinary simulation steps do not perform those host copies.
        Mimic coefficients and enable bits (constraint and joint-owned) are
        read at a :attr:`~newton.ModelFlags.CONSTRAINT_PROPERTIES`
        notification, by a host copy as well. Material-equivalence changes also require
        :meth:`newton.CollisionPipeline.refresh_body_pair_reduction_groups` when
        body-pair reduction is enabled. Capacity failures remain latched until
        an explicit episode reset. Body flags that make a DOF of a
        prescribed-response articulation dynamic, or a DOF of a sparse split or
        velocity-limit response kinematic, raise before any solver state
        changes; reconstruct the solver for them, as for a joint limit given to
        an axis built without one (``newton.MAXVAL``, Newton's "no limit").

        With cached dynamics active, a notification whose only flag among the
        cached inputs is :attr:`~newton.ModelFlags.JOINT_PROPERTIES` keeps the
        cache once the cache's device checksums of every joint frame and axis
        match their stored values. A notification whose flags are not all
        numeric runs that check, and one that finds a moved joint frame, as
        when Isaac Lab re-poses a fixed root through
        :attr:`~newton.Model.joint_X_p`, invalidates every cache instead, while
        a changed joint axis raises. Cached mass factors take a moved frame at
        their next mass refresh, as ordinary dynamics' mass matrix does: a
        rigid re-pose of a fixed root leaves them unchanged up to rounding, and
        :meth:`reset` requests that refresh for the worlds it selects. That
        flag covers the :class:`~newton.Model` joint arrays only: after
        writing :class:`~newton.State` joint coordinates outside :meth:`step`,
        call :meth:`reset` with a world mask or :meth:`notify_state_changed`.

        A body feels the gravity of its own world (:attr:`~newton.Model.gravity`,
        a vector a world and the global world's last, which a body outside
        every world feels). A write to it takes effect on the next step once
        announced with :attr:`~newton.ModelFlags.MODEL_PROPERTIES`: the worlds
        whose vector changed are found on the device and only their cached
        dynamics are repaired.
        """
        self.cut.refresh()
        # Derive the kinematic state first: a body-flag change the solver
        # cannot absorb raises here, before any mask, cache or owner changes.
        kinematic = (
            self.factor.kinematic_state()
            if flags & (ModelFlags.BODY_PROPERTIES | ModelFlags.JOINT_DOF_PROPERTIES)
            else None
        )
        if flags & ModelFlags.JOINT_DOF_PROPERTIES:
            # A limit given to an axis built without one raises here too: the placement holds no row for it.
            self.placement.check_limits(self.model)
        if flags & ModelFlags.SHAPE_PROPERTIES:
            # Geometry edits retire affected material points; unrelated shape
            # properties keep their history and live materials are checked per step.
            self.laws.friction_patches.update_geometry(self.model)
        if flags & ModelFlags.CONSTRAINT_PROPERTIES:
            # The mimics' coefficients and enable bits, of both representations (forest_plan.MimicRelations).
            self.laws.refresh_mimics(self.model)
        self.factor.notify_model_changed(flags, kinematic)
        if self.sleep is not None:
            # A fixed root's re-pose (the held tree's proof keeps the cached dynamics) moves no tree, and a change of
            # the model's properties reaches a tree through its world's gravity alone: the worlds whose gravity
            # changed (the factor found them above) wake. Any other change reads the trees that never rest again
            # and wakes every tree.
            if int(flags) & ~int(ModelFlags.JOINT_PROPERTIES | ModelFlags.MODEL_PROPERTIES):
                self.sleep.refresh()
            elif flags & ModelFlags.MODEL_PROPERTIES:
                self.sleep.wake_changed_worlds(self.factor.gravity_changed)
        if flags & (
            ModelFlags.BODY_PROPERTIES
            | ModelFlags.BODY_INERTIAL_PROPERTIES
            | ModelFlags.JOINT_DOF_PROPERTIES
            | ModelFlags.SHAPE_PROPERTIES
        ):
            self.sweep.clear_history(None)

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Invalidate cached dynamics and clear warm-start state and friction-anchor history for reset worlds.

        The authored simulation state is preserved. Solver-owned state derived
        from it, along with dense and matrix-free impulse history, the carried
        friction anchors, and overflow status, is cleared. Mass
        factors for selected worlds refresh on the next step after a teleport;
        other worlds retain their normal refresh cadence.

        Args:
            state: Simulation state, which is left unchanged.
            world_mask: Optional per-world reset mask. ``None`` resets every world.
            flags: State flags, which do not affect solver-owned impulse history.
        """
        del flags
        if world_mask is not None and world_mask.shape[0] != self.forest.world_count:
            raise ValueError(
                f"world_mask has length {world_mask.shape[0]}, expected {self.forest.world_count} (one entry per world)."
            )
        if self.forest.world_count == 0:
            return

        self.factor.held.invalidate(world_mask)

        self.placement.reset_status(world_mask)
        # Use the world associated with each stored patch anchor.
        self.laws.friction_patches.reset(world_mask)
        self.factor.reset_cache(world_mask)
        self.sweep.clear_history(world_mask)
        if self.sleep is not None:
            self.sleep.wake(world_mask)

    def set_loop_joint_enabled(self, joint: int, enabled: bool) -> None:
        """Enable or disable the closure of a loop joint, of any type, at runtime.

        The closure keeps its allocated capacity and takes effect on the next :meth:`step`, also in a captured graph.
        Closures disabled through :attr:`~newton.Model.joint_enabled` at construction still count as capacity.

        Args:
            joint: Model joint index of a loop joint.
            enabled: ``True`` to enforce the closure, ``False`` to release it.
        """
        self.cut.set_enabled(joint, enabled)
        self.laws.set_links_enabled()
        self.notify_model_changed(ModelFlags.BODY_PROPERTIES | ModelFlags.BODY_INERTIAL_PROPERTIES)

    def set_loop_joint_anchors(self, joint: int, parent_anchor, child_anchor) -> None:
        """Move the anchors of a loop joint, of any type, at runtime: the origins of its frames on the model.

        Both anchors are body-local points [m] (world-frame for a world parent). Use it
        to re-target a closure before enabling it, for example to attach a body to a
        prescribed hand at the relative pose measured at acquisition.

        Args:
            joint: Model joint index of a loop joint.
            parent_anchor: Anchor in the parent body frame [m].
            child_anchor: Anchor in the child body frame [m].
        """
        self.cut.set_anchors(joint, parent_anchor, child_anchor)
        self.notify_model_changed(ModelFlags.JOINT_PROPERTIES)

    def loop_joint_anchors(self, joint: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the current ``(parent_anchor, child_anchor)`` of a loop joint [m]."""
        return self.cut.anchors(joint)

    def notify_state_changed(self, articulations: wp.array | None = None) -> None:
        """Invalidate cached kinematics after writing joint state outside :meth:`step`.

        The held tree caches forward kinematics and inverse dynamics of the state it
        produced (ordinary dynamics derive them from the state at every step). Writes to
        ``joint_q``/``joint_qd`` of the next input state between steps (for example to
        prescribe kinematic bodies) must be notified here: the held tree sees an
        un-notified write one step late. A kinematic root of the notified articulations
        keeps the written joint state at the next step, whatever its body state holds.
        A kinematic root prescribed through its body state instead (``body_q``/``body_qd``,
        as maximal-coordinate solvers take it) needs no notification: see the class notes.

        Args:
            articulations: Optional device array of articulation indices whose joint
                state changed. ``None`` invalidates every articulation.
        """
        self.factor.notify_state_changed(self.cut.trees(articulations))
        if self.sleep is not None:
            self.sleep.wake_articulations(self.cut.trees(articulations))

    def _allocate_common_buffers(self, model):
        arrays = self._arrays
        # The joints' reaction wrenches (BODY_PARENT_F, joint_wrenches): each forest body's accumulator, joint wrench and
        # velocity product, and the input pose's twists of the speeds before and after the solve.
        bodies = max(1, model.body_count)
        self._parent_wrench_acc, self._parent_wrench, self._parent_wrench_product = (
            wp.zeros(bodies, dtype=wp.spatial_vector, device=model.device) for _ in range(3)
        )
        self._parent_wrench_twists = tuple(
            SimpleNamespace(
                body_q=wp.zeros(bodies, dtype=wp.transform, device=model.device),
                body_qd=wp.zeros(bodies, dtype=wp.spatial_vector, device=model.device),
            )
            for _ in range(2)
        )
        if model.joint_count:
            arrays.allocate(DOF_WORK, dof=model.joint_dof_count)
            arrays.allocate(BODY_WORK, body=bodies)
            # Stage-3 snapshots for external NaN dumpers, which read their values
            # by these names: None unless opted in.
            if self.options.diagnostics.snapshots:
                arrays.allocate(STAGE3_SNAPSHOTS, dof=model.joint_dof_count)
            else:
                arrays.release(STAGE3_SNAPSHOTS)
        else:
            arrays.release(DOF_WORK)
            arrays.release(BODY_WORK)
            arrays.release(STAGE3_SNAPSHOTS)

        # The tree factor's mass-update mask, compact inverse mass, body inertia records and articulation origins.
        self.factor.allocate_common()

    def read_audit(self) -> dict:
        """Return the per-world audit of ``Diagnostics.audit`` by name (:data:`.audit.AUDIT_SLOTS`), each a NumPy array.

        ``gap``, ``violation`` and ``work`` are the last step's ``G``, ``D`` and ``W``, NaN in a world without readable
        rows; ``gap_sum``, ``violation_max``, ``work_sum`` and ``steps`` cover the steps read since construction,
        captured graph replays included. This synchronizes with the device.
        """
        if self._audit is None:
            raise RuntimeError(
                "read_audit() needs a solver built with diagnostics=SolverFeatherPGS.Diagnostics(audit=True)."
            )
        return self._audit.read()

    def _bind_contact_material(self, contacts: Contacts | None) -> None:
        """Bind the contacts' per-contact material for the writers (``contact_compliance``), or the placeholders.

        An attribute test, no device read: contacts without the three arrays are refused.
        """
        names = ("rigid_contact_stiffness", "rigid_contact_damping", "rigid_contact_friction")
        material = [self._contact_material_placeholder] * 3
        if self.options.contact_compliance and contacts is not None:
            material = [getattr(contacts, name, None) for name in names]
            if any(array is None for array in material):
                raise ValueError(f"contact_compliance requires the contacts' per-contact {', '.join(names)}")
        self.contact_stiffness, self.contact_damping, self.contact_friction_weight = material

    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts,
        dt: float,
        collide_done_event=None,
        *,
        observables: SolverBase.Observables | None = None,
    ):
        """Advance one step of ``dt`` in the solver's ``substeps`` (the ``substeps`` option); with
        :attr:`~newton.solvers.SolverBase.ObservableKind.CONTACT_F` requested in
        ``observables``, also write each contact's solved force into ``observables.contact_f``; with
        :attr:`~newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F`, each body's incoming joint wrench over the step
        into ``observables.body_parent_f`` (world frame, at the body's centre of mass: the joint's constraint wrench with
        its drive, limit and passive forces, from the bodies' momentum balance over the solve; see
        :mod:`.joint_wrenches`). A body whose joint the solver cuts into a loop reports its tree joint's wrench. Both
        are the last substep's.

        The contact force is linear only: its torque half is zero, not a solved wrench about body0's center of
        mass. With persistent patches, normal and friction rows can act at different points, so crossing the
        contact point with the combined force does not recover the solved torque.
        """
        # The call's checks come first, before any state is read; then the plan's stages (step_plan.StepPlan.stages).
        if state_in.requires_grad or state_out.requires_grad:
            raise ValueError("FeatherPGS has no gradients: step states built with requires_grad=False.")
        self.validate_observables(observables, contacts)
        # The warm start carries by the contacts' identity: contacts that differ from the plan's in it plan the step
        # anew, outside capture.
        identity = contacts is not None and contacts.rigid_contact_match_index is not None
        if contacts is not None and identity != self.options.contact_identity:
            if capturing(self.model.device):
                raise RuntimeError(
                    "FeatherPGS: the step's contacts "
                    + ("carry identity (contact matching)" if identity else "carry no identity (no contact matching)")
                    + " where the solver's plan does not: step once outside capture first"
                )
            self._plan_anew(dataclasses.replace(self.options, contact_identity=identity))
        # A step of the current plan: no graph replays a retired one from here (:meth:`_grow_rows`).
        self._retired = None
        # The substeps, each from the last one's state (the solver's own between them), all against the step's
        # contacts: every substep after the first holds the collision pass's frame.
        substeps = self.options.substeps
        states = (state_in, *self._between(state_in, substeps - 1), state_out)
        # The outputs past the first substep's: the second state between substeps (where one is) and the step's.
        ahead = (*self._substates[1 : substeps - 1], state_out) if substeps > 1 else ()
        held = False
        life = self.options.contact_row_life
        for k in range(substeps):
            while True:
                try:
                    self._plan.run(
                        Step(
                            states[k],
                            states[k + 1],
                            control,
                            contacts,
                            dt / substeps,
                            collide_done_event if k == 0 else None,
                            self._step,
                            held,
                            first=k == 0,
                            last=k == substeps - 1,
                            ahead=ahead,
                            step_in=state_in,
                            rows_held=held and k % life != 0,
                        )
                    )
                    break
                except RowsDropped as dropped:
                    # Outside capture a world that asked past a capacity ended the substep before it latched a status
                    # or wrote anything it keeps: grow the capacity and repeat the substep, which then drops nothing
                    # and, on the grown plan, decides the pass's frame itself. The growth runs past this handler, whose
                    # traceback holds the old plan.
                    asked = dropped.asked
                held = False
                if not self._grow_rows(asked):
                    raise RuntimeError(f"FeatherPGS: a world asked for {asked} rows, and the capacities did not grow")
            held = True
        last_in, last_out = states[-2], states[-1]
        if observables is not None and observables.is_requested(SolverBase.ObservableKind.CONTACT_F):
            self.sweep.forces(contacts, observables.contact_f)
        if observables is not None and observables.is_requested(SolverBase.ObservableKind.BODY_PARENT_F):
            parent_wrenches(self, last_in, last_out, contacts, observables.body_parent_f)
        return state_out

    def _between(self, state_in: State, count: int) -> tuple[State, ...]:
        """The ``count`` states between a step's substeps: the solver's two, in turn; each takes the step's applied
        wrenches (``state_in.body_f``, the same array)."""
        for state in self._substates:
            state.body_f = state_in.body_f
        return tuple(self._substates[k % 2] for k in range(count))

    def collision_sleep_filter(self) -> tuple[wp.array[wp.vec2i], wp.array2d[wp.int32]] | None:
        """Return the shapes' sleep index and the live sleep state for
        :meth:`~newton.CollisionPipeline.configure_sleep_filter`, or ``None`` where no tree can rest.

        A tree rests (sleeps) once it has been quiet for a number of substeps: its kinetic energy under that of its
        mass at 3 mm/s, its contacts sticking, and no drive gain, joint force or body wrench on it. Its contacts with
        static, kinematic and asleep shapes are then not made, and its coordinates are held; it wakes at the pass
        whose grown boxes join it to an awake body or a moving kinematic one, before its contacts are made, and at a
        reset or a notified state write of its world. A tree joined to another by a loop or a mimic never rests. A
        tree that never rests is resting load while it is neither commanded (its drive targets and joint forces as the
        last substep's) nor moving: what rests on it may sleep, a static side to it; once commanded or moving it
        wakes what its grown boxes reach at the next pass.

        Only a pass that filters by these arrays puts a tree to sleep, so the law holds and counts from this call on:
        a solver whose pipeline never filters by it pays nothing for it.
        """
        return None if self.sleep is None else self.sleep.collision_sleep_filter()

    def constraint_capacity_status(self, *, clear: bool = False) -> dict[str, bool]:
        """Return sticky capacity-overflow flags without enabling row telemetry.

        The keys ``dense`` and ``matrix_free`` identify row buffers whose
        capacity omitted constraints. A contact stream's count never exceeds its
        rows: a collision pass clamps it and flags the drop in its own capacity
        status. ``contact_launches`` identifies a contact-sized
        launch of a captured graph, the solver's or the collision pipeline's
        sharing its contact rows, that the graph's last replay skipped: its
        device graph updater failed closed after the capture emitted it, or its
        count passed the captured bound. ``slip_frames`` identifies a step in which a
        tree's slip could not be built (a slip's path deeper than the release's
        depth, or a tree the walk does not hold: its step keeps every ``K``);
        every drive that can slip has its slot (``TreeFactor.slip_capacity``).
        Flags remain set across later successful
        steps and :meth:`reset` calls; ``contact_launches`` until a replay runs
        the launch again.

        Call outside CUDA graph capture, on the solver's execution stream or
        after explicitly joining that stream. This copies two integers to the
        host. Graph replays update the same device flags without host reads.

        Args:
            clear: Clear the flags after reading, returning their previous
                values. Clearing acknowledges past loss; it does not repair
                affected states or resize storage; the capacities grow by
                themselves (:meth:`serve_rows`).

        Raises:
            RuntimeError: If called during CUDA graph capture.
        """
        return self.placement.capacity_status(clear=clear)

    def check_constraint_capacity(self) -> None:
        """Raise for worlds invalidated by contact or constraint capacity exhaustion.

        Call at a host observation boundary, outside CUDA graph capture. The
        device-resident ``placement.constraint_overflow`` boolean array is always
        maintained, including without ``Diagnostics.row_watermark``; GPU consumers can
        inspect it without host synchronization. Status remains set until
        :meth:`reset` clears the affected worlds. The error names the rows the
        invalid worlds asked for past each row class's capacity and the option
        value that holds them. The capacities grow at the next service
        (:meth:`serve_rows`); an invalidated transition is restarted after a
        reset.
        """
        self.placement.check_capacity()

    def constraint_row_watermarks(self) -> dict:
        """Return the opt-in constraint/contact row high-water marks.

        These are whole-run running maxima (warmup included) of retained and
        raw per-world dense / matrix-free / rigid-contact row counts, rejected
        contact rows that allocators rolled back, peak over-capacity demand,
        and the number of overflowing world-steps. They are accumulated inside
        the captured :meth:`step` when
        ``Diagnostics.row_watermark`` is on. Reads the telemetry words back in one
        copy and so must be called OUTSIDE any captured/timed region (it
        forces a device sync).

        Returns ``0`` for every field when the telemetry was not enabled; these
        zeros do not establish absence of overflow. Use
        :meth:`check_constraint_capacity` for always-available overflow visibility.
        """
        return self.placement.row_watermarks()

    @override
    def _eval_particle_forces(self, state_in: State, control: Control, contacts: Contacts):
        model = self.model

        particle_f = state_in.particle_f if state_in.particle_count else None
        body_f = state_in.body_f if state_in.body_count else None

        # damped springs
        eval_spring_forces(model, state_in, particle_f)

        # triangle elastic and lift/drag forces
        eval_triangle_forces(model, state_in, control, particle_f)

        # triangle bending
        eval_bending_forces(model, state_in, particle_f)

        # tetrahedral FEM
        eval_tetrahedra_forces(model, state_in, control, particle_f)

        # particle-particle interactions
        eval_particle_contact_forces(model, state_in, particle_f)

        # particle shape contact
        eval_particle_body_contact_forces(model, state_in, contacts, particle_f, body_f, body_f_in_world_frame=True)

    def __del__(self):
        """Drain queued work without accessing cyclically finalized streams."""
        if sys.is_finalizing():
            return
        model = getattr(self, "model", None)
        if model is None:
            return
        try:
            # Cyclic GC may finalize a stream before its owning solver. Its
            # Python wrapper can still contain the destroyed native handle.
            # Synchronizing the context avoids dereferencing that handle and
            # drains all solver work before the remaining buffers are released.
            wp.synchronize_device(model.device)
        except (AttributeError, RuntimeError, TypeError):
            # CUDA/Python callables may already be unavailable at shutdown.
            pass
