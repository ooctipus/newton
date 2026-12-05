# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The route table: the row laws a solver's worlds solve and the route its class takes.

The row laws (:class:`Laws`) are read once from the physics options and the model, never from a route; every
placement's writer and sweep call each law's function, so no placement declines a law. The class's placement case is
decided by rules over data before its owners (:mod:`.class_plan`), each rule saying why the class does not fit by the
first check that fails (:func:`first_failed`); a test fixes a route by its pins (:class:`Pins`). The route
(:class:`RouteRow`) records the case with what the owners built from it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

__all__ = ["Laws", "Pins", "RouteRow", "first_failed"]


def first_failed(checks) -> str | None:
    """The reason of the first ``(holds, reason)`` check that fails, or ``None`` when every check holds."""
    return next((reason for holds, reason in checks if not holds), None)


@dataclass(frozen=True)
class Pins:
    """Test-only route pins: an axis value a test fixes where the rules would choose another, so that every route the
    data can select runs on the test scenes. Only a test passes them (``SolverFeatherPGS(..., pins=...)``); the spec
    holds them and the route record lists those in force (``routes.spec.pins``)."""

    storage: str | None = None
    """``"dense"``: no packed (native sparse) factor."""
    grouping: str | None = None
    """``"forest"`` or ``"per_size"``: the held families."""
    star: str | None = None
    """``"held"``: the compact diagonal family in a held tree group, never the one-coordinate class."""
    sink: str | None = None
    """``"store"``: the Jacobi tiers read the one writer's stored rows; ``"emit"``: every tier walks its rows' seeds,
    whatever the device (:func:`.sweep_routes_tiers.emits`)."""
    separated_worlds: bool = True
    """``False``: a world none of whose rows can act at the predictor takes its sweeps too
    (:meth:`.placement.Placement.hold_acts`)."""
    active_rows: bool = True
    """``False``: full-order sparse sweeps."""
    contact_units: str | None = "triplets"
    """``None``: unfused sparse contact triplets."""
    mf_storage: str | None = None
    """``"streamed"``: streamed matrix-free impulses, the free bodies'; ``"line"``: every row's, the line's too."""
    row_support: bool = True
    """``False``: packed rows on their sides, not their support classes."""
    placement: str | None = None
    """``"general"``: every class keeps the general placement, case K6 (:func:`.class_plan.general_reason`)."""
    tiers: int | None = None
    """The Jacobi tiers' row bound, on any class whose response they form (0: no tiers)."""
    tier_sweeps: int | None = None
    """Every Jacobi tier's sweep budget, in place of the equal-accuracy rule."""
    units: bool = True
    """``False``: no world takes the colored mapping's contact units, so the free bodies' contacts are regions (the
    regions' block, :attr:`.sweep_plan.Sweep.region_slot`) where the units would take them."""
    regions: bool = True
    """``False``: the free bodies' contacts stay rows (the colored and the general sweep's row mappings) where the rule
    would make them regions, so a test solves one state on both mappings."""
    left_regions: bool = True
    """``False``: no region is left out of the sweeps until their end (:func:`.region_sweep.region_left`), so a test
    holds the published point to the sweep of every region from the start."""
    region_block: bool = True
    """``False``: a world whose contacts are regions keeps the warp where the colored mapping's block would take them
    (:attr:`.sweep_plan.Sweep.region_slot`), so a test solves one state on both mappings."""
    world_group: bool = True
    """``False``: a world whose stages (region levels, colored units, colors of groups) outgrow its block keeps its
    block alone, where it would take the device's other blocks beside it (:func:`.sweep_routes.group_stage`), so a test
    solves one state both ways."""
    kept_runs: bool = True
    """``False``: a colored world's dense rows' runs are built anew at every step of a collision pass, where a plan
    without limit rows keeps the pass's (:func:`.sweep_units.build_units_kernel`), so a test solves one state both
    ways."""
    velocity: str | None = None
    """``"global"``: the general sweep's velocity change in global memory (:class:`.sweep_routes.RowPlaces`), where a
    block would hold it; ``"marks"``: and the colored block's marks after it in its line."""
    closure: str | None = None
    """``"global"``: the closure's staged rows in a line of global memory a world (:func:`.walk_rows.closure_place`),
    where the writer's block would stage them."""

    def record(self) -> dict:
        """The pins in force (those off their defaults) as a JSON-compliant record."""
        return {
            pin.name: list(value) if isinstance(value, tuple) else value
            for pin in fields(self)
            if (value := getattr(self, pin.name)) != pin.default
        }


@dataclass(frozen=True)
class Laws:
    """Axis 2: the row laws, from the physics options and the model (never from a route)."""

    regularized: bool
    """Contact rows step toward the hard law with a float32 weight below one (``pgs_contact_regularization``)."""
    torsion: bool
    """Spin rows may follow friction pairs: on a patch region with a footprint (one wrench a region), or on every
    friction contact under ``contact_torsion``; the sweeps read each contact's rows from the data."""
    compliance: bool
    """Contacts of positive per-contact stiffness take the row law's compliance (``contact_compliance``)."""
    authored: bool
    """Contacts of shapes that author their material (:attr:`~newton.ShapeFlags.CONTACT_MATERIAL`) take its law (read
    from the model)."""
    limits: bool
    """Joint position limits take rows (``enable_joint_limits``)."""
    warm_start: bool
    """Contact impulses carry from the previous step."""
    preelimination: bool
    """Bilateral rows are pre-eliminated through a Schur complement."""
    mimic: bool
    """The model has mimic rows."""

    @property
    def verdicts(self) -> bool:
        """A contact's rows start at zero and its verdict at the predictor (:func:`.row_laws.separates`) is its law's:
        no warm start (a carried load would mark the row) and no per-contact compliance (the admission forms the hard
        law's or an authored material's residual)."""
        return not (self.warm_start or self.compliance)

    @property
    def separable(self) -> bool:
        """Every row starts at zero and keeps it at a positive predictor residual, the residual the contacts'
        admission forms: the hard contact law, an authored material's, their friction and spin rows, position limits;
        no warm start, relatively regularized or per-contact compliant contact,
        mimic or eliminated row. (A weighted step from zero at a positive residual stays at zero; the admission forms
        an authored row's residual by its law, :func:`.row_slots.contact_separates`.)"""
        return self.verdicts and not (self.regularized or self.mimic or self.preelimination)

    @property
    def material(self) -> bool:
        """Contact normals may carry a compliance: a per-contact stiffness's, or an authored material's."""
        return self.compliance or self.authored

    @property
    def weighted(self) -> bool:
        """Contact rows step by their weights: the relative regularization's, or a material contact's from its
        compliance (every placement's sweep reads them)."""
        return self.regularized or self.material

    @classmethod
    def build(cls, laws, options, model, *, preelimination: bool) -> Laws:
        """Read the laws from the row laws' tables (:class:`.rows.RowLaws`: friction, regularization, torsion, mimic
        and link plans), the options and the model, with the bilateral pre-elimination decision."""
        return cls(
            regularized=bool(laws.regularization_enabled),
            torsion=bool(laws.spin_rows),
            compliance=bool(options.contact_compliance),
            authored=bool(laws.authored_materials),
            limits=bool(options.enable_joint_limits),
            warm_start=bool(options.contact_identity),
            preelimination=bool(preelimination),
            mimic=bool(laws.mimic_count),
        )

    def record(self) -> dict:
        """The laws as a JSON-compliant record, with the derived ones."""
        return {**asdict(self), "material": self.material, "weighted": self.weighted}


@dataclass(frozen=True)
class RouteRow:
    """The solver's route: the row of the route table its class takes, fixed once every owner has built.

    The step's plan holds it (:attr:`.step_plan.StepPlan.route`); the stages and the route record read it there, not
    the owners' state.
    """

    laws: Laws
    """Axis 2: the row laws."""
    support: str
    """Axis 3: where a row's entries live (:attr:`.class_plan.ClassPlan.support`)."""
    producer: str
    """Axis 3: the producer of the contact rows, decided once at construction: ``walk`` (the one writer) or ``none`` (a
    class without a responding coordinate admits no contact)."""
    packed: bool
    """Axis 3: the matrix-free sweeps read the dense rows packed by support, so no size builds a response."""
    tier_rows: int
    """Axis 4: the dense rows of the worlds the Jacobi tiers own (case K4; 0 without tiers)."""
    sizes: dict[str, int | None]
    """The case owners' sizes: ``"packed"`` (K1's factored size), ``"diagonal"`` and ``"dense"`` (K2's pair)."""
    reasons: dict[str, str | None]
    """Why each placement rule holds the class or does not (:attr:`.class_plan.ClassPlan.reasons`)."""

    def record(self) -> dict:
        """The row's axes and each case's reason as a JSON-compliant record (``routes.row``; the laws are
        ``routes.laws``)."""
        return {name: value for name, value in asdict(self).items() if name != "laws"}
