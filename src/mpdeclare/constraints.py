"""MP-Declare constraint types and support metrics.

This module defines the three core data structures used throughout the
redundancy-removal pipeline:

- :class:`BinaryConstraint` — a temporal ordering constraint between two
  activity types (e.g. "every A is eventually followed by some B").
- :class:`UnaryConstraint` — a constraint on a single activity type
  (e.g. "A occurs at least once", "the first event is A").
- :class:`AnnotatedConstraint` — a constraint together with statistical
  support metrics used to define the iteration order.

Constraint model
----------------

Both constraint types follow the **Multi-Perspective Declare** (MP-Declare)
formalism of Burattin et al. (2015) / Di Ciccio et al. (2017), extended
with an optional **activation condition** φ_a — a simple predicate on event
attributes that gates which events trigger the constraint.

Declare template family
~~~~~~~~~~~~~~~~~~~~~~~

Binary constraints cover three template *families*:

- **Response family** (``activation=Source``): the source activity
  triggers an obligation; the target must eventually follow.
  Sub-templates: ``Indirect`` (Response), ``Direct`` (ChainResponse),
  ``Alternate`` (AlternateResponse).
- **Precedence family** (``activation=Target``): the target can only
  occur if the source preceded it.
  Sub-templates: ``Indirect`` (Precedence), ``Direct`` (ChainPrecedence),
  ``Alternate`` (AlternatePrecedence).
- **Succession family** (``activation=Both``): the conjunction of
  Response and Precedence.
  Sub-templates: ``Direct`` (ChainSuccession), ``Alternate``
  (AlternateSuccession), ``Indirect`` (Succession).

Unary constraints cover:

- **Existence(n=1)** — at least one qualifying occurrence of the activity.
- **Init** — the *first* event of the trace is the given activity.
- **End** — the *last* event of the trace is the given activity.

Each template comes in a *strict* and a *vacuous-activation* variant;
see :class:`UnaryTemplateType` for details.

Activation condition φ_a
~~~~~~~~~~~~~~~~~~~~~~~~

An optional :class:`ActivationCondition` ``(attribute, operator, value)``
that refines which events count as activations. For example,
``ActivationCondition("org:role", "==", "manager")`` restricts a
Response constraint to cases where the source event has ``org:role =
manager``.

Supported operators: ``==``, ``!=``, ``<``, ``>``, ``<=``, ``>=``.
Ordered comparisons (``<``, ``>``, etc.) require a numeric value.

SFA encoding
~~~~~~~~~~~~

Every constraint implements :meth:`encode(alphabet) -> SFA`, which
produces the symbolic finite automaton (SFA) for the constraint over
the given activity alphabet. The SFA is deterministic by construction.
See :mod:`mpdeclare.sfa.encode` for the template encoders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class BinaryTemplateType(str, Enum):
    """Which Declare template sub-type a binary constraint uses."""

    Direct = "Direct"      # ChainResponse / ChainPrecedence / ChainSuccession
    Indirect = "Indirect"  # Response / Precedence / Succession
    Alternate = "Alternate"  # AlternateResponse / AlternatePrecedence / AlternateSuccession


class ActivationSide(str, Enum):
    """Which event side acts as the activation (the side φ_a is applied to).

    Determines the template *family*:
    - ``Source`` → Response family
    - ``Target`` → Precedence family
    - ``Both``   → Succession family
    """

    Source = "Source"
    Target = "Target"
    Both = "Both"


class ComparisonOperator(str, Enum):
    """Comparison operator used in an activation condition φ_a."""

    Equal = "=="
    NotEqual = "!="
    LessThan = "<"
    GreaterThan = ">"
    LessThanOrEqual = "<="
    GreaterThanOrEqual = ">="


class UnaryTemplateType(str, Enum):
    """Unary template type, including the guard-semantics variant.

    The semantics is encoded in the type itself because the support
    statistics σ depend on which semantics variant was used.

    *Strict* (Schönig 2016): φ_a is a *witness narrower* — the trace
    is non-conforming if the boundary event fails φ_a.

    *Vacuous-activation*: φ_a *gates* the constraint — traces where the
    case fails φ_a are vacuously conforming. This weakens the constraint:
    adding φ_a reduces the number of cases that must satisfy it.

    The catalogs in ``catalogs/`` contain vacuous variants only. The
    strict variants are retained in the type system for forward
    compatibility.
    """

    # Strict (Schönig 2016)
    Existence = "Existence"
    Init = "Init"
    End = "End"

    # Vacuous (activation-gate) — used in the provided catalogs
    VacuousExistence = "VacuousExistence"
    VacuousInit = "VacuousInit"
    VacuousEnd = "VacuousEnd"

    @property
    def is_vacuous(self) -> bool:
        return self in (
            UnaryTemplateType.VacuousExistence,
            UnaryTemplateType.VacuousInit,
            UnaryTemplateType.VacuousEnd,
        )

    @property
    def template(self) -> str:
        """Base template name, independent of semantics variant."""
        if self in (UnaryTemplateType.Existence, UnaryTemplateType.VacuousExistence):
            return "Existence"
        if self in (UnaryTemplateType.Init, UnaryTemplateType.VacuousInit):
            return "Init"
        return "End"


# ---------------------------------------------------------------------------
# Activation condition φ_a
# ---------------------------------------------------------------------------


class ActivationCondition(BaseModel):
    """A simple predicate on source-event attributes: ``attribute op value``.

    Example: ``ActivationCondition(attribute="org:role", operator="==", value="manager")``
    restricts a constraint to events where ``org:role == "manager"``.

    Numeric comparisons (``<``, ``>``, ``<=``, ``>=``) require ``value``
    to be a number; categorical comparisons (``==``, ``!=``) accept any
    hashable value.
    """

    model_config = ConfigDict(frozen=True)

    attribute: str
    operator: ComparisonOperator
    value: str | int | float | bool


# ---------------------------------------------------------------------------
# Constraint types
# ---------------------------------------------------------------------------


def _encode_phi_a(cond: ActivationCondition | None):
    """Translate an ActivationCondition to a ConjPred for the SFA encoder."""
    if cond is None:
        return None
    from mpdeclare.sfa.predicates import ConjPred, EqLiteral, NotEqLiteral

    op = cond.operator
    attr, val = cond.attribute, cond.value

    if op == ComparisonOperator.Equal:
        return ConjPred.of(EqLiteral(attr, val))
    if op == ComparisonOperator.NotEqual:
        return ConjPred.of(NotEqLiteral(attr, val))
    # Ordered comparisons (<, >, <=, >=) have no categorical encoding and
    # are absent from the real catalogs; they fall through unencoded.
    return None


class BinaryConstraint(BaseModel):
    """An MP-Declare binary constraint over two activity types.

    Parameters
    ----------
    template:
        Sub-type: ``Indirect`` (Response/Precedence/Succession),
        ``Direct`` (Chain* variants), or ``Alternate``.
    source_activities:
        Tuple of source activity names (usually length 1).
    target_activities:
        Tuple of target activity names (usually length 1).
    activation:
        Which side triggers the constraint.
        ``Source`` → Response family; ``Target`` → Precedence family;
        ``Both`` → Succession family.
    activation_condition:
        Optional φ_a predicate on the activating event's attributes.
    time_condition_min_sec / time_condition_max_sec:
        Optional φ_τ time window (in seconds) between activation and
        fulfilling event. ``[min, max)`` half-open interval.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["binary_constraint"] = "binary_constraint"
    type: BinaryTemplateType
    source_events: tuple[str, ...] = Field(min_length=1)
    target_events: tuple[str, ...] = Field(min_length=1)
    activity_activation: ActivationSide = ActivationSide.Source
    activation_condition: ActivationCondition | None = None
    time_condition_min_sec: int | None = None
    time_condition_max_sec: int | None = None

    @model_validator(mode="after")
    def _check_time_window(self) -> "BinaryConstraint":
        if (
            self.time_condition_min_sec is not None
            and self.time_condition_max_sec is not None
            and self.time_condition_min_sec >= self.time_condition_max_sec
        ):
            raise ValueError(
                f"time_condition_min_sec ({self.time_condition_min_sec}) must be "
                f"strictly less than time_condition_max_sec ({self.time_condition_max_sec})"
            )
        return self

    def encode(self, alphabet: list[str]):
        """Encode this constraint as an SFA over ``alphabet``.

        Returns an :class:`mpdeclare.sfa.SFA` whose language is exactly
        the set of traces satisfying this constraint. The SFA is
        deterministic by construction.

        Constraints with multi-event ``source_events`` /
        ``target_events`` are not supported and raise :class:`ValueError`.

        Parameters
        ----------
        alphabet:
            The full activity alphabet (union of all activities in Γ).
            The encoder adds self-loops for activities not involved in
            this constraint.
        """
        from mpdeclare.sfa.encode import (
            encode_alternate_precedence,
            encode_alternate_response,
            encode_alternate_succession,
            encode_chain_precedence,
            encode_chain_response,
            encode_chain_succession,
            encode_precedence,
            encode_response,
        )
        from mpdeclare.sfa.product import intersection, minimise

        if len(self.source_events) != 1 or len(self.target_events) != 1:
            raise ValueError("encode() only supports single source/target events")

        src = self.source_events[0]
        tgt = self.target_events[0]
        others = [a for a in alphabet if a not in (src, tgt)]
        phi_a = _encode_phi_a(self.activation_condition)

        # φ_τ (time-delta windows) are out of scope and no longer encoded.
        # The time_condition_* fields are retained on the model for
        # round-tripping catalogs that still carry them.
        phi_tau = None

        tmpl = self.type
        act = self.activity_activation

        if act == ActivationSide.Source:
            if tmpl == BinaryTemplateType.Indirect:
                return encode_response(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)
            if tmpl == BinaryTemplateType.Direct:
                return encode_chain_response(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)
            if tmpl == BinaryTemplateType.Alternate:
                return encode_alternate_response(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)
        if act == ActivationSide.Target:
            if tmpl == BinaryTemplateType.Indirect:
                return encode_precedence(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)
            if tmpl == BinaryTemplateType.Direct:
                return encode_chain_precedence(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)
            if tmpl == BinaryTemplateType.Alternate:
                return encode_alternate_precedence(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)
        if act == ActivationSide.Both:
            if tmpl == BinaryTemplateType.Indirect:
                fwd = encode_response(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)
                bwd = encode_precedence(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)
                return minimise(intersection(fwd, bwd))
            if tmpl == BinaryTemplateType.Direct:
                return encode_chain_succession(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)
            if tmpl == BinaryTemplateType.Alternate:
                return encode_alternate_succession(src, tgt, others, phi_a=phi_a, phi_tau=phi_tau)

        raise ValueError(f"unsupported combination: template={tmpl}, activation={act}")


class UnaryConstraint(BaseModel):
    """An MP-Declare unary constraint on a single activity type.

    Parameters
    ----------
    type:
        Template type and semantics variant (see :class:`UnaryTemplateType`).
    events:
        Tuple of activity names (usually length 1).
    n:
        Occurrence threshold for ``Existence`` / ``VacuousExistence``.
        Only ``n=1`` is supported by the SFA encoder.
    activation_condition:
        Optional φ_a predicate on the event's attributes.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["unary_constraint"] = "unary_constraint"
    type: UnaryTemplateType
    events: tuple[str, ...] = Field(min_length=1)
    n: int = Field(default=1, ge=1)
    activation_condition: ActivationCondition | None = None

    def encode(self, alphabet: list[str]):
        """Encode this constraint as an SFA over ``alphabet``."""
        from mpdeclare.sfa import (
            encode_end,
            encode_end_vacuous,
            encode_existence_n1,
            encode_existence_n1_vacuous,
            encode_init,
            encode_init_vacuous,
        )

        activity = self.events[0]
        others = [a for a in alphabet if a != activity]
        phi_a = _encode_phi_a(self.activation_condition)

        t = self.type
        if t == UnaryTemplateType.Existence:
            if self.n != 1:
                raise ValueError(f"SFA encoding for Existence(n={self.n}) is not implemented")
            return encode_existence_n1(activity, others, phi_a=phi_a)
        if t == UnaryTemplateType.VacuousExistence:
            if self.n != 1:
                raise ValueError(f"SFA encoding for VacuousExistence(n={self.n}) is not implemented")
            return encode_existence_n1_vacuous(activity, others, phi_a=phi_a)
        if t == UnaryTemplateType.Init:
            return encode_init(activity, others, phi_a=phi_a)
        if t == UnaryTemplateType.VacuousInit:
            return encode_init_vacuous(activity, others, phi_a=phi_a)
        if t == UnaryTemplateType.End:
            return encode_end(activity, others, phi_a=phi_a)
        if t == UnaryTemplateType.VacuousEnd:
            return encode_end_vacuous(activity, others, phi_a=phi_a)
        raise ValueError(f"unsupported unary type: {t}")


# Discriminated union for JSON deserialization
Constraint = Annotated[
    BinaryConstraint | UnaryConstraint,
    Field(discriminator="kind"),
]


# ---------------------------------------------------------------------------
# AnnotatedConstraint
# ---------------------------------------------------------------------------


@dataclass
class AnnotatedConstraint:
    """A constraint together with statistical support metrics.

    The redundancy reducer uses these metrics to define the iteration
    order: constraints with lower support are tried for removal first,
    so well-supported constraints are more likely to be retained.

    Attributes
    ----------
    constraint:
        The underlying :class:`BinaryConstraint` or :class:`UnaryConstraint`.
    support:
        σ — primary support weight, between 0 and 1.
    activation_support:
        Support restricted to activating cases. ``None`` for unguarded
        constraints where this equals ``support``.
    confidence:
        κ — confidence weight. ``None`` when not available.
    population_support:
        ι — population support weight. ``None`` when not available.
    index:
        Position of this constraint in the input list (0-based).
        Used as a stable tie-breaker in the sort order.
    tags:
        Arbitrary string labels attached to the constraint.
    """

    constraint: BinaryConstraint | UnaryConstraint
    support: float
    activation_support: float | None = None
    confidence: float | None = None
    population_support: float | None = None
    index: int | None = None
    tags: frozenset = field(default_factory=frozenset)


#: Legacy alias kept for backward compatibility.
MinedConstraint = AnnotatedConstraint


__all__ = [
    "ActivationCondition",
    "ActivationSide",
    "AnnotatedConstraint",
    "BinaryConstraint",
    "BinaryTemplateType",
    "ComparisonOperator",
    "Constraint",
    "UnaryConstraint",
    "UnaryTemplateType",
]
