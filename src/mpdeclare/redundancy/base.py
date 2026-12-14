"""Strategy interface for redundancy reducers.

This module defines the shared data structures used by all reduction
strategies:

- :class:`StrategyCapabilities` — declares which φ-classes and templates
  a strategy can handle. Constraints outside the supported subset land
  in :attr:`ReductionReport.held_back` rather than being silently kept
  or dropped.

- :class:`ReductionReport` — the strategy-agnostic output: kept
  constraints, dropped constraints, held-back constraints,
  runtime, and strategy name.

- :class:`Reducer` — a :class:`typing.Protocol` every strategy satisfies.

Sort metric contract
--------------------

Greedy reducers process Γ one constraint at a time in a deterministic
order given by a configurable sort. The default for
:class:`~mpdeclare.redundancy.reducer.IncrementalSFAReducer` is the
Di Ciccio sequence ``("linkage", "template", "subsumption")``. Reducers
record what they actually used in :attr:`ReductionReport.sort_metric`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from mpdeclare.constraints import AnnotatedConstraint, BinaryConstraint, UnaryConstraint

# Backward-compat alias
MinedConstraint = AnnotatedConstraint

Constraint = BinaryConstraint | UnaryConstraint
SortMetric = Literal["sigma", "kappa", "iota"] | str


@dataclass(frozen=True)
class StrategyCapabilities:
    """Declared scope of a redundancy strategy.

    A constraint is *supported* iff every φ-class it uses is supported
    AND its template is in :attr:`supported_templates` (when set).

    Unsupported constraints land in :attr:`ReductionReport.held_back`.

    Attributes
    ----------
    supports_phi_a:
        Whether the strategy can handle activation conditions (φ_a).
    supports_phi_tau:
        Whether the strategy can handle time conditions (φ_τ).
        The SFA-based strategy sets this to ``False``; such constraints
        are passed through in ``held_back``.
    supported_templates:
        Frozenset of template names this strategy supports. ``None``
        means all templates. For binary constraints the names are
        ``"Direct"``, ``"Indirect"``, ``"Alternate"``; for unary
        constraints ``"Existence"``, ``"Init"``, ``"End"``.
    """

    supports_phi_a: bool = True
    supports_phi_tau: bool = True
    supported_templates: frozenset[str] | None = None

    def supports(self, constraint: Constraint) -> bool:
        """Return ``True`` iff ``constraint`` is in this strategy's scope."""
        if self.supported_templates is not None:
            if constraint.type.value not in self.supported_templates:
                return False

        if not self.supports_phi_a and getattr(constraint, "activation_condition", None) is not None:
            return False
        if not self.supports_phi_tau:
            if (
                getattr(constraint, "time_condition_min_sec", None) is not None
                or getattr(constraint, "time_condition_max_sec", None) is not None
            ):
                return False

        return True


@dataclass
class ReductionReport:
    """Algorithm-agnostic output of a :meth:`Reducer.reduce` call.

    Attributes
    ----------
    kept:
        In-scope constraints the algorithm decided are not redundant.
        Does *not* include held-back constraints.
    dropped:
        Constraints the algorithm decided are redundant.
    held_back:
        Constraints outside the strategy's scope (capability mismatch
        or unsupported template). Passed through unchanged.
        The deployable reduced model is ``Γ' = kept ∪ held_back``.
    skipped:
        Constraints the reducer did not process (e.g., time cap).
    deferred_kept:
        Constraints that were deferred by the size cap and never received
        a true verdict; they are included in ``kept`` conservatively.
        Equals 0 when no cap is active or when the revisit pass resolved
        all deferrals. Used to compute constraint coverage:
        ``cov = (len(kept) - deferred_kept + len(dropped)) / in_scope``.
    runtime_ms:
        Wall-clock time from start to end of :meth:`Reducer.reduce`.
    strategy_name:
        Opaque identifier for the strategy.
    sort_metric:
        Iteration metric actually used by the algorithm.
    """

    kept: list[Constraint] = field(default_factory=list)
    dropped: list[Constraint] = field(default_factory=list)
    held_back: list[Constraint] = field(default_factory=list)
    skipped: list[Constraint] = field(default_factory=list)
    deferred_kept: int = 0
    runtime_ms: float = 0.0
    strategy_name: str = ""
    sort_metric: SortMetric | None = None
    abort_reason: str | None = None

    @property
    def total_input(self) -> int:
        return (
            len(self.kept)
            + len(self.dropped)
            + len(self.held_back)
            + len(self.skipped)
        )

    @property
    def total_supported(self) -> int:
        return len(self.kept) + len(self.dropped)

    @property
    def deployable(self) -> list[Constraint]:
        """``Γ' = kept ∪ held_back`` — the deployable reduced model."""
        return list(self.kept) + list(self.held_back)

    @property
    def redundancy_ratio_supported(self) -> float:
        """Fraction of in-scope constraints dropped (algorithm quality)."""
        if self.total_supported == 0:
            return 0.0
        return len(self.dropped) / self.total_supported

    @property
    def redundancy_ratio_full(self) -> float:
        """Fraction of total input constraints dropped (real-world impact)."""
        if self.total_input == 0:
            return 0.0
        return len(self.dropped) / self.total_input


@runtime_checkable
class Reducer(Protocol):
    """Interface every redundancy strategy implements."""

    capabilities: StrategyCapabilities
    name: str

    def reduce(self, gamma: list[AnnotatedConstraint]) -> ReductionReport: ...


__all__ = [
    "Constraint",
    "Reducer",
    "ReductionReport",
    "SortMetric",
    "StrategyCapabilities",
]
