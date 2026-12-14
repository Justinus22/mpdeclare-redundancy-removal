"""Incremental SFA-product redundancy reducer.

This module implements the core algorithm described in the paper:
*"Removing Redundancy in Multi-Perspective Declarative Process Models"*.

Algorithm overview
------------------

The reducer walks a sorted constraint queue, intersecting each constraint's
SFA into a running SFA product. For each constraint, the per-constraint
step returns one of three verdicts:

**DROP** (redundant)
    The running product is already a subset of the candidate's language —
    i.e. every trace satisfying all previously kept constraints also
    satisfies this one. The constraint is redundant and can be dropped.
    Formally: L(running) ⊆ L(candidate).

**KEEP** (not redundant)
    The candidate is not implied by the current running product. It is
    admitted; the running product is updated to ``running ∩ candidate``.

**DEFER** (size cap exceeded)
    A size cap on the running SFA product fired (optional; disabled by
    default). The constraint is retried in a follow-up revisit pass.

Consistency precondition
------------------------

Matching Algorithm 1 in the paper, the reducer **requires a consistent
input catalog** (``Require: Γ consistent``). Conflict detection and removal
are *not* part of this algorithm — they are an upstream step performed by a
separate tool that emits a conflict-free catalog. If an inconsistent catalog
slips through, the running SFA product will go empty at the offending merge;
the reducer **raises** a :class:`RuntimeError` naming the constraint rather
than silently collapsing (which would make every subsequent constraint look
vacuously redundant). It never produces conflict output of its own.

The iteration order follows Di Ciccio 2017 §5.2 (locality → template
→ subsumption → σκι), putting well-supported, highly specific constraints
first so that weaker constraints are tested for redundancy against a
richer running product.

Usage
-----

::

    from mpdeclare.redundancy import IncrementalSFAReducer, load_catalog

    constraints = load_catalog("catalogs_conflict_free/bpic_2013_open_problems.json")
    reducer = IncrementalSFAReducer()
    report = reducer.reduce(constraints)

    print(f"kept {len(report.kept)}, dropped {len(report.dropped)}")
    print(f"redundancy ratio: {report.redundancy_ratio_supported:.1%}")

Constraints with time conditions (φ_τ) are not supported by the SFA
encoder and land in
:attr:`~mpdeclare.redundancy.base.ReductionReport.held_back`. The
deployable reduced model is ``report.kept ∪ report.held_back``.

Caps and revisit passes
-----------------------

The optional ``max_running_states`` and ``max_growth_factor`` parameters
limit the size of the running SFA product. Constraints whose intersection
would exceed the cap are **deferred** and retried in up to ``max_passes``
revisit passes. After the final pass, any still-deferred constraints are
conservatively added to ``kept`` (sound but incomplete: the returned
``kept`` set is a superset of the true irreducible set).

The caps exist for tractability on very large catalogs. For the
catalogs in ``catalogs_conflict_free/``, the default settings (no caps) work well.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from mpdeclare.constraints import AnnotatedConstraint, BinaryConstraint, UnaryConstraint
from mpdeclare.redundancy.base import Constraint, ReductionReport, StrategyCapabilities
from mpdeclare.redundancy.sort_framework import DI_CICCIO_SORT_SEQUENCE, make_sort_key
from mpdeclare.sfa import (
    SFA,
    ConjPred,
    canonical_minterm_rewrite,
    intersection,
    is_empty,
    is_subset_on_the_fly,
    minimise,
)

# ---------------------------------------------------------------------------
# Capability gate
# ---------------------------------------------------------------------------

_SUPPORTED_TEMPLATES = frozenset({
    "Direct", "Indirect", "Alternate",    # BinaryTemplateType values
    "Existence", "Init", "End",           # UnaryTemplateType base templates
    "VacuousExistence", "VacuousInit", "VacuousEnd",
})


class _SFACapabilities(StrategyCapabilities):
    def __init__(self) -> None:
        super().__init__(
            supports_phi_a=True,
            supports_phi_tau=False,
            supported_templates=_SUPPORTED_TEMPLATES,
        )

    def supports(self, constraint: Constraint) -> bool:
        if not super().supports(constraint):
            return False
        return _can_translate(constraint)


def _can_translate(c: Constraint) -> bool:
    if isinstance(c, BinaryConstraint):
        if len(c.source_events) != 1 or len(c.target_events) != 1:
            return False
        if c.activation_condition is not None:
            from mpdeclare.constraints import _encode_phi_a
            if _encode_phi_a(c.activation_condition) is None:
                return False
        return True
    if isinstance(c, UnaryConstraint):
        if len(c.events) != 1:
            return False
        if c.type.template == "Existence" and c.n != 1:
            return False
        if c.activation_condition is not None:
            from mpdeclare.constraints import _encode_phi_a
            if _encode_phi_a(c.activation_condition) is None:
                return False
        return True
    return False


def _gamma_alphabet(constraints: list[Constraint]) -> list[str]:
    seen: set[str] = set()
    for c in constraints:
        if isinstance(c, BinaryConstraint):
            seen.update(c.source_events)
            seen.update(c.target_events)
        elif isinstance(c, UnaryConstraint):
            seen.update(c.events)
    return sorted(seen)


def _universal_sfa(alphabet: list[str]) -> SFA:
    from mpdeclare.sfa.predicates import Predicate
    sfa = SFA(alphabet=tuple(alphabet))
    q0 = ("q0",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)
    for a in alphabet:
        sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)
    return sfa


# ---------------------------------------------------------------------------
# Per-constraint verdict
# ---------------------------------------------------------------------------


class _Outcome(Enum):
    KEEP = "keep"
    DROP = "drop"
    DEFER = "defer"


@dataclass
class _PassResult:
    running: SFA
    kept: list[Constraint] = field(default_factory=list)
    dropped: list[Constraint] = field(default_factory=list)
    deferred: list[AnnotatedConstraint] = field(default_factory=list)
    abort_reason: str | None = None


# ---------------------------------------------------------------------------
# IncrementalSFAReducer
# ---------------------------------------------------------------------------


class IncrementalSFAReducer:
    """Incremental SFA-product redundancy reducer.

    See the module docstring for the algorithm.

    Parameters
    ----------
    canonical_minterms:
        If ``True``, apply a canonical-minterm rewrite after each merge
        to collapse parallel equality/inequality edges on the same
        attribute. Reduces SFA size on catalogs with many activation
        conditions on the same attribute.
    max_running_states:
        Maximum number of states in the running SFA product. When the
        post-merge product would exceed this, the constraint is deferred
        to a revisit pass. ``None`` (default) disables the cap.
    max_growth_factor:
        Slope-based cliff detector. If the post-merge product would have
        more than ``max_growth_factor × |running|`` states, the constraint
        is deferred. ``None`` disables.
    cheap_pre_check_factor:
        *CapPre* pre-product size cap. Before building the SFA
        product, estimate its size with the upper bound
        ``|states(running)| × |states(cand)|`` and defer the candidate
        when that product exceeds ``cheap_pre_check_factor ×
        max_running_states`` (both must be set). This skips the
        intersect+minimise cost for merges that are predicted to blow up.
        Deferred constraints are retried under revisit, so this is a
        tractability guard only and does not affect soundness. ``None``
        (default) disables.
    sort_sequence:
        Names of partial orders to compose into the iteration order.
        Defaults to :data:`~mpdeclare.redundancy.sort_framework.DI_CICCIO_SORT_SEQUENCE`.
    max_passes:
        Maximum number of revisit passes over deferred constraints.
        0 = single pass only; deferred constraints become conservative
        ``kept``. Default is 1.
    record_state_trace:
        If ``True``, after each call to :meth:`reduce` the attribute
        :attr:`state_trace` holds the running product state count after
        each KEEP verdict (one entry per kept constraint, in order).
        Used to generate the cliff plot in the paper. Default ``False``.

    Attributes
    ----------
    state_trace:
        List of running-product state counts recorded after each KEEP
        verdict during the most recent :meth:`reduce` call. Empty unless
        ``record_state_trace=True``.
    """

    def __init__(
        self,
        canonical_minterms: bool = False,
        max_running_states: int | None = None,
        max_growth_factor: float | None = None,
        cheap_pre_check_factor: float | None = None,
        sort_sequence: Sequence[str] = DI_CICCIO_SORT_SEQUENCE,
        max_passes: int = 1,
        record_state_trace: bool = False,
    ) -> None:
        if max_passes < 0:
            raise ValueError(f"max_passes must be >= 0; got {max_passes}")
        self.name = "sfa-incremental"
        self.capabilities: StrategyCapabilities = _SFACapabilities()
        self._canonical_minterms = canonical_minterms
        self._max_running_states = max_running_states
        self._max_growth_factor = max_growth_factor
        self._cheap_pre_check_factor = cheap_pre_check_factor
        self._sort_sequence = tuple(sort_sequence)
        self._max_passes = max_passes
        self._record_state_trace = record_state_trace
        self.state_trace: list[int] = []

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def reduce(
        self,
        gamma: list[AnnotatedConstraint],
        on_verdict=None,
    ) -> ReductionReport:
        """Run the incremental SFA redundancy reduction on ``gamma``.

        Parameters
        ----------
        gamma:
            List of :class:`~mpdeclare.constraints.AnnotatedConstraint`
            instances loaded from a catalog file via
            :func:`~mpdeclare.redundancy.io.load_catalog`.
        on_verdict:
            Optional callback ``on_verdict(pass_idx, outcome, constraint,
            running_states, index)`` fired synchronously as each constraint's
            verdict is decided, BEFORE the run completes. ``index`` is the
            constraint's catalog index (stable identity; labels can collide).
            Lets a caller stream verdicts to a persistent log so a timed-out /
            killed run still has recoverable per-constraint results. ``None``
            (default) disables it and leaves behaviour byte-for-byte unchanged.

        Returns
        -------
        ReductionReport
            Contains the kept, dropped, and held-back constraint lists,
            plus runtime and redundancy ratio properties.
        """
        t0 = time.perf_counter()
        self.state_trace = []

        # Phase 1: capability filter + sort
        supported: list[AnnotatedConstraint] = []
        held_back: list[Constraint] = []
        for m in gamma:
            if self.capabilities.supports(m.constraint):
                supported.append(m)
            else:
                held_back.append(m.constraint)

        sort_key = make_sort_key(self._sort_sequence, supported)
        ordered = sorted(supported, key=sort_key)
        alphabet = _gamma_alphabet([m.constraint for m in ordered])

        # Phase 2: multi-pass reduction
        running = _universal_sfa(alphabet)
        sfa_cache: dict[Constraint, SFA] = {}

        all_kept: list[Constraint] = []
        all_dropped: list[Constraint] = []
        last_deferred: list[AnnotatedConstraint] = []
        last_abort: str | None = None

        queue = ordered
        for pass_idx in range(self._max_passes + 1):
            result = self._run_pass(
                queue, running, alphabet, sfa_cache, self.state_trace,
                on_verdict, pass_idx,
            )
            running = result.running
            all_kept.extend(result.kept)
            all_dropped.extend(result.dropped)
            if result.abort_reason is not None:
                last_abort = result.abort_reason
            last_deferred = result.deferred

            if not last_deferred:
                break
            # Optimisation (not in the paper's pseudo-code): if a revisit pass
            # (pass_idx > 0) kept nothing, the running product did not change,
            # so a further pass over the same deferred queue would reach the
            # identical verdicts. Stop early. This never changes the result; it
            # only skips provably-redundant passes.
            if pass_idx > 0 and len(result.kept) == 0:
                break
            if pass_idx >= self._max_passes:
                break
            queue = last_deferred

        # Deferred residual is conservatively added to kept (sound)
        deferred_kept = len(last_deferred)
        all_kept.extend(m.constraint for m in last_deferred)

        runtime_ms = (time.perf_counter() - t0) * 1000.0
        return ReductionReport(
            kept=all_kept,
            dropped=all_dropped,
            held_back=held_back,
            skipped=[],
            deferred_kept=deferred_kept,
            runtime_ms=runtime_ms,
            strategy_name=self.name,
            sort_metric=",".join(self._sort_sequence),
            abort_reason=last_abort,
        )

    # ------------------------------------------------------------------
    # Single pass
    # ------------------------------------------------------------------

    def _run_pass(
        self,
        queue: list[AnnotatedConstraint],
        running: SFA,
        alphabet: list[str],
        sfa_cache: dict[Constraint, SFA],
        state_trace: list[int],
        on_verdict=None,
        pass_idx: int = 0,
    ) -> _PassResult:
        result = _PassResult(running=running)

        for ac in queue:
            c = ac.constraint
            cand_sfa = sfa_cache.get(c)
            if cand_sfa is None:
                cand_sfa = c.encode(alphabet)
                sfa_cache[c] = cand_sfa

            outcome, new_running, abort = self._merge_step(result.running, cand_sfa, c)

            if outcome == _Outcome.DROP:
                result.dropped.append(c)
            elif outcome == _Outcome.KEEP:
                result.running = new_running  # type: ignore[assignment]
                result.kept.append(c)
                if self._record_state_trace:
                    state_trace.append(len(result.running.states))
            else:  # DEFER
                result.deferred.append(ac)
                if result.abort_reason is None:
                    result.abort_reason = abort

            if on_verdict is not None:
                # Stream the verdict immediately so a timed-out/killed run still
                # has recoverable per-constraint results on disk. ``ac.index`` is
                # the catalog index, the only stable per-constraint identity
                # (labels collide — a catalog may hold duplicate constraints).
                on_verdict(
                    pass_idx, outcome.value, c,
                    len(result.running.states), ac.index,
                )

        return result

    # ------------------------------------------------------------------
    # Per-constraint merge step
    # ------------------------------------------------------------------

    def _merge_step(
        self, running: SFA, cand_sfa: SFA, constraint: Constraint
    ) -> tuple[_Outcome, SFA | None, str | None]:
        # Step 1: redundancy check
        if is_subset_on_the_fly(running, cand_sfa):
            return _Outcome.DROP, None, None

        # Step 1.5: cheap pre-product size cap (CapPre). Defer a merge
        # whose product-size upper bound |Q_running| x |Q_cand| would exceed
        # pre_factor x max_running_states, before paying the intersect+minimise
        # cost. Deferred constraints are retried under revisit, so this is a
        # tractability guard only and does not affect soundness.
        if (
            self._cheap_pre_check_factor is not None
            and self._max_running_states is not None
            and len(running.states) * len(cand_sfa.states)
            > self._cheap_pre_check_factor * self._max_running_states
        ):
            return _Outcome.DEFER, None, "pre-check-trip"

        # Step 2: build product. Algorithm 1 requires a *consistent* input
        # catalog (Require: Γ consistent); conflict removal is an upstream step.
        # If an inconsistent catalog slips through, the product goes empty here.
        # We refuse to continue rather than silently collapse the running
        # language (which would make every later constraint look vacuously
        # redundant and produce meaningless redundancy numbers).
        product = intersection(running, cand_sfa)
        if is_empty(product):
            raise RuntimeError(
                "Running SFA product became empty while merging constraint "
                f"{constraint!r}. The input catalog is inconsistent, which "
                "violates the reducer's precondition (Require: Γ consistent). "
                "Run conflict removal to produce a conflict-free catalog "
                "before reducing."
            )

        # Step 3: minimise + optional canonical-minterm rewrite
        candidate = minimise(product)
        if self._canonical_minterms:
            rewritten, stats = canonical_minterm_rewrite(candidate)
            if stats.buckets_collapsed > 0 or stats.buckets_partial > 0:
                candidate = minimise(rewritten)
            else:
                candidate = rewritten

        # Step 4: size cap checks
        if (
            self._max_running_states is not None
            and len(candidate.states) > self._max_running_states
        ):
            return _Outcome.DEFER, None, "state-cap-trip"

        if (
            self._max_growth_factor is not None
            and len(running.states) > 1
            and len(candidate.states) > self._max_growth_factor * len(running.states)
        ):
            return _Outcome.DEFER, None, "growth-cap-trip"

        return _Outcome.KEEP, candidate, None


__all__ = ["IncrementalSFAReducer"]
