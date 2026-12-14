"""Smoke tests for the full redundancy reduction pipeline.

These tests verify the end-to-end pipeline without mocking any SFA internals.
"""

import pytest

from mpdeclare.constraints import (
    ActivationCondition,
    ActivationSide,
    AnnotatedConstraint,
    BinaryConstraint,
    BinaryTemplateType,
    ComparisonOperator,
    UnaryConstraint,
    UnaryTemplateType,
)
from mpdeclare.redundancy import IncrementalSFAReducer, ReductionReport
from mpdeclare.redundancy.reducer import _Outcome


def _annotated(c, support: float = 1.0, idx: int = 0) -> AnnotatedConstraint:
    return AnnotatedConstraint(constraint=c, support=support, index=idx)


def _response(src: str, tgt: str, others=()) -> BinaryConstraint:
    return BinaryConstraint(
        type=BinaryTemplateType.Indirect,
        source_events=(src,),
        target_events=(tgt,),
        activity_activation=ActivationSide.Source,
    )


def _chain_response(src: str, tgt: str) -> BinaryConstraint:
    return BinaryConstraint(
        type=BinaryTemplateType.Direct,
        source_events=(src,),
        target_events=(tgt,),
        activity_activation=ActivationSide.Source,
    )


def _existence(activity: str) -> UnaryConstraint:
    return UnaryConstraint(type=UnaryTemplateType.Existence, events=(activity,))


# ---------------------------------------------------------------------------
# Basic correctness
# ---------------------------------------------------------------------------


def test_empty_catalog():
    reducer = IncrementalSFAReducer()
    report = reducer.reduce([])
    assert report.kept == []
    assert report.dropped == []
    assert report.total_input == 0


def test_single_constraint_kept():
    """A single constraint can never be redundant in itself."""
    reducer = IncrementalSFAReducer()
    c = _response("A", "B")
    report = reducer.reduce([_annotated(c)])
    assert len(report.kept) == 1
    assert len(report.dropped) == 0


def test_chain_response_drops_response():
    """ChainResponse(A→B) ⊆ Response(A→B): if ChainResponse is kept, Response is redundant."""
    chain = _chain_response("A", "B")
    resp = _response("A", "B")
    # Give ChainResponse higher support so it is processed first (kept first)
    constraints = [_annotated(chain, support=1.0, idx=0), _annotated(resp, support=0.9, idx=1)]
    reducer = IncrementalSFAReducer()
    report = reducer.reduce(constraints)
    assert chain in report.kept
    assert resp in report.dropped


def test_no_spurious_drops():
    """Two Response constraints on different pairs cannot subsume each other."""
    r1 = _response("A", "B")
    r2 = _response("C", "D")
    constraints = [_annotated(r1, idx=0), _annotated(r2, idx=1)]
    reducer = IncrementalSFAReducer()
    report = reducer.reduce(constraints)
    assert len(report.kept) == 2
    assert len(report.dropped) == 0


def test_activation_condition_preserved():
    """A constraint with φ_a that is not implied by anything else must be kept."""
    c = BinaryConstraint(
        type=BinaryTemplateType.Indirect,
        source_events=("A",),
        target_events=("B",),
        activity_activation=ActivationSide.Source,
        activation_condition=ActivationCondition(
            attribute="org:role",
            operator=ComparisonOperator.Equal,
            value="manager",
        ),
    )
    constraints = [_annotated(c)]
    reducer = IncrementalSFAReducer()
    report = reducer.reduce(constraints)
    assert c in report.kept
    assert report.dropped == []


def test_report_properties():
    """ReductionReport computed properties are consistent."""
    chain = _chain_response("A", "B")
    resp = _response("A", "B")
    constraints = [_annotated(chain, support=1.0, idx=0), _annotated(resp, support=0.9, idx=1)]
    report = IncrementalSFAReducer().reduce(constraints)

    assert report.total_input == 2
    assert report.total_supported >= 1
    assert 0.0 <= report.redundancy_ratio_supported <= 1.0
    assert 0.0 <= report.redundancy_ratio_full <= 1.0
    # deployable = kept ∪ held_back
    assert set(report.deployable) == set(report.kept) | set(report.held_back)


# ---------------------------------------------------------------------------
# CapPre cheap pre-product size cap
# ---------------------------------------------------------------------------


def _disjoint_pair_sfas():
    """Two encoded constraints on disjoint activity pairs.

    Neither language subsumes the other, so the reducer's Step 1
    redundancy check does NOT short-circuit and the CapPre pre-check
    (Step 1.5) is actually reached. State counts are small and fixed
    (2 and 3 over this 4-symbol alphabet), giving a deterministic
    product-size upper bound of 6 for the pre-check arithmetic.
    """
    alphabet = ["A", "B", "C", "D"]
    c_running = BinaryConstraint(
        type=BinaryTemplateType.Indirect,
        source_events=("A",),
        target_events=("B",),
        activity_activation=ActivationSide.Source,
    )
    c_cand = BinaryConstraint(
        type=BinaryTemplateType.Direct,
        source_events=("C",),
        target_events=("D",),
        activity_activation=ActivationSide.Source,
    )
    return c_running.encode(alphabet), c_cand.encode(alphabet), c_cand


def test_pre_check_defers_oversized_merge():
    """CapPre defers a merge whose |running|*|cand| exceeds the threshold.

    running has 2 states, cand has 3 states -> product-size bound 6.
    Threshold = cheap_pre_check_factor * max_running_states = 2.0 * 2 = 4.
    Since 6 > 4, the merge is deferred *before* the product is built,
    with the CapPre reason.
    """
    running, cand, cand_c = _disjoint_pair_sfas()
    assert len(running.states) * len(cand.states) == 6
    reducer = IncrementalSFAReducer(
        max_running_states=2,
        cheap_pre_check_factor=2.0,
    )
    outcome, new_running, reason = reducer._merge_step(running, cand, cand_c)
    assert outcome == _Outcome.DEFER
    assert new_running is None
    assert reason == "pre-check-trip"


def test_pre_check_allows_within_budget_merge():
    """CapPre does not fire when |running|*|cand| is within the threshold.

    Same SFAs (product-size bound 6), but threshold = 2.0 * 10 = 20.
    Since 6 <= 20 the pre-check is not tripped; the step proceeds to the
    real redundancy/product logic rather than a pre-check DEFER.
    """
    running, cand, cand_c = _disjoint_pair_sfas()
    reducer = IncrementalSFAReducer(
        max_running_states=10,
        cheap_pre_check_factor=2.0,
    )
    outcome, _new_running, reason = reducer._merge_step(running, cand, cand_c)
    assert reason != "pre-check-trip"
    assert not (outcome == _Outcome.DEFER and reason == "pre-check-trip")


def test_pre_check_off_by_default():
    """With cheap_pre_check_factor=None (default), behaviour is unchanged.

    The ChainResponse/Response scenario drops Response in both runs; adding
    only max_running_states (no pre-check factor) must not change the
    kept/dropped verdicts, confirming CapPre is inert when the factor is
    unset.
    """
    chain = _chain_response("A", "B")
    resp = _response("A", "B")
    constraints = [
        _annotated(chain, support=1.0, idx=0),
        _annotated(resp, support=0.9, idx=1),
    ]

    baseline = IncrementalSFAReducer().reduce(constraints)
    # Same reducer config but with a (large) running-states cap and no
    # pre-check factor: CapPre must stay inert.
    no_factor = IncrementalSFAReducer(
        max_running_states=1000,
        cheap_pre_check_factor=None,
    ).reduce(constraints)

    assert set(no_factor.kept) == set(baseline.kept)
    assert set(no_factor.dropped) == set(baseline.dropped)
    assert chain in no_factor.kept
    assert resp in no_factor.dropped
