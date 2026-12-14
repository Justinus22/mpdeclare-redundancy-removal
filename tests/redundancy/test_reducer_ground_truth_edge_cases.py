"""Ground-truth edge cases for the reducer — light additions.

These complement ``test_redundancy_ground_truth.py``. Every expected verdict
is derived BY HAND from Declare semantics (proof in each docstring), NOT by
running the reducer and copying its output.

The mutually-exclusive-guard regression uses ``is_trivial_language`` on the
hand-built running product AND an explicit witness trace through
``SFA.accepts`` — the honest probe — to show the kept language does NOT
collapse to {ε}.
"""

from __future__ import annotations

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
from mpdeclare.redundancy import IncrementalSFAReducer
from mpdeclare.sfa import ConjPred, EqLiteral, intersection, is_trivial_language


def _ann(c, support: float = 1.0, idx: int = 0) -> AnnotatedConstraint:
    return AnnotatedConstraint(constraint=c, support=support, index=idx)


def _binary(template, src, tgt, side=ActivationSide.Source, phi=None):
    return BinaryConstraint(
        type=template,
        source_events=(src,),
        target_events=(tgt,),
        activity_activation=side,
        activation_condition=phi,
    )


def _eq(attr, value):
    return ActivationCondition(
        attribute=attr, operator=ComparisonOperator.Equal, value=value
    )


def _reduce(constraints):
    reducer = IncrementalSFAReducer(max_running_states=None, max_growth_factor=None)
    return reducer.reduce(constraints)


# ---------------------------------------------------------------------------
# A tiny hand-built catalog where we KNOW which constraint is redundant.
# ---------------------------------------------------------------------------


def test_chain_response_catalog_drops_the_weaker_two():
    """{ChainResponse(A→B), AlternateResponse(A→B), Response(A→B)} → keep the
    chain, drop the other two.

    PROOF (hand): L(ChainResponse) ⊆ L(AlternateResponse) ⊆ L(Response) — a B
    immediately after every A is a special case of "B after every A with no
    other A between", which is a special case of "some B after every A". With
    the strongest (Chain) kept first, the other two are redundant.
    EXPECT: ChainResponse kept; the other two dropped; no conflicts.
    """
    chain = _binary(BinaryTemplateType.Direct, "A", "B")
    alt = _binary(BinaryTemplateType.Alternate, "A", "B")
    resp = _binary(BinaryTemplateType.Indirect, "A", "B")
    report = _reduce(
        [
            _ann(chain, support=1.0, idx=0),
            _ann(alt, support=0.9, idx=1),
            _ann(resp, support=0.8, idx=2),
        ]
    )
    assert chain in report.kept
    assert alt in report.dropped
    assert resp in report.dropped


def test_existence_plus_response_no_redundancy():
    """Existence(A) and Response(A→B): neither redundant.

    PROOF (hand): Existence(A) says "A occurs at least once"; Response(A→B)
    says "every A is followed by some B". Neither implies the other —
    Existence admits [A] (no B), which Response rejects; Response admits []
    (no A), which Existence rejects. Disjoint obligations.
    EXPECT: both kept; nothing dropped.
    """
    ex = UnaryConstraint(type=UnaryTemplateType.Existence, events=("A",))
    resp = _binary(BinaryTemplateType.Indirect, "A", "B")
    report = _reduce([_ann(ex, support=1.0, idx=0), _ann(resp, support=0.9, idx=1)])
    assert ex in report.kept
    assert resp in report.kept
    assert report.dropped == []


# ---------------------------------------------------------------------------
# Regression: mutually-exclusive guards (High vs Low) must NOT collapse the
# kept language to {ε}. Ground truth via is_trivial_language on the hand-built
# running product AND an explicit witness trace via accepts.
# ---------------------------------------------------------------------------


def test_mutually_exclusive_guard_precedence_pair_does_not_collapse():
    """ChainPrecedence(A→B | impact=High) ∧ ChainPrecedence(A→B | impact=Low)
    kept together must NOT produce a running language of {ε}.

    PROOF (hand). Under guard-on-B each constraint obligates a DISJOINT
    population of B's (High-B's vs Low-B's). The trace
        [A, B{impact:High}, A, B{impact:Low}]
    satisfies BOTH: each guarded B is immediately preceded by its own A. So the
    intersection language contains a non-empty trace and is therefore NOT {ε}.
    (If the two guards were wrongly treated as jointly unsatisfiable — the old
    guard-on-A collapse — the running product would accept only ε.)

    We build the running product directly (intersection of the two encoded
    SFAs) and assert:
      (1) is_trivial_language(product) is False — language is not ⊆ {ε}.
      (2) product.accepts(witness) is True — the explicit witness is accepted.
    Both are oracle-free: (1) is a structural reachability probe, (2) is the
    honest concrete-trace probe.
    """
    phi_hi = _eq("impact", "High")
    phi_lo = _eq("impact", "Low")
    k_hi = _binary(BinaryTemplateType.Direct, "A", "B", side=ActivationSide.Target, phi=phi_hi)
    k_lo = _binary(BinaryTemplateType.Direct, "A", "B", side=ActivationSide.Target, phi=phi_lo)

    alpha = ["A", "B"]
    sfa_hi = k_hi.encode(alpha)
    sfa_lo = k_lo.encode(alpha)
    product = intersection(sfa_hi, sfa_lo)

    # (1) The kept language is not a subset of {ε}.
    assert not is_trivial_language(product), (
        "mutually-exclusive guards collapsed the kept language to {ε}"
    )

    # (2) The hand-derived witness is accepted by the running product.
    witness = [
        ("A", {}),
        ("B", {"impact": "High"}),
        ("A", {}),
        ("B", {"impact": "Low"}),
    ]
    assert product.accepts(witness), "witness trace rejected by the kept product"

    # And through the reducer: both are kept, no conflict is reported.
    report = _reduce([_ann(k_hi, support=1.0, idx=0), _ann(k_lo, support=0.9, idx=1)])
    assert k_hi in report.kept
    assert k_lo in report.kept


def test_mutually_exclusive_guard_response_pair_witness_accepted():
    """Response(A→B | impact=High) ∧ Response(A→B | impact=Low): the running
    product still accepts a non-ε witness.

    PROOF (hand). Response-family guards gate the SOURCE A. The trace
        [A{impact:High}, B, A{impact:Low}, B]
    satisfies BOTH: the High-A is followed by a B; the Low-A is followed by a
    B. The empty trace is also accepted, but crucially a NON-empty witness is
    accepted too, so the kept language is not {ε}.
    """
    phi_hi = _eq("impact", "High")
    phi_lo = _eq("impact", "Low")
    sfa_hi = _binary(BinaryTemplateType.Indirect, "A", "B", phi=phi_hi).encode(["A", "B"])
    sfa_lo = _binary(BinaryTemplateType.Indirect, "A", "B", phi=phi_lo).encode(["A", "B"])
    product = intersection(sfa_hi, sfa_lo)

    assert not is_trivial_language(product)
    witness = [
        ("A", {"impact": "High"}),
        ("B", {}),
        ("A", {"impact": "Low"}),
        ("B", {}),
    ]
    assert product.accepts(witness)
