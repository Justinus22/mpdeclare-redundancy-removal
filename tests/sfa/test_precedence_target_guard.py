"""Figure-faithful tests for the Precedence-family guard semantics.

Ground truth: the SFA drawings of the Precedence, ChainPrecedence and
AlternatePrecedence encodings. The
activation guard φ_a is applied to the **target B** (the activator), not
the predecessor A:

    Precedence(A, B | φ_a)       — every B satisfying φ_a is preceded by an A.
    ChainPrecedence(A, B | φ_a)  — every B satisfying φ_a is immediately preceded by an A.
    AlternatePrecedence(A, B|φ_a)— every B satisfying φ_a is preceded by an A,
                                   with an A between consecutive guarded B's.

Every A is a qualifying predecessor; a B that fails φ_a is an unrelated
event and carries no obligation.

These assertions would FAIL under the old guard-on-A encoding (which
gated the predecessor A and made every B obligated). They use the
oracle-free ``SFA.accepts`` path on explicit traces — not
``is_subset_on_the_fly`` (which shares the encoding and would be
circular).
"""

import pytest

from mpdeclare.sfa import ConjPred, EqLiteral
from mpdeclare.sfa.encode import (
    encode_alternate_precedence,
    encode_chain_precedence,
    encode_precedence,
)

HI = {"impact": "High"}
LO = {"impact": "Low"}
GUARD = ConjPred.of(EqLiteral("impact", "High"))  # φ_a: impact == High

PRECEDENCE_ENCODERS = [
    encode_precedence,
    encode_chain_precedence,
    encode_alternate_precedence,
]


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_guard_is_on_the_target_not_the_predecessor(enc):
    """A guarded B needs a preceding A; a non-guarded B is unconstrained."""
    sfa = enc("A", "B", [], phi_a=GUARD, phi_tau=None)

    # A guarded B (impact=High) with a preceding A is satisfied.
    assert sfa.accepts([("A", {}), ("B", HI)])
    # A guarded B with NO preceding A is a violation.
    assert not sfa.accepts([("B", HI)])
    # A NON-guarded B (impact=Low) with no preceding A is fine — it is not
    # the activator, so it carries no obligation. (Under guard-on-A this
    # would have been rejected: every B was obligated.)
    assert sfa.accepts([("B", LO)])
    # A plain A alone is vacuous (no guarded B to satisfy).
    assert sfa.accepts([("A", {})])
    # Every A qualifies as a predecessor (the guard is NOT on A): an A whose
    # attributes don't mention `impact` still discharges a later guarded B.
    assert sfa.accepts([("A", {}), ("B", HI)])


def test_two_mutually_exclusive_guards_do_not_conflict():
    """The K1 ∧ K9 scenario: ChainPrecedence(A→B|High) ∧ (…|Low).

    Under guard-on-B these count disjoint B-populations (High-B's vs
    Low-B's), each independently requiring an immediate A predecessor.
    A trace with an A before each B satisfies BOTH simultaneously —
    i.e. they are NOT in conflict. (Under the old guard-on-A encoding
    both constrained the single predecessor A and were jointly
    unsatisfiable on any trace containing a B.)
    """
    k_high = encode_chain_precedence(
        "A", "B", [], phi_a=ConjPred.of(EqLiteral("impact", "High")), phi_tau=None
    )
    k_low = encode_chain_precedence(
        "A", "B", [], phi_a=ConjPred.of(EqLiteral("impact", "Low")), phi_tau=None
    )

    # A High-B immediately preceded by an A: satisfies k_high; vacuous for k_low.
    trace_hi = [("A", {}), ("B", HI)]
    assert k_high.accepts(trace_hi)
    assert k_low.accepts(trace_hi)

    # A Low-B immediately preceded by an A: satisfies k_low; vacuous for k_high.
    trace_lo = [("A", {}), ("B", LO)]
    assert k_high.accepts(trace_lo)
    assert k_low.accepts(trace_lo)

    # Both B-flavours, each immediately preceded by its own A: satisfies BOTH.
    trace_both = [("A", {}), ("B", HI), ("A", {}), ("B", LO)]
    assert k_high.accepts(trace_both)
    assert k_low.accepts(trace_both)


def test_chain_precedence_run_of_predecessors():
    """`[A, A, B(φ)]` is accepted: the immediate predecessor of the guarded B is an A.

    This pins the q_after_a self-loop on A — without it the second A would
    reset the 'last event was an A' state and the guarded B would be
    wrongly rejected.
    """
    sfa = encode_chain_precedence("A", "B", [], phi_a=GUARD, phi_tau=None)
    assert sfa.accepts([("A", {}), ("A", {}), ("B", HI)])
    # A non-A event immediately before the guarded B breaks the chain.
    sfa_c = encode_chain_precedence("A", "B", ["C"], phi_a=GUARD, phi_tau=None)
    assert not sfa_c.accepts([("A", {}), ("C", {}), ("B", HI)])
    # …but the same interposed C is harmless for a NON-guarded B.
    assert sfa_c.accepts([("A", {}), ("C", {}), ("B", LO)])


def test_chain_precedence_guarded_b_consumes_predecessor():
    """After a guarded B the 'last event was A' status is gone.

    `[A, B(φ), B(φ)]`: the first guarded B is immediately preceded by A
    (ok), but the second guarded B's immediate predecessor is a B, not an
    A → violation.
    """
    sfa = encode_chain_precedence("A", "B", [], phi_a=GUARD, phi_tau=None)
    assert not sfa.accepts([("A", {}), ("B", HI), ("B", HI)])
    # With an A between the two guarded B's, both are satisfied.
    assert sfa.accepts([("A", {}), ("B", HI), ("A", {}), ("B", HI)])


def test_alternate_precedence_requires_a_between_guarded_bs():
    """`[A, B(φ), B(φ)]` violates alternation; interposing an A fixes it."""
    sfa = encode_alternate_precedence("A", "B", [], phi_a=GUARD, phi_tau=None)
    # First guarded B has a preceding A; second has no fresh A → violation.
    assert not sfa.accepts([("A", {}), ("B", HI), ("B", HI)])
    # A fresh A before the second guarded B satisfies alternation.
    assert sfa.accepts([("A", {}), ("B", HI), ("A", {}), ("B", HI)])
    # Non-guarded B's between guarded B's don't consume the A and don't
    # themselves require one.
    assert sfa.accepts([("A", {}), ("B", LO), ("B", HI)])


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_absent_guard_attribute_on_b_is_unrelated(enc):
    """A B whose guard attribute is ABSENT is NOT the activator → vacuous.

    Total-complement semantics: ¬φ_a fires on the absent attribute, so a
    B with no `impact` key carries no precedence obligation.
    """
    sfa = enc("A", "B", [], phi_a=GUARD, phi_tau=None)
    # B with no `impact` attribute, no preceding A: accepted (not the guarded B).
    assert sfa.accepts([("B", {})]), f"{enc.__name__}: absent-guard B must be unrelated"


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_determinism_and_completeness(enc):
    sfa = enc("A", "B", [], phi_a=GUARD, phi_tau=None)
    assert sfa.is_deterministic(), f"{enc.__name__}: target split broke determinism"
    assert sfa.is_complete(["A", "B"]), f"{enc.__name__}: target split left a gap"
