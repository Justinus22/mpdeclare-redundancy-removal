"""Exhaustive oracle-free trace-level tests for the guarded binary encoders.

GROUND TRUTH is the six SFA drawings of the guarded binary templates
(Response and Precedence families) and raw Declare LTLf-on-finite-traces
semantics computed BY HAND for each explicit trace. Every assertion goes
through ``SFA.accepts`` on a concrete trace — never ``is_subset_on_the_fly``
and never a comparison of two encoder outputs through the shared algebra.

Figure recap (transition guards, as drawn):

* Response       q0 --act=A ∧ φ_a--> q1 ;  q1 --act=B--> q0.  q0 accept.
* ChainResponse  q0 --A∧φ_a--> q1 ; q1 --B--> q0 ; q1 --else--> dead.
* AltResponse    q0 --A∧φ_a--> q1 ; q1 --B--> q0 ; q1 --A∧φ_a--> dead.
* Precedence     q0 --A--> q1 ; q0 --B∧φ_a--> dead.  q0,q1 accept.
* ChainPrecedence q0 --A--> q1 ; q1 --A--> q1 (loop) ; q1 --else--> q0 ;
                  q0 --B∧φ_a--> dead.  q0,q1 accept.
* AltPrecedence  q0 --A--> q1 ; q1 --B∧φ_a--> q0 ; q0 --B∧φ_a--> dead.
                  q0,q1 accept.

Response family: φ_a gates the SOURCE A (an A failing/absent φ_a is vacuous).
Precedence family: φ_a gates the TARGET B (a B failing/absent φ_a is unrelated).
"""

from __future__ import annotations

import pytest

from mpdeclare.sfa import ConjPred, EqLiteral
from mpdeclare.sfa.encode import (
    encode_alternate_precedence,
    encode_alternate_response,
    encode_chain_precedence,
    encode_chain_response,
    encode_precedence,
    encode_response,
)

CAT = ConjPred.of(EqLiteral("role", "mgr"))  # categorical guard
HI = {"role": "mgr"}  # guard present-matching
LO = {"role": "clerk"}  # guard present-mismatched
NO: dict = {}  # guard absent

RESPONSE_ENCODERS = [
    encode_response,
    encode_chain_response,
    encode_alternate_response,
]
PRECEDENCE_ENCODERS = [
    encode_precedence,
    encode_chain_precedence,
    encode_alternate_precedence,
]
ALL_BINARY = RESPONSE_ENCODERS + PRECEDENCE_ENCODERS


# ---------------------------------------------------------------------------
# _check_distinct_binary — A==B raises for every binary encoder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enc", ALL_BINARY, ids=lambda f: f.__name__)
def test_self_template_raises(enc):
    """A == B is rejected at the encoder boundary (documented ValueError)."""
    with pytest.raises(ValueError, match="distinct"):
        enc("A", "A", [])


# ---------------------------------------------------------------------------
# Empty trace — vacuously satisfied by every binary ordering template
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enc", ALL_BINARY, ids=lambda f: f.__name__)
def test_empty_trace_accepted(enc):
    """ε has no activation and no activator → vacuously satisfied.

    Hand truth: every ordering template is an implication quantified over
    events; with no events the premise is never met.
    """
    assert enc("A", "B", []).accepts([])
    assert enc("A", "B", [], phi_a=CAT).accepts([])


# ---------------------------------------------------------------------------
# Response family — unguarded bare/violating + extend_alphabet invariance
# ---------------------------------------------------------------------------


def test_response_bare_and_violating():
    """Response(A→B): [A,B] accepted; [A] rejected (hand truth: A needs a later B)."""
    sfa = encode_response("A", "B", [])
    assert sfa.accepts([("A", NO), ("B", NO)])
    assert not sfa.accepts([("A", NO)])
    # Interposed other activity between A and B is fine for (indirect) Response.
    s2 = encode_response("A", "B", ["C"])
    assert s2.accepts([("A", NO), ("C", NO), ("B", NO)])


def test_chain_response_bare_and_violating():
    """ChainResponse(A→B): B must be the IMMEDIATE next event (figure: q1 --else--> dead)."""
    sfa = encode_chain_response("A", "B", ["C"])
    assert sfa.accepts([("A", NO), ("B", NO)])
    assert not sfa.accepts([("A", NO), ("C", NO), ("B", NO)])  # not immediate
    assert not sfa.accepts([("A", NO)])  # A with no following B at all


def test_alternate_response_bare_and_violating():
    """AlternateResponse(A→B): B follows A with no other A between (figure: q1 --A--> dead)."""
    sfa = encode_alternate_response("A", "B", ["C"])
    assert sfa.accepts([("A", NO), ("C", NO), ("B", NO)])  # interposed C ok
    assert not sfa.accepts([("A", NO), ("A", NO), ("B", NO)])  # second A before B → dead
    assert not sfa.accepts([("A", NO)])


@pytest.mark.parametrize("enc", RESPONSE_ENCODERS, ids=lambda f: f.__name__)
def test_response_family_repeated_activators(enc):
    """A run of A's then a B: hand truth differs per template.

    - Response: [A,A,B] accepted — the single eventual B discharges the
      pending obligation (q1 --B--> q0; a second A self-loops at q1).
    - ChainResponse: [A,A,B] rejected — the first A's immediate successor is
      an A, not B → dead.
    - AlternateResponse: [A,A,B] rejected — a second qualifying A before B.
    """
    sfa = enc("A", "B", [])
    trace = [("A", NO), ("A", NO), ("B", NO)]
    if enc is encode_response:
        assert sfa.accepts(trace)
    else:
        assert not sfa.accepts(trace)


@pytest.mark.parametrize("enc", ALL_BINARY, ids=lambda f: f.__name__)
def test_extend_alphabet_preserves_acceptance_on_in_alphabet_traces(enc):
    """extend_alphabet adds self-loops on new symbols; acceptance of traces
    over the ORIGINAL alphabet is unchanged (hand truth: the constraint says
    nothing about the new activity).
    """
    from mpdeclare.sfa.product import extend_alphabet

    sfa = enc("A", "B", [])
    ext = extend_alphabet(sfa, ["A", "B", "Z"])
    for trace in (
        [],
        [("A", NO), ("B", NO)],
        [("A", NO)],
        [("B", NO)],
    ):
        assert sfa.accepts(trace) == ext.accepts(trace), f"{enc.__name__} {trace}"
    # And a trace containing the new symbol Z between A and B is accepted for
    # the indirect Response (Z is unconstrained); for Chain it breaks the chain.
    if enc is encode_response:
        assert ext.accepts([("A", NO), ("Z", NO), ("B", NO)])


# ---------------------------------------------------------------------------
# Response family — guard present-matching / mismatched / absent (categorical)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enc", RESPONSE_ENCODERS, ids=lambda f: f.__name__)
def test_response_guard_matching_creates_obligation(enc):
    """A matching φ_a obliges a following B (figure: q0 --A∧φ_a--> q1)."""
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.accepts([("A", HI), ("B", NO)])
    assert not sfa.accepts([("A", HI)])  # obligation unfulfilled


@pytest.mark.parametrize("enc", RESPONSE_ENCODERS, ids=lambda f: f.__name__)
def test_response_guard_mismatched_is_vacuous(enc):
    """A with role=clerk fails φ_a → stays at q0 (vacuous), no B required."""
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.accepts([("A", LO)])
    assert sfa.accepts([("A", LO), ("A", LO)])


@pytest.mark.parametrize("enc", RESPONSE_ENCODERS, ids=lambda f: f.__name__)
def test_response_guard_absent_is_vacuous(enc):
    """A with the guard attribute absent fails φ_a (total complement) → vacuous.

    This is the absent-attribute case that bit before: ¬φ_a must fire on a
    missing attribute so the A routes to the accepting fallback.
    """
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.accepts([("A", NO)]), f"{enc.__name__}: absent-guard A must be vacuous"


@pytest.mark.parametrize("enc", RESPONSE_ENCODERS, ids=lambda f: f.__name__)
def test_response_mismatched_A_does_not_count_as_pending(enc):
    """A matching A then a mismatched A then B: the mismatched A is NOT a 2nd
    activation.

    Hand truth for AlternateResponse especially: a non-qualifying A must
    self-loop at q1 (not go to dead). [A(HI), A(LO), B] should be accepted by
    all three (the obligation from the first A is discharged by B; the LO A is
    vacuous). For ChainResponse, the immediate successor of A(HI) is A(LO), not
    B → dead, so ChainResponse rejects.
    """
    sfa = enc("A", "B", [], phi_a=CAT)
    trace = [("A", HI), ("A", LO), ("B", NO)]
    if enc is encode_chain_response:
        assert not sfa.accepts(trace)  # chain broken by the interposed A(LO)
    else:
        assert sfa.accepts(trace)


@pytest.mark.parametrize("enc", RESPONSE_ENCODERS, ids=lambda f: f.__name__)
def test_response_guard_determinism_and_completeness(enc):
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.is_deterministic(), f"{enc.__name__}: guard split broke determinism"
    assert sfa.is_complete(["A", "B"]), f"{enc.__name__}: guard split left a gap"


# ---------------------------------------------------------------------------
# Precedence family — guard present-matching / mismatched / absent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_guard_matching_requires_predecessor(enc):
    """A guarded B needs a preceding A (figure: q0 --B∧φ_a--> dead)."""
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.accepts([("A", NO), ("B", HI)])
    assert not sfa.accepts([("B", HI)])  # guarded B with no preceding A → dead


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_guard_mismatched_is_unrelated(enc):
    """A B failing φ_a is an unrelated event → accepted with no preceding A."""
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.accepts([("B", LO)])


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_guard_absent_is_unrelated(enc):
    """A B with the guard attribute absent is unrelated (total complement)."""
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.accepts([("B", NO)]), f"{enc.__name__}: absent-guard B must be unrelated"


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_every_A_is_qualifying_predecessor(enc):
    """The guard is on B, NOT on A: an A with any attributes discharges a later
    guarded B (hand truth from the figures — the q0 --A--> q1 edge is
    unguarded).
    """
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.accepts([("A", LO), ("B", HI)])  # A with mismatched attrs still qualifies
    assert sfa.accepts([("A", NO), ("B", HI)])  # A with no attrs still qualifies


def test_precedence_interposed_other_before_guarded_b():
    """Precedence (indirect): [A, C, B(φ)] accepted — SOME earlier A suffices."""
    sfa = encode_precedence("A", "B", ["C"], phi_a=CAT)
    assert sfa.accepts([("A", NO), ("C", NO), ("B", HI)])


def test_chain_precedence_run_of_predecessors_and_break():
    """ChainPrecedence figure: q1 --A--> q1 loop; q1 --else--> q0.

    [A, A, B(φ)] accepted (immediate predecessor of guarded B is an A);
    [A, C, B(φ)] rejected (immediate predecessor is C).
    """
    sfa = encode_chain_precedence("A", "B", ["C"], phi_a=CAT)
    assert sfa.accepts([("A", NO), ("A", NO), ("B", HI)])
    assert not sfa.accepts([("A", NO), ("C", NO), ("B", HI)])


def test_alternate_precedence_needs_fresh_A_between_guarded_bs():
    """AltPrecedence: [A, B(φ), B(φ)] rejected; an A between fixes it."""
    sfa = encode_alternate_precedence("A", "B", [])
    sfa = encode_alternate_precedence("A", "B", [], phi_a=CAT)
    assert not sfa.accepts([("A", NO), ("B", HI), ("B", HI)])
    assert sfa.accepts([("A", NO), ("B", HI), ("A", NO), ("B", HI)])
    # A non-guarded B between two guarded B's does NOT consume the A.
    assert sfa.accepts([("A", NO), ("B", LO), ("B", HI)])


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_repeated_activators_runs(enc):
    """A run of guarded B's each with its own fresh A.

    Hand truth: [A, B(φ), A, B(φ)] satisfies all three precedence templates
    (each guarded B has an immediately/eventually preceding A, and for the
    alternate template a fresh A separates them).
    """
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.accepts([("A", NO), ("B", HI), ("A", NO), ("B", HI)])


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_guard_determinism_and_completeness(enc):
    sfa = enc("A", "B", [], phi_a=CAT)
    assert sfa.is_deterministic(), f"{enc.__name__}: target split broke determinism"
    assert sfa.is_complete(["A", "B"]), f"{enc.__name__}: target split left a gap"


# ---------------------------------------------------------------------------
# Multi-literal guards (ConjPred with 2+ atoms) through the negation path.
# These exercise the first-failing-atom decomposition inside the split.
# ---------------------------------------------------------------------------

MULTI = ConjPred.of(EqLiteral("role", "mgr"), EqLiteral("dept", "fin"))
BOTH = {"role": "mgr", "dept": "fin"}  # satisfies the 2-literal guard
ONE = {"role": "mgr", "dept": "hr"}  # fails second atom
NEITHER = {"role": "x", "dept": "y"}  # fails both


@pytest.mark.parametrize("enc", RESPONSE_ENCODERS, ids=lambda f: f.__name__)
def test_response_multi_literal_guard(enc):
    """Response family with a 2-EqLiteral φ_a: only the fully-matching A is
    obligated; a partial match is vacuous.

    Hand truth: φ_a = role=mgr ∧ dept=fin. An A satisfying BOTH creates the
    obligation; an A satisfying only one is vacuous (¬φ_a via first-failing
    atom). We check acceptance via accepts on explicit traces.
    """
    sfa = enc("A", "B", [], phi_a=MULTI)
    assert sfa.accepts([("A", BOTH), ("B", NO)])  # obligated, B follows
    assert not sfa.accepts([("A", BOTH)])  # obligated, no B → violation
    assert sfa.accepts([("A", ONE)])  # partial match → vacuous
    assert sfa.accepts([("A", NEITHER)])  # no match → vacuous
    assert sfa.accepts([("A", NO)])  # absent attrs → vacuous
    assert sfa.is_deterministic()
    assert sfa.is_complete(["A", "B"])


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_multi_literal_guard(enc):
    """Precedence family with a 2-EqLiteral φ_a on B: only the fully-matching B
    is the activator (needs a preceding A); a partial/absent match is unrelated.
    """
    sfa = enc("A", "B", [], phi_a=MULTI)
    assert sfa.accepts([("A", NO), ("B", BOTH)])  # guarded B, A precedes
    assert not sfa.accepts([("B", BOTH)])  # guarded B, no preceding A → dead
    assert sfa.accepts([("B", ONE)])  # partial match → unrelated
    assert sfa.accepts([("B", NEITHER)])  # no match → unrelated
    assert sfa.accepts([("B", NO)])  # absent → unrelated
    assert sfa.is_deterministic()
    assert sfa.is_complete(["A", "B"])
