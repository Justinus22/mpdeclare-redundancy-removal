"""Tests for the SFA predicate algebra and automaton operations."""

import pytest

from mpdeclare.sfa import (
    SFA,
    ConjPred,
    EqLiteral,
    Predicate,
    complement,
    intersection,
    is_empty,
    minimise,
)


def _single_state_accept(alphabet: list[str]) -> SFA:
    """SFA accepting Σ* (single accepting state with self-loops)."""
    sfa = SFA(alphabet=tuple(alphabet))
    q0 = ("q0",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)
    for a in alphabet:
        sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)
    return sfa


def test_empty_intersection():
    """L(A) ∩ ¬L(A) = ∅."""
    alphabet = ["A", "B"]
    accept_all = _single_state_accept(alphabet)
    comp = complement(accept_all, alphabet)
    product = intersection(accept_all, comp)
    assert is_empty(product)


def test_self_intersection_not_empty():
    """L(A) ∩ L(A) ≠ ∅ when L(A) is non-empty."""
    from mpdeclare.sfa.encode import encode_response
    alphabet = ["A", "B"]
    sfa = encode_response("A", "B", [], phi_a=None, phi_tau=None)
    product = intersection(sfa, sfa)
    assert not is_empty(product)


def test_response_encodes_correctly():
    """Response(A→B) accepts 'AB' and rejects 'A' alone."""
    from mpdeclare.sfa.encode import encode_response
    sfa = encode_response("A", "B", [], phi_a=None, phi_tau=None)
    # 'AB': A occurs, then B follows — accepted
    assert sfa.accepts([("A", {}), ("B", {})])
    # 'A' alone: A occurs but B never follows — rejected
    assert not sfa.accepts([("A", {})])
    # empty trace: no A, so vacuously satisfied — accepted
    assert sfa.accepts([])


def test_chain_response_rejects_non_immediate():
    """ChainResponse(A→B) requires B to be the *immediately* next event after A."""
    from mpdeclare.sfa.encode import encode_chain_response
    sfa = encode_chain_response("A", "B", ["C"], phi_a=None, phi_tau=None)
    # ACB: A then C then B — chain violated (B not immediately after A)
    assert not sfa.accepts([("A", {}), ("C", {}), ("B", {})])
    # AB: immediately followed — accepted
    assert sfa.accepts([("A", {}), ("B", {})])


def test_minimise_preserves_language():
    """Minimised SFA accepts the same language."""
    from mpdeclare.sfa.encode import encode_response
    sfa = encode_response("A", "B", ["C"], phi_a=None, phi_tau=None)
    mini = minimise(sfa)
    traces = [
        [],
        [("A", {}), ("B", {})],
        [("A", {})],
        [("A", {}), ("C", {}), ("B", {})],
    ]
    for t in traces:
        assert sfa.accepts(t) == mini.accepts(t), f"mismatch on trace {t}"


def test_eq_literal_in_predicate():
    """EqLiteral-guarded predicate matches only events with that attribute value."""
    from mpdeclare.sfa.encode import encode_response
    phi_a = ConjPred.of(EqLiteral("role", "manager"))
    sfa = encode_response("A", "B", [], phi_a=phi_a, phi_tau=None)
    # A with role=manager activates, B follows → accepted
    assert sfa.accepts([("A", {"role": "manager"}), ("B", {})])
    # A with role=clerk does NOT activate → vacuously accepted (no obligation)
    assert sfa.accepts([("A", {"role": "clerk"})])
