"""Oracle-free tests for the product/language operations.

GROUND TRUTH:

* For ``intersection`` / ``complement`` / ``minimise`` we verify behaviour via
  ``SFA.accepts`` on EXPLICIT concrete traces whose membership we determine by
  hand from the component languages — NEVER via ``language_equivalent`` /
  ``is_subset_on_the_fly`` (which would re-use the very algebra under test).
* For ``is_empty`` / ``is_trivial_language`` we build TINY SFAs by hand whose
  language we know by inspection (empty-language, {ε}-only, Σ*), independent of
  any encoder.
* ``complement``'s determinism/completeness preconditions are checked on
  hand-built non-deterministic / incomplete SFAs.
"""

from __future__ import annotations

import pytest

from mpdeclare.sfa import (
    SFA,
    ConjPred,
    EqLiteral,
    Predicate,
    complement,
    intersection,
    is_empty,
    is_trivial_language,
    minimise,
)
from mpdeclare.sfa.encode import (
    encode_existence_n1,
    encode_precedence,
    encode_response,
)

NO: dict = {}


# ---------------------------------------------------------------------------
# Tiny hand-built SFAs — ground truth by inspection
# ---------------------------------------------------------------------------


def _sigma_star(alphabet):
    """Σ*: one accepting state, universal self-loops. L = everything."""
    sfa = SFA(alphabet=tuple(alphabet))
    q0 = ("q0",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)
    for a in alphabet:
        sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)
    return sfa


def _empty_language(alphabet):
    """L = ∅: a single NON-accepting sink with self-loops."""
    sfa = SFA(alphabet=tuple(alphabet))
    q0 = ("q0",)
    sfa.set_initial(q0)  # not accepting
    for a in alphabet:
        sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)
    return sfa


def _epsilon_only(alphabet):
    """L = {ε}: initial accepting, but any symbol drops to a non-accepting sink."""
    sfa = SFA(alphabet=tuple(alphabet))
    q0, dead = ("q0",), ("dead",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)
    for a in alphabet:
        sfa.add_edge(q0, Predicate(a, ConjPred.universal()), dead)
        sfa.add_edge(dead, Predicate(a, ConjPred.universal()), dead)
    return sfa


def test_is_empty_on_hand_built():
    """is_empty: True for the ∅ SFA, False for Σ* and {ε}."""
    assert is_empty(_empty_language(["A", "B"]))
    assert not is_empty(_sigma_star(["A", "B"]))
    assert not is_empty(_epsilon_only(["A", "B"]))  # ε ∈ L ⟹ non-empty


def test_is_trivial_language_on_hand_built():
    """is_trivial_language: True iff L ⊆ {ε}.

    Hand truth: {ε}-only SFA → trivial (True); Σ* → not trivial (accepts 'A');
    ∅ → trivial (accepts nothing of length ≥ 1, and is_empty too).
    """
    assert is_trivial_language(_epsilon_only(["A", "B"]))
    assert not is_trivial_language(_sigma_star(["A", "B"]))
    assert is_trivial_language(_empty_language(["A", "B"]))


def test_epsilon_only_accepts_only_empty_trace():
    """Sanity on the hand-built {ε} SFA via accepts."""
    sfa = _epsilon_only(["A", "B"])
    assert sfa.accepts([])
    assert not sfa.accepts([("A", NO)])
    assert not sfa.accepts([("B", NO)])


# ---------------------------------------------------------------------------
# intersection — language = both, checked via accepts on explicit traces
# ---------------------------------------------------------------------------


def test_intersection_language_is_both():
    """L(Response(A→B) ∩ Precedence(A→B)) = traces satisfying BOTH.

    Hand truth per trace (A→B response: every A eventually has a later B;
    A→B precedence: every B has an earlier A):
      - [A,B]: response ok (B after A), precedence ok (A before B) → ACCEPT.
      - [A]:   response FAILS (A with no later B) → REJECT.
      - [B]:   precedence FAILS (B with no earlier A) → REJECT.
      - [B,A]: response ok (A… but A has no later B!) actually response needs a
               B after the A → the trailing A has no later B → REJECT.
      - []:    both vacuous → ACCEPT.
    """
    resp = encode_response("A", "B", [])
    prec = encode_precedence("A", "B", [])
    prod = intersection(resp, prec)
    assert prod.accepts([])
    assert prod.accepts([("A", NO), ("B", NO)])
    assert not prod.accepts([("A", NO)])  # response fails
    assert not prod.accepts([("B", NO)])  # precedence fails
    assert not prod.accepts([("B", NO), ("A", NO)])  # trailing A has no later B


def test_intersection_matches_component_conjunction_on_batch():
    """For a batch of explicit traces, product.accepts == (a.accepts ∧ b.accepts).

    Hand-independent cross-check: the product language is exactly the pointwise
    conjunction. We compute each side's accepts separately (each is the honest
    probe on its own SFA) and require the product to match their AND.
    """
    a = encode_response("A", "B", ["C"])
    b = encode_precedence("A", "B", ["C"])
    prod = intersection(a, b)
    traces = [
        [],
        [("A", NO), ("B", NO)],
        [("A", NO)],
        [("B", NO)],
        [("A", NO), ("C", NO), ("B", NO)],
        [("B", NO), ("A", NO)],
        [("C", NO)],
        [("A", NO), ("B", NO), ("A", NO), ("B", NO)],
    ]
    for t in traces:
        assert prod.accepts(t) == (a.accepts(t) and b.accepts(t)), t


# ---------------------------------------------------------------------------
# complement — round-trips via accepts on explicit traces
# ---------------------------------------------------------------------------


def test_complement_roundtrip_on_explicit_traces():
    """accepts(t) == not accepts_complement(t) for every t over the alphabet.

    Hand truth: complement flips acceptance of every trace. We probe both SFAs
    with accepts (the honest probe) on explicit traces — no equivalence check.
    """
    sfa = encode_response("A", "B", [])
    comp = complement(sfa, ["A", "B"])
    traces = [
        [],
        [("A", NO)],
        [("A", NO), ("B", NO)],
        [("B", NO)],
        [("A", NO), ("A", NO), ("B", NO)],
        [("B", NO), ("A", NO)],
    ]
    for t in traces:
        assert sfa.accepts(t) != comp.accepts(t), f"complement failed to flip {t}"


def test_complement_double_is_identity_on_traces():
    """¬¬L = L, probed via accepts on explicit traces."""
    sfa = encode_precedence("A", "B", [])
    dd = complement(complement(sfa, ["A", "B"]), ["A", "B"])
    for t in ([], [("A", NO), ("B", NO)], [("B", NO)], [("A", NO)]):
        assert sfa.accepts(t) == dd.accepts(t), t


def test_complement_rejects_nondeterministic():
    """complement raises on a non-deterministic SFA (documented precondition)."""
    sfa = SFA(alphabet=("A",))
    q0, q1, q2 = ("q0",), ("q1",), ("q2",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q1)
    # Two overlapping edges on activity A from q0 → non-deterministic.
    sfa.add_edge(q0, Predicate("A", ConjPred.universal()), q1)
    sfa.add_edge(q0, Predicate("A", ConjPred.universal()), q2)
    for s in (q1, q2):
        sfa.add_edge(s, Predicate("A", ConjPred.universal()), s)
    assert not sfa.is_deterministic()
    with pytest.raises(ValueError, match="deterministic"):
        complement(sfa, ["A"])


def test_complement_rejects_incomplete():
    """complement raises on an incomplete SFA (missing activity coverage)."""
    sfa = SFA(alphabet=("A", "B"))
    q0 = ("q0",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)
    # Only an A self-loop; activity B is uncovered at q0.
    sfa.add_edge(q0, Predicate("A", ConjPred.universal()), q0)
    assert not sfa.is_complete(["A", "B"])
    with pytest.raises(ValueError, match="complete"):
        complement(sfa, ["A", "B"])


def test_complement_requires_alphabet():
    """complement with no alphabet (and no SFA.alphabet) raises."""
    sfa = SFA()  # alphabet None
    q0 = ("q0",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)
    with pytest.raises(ValueError, match="alphabet"):
        complement(sfa)


# ---------------------------------------------------------------------------
# minimise — preserves accepts over a batch, does not increase state count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "enc", [encode_response, encode_precedence], ids=lambda f: f.__name__
)
def test_minimise_preserves_accepts_and_reduces_states(enc):
    """minimise keeps the language (accepts batch) and |states| does not grow."""
    sfa = enc("A", "B", ["C"])
    mini = minimise(sfa)
    traces = [
        [],
        [("A", NO), ("B", NO)],
        [("A", NO)],
        [("B", NO)],
        [("A", NO), ("C", NO), ("B", NO)],
        [("C", NO)],
        [("B", NO), ("A", NO)],
    ]
    for t in traces:
        assert sfa.accepts(t) == mini.accepts(t), t
    assert len(mini.states) <= len(sfa.states)


def test_minimise_collapses_redundant_states():
    """Σ* built with two equivalent accepting states collapses to fewer states.

    Hand truth: q0 and q1 are both accepting with identical universal
    self-loop-ish behaviour (both route all symbols to an accepting sink),
    so minimise should merge them; the language stays Σ*.
    """
    sfa = SFA(alphabet=("A",))
    q0, q1 = ("q0",), ("q1",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)
    sfa.mark_accepting(q1)
    # q0 -A-> q1 ; q1 -A-> q1 ; both accepting ⟹ language Σ* and q0≡q1.
    sfa.add_edge(q0, Predicate("A", ConjPred.universal()), q1)
    sfa.add_edge(q1, Predicate("A", ConjPred.universal()), q1)
    mini = minimise(sfa)
    assert len(mini.states) < len(sfa.states)
    # Language unchanged: accepts every A-string and ε.
    assert mini.accepts([])
    assert mini.accepts([("A", NO)])
    assert mini.accepts([("A", NO), ("A", NO)])


# ---------------------------------------------------------------------------
# extend_alphabet — preserves accepts on in-alphabet traces (product-side)
# ---------------------------------------------------------------------------


def test_extend_alphabet_preserves_language_and_requires_alphabet():
    from mpdeclare.sfa.product import extend_alphabet

    sfa = encode_existence_n1("X", ["Y"])
    ext = extend_alphabet(sfa, ["X", "Y", "Z"])
    for t in ([], [("X", NO)], [("Y", NO)], [("Y", NO), ("X", NO)]):
        assert sfa.accepts(t) == ext.accepts(t), t
    # Z is unconstrained: a trace with only Z's still lacks the X witness.
    assert not ext.accepts([("Z", NO)])
    # And X still satisfies after a Z.
    assert ext.accepts([("Z", NO), ("X", NO)])
    # No-alphabet SFA raises.
    bare = SFA()
    bare.set_initial(("q0",))
    with pytest.raises(ValueError, match="alphabet"):
        extend_alphabet(bare, ["A"])
