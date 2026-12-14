"""Oracle-free edge-case tests for the predicate algebra.

GROUND TRUTH for this file is NOT any automaton or ``is_subset_on_the_fly``.
It is one of:

* Hand-computed set semantics of a literal / conjunction over concrete
  assignments. Each literal has an ``evaluate(assignment)`` method whose
  Boolean truth on a specific dict we determine by hand from the literal's
  definition (EqLiteral: present-and-equal; NotEqLiteral/NotInLiteral: total
  complement — present-and-unequal OR absent).
* The DOCUMENTED normalisation contract in ``predicates.py`` (UNSAT corners,
  NaN rejection, empty-NotIn rejection), which is a spec independent of any
  SFA.
* The DOCUMENTED ``Predicate.negation`` disjoint-partition contract and its
  stated missing-attribute caveat (pinned so a future change is caught).

We deliberately avoid using ``ConjPred.is_subset`` / ``Predicate.is_subset``
to *derive* an expected result where a hand-computed evaluation is available;
where we do test ``is_subset``/``implies`` we assert the DOCUMENTED soundness
property (on same-attr literal pairs) whose truth we fix by hand.
"""

from __future__ import annotations

import pytest

from mpdeclare.sfa.predicates import (
    UNSAT,
    ConjPred,
    EqLiteral,
    NotEqLiteral,
    NotInLiteral,
    Predicate,
)


# ---------------------------------------------------------------------------
# Literal.evaluate — hand-computed truth on concrete assignments
# ---------------------------------------------------------------------------


def test_eq_literal_present_equal_and_absent():
    """EqLiteral(x,v): True iff x present and == v; False on absent/None.

    Hand truth: EqLiteral is the categorical equality. A missing key or a
    None value does NOT satisfy it.
    """
    lit = EqLiteral("x", "v")
    assert lit.evaluate({"x": "v"}) is True
    assert lit.evaluate({"x": "w"}) is False
    assert lit.evaluate({}) is False  # absent → not satisfied
    assert lit.evaluate({"x": None}) is False  # None → not satisfied


def test_noteq_literal_is_total_complement_of_eq():
    """NotEqLiteral(x,v): True on present!=v AND on absent/None (total complement).

    Hand truth (DOCUMENTED asymmetry): ``¬(x=v)`` over the closed value
    domain covers every value other than v, INCLUDING "no value". So
    NotEq evaluates True on a missing attribute — the opposite of EqLiteral.
    """
    lit = NotEqLiteral("x", "v")
    assert lit.evaluate({"x": "w"}) is True
    assert lit.evaluate({"x": "v"}) is False
    assert lit.evaluate({}) is True  # absent → vacuously satisfied
    assert lit.evaluate({"x": None}) is True  # None treated as absent


def test_notin_literal_is_total_complement():
    """NotInLiteral(x,{a,b}): True on present value∉set AND on absent/None.

    Hand truth: NotIn is a conjunction of NotEq's, so it inherits the total
    complement — a missing attribute satisfies it.
    """
    lit = NotInLiteral("x", frozenset({"a", "b"}))
    assert lit.evaluate({"x": "c"}) is True
    assert lit.evaluate({"x": "a"}) is False
    assert lit.evaluate({"x": "b"}) is False
    assert lit.evaluate({}) is True  # absent → vacuously satisfied


# ---------------------------------------------------------------------------
# ConjPred normalisation / UNSAT corners — documented contract
# ---------------------------------------------------------------------------


def test_two_eq_different_values_unsat():
    """EqLiteral(x,1) ∧ EqLiteral(x,2) → UNSAT (documented).

    Hand truth: no assignment can have x==1 and x==2 simultaneously.
    """
    c = ConjPred.of(EqLiteral("x", 1), EqLiteral("x", 2))
    assert c is UNSAT
    assert not c.is_satisfiable()
    assert c.evaluate({"x": 1}) is False


def test_two_eq_same_value_collapses():
    """EqLiteral(x,1) ∧ EqLiteral(x,1) collapses to a single satisfiable atom."""
    c = ConjPred.of(EqLiteral("x", 1), EqLiteral("x", 1))
    assert c.is_satisfiable()
    assert c.evaluate({"x": 1}) is True
    assert c.evaluate({"x": 2}) is False


def test_noteq_plus_noteq_merges_to_notin():
    """NotEq(x,1) ∧ NotEq(x,2) = NotIn(x,{1,2}) (documented merge).

    Hand truth: must exclude BOTH 1 and 2; admits 3 and absent.
    """
    c = ConjPred.of(NotEqLiteral("x", 1), NotEqLiteral("x", 2))
    assert c.is_satisfiable()
    assert c.evaluate({"x": 3}) is True
    assert c.evaluate({"x": 1}) is False
    assert c.evaluate({"x": 2}) is False
    assert c.evaluate({}) is True  # total-complement: absent satisfies
    # The canonical form is a single NotInLiteral of {1,2}.
    lits = list(c.literals)
    assert len(lits) == 1
    assert isinstance(lits[0], NotInLiteral)
    assert lits[0].values == frozenset({1, 2})


def test_eq_plus_noteq_same_value_unsat():
    """EqLiteral(x,1) ∧ NotEq(x,1) → UNSAT (can't be ==1 and !=1)."""
    c = ConjPred.of(EqLiteral("x", 1), NotEqLiteral("x", 1))
    assert c is UNSAT


def test_eq_plus_noteq_different_value_keeps_eq():
    """EqLiteral(x,1) ∧ NotEq(x,2): eq subsumes the exclusion → x==1.

    Hand truth: x==1 already excludes 2, so the result is just x==1.
    """
    c = ConjPred.of(EqLiteral("x", 1), NotEqLiteral("x", 2))
    assert c.is_satisfiable()
    assert c.evaluate({"x": 1}) is True
    assert c.evaluate({"x": 3}) is False  # must be == 1


def test_universal_conjpred():
    """The empty ConjPred is universal: true on every assignment incl. empty."""
    c = ConjPred.universal()
    assert c.is_universal()
    assert c.evaluate({}) is True
    assert c.evaluate({"anything": 123}) is True


# ---------------------------------------------------------------------------
# NaN rejection + empty-NotIn rejection at construction (documented)
# ---------------------------------------------------------------------------


def test_eq_literal_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        EqLiteral("x", float("nan"))


def test_notin_literal_rejects_nan_member():
    with pytest.raises(ValueError, match="NaN"):
        NotInLiteral("x", frozenset({1.0, float("nan")}))


def test_notin_literal_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        NotInLiteral("x", frozenset())


# ---------------------------------------------------------------------------
# Predicate.conjunction — activity short-circuit
# ---------------------------------------------------------------------------


def test_predicate_conjunction_different_activity_is_none():
    """Predicate.conjunction of different activities is None (short-circuit).

    Hand truth: no concrete symbol has two different activity labels at once.
    """
    p = Predicate.of("A", EqLiteral("x", 1))
    q = Predicate.of("B", EqLiteral("x", 1))
    assert p.conjunction(q) is None


def test_predicate_conjunction_same_activity_unsat_data_is_none():
    """Same activity but data UNSAT → None."""
    p = Predicate.of("A", EqLiteral("x", 1))
    q = Predicate.of("A", EqLiteral("x", 2))
    assert p.conjunction(q) is None


def test_predicate_conjunction_same_activity_sat():
    """Same activity, compatible data → merged predicate fires on the common symbol."""
    p = Predicate.of("A", NotEqLiteral("x", 5))
    q = Predicate.of("A", NotEqLiteral("x", 7))
    r = p.conjunction(q)
    assert r is not None
    assert r.has_letter(("A", {"x": 3})) is True
    assert r.has_letter(("A", {"x": 5})) is False
    assert r.has_letter(("B", {"x": 3})) is False  # wrong activity


# ---------------------------------------------------------------------------
# is_subset / implies — DOCUMENTED soundness on same-attr literal pairs
# ---------------------------------------------------------------------------


def test_implies_different_attr_is_false():
    """implies returns False (not raises) when attributes differ."""
    assert EqLiteral("x", 1).implies(EqLiteral("y", 1)) is False


def test_implies_eq_noteq_and_notin():
    """EqLit(v) implies NotEq(w)/NotIn(S) iff v≠w / v∉S (hand truth)."""
    assert EqLiteral("x", 1).implies(NotEqLiteral("x", 2)) is True
    assert EqLiteral("x", 1).implies(NotEqLiteral("x", 1)) is False
    assert EqLiteral("x", 1).implies(NotInLiteral("x", frozenset({2, 3}))) is True
    assert EqLiteral("x", 1).implies(NotInLiteral("x", frozenset({1, 3}))) is False


def test_conjpred_is_subset_sound_direction():
    """ConjPred(x==1) ⊨ ConjPred(x!=2); hand truth: {x:1} ⊆ {x≠2}.

    We fix the truth by hand (any assignment with x==1 has x!=2), not by
    comparing automaton languages.
    """
    narrow = ConjPred.of(EqLiteral("x", 1))
    wider = ConjPred.of(NotEqLiteral("x", 2))
    assert narrow.is_subset(wider) is True
    # Reverse is not sound: x!=2 admits x==5 which is not x==1.
    assert wider.is_subset(narrow) is False


def test_unsat_is_subset_of_everything():
    """UNSAT ⊨ anything (false implies anything); nothing ⊨ UNSAT except UNSAT."""
    assert UNSAT.is_subset(ConjPred.of(EqLiteral("x", 1))) is True
    assert ConjPred.of(EqLiteral("x", 1)).is_subset(UNSAT) is False


# ---------------------------------------------------------------------------
# Predicate.negation — DOCUMENTED disjoint-partition contract on
# well-populated symbols, plus the pinned missing-attribute caveat.
# ---------------------------------------------------------------------------


def _fires_any(preds: list[Predicate], symbol) -> bool:
    return any(p.has_letter(symbol) for p in preds)


def _count_firing(preds: list[Predicate], symbol) -> int:
    return sum(1 for p in preds if p.has_letter(symbol))


def test_negation_totality_and_disjointness_populated_single_eq():
    """¬(A ∧ x=v) over {A,B}: partitions every WELL-POPULATED symbol.

    Hand truth: the negation disjuncts' union must equal the complement of
    (act=A ∧ x=v) and be pairwise disjoint. On symbols that carry x, exactly:
      - ("A",{x:v})  → original fires, negation fires on 0 (NOT in ¬p)
      - ("A",{x:w})  → negation fires on exactly 1
      - ("B",{x:v})  → negation fires on exactly 1 (different activity branch)
    """
    p = Predicate.of("A", EqLiteral("x", "v"))
    neg = p.negation(["A", "B"])
    # Original symbol: NOT in the negation (0 disjuncts fire).
    assert _count_firing(neg, ("A", {"x": "v"})) == 0
    # Populated symbols NOT matching the original: exactly one disjunct.
    assert _count_firing(neg, ("A", {"x": "w"})) == 1
    assert _count_firing(neg, ("B", {"x": "v"})) == 1
    assert _count_firing(neg, ("B", {"x": "w"})) == 1


def test_negation_multi_literal_first_failing_atom_disjoint():
    """¬(A ∧ x=1 ∧ y=2): first-failing-atom decomposition is a disjoint cover.

    Hand truth over well-populated {x,y} symbols. The original fires only on
    (x=1,y=2). Every other populated A-symbol is in exactly ONE negation
    disjunct; (x=1,y=2) is in zero.
    """
    p = Predicate.of("A", EqLiteral("x", 1), EqLiteral("y", 2))
    neg = p.negation(["A"])
    # Enumerate the 2x2 populated grid over {1,0}x{2,0}.
    assert _count_firing(neg, ("A", {"x": 1, "y": 2})) == 0  # the original
    assert _count_firing(neg, ("A", {"x": 0, "y": 2})) == 1  # fails first atom
    assert _count_firing(neg, ("A", {"x": 1, "y": 0})) == 1  # fails second atom
    assert _count_firing(neg, ("A", {"x": 0, "y": 0})) == 1  # fails both → first wins


def test_negation_notin_one_branch_per_value():
    """¬(A ∧ x∉{1,2}) = (x=1) ∨ (x=2): one disjoint branch per excluded value.

    Hand truth: the negation of "not in {1,2}" is "equal to 1 or equal to 2".
    """
    p = Predicate.of("A", NotInLiteral("x", frozenset({1, 2})))
    neg = p.negation(["A"])
    assert _count_firing(neg, ("A", {"x": 1})) == 1
    assert _count_firing(neg, ("A", {"x": 2})) == 1
    assert _count_firing(neg, ("A", {"x": 3})) == 0  # in ¬p? no: 3 satisfies x∉{1,2}


def test_negation_of_universal_predicate_empty_same_activity():
    """¬(A ∧ ⊤) over {A}: the same-activity contribution is empty.

    Hand truth: every A-symbol satisfies act=A∧⊤, so none are in the negation
    for activity A.
    """
    p = Predicate("A", ConjPred.universal())
    neg = p.negation(["A"])
    assert neg == []


def test_negation_missing_attribute_caveat_is_pinned():
    """PIN the DOCUMENTED missing-attribute caveat of Predicate.negation.

    The docstring states: on a synthetic symbol whose referenced attribute is
    ABSENT, the disjoint-partition contract's PRECONDITION is violated, and
    BOTH has_letter(p) and has_letter(¬p) return False for a positive
    EqLiteral guard (because EqLiteral.evaluate is False on missing).

    This is NOT asserting the behaviour is correct — it is pinning the
    documented behaviour so a future change to Predicate.negation (or the
    missing-attribute convention) is flagged by a failing test and reviewed.

    Hand truth for the guard EqLiteral("x","v") on symbol ("A", {}):
      - p = (act=A ∧ x=v): has_letter False (x absent ⟹ EqLiteral False).
      - ¬p same-activity branch = (act=A ∧ x≠v): x absent ⟹ NotEqLiteral True,
        so ¬p DOES fire here. So for a positive Eq guard the hole does NOT
        appear (NotEq is the total complement). The caveat BITES only when
        the positive literal is the one evaluated on the absent attr.
    """
    p = Predicate.of("A", EqLiteral("x", "v"))
    sym_absent = ("A", {})
    # Positive predicate does not fire (x absent).
    assert p.has_letter(sym_absent) is False
    # The negation (NotEq-based) DOES fire on the absent attr — total complement.
    neg = p.negation(["A"])
    assert _fires_any(neg, sym_absent) is True
    # Now the dual direction: a predicate whose literal is NotEq. Its negation
    # is an EqLiteral, which is False on absent → here the hole genuinely
    # appears: neither p nor ¬p fires on the absent symbol.
    q = Predicate.of("A", NotEqLiteral("x", "v"))
    assert q.has_letter(sym_absent) is True  # NotEq True on absent
    negq = q.negation(["A"])
    # ¬q = EqLiteral(x,v) which is False on absent → the documented hole.
    assert _fires_any(negq, sym_absent) is False
