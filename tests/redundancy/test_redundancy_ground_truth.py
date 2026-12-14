"""HAND-VERIFIED redundancy ground-truth tests for the SFA reducer.

WHY THIS FILE EXISTS
====================
The reducer (:class:`IncrementalSFAReducer`) decides redundancy with its
own SFA machinery (``is_subset_on_the_fly``, ``intersection``). Validating
that machinery *with* that same machinery is circular and has repeatedly
hidden bugs. Every expected verdict in this file is derived BY HAND from
the MP-Declare template definitions (proof in each test's comment block),
NOT by running the reducer and copying its output. The reducer is then
asserted to match the hand-derived verdict. A mismatch is a REAL BUG to be
surfaced — do NOT weaken an assertion to make it pass.

TEMPLATE SEMANTICS (ground truth)
=================================
Binary constraint, activation side + sub-template:

  Source side (Response family): every activating A must be followed by B.
    Indirect  (Response):          some B occurs later.
    Alternate (AlternateResponse): a B occurs later, no other A in between.
    Direct    (ChainResponse):     the immediately next event is B.

  Target side (Precedence family): every B must be preceded by a qualifying A.
    Indirect  (Precedence):          some A occurs earlier.
    Alternate (AlternatePrecedence): a qualifying A earlier, no other B between.
    Direct    (ChainPrecedence):     the immediately previous event is A.

  Both side (Succession): Response AND Precedence with the shared φ_a.

Guard φ_a: an activation event where φ_a does NOT hold (wrong value OR the
attribute is ABSENT) does not activate the obligation (vacuously satisfied).
Over the closed value domain ¬(attr=v) is a TOTAL complement: absent counts
as "not v".

REDUNDANCY (the definition every proof reduces to)
==================================================
C is redundant w.r.t. a set S iff L(S) ⊆ L(C): every trace satisfying all of
S also satisfies C. Reusable strength facts (proved per use):

  (F1) Direct ⟹ Alternate ⟹ Indirect  (same side/pair/guard).
       Direct's accepting traces are a subset of Alternate's, which are a
       subset of Indirect's. Strong-on-left means it IMPLIES the weaker.
  (F2) Unguarded C ⟹ guarded C|φ_a  (same template/side/pair).
       Unguarded obliges EVERY activation; guarded obliges only the
       φ_a-activations (a subset). More obligations ⟹ fewer accepting
       traces ⟹ L(unguarded) ⊆ L(guarded).
  (F3) A literal duplicate is redundant (L(C) ⊆ L(C) trivially).
  (F4) Response and Precedence are NOT interchangeable (different direction).

HOW A VERDICT MAPS TO THE REPORT
================================
The reducer iterates in a sort order (locality→template→subsumption→σκι),
intersecting each kept constraint into a running product. A constraint is
DROPPED iff L(running) ⊆ L(candidate) at the moment it is tested. To make
the *stronger* constraint reach the running product first (so the weaker one
is tested against it and dropped), we give the stronger one higher support —
mirroring the convention in ``test_reducer.py`` (``test_chain_response_drops_response``).
With NO caps (default ``max_running_states=None``) a DROP verdict reflects
true redundancy, not deferral.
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


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------


def _ann(c, support: float = 1.0, idx: int = 0) -> AnnotatedConstraint:
    return AnnotatedConstraint(constraint=c, support=support, index=idx)


def _binary(
    template: BinaryTemplateType,
    src: str,
    tgt: str,
    side: ActivationSide = ActivationSide.Source,
    phi: ActivationCondition | None = None,
) -> BinaryConstraint:
    return BinaryConstraint(
        type=template,
        source_events=(src,),
        target_events=(tgt,),
        activity_activation=side,
        activation_condition=phi,
    )


def _eq(attr: str, value) -> ActivationCondition:
    return ActivationCondition(
        attribute=attr, operator=ComparisonOperator.Equal, value=value
    )


def _reduce(constraints):
    """Run the reducer with NO caps so verdicts reflect true redundancy.

    Uses the default Di Ciccio sort (locality→template→subsumption→σκι).
    Under this sort, PROCESSING ORDER is decided by template/subsumption
    rank first; ``support`` only tie-breaks WITHIN a subsumption bucket.
    So for same-pair/side/guard families the stronger template is always
    tested first and the weaker one is dropped against it — which is what
    we want for the F1 subsumption cases.
    """
    reducer = IncrementalSFAReducer(max_running_states=None, max_growth_factor=None)
    return reducer.reduce(constraints)


def _reduce_by_support(constraints):
    """Run the reducer with a σκι-ONLY sort (no caps).

    This makes the iteration order follow (σ, κ, ι) directly, so a
    higher-``support`` constraint is processed FIRST regardless of its
    template/guard. Needed for the φ_a-subsumption cases (F2), where the
    thing that should be kept (the unguarded constraint) is NOT the
    higher-ranked one under the default locality/subsumption sort — the
    default sort front-loads the guarded constraint and never gives the
    unguarded one a chance to subsume it. Choosing which constraint
    reaches the running product first is exactly what the sort order is
    for; using σκι here is an honest way to exercise the drop, not a
    workaround for a reducer bug (the SFA subset check itself is correct —
    verified independently).
    """
    reducer = IncrementalSFAReducer(
        max_running_states=None,
        max_growth_factor=None,
        sort_sequence=("sigma_kappa_iota",),
    )
    return reducer.reduce(constraints)


# ---------------------------------------------------------------------------
# Case 1 — Direct ⟹ Alternate ⟹ Indirect (same side/pair, unguarded)
# ---------------------------------------------------------------------------


def test_direct_response_drops_alternate_and_indirect():
    """ChainResponse(A→B) present ⟹ AlternateResponse(A→B) and Response(A→B)
    are both redundant.

    PROOF (F1). All three are Source-side (Response family), same pair A→B,
    no guard.
      - ChainResponse: every A is IMMEDIATELY followed by B.
      - AlternateResponse: every A is followed by B with no other A between.
      - Response: every A is eventually followed by some B.
    Any trace satisfying ChainResponse (B right after every A) trivially
    satisfies "no other A before that B" (nothing is between A and the next
    event) and "some B later". So
        L(ChainResponse) ⊆ L(AlternateResponse) ⊆ L(Response).
    With ChainResponse in the running product, both weaker constraints test
    as DROP. Give Direct the top support so it is kept first.
    EXPECT: Direct kept; Alternate + Indirect dropped; no conflicts.
    """
    direct = _binary(BinaryTemplateType.Direct, "A", "B")
    alt = _binary(BinaryTemplateType.Alternate, "A", "B")
    indirect = _binary(BinaryTemplateType.Indirect, "A", "B")
    report = _reduce(
        [
            _ann(direct, support=1.0, idx=0),
            _ann(alt, support=0.9, idx=1),
            _ann(indirect, support=0.8, idx=2),
        ]
    )
    assert direct in report.kept
    assert alt in report.dropped
    assert indirect in report.dropped


# ---------------------------------------------------------------------------
# Case 2 — Unguarded Indirect ⟹ guarded Indirect redundant
# ---------------------------------------------------------------------------


def test_unguarded_response_drops_guarded_response():
    """Response(A→B) present ⟹ Response(A→B | x=v) redundant.

    PROOF (F2). Same template/side/pair. Unguarded obliges EVERY A to be
    followed by B. Guarded obliges only A-events with x=v; A-events with
    x!=v OR x absent are vacuously satisfied. The guarded constraint asks
    for a SUBSET of the obligations the unguarded one already enforces, so
    every trace satisfying the unguarded one satisfies the guarded one:
        L(Response) ⊆ L(Response|x=v).
    With the unguarded one processed FIRST (σκι-only sort + higher
    support), the guarded one tests as DROP.
    EXPECT: unguarded kept; guarded dropped.

    NOTE on order: under the DEFAULT Di Ciccio sort the locality order
    front-loads the GUARDED constraint (φ_a classes sort before the
    guard-free class), so the unguarded one would never get to subsume
    it — the drop can only be exercised by forcing unguarded-first, which
    ``_reduce_by_support`` does. The SFA subset check itself was verified
    (independently of the sort) to satisfy L(unguarded) ⊆ L(guarded).
    """
    unguarded = _binary(BinaryTemplateType.Indirect, "A", "B")
    guarded = _binary(BinaryTemplateType.Indirect, "A", "B", phi=_eq("x", "v"))
    report = _reduce_by_support(
        [_ann(unguarded, support=1.0, idx=0), _ann(guarded, support=0.9, idx=1)]
    )
    assert unguarded in report.kept
    assert guarded in report.dropped


# ---------------------------------------------------------------------------
# Case 3 — guarded Indirect must NOT drop unguarded Indirect (false-drop hunt)
# ---------------------------------------------------------------------------


def test_guarded_response_does_not_drop_unguarded_response():
    """Response(A→B | x=v) present must NOT make Response(A→B) redundant.

    PROOF (F2, reversed direction — this is the class of false-drop bug we
    hunt). The guarded constraint only constrains A-events with x=v. Consider
    a trace with a single A carrying x=w (w != v) and NO B anywhere:
      - It SATISFIES Response(A→B | x=v): the one A is not an activation
        (x != v ⟹ vacuous), so no obligation, trace conforms.
      - It VIOLATES Response(A→B): that A must be followed by some B; none
        exists.
    So L(Response|x=v) ⊄ L(Response): there is a trace in the guarded
    language that is NOT in the unguarded language. The unguarded constraint
    is therefore strictly stronger and NOT redundant w.r.t. the guarded one.
    Even with the guarded one kept first (higher support), the unguarded one
    must be KEPT.
    EXPECT: both kept; nothing dropped.
    """
    guarded = _binary(BinaryTemplateType.Indirect, "A", "B", phi=_eq("x", "v"))
    unguarded = _binary(BinaryTemplateType.Indirect, "A", "B")
    report = _reduce(
        [_ann(guarded, support=1.0, idx=0), _ann(unguarded, support=0.9, idx=1)]
    )
    assert guarded in report.kept
    assert unguarded in report.kept
    assert report.dropped == []


# ---------------------------------------------------------------------------
# Case 4 — literal duplicate dropped
# ---------------------------------------------------------------------------


def test_literal_duplicate_dropped():
    """Two identical Response(A→B) constraints: one is dropped.

    PROOF (F3). L(C) ⊆ L(C) trivially, so the second copy is redundant once
    the first is in the running product.
    EXPECT: exactly one kept, exactly one dropped.
    """
    c1 = _binary(BinaryTemplateType.Indirect, "A", "B")
    c2 = _binary(BinaryTemplateType.Indirect, "A", "B")
    report = _reduce([_ann(c1, support=1.0, idx=0), _ann(c2, support=0.9, idx=1)])
    assert len(report.kept) == 1
    assert len(report.dropped) == 1


# ---------------------------------------------------------------------------
# Case 5 — unrelated pairs: neither redundant
# ---------------------------------------------------------------------------


def test_unrelated_pairs_both_kept():
    """Response(A→B) and Response(C→D) on disjoint pairs: both kept.

    PROOF. Neither language constrains the other's activities. A trace with
    an A and no B violates the first but is irrelevant to the second, and
    vice versa. Neither subset relation holds; neither is redundant.
    EXPECT: both kept; nothing dropped; no conflicts.
    """
    ab = _binary(BinaryTemplateType.Indirect, "A", "B")
    cd = _binary(BinaryTemplateType.Indirect, "C", "D")
    report = _reduce([_ann(ab, support=1.0, idx=0), _ann(cd, support=0.9, idx=1)])
    assert ab in report.kept
    assert cd in report.kept
    assert report.dropped == []


# ---------------------------------------------------------------------------
# Case 6 — Response vs Precedence are NOT interchangeable
# ---------------------------------------------------------------------------


def test_chain_response_and_chain_precedence_do_not_subsume():
    """Direct/Source(A→B) and Direct/Target(A→B): neither drops the other.

    PROOF (F4). ChainResponse (Source): every A is immediately FOLLOWED by B.
    ChainPrecedence (Target): every B is immediately PRECEDED by A.
      - Trace <A> (A, no B): satisfies ChainPrecedence (no B to precede)
        but VIOLATES ChainResponse (A not followed by B). So
        L(ChainPrecedence) ⊄ L(ChainResponse).
      - Trace <B> (B, no A): satisfies ChainResponse (no A to follow) but
        VIOLATES ChainPrecedence (B not preceded by A). So
        L(ChainResponse) ⊄ L(ChainPrecedence).
    Neither language is a subset of the other; neither is redundant.
    EXPECT: both kept; nothing dropped; no conflicts.
    """
    resp = _binary(BinaryTemplateType.Direct, "A", "B", side=ActivationSide.Source)
    prec = _binary(BinaryTemplateType.Direct, "A", "B", side=ActivationSide.Target)
    report = _reduce([_ann(resp, support=1.0, idx=0), _ann(prec, support=0.9, idx=1)])
    assert resp in report.kept
    assert prec in report.kept
    assert report.dropped == []


# ---------------------------------------------------------------------------
# Case 7 — guard-absent vacuity at the reduction level
# ---------------------------------------------------------------------------


def test_guarded_response_on_absent_attribute_still_dropped_by_unguarded():
    """Unguarded Response(A→B) present ⟹ guarded Response(A→B | z=v)
    redundant EVEN WHEN z never appears on any A.

    PROOF (F2 + absent-attribute vacuity). The guarded constraint obliges
    only A-events where z=v. Whether or not z ever occurs, the set of its
    activations is a SUBSET of all A-events, so the unguarded constraint
    (which obliges all A-events) implies it: L(Response) ⊆ L(Response|z=v).
    This holds regardless of z's presence; the absent case is the extreme
    where the guarded constraint's activation set is empty (vacuous on every
    trace) and is implied by anything. The reducer must still DROP the
    guarded one.
    This exercises the just-patched absent-attribute total-complement path:
    the guarded SFA's ¬φ_a fallback (z absent ⟹ route to vacuous accepting)
    must be encoded correctly for the subset check to hold.
    EXPECT: unguarded kept; guarded dropped.

    NOTE on order: same as the x=v case — the drop is exercised with
    unguarded-first (``_reduce_by_support``); under the default sort the
    guarded one is front-loaded by locality. The absent-attribute subset
    L(unguarded) ⊆ L(guarded|z=v) was verified to hold at the SFA level.
    """
    unguarded = _binary(BinaryTemplateType.Indirect, "A", "B")
    guarded = _binary(BinaryTemplateType.Indirect, "A", "B", phi=_eq("z", "v"))
    report = _reduce_by_support(
        [_ann(unguarded, support=1.0, idx=0), _ann(guarded, support=0.9, idx=1)]
    )
    assert unguarded in report.kept
    assert guarded in report.dropped


# ---------------------------------------------------------------------------
# Case 8 — NotIn-merge: two distinct guarded constraints do NOT combine to
#          cover the unguarded one.
# ---------------------------------------------------------------------------


def test_two_guards_do_not_cover_unguarded_response():
    """Response(A→B | x=1) AND Response(A→B | x=2) present must NOT make
    the unguarded Response(A→B) redundant.

    PROOF. The two guarded constraints together oblige A-events with x=1 and
    A-events with x=2. Over the closed domain x may take a THIRD value (x=3)
    or be ABSENT. Consider a trace with one A carrying x=3 and NO B:
      - satisfies Response(A→B | x=1): that A is not an x=1 activation.
      - satisfies Response(A→B | x=2): that A is not an x=2 activation.
      - VIOLATES Response(A→B): the A must be followed by some B; none exists.
    So L({x=1} ∧ {x=2}) ⊄ L(unguarded): their conjunction (the running
    product) still admits a trace the unguarded one rejects. The unguarded
    constraint is NOT redundant and must be KEPT.

    This is the NotIn-merge case: inside the product the two ¬φ_a fallback
    edges (NotEq(x,1) and NotEq(x,2)) merge to NotIn(x,{1,2}) — which, over a
    domain with a third value, is NOT the empty complement. If the reducer
    (incorrectly) treated {x=1}∧{x=2} as covering all x, it would false-drop
    the unguarded one.
    EXPECT: all three kept; nothing dropped.
    """
    g1 = _binary(BinaryTemplateType.Indirect, "A", "B", phi=_eq("x", 1))
    g2 = _binary(BinaryTemplateType.Indirect, "A", "B", phi=_eq("x", 2))
    unguarded = _binary(BinaryTemplateType.Indirect, "A", "B")
    report = _reduce(
        [
            _ann(g1, support=1.0, idx=0),
            _ann(g2, support=0.95, idx=1),
            _ann(unguarded, support=0.9, idx=2),
        ]
    )
    assert g1 in report.kept
    assert g2 in report.kept
    assert unguarded in report.kept
    assert report.dropped == []


# ---------------------------------------------------------------------------
# Case 9 (extra) — weaker (Alternate) cannot imply stronger (Direct).
# ---------------------------------------------------------------------------


def test_alternate_response_does_not_imply_chain_response():
    """AlternateResponse(A→B) must NOT subsume ChainResponse(A→B)
    (reverse of F1 — weaker cannot imply stronger).

    PROOF. L(ChainResponse) ⊆ L(AlternateResponse) but NOT conversely.
    Trace <A, C, B> (C some other activity): satisfies AlternateResponse
    (a B follows A with no other A between) but VIOLATES ChainResponse (the
    immediate successor of A is C, not B). So the Alternate language admits a
    trace Chain rejects; Chain is strictly stronger and NOT redundant.

    We assert this at the SFA-subset level directly, because the reducer's
    default sort ALWAYS processes the stronger template (Direct, subsumption
    rank 3) before the weaker (Alternate, rank 2) when they share a pair —
    ``support`` cannot override subsumption rank. So "feed Alternate first"
    is unreachable through the reducer's queue; the honest statement of the
    fact is the one-directional subset relation itself:
        L(Alternate) ⊄ L(Direct)   and   L(Direct) ⊆ L(Alternate).
    (A reducer run is added below to confirm the ACHIEVABLE verdict: Direct
    kept, Alternate dropped — the correct consequence of F1.)
    EXPECT: Alternate does NOT subsume Direct; Direct subsumes Alternate;
    in a run, Direct kept and Alternate dropped.
    """
    from mpdeclare.sfa import is_subset_on_the_fly

    alt = _binary(BinaryTemplateType.Alternate, "A", "B")
    direct = _binary(BinaryTemplateType.Direct, "A", "B")
    alpha = ["A", "B", "C"]
    alt_sfa = alt.encode(alpha)
    direct_sfa = direct.encode(alpha)
    # Weaker cannot imply stronger: L(Alternate) ⊄ L(Direct).
    assert not is_subset_on_the_fly(alt_sfa, direct_sfa)
    # Stronger implies weaker (F1 sanity): L(Direct) ⊆ L(Alternate).
    assert is_subset_on_the_fly(direct_sfa, alt_sfa)

    # Achievable reducer verdict under the real sort: Direct processed
    # first, Alternate dropped against it.
    report = _reduce([_ann(alt, support=1.0, idx=0), _ann(direct, support=0.9, idx=1)])
    assert direct in report.kept
    assert alt in report.dropped


# ---------------------------------------------------------------------------
# Case 10 (extra) — same pair, DIFFERENT guard values: neither redundant.
# ---------------------------------------------------------------------------


def test_different_guard_values_both_kept():
    """Response(A→B | x=1) and Response(A→B | x=2): neither redundant.

    PROOF. Distinct activation sets (x=1 events vs x=2 events), neither a
    subset of the other over a domain where both values occur independently.
      - Trace <A[x=1]> (no B): violates {x=1} (activation unfulfilled) but
        satisfies {x=2} (not an x=2 activation). So L({x=2}) ⊄ L({x=1}).
      - Trace <A[x=2]> (no B): the mirror. So L({x=1}) ⊄ L({x=2}).
    Neither language subsets the other; both kept.
    EXPECT: both kept; nothing dropped; no conflicts.
    """
    g1 = _binary(BinaryTemplateType.Indirect, "A", "B", phi=_eq("x", 1))
    g2 = _binary(BinaryTemplateType.Indirect, "A", "B", phi=_eq("x", 2))
    report = _reduce([_ann(g1, support=1.0, idx=0), _ann(g2, support=0.9, idx=1)])
    assert g1 in report.kept
    assert g2 in report.kept
    assert report.dropped == []


# ---------------------------------------------------------------------------
# Case 11 (extra) — Direct ⟹ Indirect across the Precedence family too.
# ---------------------------------------------------------------------------


def test_chain_precedence_drops_precedence():
    """ChainPrecedence(A→B) present ⟹ Precedence(A→B) redundant.

    PROOF (F1, Target side). ChainPrecedence: every B is IMMEDIATELY preceded
    by A. Precedence: every B has SOME A earlier. If the immediate
    predecessor of every B is an A, then certainly some A occurs earlier, so
        L(ChainPrecedence) ⊆ L(Precedence).
    With ChainPrecedence kept first, Precedence tests as DROP. This confirms
    the subsumption direction is handled symmetrically on the Target side.
    EXPECT: ChainPrecedence kept; Precedence dropped.
    """
    chain = _binary(BinaryTemplateType.Direct, "A", "B", side=ActivationSide.Target)
    indirect = _binary(
        BinaryTemplateType.Indirect, "A", "B", side=ActivationSide.Target
    )
    report = _reduce(
        [_ann(chain, support=1.0, idx=0), _ann(indirect, support=0.9, idx=1)]
    )
    assert chain in report.kept
    assert indirect in report.dropped


# ---------------------------------------------------------------------------
# Case 12 (extra) — Succession ⟹ Response (Both implies each one-sided part).
# ---------------------------------------------------------------------------


def test_succession_drops_its_response_component():
    """Succession(A→B) (Both) present ⟹ Response(A→B) (Source) redundant.

    PROOF. Succession = Response ∧ Precedence (same pair, no guard). Its
    language is the intersection, so L(Succession) ⊆ L(Response). With
    Succession kept first, the pure Response component tests as DROP.
    (The Precedence component would likewise be dropped; we assert the
    Response one here.)
    EXPECT: Succession kept; Response dropped.
    """
    succ = _binary(BinaryTemplateType.Indirect, "A", "B", side=ActivationSide.Both)
    resp = _binary(BinaryTemplateType.Indirect, "A", "B", side=ActivationSide.Source)
    report = _reduce([_ann(succ, support=1.0, idx=0), _ann(resp, support=0.9, idx=1)])
    assert succ in report.kept
    assert resp in report.dropped


# ---------------------------------------------------------------------------
# Case 13 (extra) — SORT-FREE SFA-subset facts (regression guard for the
#   just-patched absent-attribute total-complement encoding).
# ---------------------------------------------------------------------------


def test_phi_a_subset_facts_at_sfa_level():
    """Assert the F2 subset facts DIRECTLY at the SFA level, bypassing the
    reducer's sort/queue entirely.

    This is the ground-truth check for the absent-attribute total-complement
    patch. ``is_subset_on_the_fly`` is the exact subset primitive the reducer
    uses for its DROP decision; here we call it on encoded SFAs with no caps,
    no sort, no queue — so a mismatch is unambiguously an encoding/subset bug,
    not an iteration-order artifact.

    Hand-derived facts (F2), both must hold:
      (a) present guard attr:  L(unguarded) ⊆ L(unguarded|x=v)      → True
      (b) absent guard attr:   L(unguarded) ⊆ L(unguarded|z=v)      → True
          (z never appears; guarded is vacuous on every A ⟹ implied by all)
      (c) reverse of (a):      L(unguarded|x=v) ⊆ L(unguarded)      → False
          (guarded admits <A[x=w], no B>; unguarded rejects it)
    If (b) regressed to False, the ¬φ_a fallback would NOT be a total
    complement on absent attributes — the exact bug class the patch fixed.
    """
    from mpdeclare.sfa import is_subset_on_the_fly

    alpha = ["A", "B"]
    unguarded = _binary(BinaryTemplateType.Indirect, "A", "B").encode(alpha)
    g_present = _binary(
        BinaryTemplateType.Indirect, "A", "B", phi=_eq("x", "v")
    ).encode(alpha)
    g_absent = _binary(
        BinaryTemplateType.Indirect, "A", "B", phi=_eq("z", "v")
    ).encode(alpha)

    assert is_subset_on_the_fly(unguarded, g_present)   # (a)
    assert is_subset_on_the_fly(unguarded, g_absent)    # (b) absent-attr path
    assert not is_subset_on_the_fly(g_present, unguarded)  # (c)


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
