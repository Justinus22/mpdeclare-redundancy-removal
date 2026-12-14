"""Canonical-minterm rewrite — a structural pass that collapses
parallel edges whose union is universal-on-activity.

## Why this exists

The naive product construction (:func:`mpdeclare.sfa.product.intersection`)
generates parallel outgoing edges from the same source state on the same
activity when both inputs carried independent ``EqLiteral`` /
``NotEqLiteral`` data guards on the same attribute — and
:func:`mpdeclare.sfa.product.minimise` cannot merge their target
states because the edge predicates are *structurally distinct*
(different ``EqLiteral`` vs ``NotEqLiteral`` literals) even when
the targets are behaviourally equivalent.

This pass detects two patterns and replaces them with a single
universal-on-activity edge:

1. **Strict Eq/NotEq complementary** (K=1): two parallel edges from
   `s` on activity `a`, one with `Eq(attr, v)`, the other with
   `NotEq(attr, v)`. Their union is ``act = a`` (universal on data).

2. **K-attribute Cartesian Eq/NotEq cover** (K≥1): exactly ``2**K``
   parallel edges from `s` on activity `a`, where the literals
   span a fixed set of K (attr, value) keys, each predicate is a
   ``ConjPred`` of K literals (one per key), and the 2^K
   combinations of (Eq, NotEq) per key all appear. Their union
   is again ``act = a``.

When a bucket matches and **all the matched edges go to the same
target state**, we can drop them and emit one universal-on-activity
edge. When the matched edges go to different target states, the
collapse would require also merging the targets — which is what
:func:`minimise` is supposed to do but can't because the edges
look distinct. So we apply the rewrite *before* :func:`minimise`,
and the rewrite is sound only when the targets agree (we check).

## Soundness

The collapse is sound at the predicate level because
``Eq(attr, v) ∨ NotEq(attr, v) = ⊤`` (with NaN excluded at literal
construction). Distributing over K attributes, the Cartesian
product of K such tautologies remains universal. Replacing 2^K
parallel edges going to the *same* target with one universal edge
does not change the language: any concrete symbol that hit any of
the 2^K edges hits the universal edge (and vice versa).

When parallel edges go to **different** targets, replacing them
with one universal edge would change the SFA (you'd need to merge
the targets, which is :func:`minimise`'s job). The rewrite only
fires in the "same target" case; the "different targets" case is
left for :func:`minimise` to handle on the resulting smaller SFA.
In practice, minimisation recovers efficiently once the obvious universal
collapses are gone.

## What is NOT in scope

- Multi-literal ``ConjPred`` mixing literal kinds beyond the plain
  ``EqLiteral`` / ``NotEqLiteral`` Cartesian cover.
- ``NotInLiteral`` set absorption.

These are deferred. Constraints producing them are held back by the
capability filter; canonical-minterm here only deals with the
guaranteed-closed case ``EqLiteral`` ∪ ``NotEqLiteral``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from mpdeclare.sfa.automaton import SFA, State
from mpdeclare.sfa.predicates import (
    ConjPred,
    EqLiteral,
    Literal,
    NotEqLiteral,
    Predicate,
)


# A canonical (attr, value) key with the *literal kind* attached so we
# can detect Eq/NotEq pairs covering the same key. The third tuple slot
# is one of "EQ" or "NEQ".
_LiteralKey = tuple[str, object, str]


def _literal_key(lit: Literal) -> _LiteralKey | None:
    """Return ``(attr, value, kind)`` for Eq/NotEq literals; ``None`` otherwise.

    The minterm rewrite only handles Eq/NotEq literals; ``NotInLiteral``
    returns None so the bucket is left alone.
    """
    if isinstance(lit, EqLiteral):
        return (lit.attr, lit.value, "EQ")
    if isinstance(lit, NotEqLiteral):
        return (lit.attr, lit.value, "NEQ")
    return None


def _conjpred_keys(data: ConjPred) -> frozenset[_LiteralKey] | None:
    """Return the canonical literal-key set of a ``ConjPred``,
    or ``None`` if the ConjPred contains anything we can't classify."""
    if not data.is_satisfiable():
        return None
    if data.is_universal():
        return frozenset()  # the universal predicate has no literals
    keys: set[_LiteralKey] = set()
    for lit in data.literals:
        k = _literal_key(lit)
        if k is None:
            return None
        keys.add(k)
    return frozenset(keys)


def _is_cartesian_universal(preds: Iterable[Predicate]) -> bool:
    """True iff ``preds`` is a K-attribute Cartesian Eq/NotEq cover.

    Exactly ``2**K`` predicates, all sharing K (attr, value) keys, with
    every (Eq, NotEq) combination present and no duplicates. Their
    disjunction is the universal-on-activity predicate.
    """
    pred_list = list(preds)
    if len(pred_list) < 2:
        return False
    activity = pred_list[0].activity
    if any(p.activity != activity for p in pred_list):
        return False
    # Decode each predicate's literal-key set.
    key_sets: list[frozenset[_LiteralKey]] = []
    for p in pred_list:
        ks = _conjpred_keys(p.data)
        if ks is None:
            return False
        key_sets.append(ks)
    # All predicates must have the same number of literals K and refer
    # to the same K (attr, value) base keys (ignoring orientation).
    base_keys: set[tuple[str, object]] = set()
    for ks in key_sets:
        for attr, val, _ in ks:
            base_keys.add((attr, val))
    K = len(base_keys)
    if K == 0:
        return False  # would be the universal case; caller handles it
    if 2**K != len(pred_list):
        return False
    if any(len(ks) != K for ks in key_sets):
        return False
    # The set of literal-key sets must contain all 2^K orientations.
    return len(set(key_sets)) == 2**K


@dataclass(frozen=True)
class CollapseStats:
    """Bookkeeping for canonical-minterm collapses applied to one SFA."""

    edges_in: int = 0
    edges_out: int = 0
    buckets_collapsed: int = 0
    buckets_inspected: int = 0
    buckets_partial: int = 0   # buckets where Espresso reduced but didn't fully collapse

    @property
    def edges_removed(self) -> int:
        return self.edges_in - self.edges_out


def _drop_one_literal_pair(
    sets: frozenset[frozenset[Literal]],
) -> frozenset[frozenset[Literal]] | None:
    """One round of Quine-McCluskey-style merging.

    Finds a pair (s1, s2) where s1 = base ∪ {Eq(a, v)} and
    s2 = base ∪ {NotEq(a, v)} for some attribute ``a`` and value ``v``.
    Replaces them with ``base`` (the literal pair covers all values on
    that attribute, so the conjunction reduces).

    Returns the updated set of literal-sets, or ``None`` if no such pair
    exists (= fixed point reached).
    """
    set_index = sets
    for s in sets:
        for lit in s:
            if isinstance(lit, EqLiteral):
                base = s - {lit}
                sibling = base | {NotEqLiteral(attr=lit.attr, value=lit.value)}
                if sibling in set_index and sibling != s:
                    return (set_index - {s, sibling}) | {base}
            elif isinstance(lit, NotEqLiteral):
                base = s - {lit}
                sibling = base | {EqLiteral(attr=lit.attr, value=lit.value)}
                if sibling in set_index and sibling != s:
                    return (set_index - {s, sibling}) | {base}
    return None


def _espresso_compact(preds: list[Predicate]) -> list[ConjPred] | None:
    """Quine-McCluskey-style minimisation of a parallel-edge bucket.

    Given parallel predicates with the same activity, all going to the
    same target state, find a smaller logically-equivalent disjunction
    by iteratively merging pairs that differ only in
    ``Eq(attr, v) ↔ NotEq(attr, v)`` on a single literal.

    The returned list is the minimised set of ``ConjPred`` values; each
    one becomes one edge. If a subset of predicates is fully universal-
    on-activity, returns ``[ConjPred.universal()]`` for that subset.

    Predicates containing ``NotInLiteral`` are not candidates for the
    simple Eq/NotEq merger; they are passed through unchanged.
    Compaction is attempted only on the Eq/NotEq subset; the
    pass-through predicates are joined into the returned list. This
    keeps the disjunction logically equivalent.

    Returns ``None`` if no compaction is possible (= the returned list
    would equal the input).
    """
    # Partition: predicates with only Eq/NotEq literals are candidates
    # for the iterative merge; others pass through unchanged.
    candidate_sets: set[frozenset[Literal]] = set()
    passthrough: list[ConjPred] = []
    for p in preds:
        cp = p.data
        if not cp.is_satisfiable():
            continue  # unsat predicates contribute nothing
        if all(isinstance(lit, (EqLiteral, NotEqLiteral)) for lit in cp.literals):
            candidate_sets.add(frozenset(cp.literals))
        else:
            passthrough.append(cp)

    if len(candidate_sets) < 2:
        # Nothing to compact among candidates; total output is unchanged.
        return None

    current = frozenset(candidate_sets)
    initial_size = len(current)
    while True:
        nxt = _drop_one_literal_pair(current)
        if nxt is None:
            break
        current = nxt

    if len(current) == initial_size and not any(
        not s for s in current  # the empty frozenset (= universal)
    ):
        # No reduction happened. Don't bother emitting a "compacted"
        # result that's the same as the input.
        return None

    # Reconstruct ConjPreds for the compacted candidates + pass-throughs.
    compacted = [
        ConjPred(literals=s, _unsat=False)
        for s in current
    ]
    return compacted + passthrough


def canonical_minterm_rewrite(sfa: SFA) -> tuple[SFA, CollapseStats]:
    """Apply the Cartesian Eq/NotEq universal collapse rule to ``sfa``.

    Returns a new SFA where any (source, activity) bucket that matches
    the Cartesian Eq/NotEq cover **and** whose edges all go to the same
    target state has been replaced by a single universal-on-activity
    edge. Otherwise the bucket is left unchanged.

    The new SFA's alphabet, initial state, and accepting set are the
    same as the input; only the edge multiset changes.

    Soundness: see module docstring. Sound for the guaranteed-closed
    Eq/NotEq case; falls through (no rewrite) on any other predicate
    shape.
    """
    out = SFA(alphabet=sfa.alphabet)
    out.set_initial(sfa.initial)
    for s in sfa.accepting:
        out.mark_accepting(s)

    edges_in = 0
    edges_out = 0
    buckets_inspected = 0
    buckets_collapsed = 0
    buckets_partial = 0

    for s in sfa.states:
        # Group outgoing edges by (activity, target). If a bucket has
        # multiple edges going to the same target on the same activity,
        # they're already combinable structurally; we still want the
        # Cartesian-cover detection to fire across the whole activity
        # bucket regardless of target.
        # First: group by activity.
        by_activity: dict[str, list] = defaultdict(list)
        for e in sfa.edges_from(s):
            edges_in += 1
            by_activity[e.predicate.activity].append(e)

        for activity, edges in by_activity.items():
            # Single-edge buckets: nothing to collapse, copy through.
            if len(edges) == 1:
                e = edges[0]
                out.add_edge(s, e.predicate, e.target)
                edges_out += 1
                continue

            buckets_inspected += 1

            # Group edges by target state. Edges going to the same
            # target with different predicates can be fused regardless
            # of the predicate shape (their union is still satisfiable
            # by anything matching either side); we don't need the full
            # Cartesian shape for that.
            by_target: dict[State, list] = defaultdict(list)
            for e in edges:
                by_target[e.target].append(e)

            # If ALL parallel edges go to the same target AND they form
            # a Cartesian Eq/NotEq cover, replace with one universal
            # edge to that target. This is the main collapse.
            if len(by_target) == 1:
                only_target = next(iter(by_target))
                preds = [e.predicate for e in edges]
                if _is_cartesian_universal(preds):
                    out.add_edge(
                        s,
                        Predicate(activity, ConjPred.universal()),
                        only_target,
                    )
                    edges_out += 1
                    buckets_collapsed += 1
                    continue
                # Same target, not a clean Cartesian cover: try the
                # Espresso/Quine-McCluskey iterative merge to compact
                # the disjunction. Catches partial covers (e.g. half
                # the Cartesian space) that the full-cover check misses.
                compacted = _espresso_compact(preds)
                if compacted is not None:
                    for cp in compacted:
                        out.add_edge(
                            s,
                            Predicate(activity, cp),
                            only_target,
                        )
                        edges_out += 1
                    if any(cp.is_universal() for cp in compacted):
                        buckets_collapsed += 1
                    else:
                        buckets_partial += 1
                    continue
                # No compaction possible: pass through.
                for e in edges:
                    out.add_edge(s, e.predicate, e.target)
                    edges_out += 1
                continue

            # Multiple targets in this activity bucket: leave
            # untouched. Collapsing would require also merging the
            # targets, which is :func:`minimise`'s job.
            for e in edges:
                out.add_edge(s, e.predicate, e.target)
                edges_out += 1

    stats = CollapseStats(
        edges_in=edges_in,
        edges_out=edges_out,
        buckets_collapsed=buckets_collapsed,
        buckets_inspected=buckets_inspected,
        buckets_partial=buckets_partial,
    )
    return out, stats


__all__ = [
    "CollapseStats",
    "canonical_minterm_rewrite",
]
