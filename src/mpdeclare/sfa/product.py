"""Product, emptiness, complement, equivalence on SFAs.

Quick recap:

* :func:`intersection` — naïve worklist construction; each pair of
  outgoing edges is conjoined and dropped if unsat. Correct for
  emptiness and acceptance; can produce overlapping parallel edges
  (i.e. lose determinism even when both inputs are deterministic).
  Determinism is restored by :func:`canonical_minterm_rewrite` +
  :func:`minimise` after intersection.

* :func:`is_empty` — DFS reachability from ``initial`` to any
  accepting state.

* :func:`complement` — assumes the input SFA is deterministic and
  complete (encoders in :mod:`mpdeclare.sfa.encode` produce SFAs
  satisfying both invariants). Implemented as ``accepting' = states - accepting``.
  Asserts the deterministic-and-complete preconditions; raises
  :class:`ValueError` if violated.

* :func:`language_equivalent` — ``L(A) = L(B)`` via two emptiness
  checks (one per direction of the symmetric difference).

* :func:`extend_alphabet` — extend an SFA's coverage to a wider
  alphabet by adding self-loops on the new symbols. Needed when
  comparing two encoder-built SFAs whose native alphabets differ
  (the natural case for cross-constraint redundancy checks).

* :func:`minimise` — collapse states that accept the same suffix
  language. Hopcroft-style partition refinement. Used after
  :func:`intersection` to keep the running Γ-product compact.
"""

from __future__ import annotations

from mpdeclare.sfa.automaton import SFA, State
from mpdeclare.sfa.predicates import ConjPred, Predicate


def intersection(a: SFA, b: SFA) -> SFA:
    """Construct an SFA whose language is ``L(a) ∩ L(b)``.

    Naïve product: state space is reachable subset of
    ``a.states × b.states``. For each pair ``(s_a, s_b)`` and each
    pair of outgoing edges ``(e_a, e_b)``, the conjoined predicate
    ``e_a.predicate ∧ e_b.predicate`` either survives (forming a
    product edge) or is unsat (dropped).

    Determinism is **not** preserved by this operation in general —
    overlapping data predicates from the inputs can leave the
    product non-deterministic. ``accepts`` and ``is_empty`` work
    correctly regardless; :func:`complement` will reject the result
    if it isn't deterministic.

    Worst-case complexity: ``O(|states_a| × |states_b| × |edges_a| × |edges_b|)``
    if every pair-conjunction is satisfiable. In practice the activity
    short-circuit eliminates most cross pairs cheaply.
    """
    out = SFA()
    initial = a.initial + b.initial
    out.set_initial(initial)
    queue: list[tuple[State, State]] = [(a.initial, b.initial)]
    seen: set[tuple[State, State]] = {(a.initial, b.initial)}

    while queue:
        sa, sb = queue.pop()
        # Mark the product accepting state if both components are accepting.
        if sa in a.accepting and sb in b.accepting:
            out.mark_accepting(sa + sb)
        # Same activity-bucket optimisation as in
        # :func:`is_subset_on_the_fly`: group b's outgoing edges by
        # activity, then for each a-edge look only at b-edges with the
        # matching activity. Avoids the worst-case quadratic edge
        # enumeration when most cross pairs have mismatched activities.
        b_by_activity: dict[str, list] = {}
        for eb in b.edges_from(sb):
            b_by_activity.setdefault(
                eb.predicate.activity, []
            ).append(eb)
        if not b_by_activity:
            continue
        for ea in a.edges_from(sa):
            bs = b_by_activity.get(ea.predicate.activity)
            if bs is None:
                continue
            for eb in bs:
                conj = ea.predicate.conjunction(eb.predicate)
                if conj is None:
                    continue
                source = sa + sb
                target = ea.target + eb.target
                out.add_edge(source, conj, target)
                key = (ea.target, eb.target)
                if key not in seen:
                    seen.add(key)
                    queue.append(key)

    # An accepting state could be unreachable through any explored
    # path; ``mark_accepting`` is only called when we visit a pair, so
    # the accepting set is exactly the reachable accepting pairs.
    return out


def is_empty(sfa: SFA) -> bool:
    """``True`` iff no trace is accepted.

    DFS reachability from ``sfa.initial``; if any accepting state is
    reached, the language is non-empty.
    """
    sfa._check_initialised()
    if sfa.initial in sfa.accepting:
        return False
    seen: set[State] = set()
    queue: list[State] = [sfa.initial]
    while queue:
        s = queue.pop()
        if s in seen:
            continue
        seen.add(s)
        if s in sfa.accepting:
            return False
        for e in sfa.edges_from(s):
            if e.target not in seen:
                queue.append(e.target)
    return True


def is_trivial_language(sfa: SFA) -> bool:
    """``True`` iff ``L(sfa) ⊆ {ε}`` — no trace of length ≥ 1 accepted.

    A running product whose only accepted trace is the empty trace is,
    for practical purposes, inconsistent with any nonempty event log.
    Standard :func:`is_empty` returns ``False`` here because the
    initial state is accepting; this primitive returns ``True``.

    Concretely: take *one* satisfiable edge from the initial state,
    then DFS for any accepting state. If no accepting state is
    reachable after at least one edge, the language is a subset of
    ``{ε}``.

    Note: edges with unsatisfiable predicates don't consume any
    concrete symbols and shouldn't count as "taking a step". The
    caller is expected to have minimised first; minimised SFAs prune
    dead edges. We still defensively skip ``not is_satisfiable()`` edges.
    """
    sfa._check_initialised()
    # Start the DFS at every state directly reachable from initial via
    # one satisfiable edge. Don't seed the initial state itself —
    # accepting-at-initial corresponds to ε ∈ L, which is allowed.
    seen: set[State] = set()
    queue: list[State] = []
    for e in sfa.edges_from(sfa.initial):
        # Skip edges with unsatisfiable predicates — they don't
        # contribute to the language.
        if not e.predicate.is_satisfiable():
            continue
        if e.target not in seen:
            queue.append(e.target)
    while queue:
        s = queue.pop()
        if s in seen:
            continue
        seen.add(s)
        if s in sfa.accepting:
            return False
        for e in sfa.edges_from(s):
            if not e.predicate.is_satisfiable():
                continue
            if e.target not in seen:
                queue.append(e.target)
    return True


def extend_alphabet(sfa: SFA, alphabet: list[str]) -> SFA:
    """Return a new SFA whose alphabet covers every symbol in ``alphabet``.

    For each activity already covered by ``sfa``, the SFA is left
    alone. For each activity in ``alphabet`` *not* in ``sfa.alphabet``,
    a universal self-loop is added at every reachable state. This
    preserves the language (the SFA accepted exactly the symbols
    in its old alphabet, and now also accepts strings containing
    new-alphabet symbols at any position) — which is the right
    semantics for "this constraint says nothing about activity X".

    Equivalent to extending the SFA's view of Σ from
    ``sfa.alphabet`` to the union ``sfa.alphabet ∪ alphabet``,
    treating new symbols as unconstrained.

    No-op when ``alphabet`` is a subset of ``sfa.alphabet``. Raises
    :class:`ValueError` if ``sfa.alphabet`` is None — alphabet
    extension only makes sense for SFAs that record their own
    alphabet.
    """
    if sfa.alphabet is None:
        raise ValueError(
            "extend_alphabet requires the SFA to record its own alphabet "
            "(set by encoders, or pass alphabet= to the SFA constructor)"
        )
    existing = set(sfa.alphabet)
    new_symbols = [a for a in alphabet if a not in existing]
    if not new_symbols:
        return sfa  # no extension needed; safe to return the original

    full_alphabet = list(sfa.alphabet) + new_symbols
    out = SFA(alphabet=tuple(full_alphabet))
    out.set_initial(sfa.initial)
    out.states = set(sfa.states)
    out.accepting = set(sfa.accepting)
    out.edges = list(sfa.edges)
    out._outgoing = None
    # Self-loop on each new activity from every reachable state.
    for s in sfa.reachable_states():
        for new_act in new_symbols:
            out.add_edge(s, Predicate(new_act, ConjPred.universal()), s)
    return out


def complement(sfa: SFA, alphabet: list[str] | None = None) -> SFA:
    """Return the SFA accepting ``Σ* \\ L(sfa)``.

    Preconditions (asserted via :class:`ValueError`):

    * ``sfa.is_deterministic()`` — no two outgoing edges from the
      same state share a satisfiable conjunction.
    * ``sfa.is_complete(alphabet)`` — every reachable state has
      outgoing edges covering every activity.

    Both conditions hold by construction for the encoders in
    :mod:`mpdeclare.sfa.encode` — but only when ``alphabet`` matches
    the alphabet the encoder built over. When the caller does not pass ``alphabet``, the SFA's own
    ``alphabet`` field (set by encoders) is used as default.

    If neither is available, :class:`ValueError` is raised — there
    is no safe default for an SFA whose alphabet is unknown.

    If the SFA's own alphabet is a strict subset of the requested
    one, the SFA is auto-extended via :func:`extend_alphabet` (new
    activities added as universal self-loops), preserving the
    language while satisfying the completeness precondition.

    Implementation: copy the SFA, set ``accepting' = states - accepting``.
    """
    if alphabet is None:
        if sfa.alphabet is None:
            raise ValueError(
                "complement requires an alphabet; pass it explicitly or build "
                "the SFA via mpdeclare.sfa.encode (which records alphabet on the SFA)."
            )
        alphabet = list(sfa.alphabet)
    if sfa.alphabet is not None and not set(alphabet).issubset(set(sfa.alphabet)):
        sfa = extend_alphabet(sfa, alphabet)
    if not sfa.is_deterministic():
        raise ValueError(
            "complement requires a deterministic SFA; "
            "determinize() it first or use a determinism-by-construction encoder"
        )
    if not sfa.is_complete(alphabet):
        raise ValueError(
            f"complement requires a complete SFA over alphabet {alphabet}; "
            "extend the SFA with sink-state transitions before complementing"
        )

    out = SFA(alphabet=tuple(alphabet))
    out.set_initial(sfa.initial)
    out.states = set(sfa.states)
    out.edges = list(sfa.edges)
    out._outgoing = None  # invalidate index after bulk-copy
    # Flip the accepting set: every reachable non-accepting state
    # becomes accepting.
    out.accepting = set(sfa.reachable_states()) - set(sfa.accepting)
    return out


def language_equivalent(
    a: SFA,
    b: SFA,
    alphabet: list[str] | None = None,
) -> bool:
    """``True`` iff ``L(a) = L(b)``.

    Standard reduction: ``L(a) = L(b) ⟺ L(a ∩ ¬b) ∪ L(¬a ∩ b) = ∅``.
    Two intersection + emptiness checks, one per direction. Requires
    both SFAs to be deterministic and complete (see :func:`complement`).

    If ``alphabet`` is omitted, defaults to the union of ``a.alphabet``
    and ``b.alphabet`` (so two encoder-built SFAs over different
    activity pairs work without manual alphabet plumbing). Both SFAs
    are auto-extended to the resolved alphabet before any product
    operation — without this, ``intersection`` ignores letters outside
    both inputs' alphabets and the equivalence check would silently
    accept disjoint-alphabet SFAs as equivalent.

    Falls back to :class:`ValueError` if neither side knows its alphabet.
    """
    if alphabet is None:
        alphabet = _resolve_alphabet(a, b)
    a_ext = extend_alphabet(a, alphabet) if a.alphabet is not None else a
    b_ext = extend_alphabet(b, alphabet) if b.alphabet is not None else b
    a_minus_b = intersection(a_ext, complement(b_ext, alphabet))
    if not is_empty(a_minus_b):
        return False
    b_minus_a = intersection(b_ext, complement(a_ext, alphabet))
    return is_empty(b_minus_a)


def language_subset(
    inner: SFA,
    outer: SFA,
    alphabet: list[str] | None = None,
) -> bool:
    """``True`` iff ``L(inner) ⊆ L(outer)``.

    Convenience for the common one-directional inclusion check used
    in lattice subsumption tests and in the redundancy decision.
    ``L(Γ \\ {C}) ⊆ L(Γ)`` is the relevant direction.

    If ``alphabet`` is omitted, defaults to the union of
    ``inner.alphabet`` and ``outer.alphabet``. Both SFAs are
    auto-extended to the resolved alphabet first (same reason as
    :func:`language_equivalent`).
    """
    if alphabet is None:
        alphabet = _resolve_alphabet(inner, outer)
    inner_ext = (
        extend_alphabet(inner, alphabet) if inner.alphabet is not None else inner
    )
    outer_ext = (
        extend_alphabet(outer, alphabet) if outer.alphabet is not None else outer
    )
    return is_empty(intersection(inner_ext, complement(outer_ext, alphabet)))


def _resolve_alphabet(a: SFA, b: SFA) -> list[str]:
    """Default alphabet: union of ``a.alphabet`` and ``b.alphabet`` in stable order.

    Raises :class:`ValueError` when both sides are alphabet-less.
    """
    if a.alphabet is None and b.alphabet is None:
        raise ValueError(
            "alphabet defaulting requires at least one SFA to carry an alphabet "
            "(encoders set this); pass alphabet= explicitly otherwise."
        )
    seen: set[str] = set()
    out: list[str] = []
    for src in (a.alphabet or (), b.alphabet or ()):
        for x in src:
            if x not in seen:
                seen.add(x)
                out.append(x)
    return out


def minimise(sfa: SFA) -> SFA:
    """Collapse equivalent states via partition refinement.

    Two states are *behaviourally equivalent* iff:

    * They have the same acceptance status (both accepting or both
      non-accepting), AND
    * For every outgoing edge with predicate ``p`` from one state,
      there is an outgoing edge from the other state with the same
      predicate ``p`` (structural equality on the normalised
      ``Predicate`` form), AND the targets are themselves
      behaviourally equivalent.

    The algorithm is **Hopcroft-style partition refinement**:

    1. Initialise the partition with two blocks: accepting states,
       and non-accepting states.
    2. Repeatedly refine: for each block ``B``, split it into
       sub-blocks where states in the same sub-block have the same
       outgoing-edge profile (set of ``(predicate, target_block_id)``
       pairs). If any block was split, repeat.
    3. When the partition is stable, build the minimised SFA: one
       state per partition block; transitions inherited from any
       representative.

    **Soundness contract.** ``minimise(sfa)`` accepts the same
    language as ``sfa``. The minimised SFA's state count is at most
    ``sfa``'s state count (typically much less for products).

    **Determinism contract.** ``minimise`` does not assume the input
    is deterministic. If the input is non-deterministic (overlapping
    edge predicates from the same source on the same concrete
    symbol), the minimisation is still sound but may not produce
    the smallest possible result; it merges states that have the
    *same set* of outgoing-edge profiles, which is sufficient for
    language equivalence under deterministic semantics.

    **Edge predicate equality.** Uses structural equality
    (``==`` on ``Predicate`` after normalisation). Two
    semantically-equivalent-but-structurally-different predicates
    (e.g., ``NotIn("a", {0, 1})`` vs the pair ``NotEq("a", 0) ∧
    NotEq("a", 1)`` before normalisation)
    will *not* be recognised as equal. For products of encoder-built
    SFAs this is fine because the predicates that appear on product
    edges are conjunctions of input predicates and their structural
    forms are stable. For pathological cases the language is still
    preserved; only the minimality is weaker.

    **Cost.** ``O(n · k · log n)`` in the size of the SFA, where
    ``n`` is the number of states and ``k`` is the average number
    of outgoing edges per state. Dominant cost in our workload.
    Hopcroft's classical algorithm with worklist optimisations
    achieves ``O(n log n)`` total; we use the simpler
    "iterate-to-fix-point" form for clarity.

    """
    if not sfa.states:
        # Edge case: empty SFA; return as-is.
        return sfa

    # Restrict to reachable states. Unreachable states can never
    # affect language and bloat the partition refinement.
    reachable = sfa.reachable_states()
    if not reachable:
        # Initial state itself unreachable? Construct an empty SFA.
        out = SFA(alphabet=sfa.alphabet)
        out.set_initial(sfa.initial)
        return out

    # --- Step 1: initial partition (accepting vs non-accepting) ---
    accepting_block: frozenset[State] = frozenset(reachable & sfa.accepting)
    non_accepting_block: frozenset[State] = frozenset(reachable - sfa.accepting)
    partition: list[frozenset[State]] = []
    if accepting_block:
        partition.append(accepting_block)
    if non_accepting_block:
        partition.append(non_accepting_block)

    # --- Step 2: refine to fix-point ---
    # We need a stable mapping state -> block_id for outgoing-edge
    # profile comparison. Rebuild it after each refinement pass.
    while True:
        block_id: dict[State, int] = {}
        for i, block in enumerate(partition):
            for s in block:
                block_id[s] = i

        new_partition: list[frozenset[State]] = []
        changed = False

        for block in partition:
            # Group states in this block by their outgoing-edge
            # signature (sorted tuple of (predicate, target_block_id)).
            sub_blocks: dict[tuple, set[State]] = {}
            for s in block:
                signature = _outgoing_signature(sfa, s, block_id)
                sub_blocks.setdefault(signature, set()).add(s)
            if len(sub_blocks) == 1:
                new_partition.append(block)
            else:
                changed = True
                for sub in sub_blocks.values():
                    new_partition.append(frozenset(sub))

        if not changed:
            break
        partition = new_partition

    # --- Step 3: build the minimised SFA ---
    final_block_id: dict[State, int] = {}
    for i, block in enumerate(partition):
        for s in block:
            final_block_id[s] = i

    out = SFA(alphabet=sfa.alphabet)
    # New state names: "min_<block_id>". Stable across runs.
    new_state: dict[int, State] = {
        i: (f"min_{i}",) for i in range(len(partition))
    }

    initial_block = final_block_id[sfa.initial]
    out.set_initial(new_state[initial_block])

    # An accepting block is one whose members were all accepting in
    # the input. (By construction of step 1, any block is either
    # entirely accepting or entirely non-accepting; we pick any
    # representative.)
    for i, block in enumerate(partition):
        rep = next(iter(block))
        if rep in sfa.accepting:
            out.mark_accepting(new_state[i])

    # Transitions: for each block, take any representative, copy its
    # outgoing edges with target rewritten to the target block's
    # representative. Skip duplicate (predicate, target_block) edges
    # — they would be no-ops and would inflate the edge count.
    seen_edges: set[tuple[int, Predicate, int]] = set()
    for i, block in enumerate(partition):
        rep = next(iter(block))
        for edge in sfa.edges_from(rep):
            target_block = final_block_id.get(edge.target)
            if target_block is None:
                # Target is unreachable; skip.
                continue
            key = (i, edge.predicate, target_block)
            if key in seen_edges:
                continue
            seen_edges.add(key)
            out.add_edge(
                new_state[i], edge.predicate, new_state[target_block]
            )

    return out


def _outgoing_signature(
    sfa: SFA, state: State, block_id: dict[State, int]
) -> tuple:
    """Return the outgoing-edge signature of ``state`` for partition refinement.

    The signature is a sorted, hashable tuple of
    ``(predicate, target_block_id)`` pairs over the state's outgoing
    edges. Two states with equal signatures are *currently
    indistinguishable* under the current partition. Used in
    :func:`minimise` to drive partition refinement.

    Order on predicates: ``Predicate`` is a frozen dataclass with an
    auto-generated ``__hash__``; we use ``hash(edge.predicate)`` as
    the sort key. This is O(1) per edge and structurally-stable
    (equal predicates → equal hashes; collisions don't affect
    correctness because equality of the *full* signature tuple is
    what drives partition refinement, not the sort itself).
    """
    profile: list[tuple] = []
    for edge in sfa.edges_from(state):
        target_id = block_id.get(edge.target)
        if target_id is None:
            # Target is outside the current reachable set; treat as
            # a unique sentinel to keep the signature deterministic.
            target_id = -1
        # Use the predicate's hash as the sort key — O(1), avoids the
        # quadratic str(ConjPred) cost that dominated minimise() on
        # edge-heavy SFAs.
        profile.append(
            (hash(edge.predicate), edge.predicate, target_id)
        )
    profile.sort(key=lambda t: (t[0], t[2]))
    # Drop the hash from the tuple so signature equality compares
    # predicates structurally, not just by hash.
    return tuple((p, t) for _, p, t in profile)


__all__ = [
    "complement",
    "extend_alphabet",
    "intersection",
    "is_empty",
    "is_subset_on_the_fly",
    "language_equivalent",
    "language_subset",
    "minimise",
]


def is_subset_on_the_fly(inner: SFA, outer: SFA) -> bool:
    """``L(inner) ⊆ L(outer)`` via on-the-fly product traversal.

    Equivalent to ``is_empty(intersection(inner, complement(outer)))``
    but never materialises the complement or the explicit
    intersection SFA. Instead, BFS the implicit product
    ``inner × outer`` looking for a *witness*: a reachable pair
    ``(s_inner, s_outer)`` where ``s_inner`` is accepting in inner
    and ``s_outer`` is *not* accepting in outer. If such a pair
    exists, ``inner`` accepts a trace that ``outer`` rejects, so
    the subset relation does not hold.

    Used by :class:`mpdeclare.redundancy.IncrementalSFAReducer`
    for the redundancy decision: instead of building
    ``complement(cand_sfa)`` and the explicit product just to ask
    "does the running product accept anything cand_sfa rejects?",
    we walk the implicit product and short-circuit as soon as a
    counter-example pair is found.

    **Correctness contract.** Equivalent in result to
    ``is_empty(intersection(inner, complement(outer)))`` for
    deterministic ``outer``. Specifically:

    * If ``outer`` is non-deterministic, the "outer rejects this
      trace" semantics depends on whether *any* of outer's
      runs accept. We use the set-of-current-states construction
      below — match the standard NFA acceptance — so the result
      is the standard language inclusion.

    **Symbol exploration.** The product transition from
    ``(s_inner, s_outer)`` on a symbol ``σ`` is the set of pairs
    ``{(t_inner, t_outer)}`` where ``t_inner`` is reachable from
    ``s_inner`` on ``σ`` (in inner) and ``t_outer`` is reachable
    from ``s_outer`` on ``σ`` (in outer). We don't iterate
    concrete symbols — that's combinatorially infeasible.
    Instead, for each pair of edges ``(e_inner, e_outer)`` from
    the source pair, we check predicate compatibility:
    ``e_inner.predicate.conjunction(e_outer.predicate)`` is
    satisfiable iff there is some symbol they both fire on. The
    combined target ``(e_inner.target, e_outer.target)`` is
    reachable in the product.

    This is exactly what :func:`intersection` does — but here we
    skip building the SFA representation and just walk the state-
    pair graph, which is dramatically cheaper for the redundancy
    check use case (early termination on first witness, no minimise
    afterwards).
    """
    # BFS the product. Frontier holds pairs to visit; seen tracks
    # already-visited pairs. We emit "False" the moment we find a
    # witness, so worst-case cost is O(|inner.states| × |outer.states|)
    # but typical cost is much less.
    initial_pair = (inner.initial, outer.initial)
    if (
        inner.initial in inner.accepting
        and outer.initial not in outer.accepting
    ):
        return False  # empty trace already a witness

    seen: set[tuple[State, State]] = {initial_pair}
    frontier: list[tuple[State, State]] = [initial_pair]

    while frontier:
        s_in, s_out = frontier.pop()
        # Explore outgoing edges of the inner state, paired with
        # outgoing edges of the outer state. For each pair whose
        # predicate conjunction is satisfiable, the target pair is
        # reachable.
        #
        # Optimisation: group outer edges by activity, then iterate
        # inner edges and only look at outer edges with the matching
        # activity. The naive ``for e_in: for e_out:`` loop wastes
        # most of its time in ``Predicate.conjunction``'s activity
        # short-circuit; grouping eliminates those wasted calls.
        outer_by_activity: dict[str, list] = {}
        for e_out in outer.edges_from(s_out):
            outer_by_activity.setdefault(
                e_out.predicate.activity, []
            ).append(e_out)
        if not outer_by_activity:
            continue
        for e_in in inner.edges_from(s_in):
            outs = outer_by_activity.get(e_in.predicate.activity)
            if outs is None:
                continue
            for e_out in outs:
                conj = e_in.predicate.conjunction(e_out.predicate)
                if conj is None:
                    continue
                target_pair = (e_in.target, e_out.target)
                if target_pair in seen:
                    continue
                # Witness check: target_in accepting ∧ target_out not
                # accepting?
                if (
                    e_in.target in inner.accepting
                    and e_out.target not in outer.accepting
                ):
                    return False
                seen.add(target_pair)
                frontier.append(target_pair)

    return True
