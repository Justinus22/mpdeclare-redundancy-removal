"""SFA data structure and traversal helpers.

The short version:

* :data:`State` is a typed ``tuple[Hashable, ...]`` — for primitive
  SFAs typically a single-element tuple ``("q0",)``; for product
  automata an n-tuple of component states.
* :class:`Edge` is frozen + hashable; pre-indexed by source state for
  O(1) outgoing-edge lookup via :meth:`SFA.edges_from`.
* :class:`SFA` uses LTLf-on-finite-traces semantics: ``accepting`` is
  a ``set[State]``; the empty trace is accepted iff
  ``initial in accepting``.
* SFAs are mutable while being built (encoders use ``add_edge`` /
  ``add_state``) and treated as immutable thereafter. Algorithms
  that mutate (e.g. ``determinize``, ``complement``) return a new
  SFA rather than mutating in place.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Hashable, Iterator, TypeAlias

from mpdeclare.sfa.predicates import ConcreteSymbol, Predicate

# A state is identified by an n-tuple of hashables. Single-component
# SFAs typically use 1-tuples (``("q0",)``); product automata use
# n-tuples whose components are themselves States or atomic state
# labels. Hashability of the tuple is inherited from its components.
State: TypeAlias = tuple[Hashable, ...]


@dataclass(frozen=True, slots=True)
class Edge:
    """A single transition in an SFA.

    The source / target states must already be in the SFA's
    ``states`` set (or will be added by the SFA builder); the
    predicate must be satisfiable (or the edge can never fire and
    should be dropped at construction time).
    """

    source: State
    predicate: Predicate
    target: State


@dataclass
class SFA:
    """Symbolic Finite Automaton with predicate-labelled transitions.

    Mutable by construction; treat as immutable once built. The
    edge-index ``_outgoing`` is computed lazily on the first call to
    :meth:`edges_from` and invalidated whenever :meth:`add_edge` /
    :meth:`add_state` mutate the SFA.

    Acceptance follows LTLf-on-finite-traces: a trace ``e1…en`` is
    accepted iff there is a state path ``s0 s1 … sn`` with
    ``s0 == initial``, every ``(s_i, p, s_{i+1})`` is an edge whose
    predicate ``p`` matches ``e_{i+1}``, and ``sn ∈ accepting``. The
    empty trace is accepted iff ``initial ∈ accepting``.
    """

    states: set[State] = field(default_factory=set)
    initial: State = ()
    accepting: set[State] = field(default_factory=set)
    edges: list[Edge] = field(default_factory=list)

    # Activity alphabet the SFA was built over, in canonical order
    # (encoders set this; standalone construction may leave it None).
    # Used by ``mpdeclare.sfa.product.complement`` and
    # ``language_equivalent`` as the default alphabet when the caller
    # does not pass one — saves callers from threading the alphabet
    # through every SFA-pair operation. ``None`` means "I don't know,
    # caller must supply explicitly".
    alphabet: tuple[str, ...] | None = None

    # Indexed view; lazily built. ``None`` means "needs rebuild".
    _outgoing: dict[State, list[Edge]] | None = field(default=None, repr=False)

    # ------------------------------------------------------------------
    # Construction helpers (used by encoders)
    # ------------------------------------------------------------------

    def add_state(self, s: State) -> None:
        self.states.add(s)
        self._outgoing = None

    def add_edge(self, source: State, predicate: Predicate, target: State) -> None:
        """Add a transition; idempotently registers the source / target states."""
        if not predicate.is_satisfiable():
            return  # silently drop edges that can never fire
        self.states.add(source)
        self.states.add(target)
        self.edges.append(Edge(source, predicate, target))
        self._outgoing = None

    def mark_accepting(self, s: State) -> None:
        self.states.add(s)
        self.accepting.add(s)
        # No edge index to invalidate; accepting set isn't part of it.

    def set_initial(self, s: State) -> None:
        self.states.add(s)
        self.initial = s
        # No edge index invalidation needed.

    # ------------------------------------------------------------------
    # Traversal
    # ------------------------------------------------------------------

    def edges_from(self, source: State) -> list[Edge]:
        """Return all outgoing edges from ``source`` (empty list if none)."""
        if self._outgoing is None:
            self._build_index()
        return self._outgoing.get(source, [])  # type: ignore[union-attr]

    def _build_index(self) -> None:
        idx: dict[State, list[Edge]] = defaultdict(list)
        for e in self.edges:
            idx[e.source].append(e)
        self._outgoing = dict(idx)

    def reachable_states(self) -> set[State]:
        """Set of states reachable from ``initial`` via any number of edges."""
        self._check_initialised()
        seen: set[State] = set()
        queue: list[State] = [self.initial]
        while queue:
            s = queue.pop()
            if s in seen:
                continue
            seen.add(s)
            for e in self.edges_from(s):
                if e.target not in seen:
                    queue.append(e.target)
        return seen

    def _check_initialised(self) -> None:
        """Raise if the SFA was constructed without ``set_initial``.

        The default ``initial = ()`` is a sentinel; any traversal
        operation against it would silently behave as if the
        language were empty (no edges from ``()``, ``()`` typically
        not in ``accepting``). A loud error here surfaces missing
        ``set_initial`` calls at use time rather than producing
        false-positive emptiness verdicts downstream.
        """
        if self.initial == () and self.initial not in self.states:
            raise ValueError(
                "SFA has no initial state set. Call sfa.set_initial(state) "
                "before traversal / acceptance / emptiness checks."
            )

    # ------------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------------

    def is_complete(self, alphabet: list[str]) -> bool:
        """Every reachable state has outgoing edges covering each activity in ``alphabet``.

        "Coverage" here is per-activity: at least one outgoing edge has
        the activity in its predicate. Data-domain coverage isn't
        checked (it would require a SAT enumeration over the data
        space). For the determinism-by-construction encoders in
        :mod:`mpdeclare.sfa.encode`, per-activity coverage is the
        relevant invariant.
        """
        for s in self.reachable_states():
            covered = {e.predicate.activity for e in self.edges_from(s)}
            if not set(alphabet).issubset(covered):
                return False
        return True

    def is_deterministic(self) -> bool:
        """No two outgoing edges from the same state have a satisfiable conjunction.

        i.e. for every state ``s`` and every pair of outgoing edges
        ``e1, e2``, ``e1.predicate ∧ e2.predicate`` is unsatisfiable.
        Sufficient (though not necessary) for non-overlapping
        coverage; encoders in :mod:`mpdeclare.sfa.encode` produce SFAs
        that satisfy this invariant by construction.
        """
        for s in self.reachable_states():
            edges = self.edges_from(s)
            for i in range(len(edges)):
                for j in range(i + 1, len(edges)):
                    p_and_q = edges[i].predicate.conjunction(edges[j].predicate)
                    if p_and_q is not None:
                        return False
        return True

    # ------------------------------------------------------------------
    # Acceptance (used by the test oracle and by emptiness checks)
    # ------------------------------------------------------------------

    def step(self, source: State, symbol: ConcreteSymbol) -> Iterator[State]:
        """Yield every target reachable from ``source`` on ``symbol``.

        Generator (not list) because deterministic SFAs almost always
        yield a single target; callers that just need "is there one?"
        can short-circuit via ``next(iter(...), None)``.
        """
        for e in self.edges_from(source):
            if e.predicate.has_letter(symbol):
                yield e.target

    def accepts(self, trace: list[ConcreteSymbol]) -> bool:
        """Does this SFA accept ``trace`` under LTLf-on-finite-traces semantics?

        The empty trace is accepted iff ``initial ∈ accepting``.
        Non-empty traces follow the standard set-of-current-states
        construction so non-deterministic SFAs work correctly.
        """
        self._check_initialised()
        current: set[State] = {self.initial}
        for sym in trace:
            nxt: set[State] = set()
            for s in current:
                for t in self.step(s, sym):
                    nxt.add(t)
            current = nxt
            if not current:
                return False
        return bool(current & self.accepting)


__all__ = ["Edge", "SFA", "State"]
