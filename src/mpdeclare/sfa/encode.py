"""Declare-template encodings as Symbolic Finite Automata.

Each template is encoded as a deterministic, complete SFA over a
fixed activity alphabet, optionally guarded by a φ_a (activation
data condition) and φ_τ (post-activation time / data condition).
The resulting SFA is determinism-by-construction, so the
:func:`mpdeclare.sfa.product.complement` precondition is satisfied
without an explicit determinization step.

================== ===========================================
Template           Semantics
================== ===========================================
Response           every A is *eventually* followed by some B
ChainResponse      every A is *immediately* followed by B
AlternateResponse  every A is followed by B with no other A in between
Precedence         every B is preceded by some A (somewhere earlier)
Existence(n=1)     A occurs at least once
================== ===========================================

**Encoder convention.** Each function takes the alphabet
*explicitly* — encoders don't read from a global activity registry.
Same input → same SFA, no hidden state. The data dimension is
also explicit: ``phi_a`` lives on the activation transition; the
"vacuous on this A" complementary edge is automatically split out
when ``phi_a`` is non-trivial. ``phi_tau`` lives on the
post-activation transition (e.g. q1 → q0 in Response).

**φ_a guard mechanics.** When ``phi_a`` is given, the guarded edge is
split from its total complement:

* **Response family** (``encode_response`` / ``encode_chain_response`` /
  ``encode_alternate_response``): φ_a gates the **source A** (the
  activation). The activation transition ``q0 → q1`` is gated by
  ``Predicate(activation, phi_a)`` via ``_add_activation_split``; an A
  that fails φ_a is vacuous and stays put.
* **Precedence family** (``encode_precedence`` / ``encode_chain_precedence``
  / ``encode_alternate_precedence``): φ_a gates the **target B** (the
  activator), matching the SFA figures. Every A is a qualifying
  predecessor; only a B satisfying φ_a (and φ_τ) triggers the precedence
  obligation. The target transition is split by ``_add_target_split`` into
  the guarded B (obligation) and the non-guarded B (unrelated / vacuous).

All guards are categorical (``EqLiteral`` → ``NotEqLiteral``); all
real catalog guards are categorical ``==`` (``EqLiteral``).

The φ_a contract is: ``phi_a`` is a :class:`ConjPred` (data atoms
only); the encoder pairs it with the activation literal and emits
the corresponding split.

**Total-complement vacuous semantics (absent attribute).** The ``¬φ_a``
fallback is a *total* complement over the activation activity: it fires
when the guard value is present-and-failing **and** when the guard
attribute is **absent/None**. This matches the closed-domain
semantics of the predicate theory, where ``¬(attr = v)``
covers every value other than ``v`` including "no value". Concretely it
relies on :class:`mpdeclare.sfa.predicates.NotEqLiteral` evaluating
``True`` on a missing attribute (the dual of ``EqLiteral``), so an
activation event whose guard attribute is absent routes to the vacuous
accepting state instead of getting stuck (``current`` emptying in
:meth:`mpdeclare.sfa.automaton.SFA.accepts`). There is therefore no
"caller must populate X" precondition: a missing guard attribute is
vacuously satisfied, as the template automata require.
"""

from __future__ import annotations

from typing import Iterable

from mpdeclare.sfa.automaton import SFA
from mpdeclare.sfa.predicates import ConjPred, Predicate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _alphabet(activation: str, target: str, others: Iterable[str]) -> list[str]:
    """Return the canonical alphabet ``[activation, target, *unique-others]``."""
    seen = {activation, target}
    out = [activation, target]
    for x in others:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _check_distinct_binary(activation: str, target: str) -> None:
    """Reject ``activation == target`` for binary templates.

    The encoders for Response / ChainResponse / AlternateResponse /
    Precedence emit *both* an activation transition and a target
    transition from the same source state. When the two literals
    coincide, those edges fire on the same letter, producing a
    non-deterministic SFA that breaks :func:`mpdeclare.sfa.product.complement`'s
    determinism precondition. We reject the case at the encoder
    boundary rather than producing silently-broken output.

    Real Declare semantics for self-templates (``Response(A→A)`` etc.)
    are decidable but require a different encoding scheme; they are
    deferred to future work.
    """
    if activation == target:
        raise ValueError(
            f"binary templates require distinct activation and target activities; "
            f"both are {activation!r}. Self-templates (e.g. Response(A→A)) need "
            f"a different encoding and are not currently supported."
        )


def _add_activation_split(
    sfa: SFA,
    source,
    target_state,
    fallback_state,
    activation: str,
    phi_a: ConjPred | None,
    alphabet: list[str],
) -> None:
    """Add ``activation`` transitions, splitting on φ_a if present.

    ``source`` is the state we transition out of. ``target_state`` is
    where the activation lands when φ_a holds; ``fallback_state`` is
    where it lands when φ_a fails (vacuous case).

    If ``phi_a`` is ``None`` or universal, only the
    ``source → target_state`` edge on ``activation`` is added.
    Otherwise the ``¬φ_a`` fallback edge is built via
    ``Predicate(activation, phi_a).negation`` and is a **total**
    complement over the activation activity: it fires on present-failing
    guard values AND on an absent guard attribute (relying on
    ``NotEqLiteral`` / ``NotInLiteral`` negation evaluating ``True`` on a
    missing attribute). So a guard-failing or guard-absent activation
    event is vacuously satisfied (routed to ``fallback_state``), matching
    the template automata's total ``¬φ_a`` / ``else`` semantics.
    """
    if phi_a is None or phi_a.is_universal():
        sfa.add_edge(source, Predicate(activation, ConjPred.universal()), target_state)
        return

    # Activation with guard: the satisfying half goes to target_state,
    # the negated half stays on fallback_state.
    sfa.add_edge(source, Predicate(activation, phi_a), target_state)
    # Negate the guard. Predicate.negation expects an alphabet to expand
    # over; here we only care about the same-activity branch (Predicate
    # with the activation literal); the other-activity branches are
    # added separately by the caller.
    same_act_negation = Predicate(activation, phi_a).negation([activation])
    for q in same_act_negation:
        sfa.add_edge(source, q, fallback_state)


def _add_target_split(
    sfa: SFA,
    source,
    guarded_state,
    vacuous_state,
    target: str,
    phi_a: ConjPred | None,
    phi_tau: ConjPred | None,
) -> None:
    """Add ``target`` transitions for a Precedence-family activator B.

    In the Precedence family the activation guard φ_a is applied to the
    **target** B (the event that triggers the obligation), per the SFA
    figures. A target event that satisfies φ_a (and φ_τ, if given) is the
    guarded B that carries the obligation and routes to ``guarded_state``;
    any target failing φ_a or φ_τ is an unrelated event and routes to
    ``vacuous_state``.

    When neither guard is present, every target is a guarded B and the
    single ``source → guarded_state`` edge is added.

    The guard split is a **total** partition over the target activity: the
    ``¬(φ_a ∧ φ_τ)`` fallback fires on present-failing guard values AND on
    an absent guard attribute (``NotEqLiteral`` / ``NotInLiteral`` negation
    evaluate ``True`` on a missing attribute), matching the
    closed-domain ``¬φ`` semantics.
    """
    guard = ConjPred.universal()
    if phi_a is not None and not phi_a.is_universal():
        guard = guard.conjunction(phi_a)
    if phi_tau is not None and not phi_tau.is_universal():
        guard = guard.conjunction(phi_tau)

    if guard.is_universal():
        sfa.add_edge(source, Predicate(target, ConjPred.universal()), guarded_state)
        return

    # Guarded B (φ_a ∧ φ_τ holds) carries the obligation.
    sfa.add_edge(source, Predicate(target, guard), guarded_state)
    # Any B failing the guard is an unrelated event (vacuous).
    for q in Predicate(target, guard).negation([target]):
        sfa.add_edge(source, q, vacuous_state)


# ---------------------------------------------------------------------------
# Response — every A is eventually followed by some B
# ---------------------------------------------------------------------------


def encode_response(
    activation: str,
    target: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
    phi_tau: ConjPred | None = None,
) -> SFA:
    """``Response(A → B)``: every activation is eventually followed by a target.

    States:

    * ``q0`` (accept) — no pending activation.
    * ``q1`` — activation seen, awaiting target.

    With ``phi_a``: a non-matching activation stays at ``q0`` (vacuous).
    With ``phi_tau``: the ``q1 → q0`` target transition is gated;
    target events that fail φ_τ leave the activation pending.
    """
    _check_distinct_binary(activation, target)
    alpha = _alphabet(activation, target, other_activities)
    sfa = SFA(alphabet=tuple(alpha))
    q0, q1 = ("q0",), ("q1",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)

    # q0 — activation transitions (split on φ_a)
    _add_activation_split(sfa, q0, q1, q0, activation, phi_a, alpha)
    # q0 — target self-loop (still no pending A)
    sfa.add_edge(q0, Predicate(target, ConjPred.universal()), q0)
    # q0 — other activities self-loop
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)

    # q1 — target transitions (split on φ_τ)
    if phi_tau is None or phi_tau.is_universal():
        sfa.add_edge(q1, Predicate(target, ConjPred.universal()), q0)
    else:
        sfa.add_edge(q1, Predicate(target, phi_tau), q0)
        # Target events failing φ_τ stay pending.
        for q in Predicate(target, phi_tau).negation([target]):
            sfa.add_edge(q1, q, q1)
    # q1 — activation self-loop (a new A doesn't cancel the pending one)
    sfa.add_edge(q1, Predicate(activation, ConjPred.universal()), q1)
    # q1 — other activities self-loop
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q1, Predicate(a, ConjPred.universal()), q1)

    return sfa


# ---------------------------------------------------------------------------
# ChainResponse — every A is *immediately* followed by B
# ---------------------------------------------------------------------------


def encode_chain_response(
    activation: str,
    target: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
    phi_tau: ConjPred | None = None,
) -> SFA:
    """``ChainResponse(A → B)``: every activation is immediately followed by a target.

    States:

    * ``q0`` (accept) — last event was not an activation (or no event yet).
    * ``q1`` — last event was an activation; the very next event must
      be a target.
    * ``dead`` — non-accepting sink; an activation was followed by
      something other than the target.
    """
    _check_distinct_binary(activation, target)
    alpha = _alphabet(activation, target, other_activities)
    sfa = SFA(alphabet=tuple(alpha))
    q0, q1, dead = ("q0",), ("q1",), ("dead",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)

    # q0 transitions
    _add_activation_split(sfa, q0, q1, q0, activation, phi_a, alpha)
    # q0 — target → q0 (target without prior activation is fine; constraint is
    # one-directional, no obligation for B alone)
    sfa.add_edge(q0, Predicate(target, ConjPred.universal()), q0)
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)

    # q1 transitions
    if phi_tau is None or phi_tau.is_universal():
        sfa.add_edge(q1, Predicate(target, ConjPred.universal()), q0)
    else:
        sfa.add_edge(q1, Predicate(target, phi_tau), q0)
        # Target failing φ_τ falls into dead — chain semantics demand the
        # immediate next event satisfies both activity AND φ_τ.
        for q in Predicate(target, phi_tau).negation([target]):
            sfa.add_edge(q1, q, dead)
    # q1 — anything else → dead.
    for a in alpha:
        if a != target:
            sfa.add_edge(q1, Predicate(a, ConjPred.universal()), dead)

    # dead transitions — sink
    for a in alpha:
        sfa.add_edge(dead, Predicate(a, ConjPred.universal()), dead)

    return sfa


# ---------------------------------------------------------------------------
# AlternateResponse — every A is followed by B, no other A in between
# ---------------------------------------------------------------------------


def encode_alternate_response(
    activation: str,
    target: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
    phi_tau: ConjPred | None = None,
) -> SFA:
    """``AlternateResponse(A → B)``: every A is eventually followed by B,
    with no other A in between.

    States:

    * ``q0`` (accept) — no pending activation.
    * ``q1`` — activation pending; another A before B → violation (dead).
    * ``dead`` — non-accepting sink.
    """
    _check_distinct_binary(activation, target)
    alpha = _alphabet(activation, target, other_activities)
    sfa = SFA(alphabet=tuple(alpha))
    q0, q1, dead = ("q0",), ("q1",), ("dead",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)

    # q0 transitions
    _add_activation_split(sfa, q0, q1, q0, activation, phi_a, alpha)
    sfa.add_edge(q0, Predicate(target, ConjPred.universal()), q0)
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)

    # q1 transitions
    if phi_tau is None or phi_tau.is_universal():
        sfa.add_edge(q1, Predicate(target, ConjPred.universal()), q0)
    else:
        sfa.add_edge(q1, Predicate(target, phi_tau), q0)
        for q in Predicate(target, phi_tau).negation([target]):
            sfa.add_edge(q1, q, q1)
    # Another *qualifying* activation while pending → violation. A
    # non-qualifying A (failing φ_a) is vacuous and must NOT count
    # as the second activation; it self-loops at q1. _add_activation_split
    # produces qualifying → dead and non-qualifying → q1 in one call.
    _add_activation_split(sfa, q1, dead, q1, activation, phi_a, alpha)
    # Other (non-target, non-activation) activities → stay pending.
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q1, Predicate(a, ConjPred.universal()), q1)

    # dead transitions — sink
    for a in alpha:
        sfa.add_edge(dead, Predicate(a, ConjPred.universal()), dead)

    return sfa


# ---------------------------------------------------------------------------
# Precedence — every B is preceded by some A
# ---------------------------------------------------------------------------


def encode_precedence(
    activation: str,
    target: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
    phi_tau: ConjPred | None = None,
) -> SFA:
    """``Precedence(A → B)``: every target is preceded by *some* activation.

    Note: in the Declare convention used here, ``activation`` = A,
    ``target`` = B, and the constraint says "if a (guarded) B occurs,
    then some earlier event was an A". Per the SFA figures the guard
    ``phi_a`` qualifies the **target B** (the activator): only a B that
    satisfies ``phi_a`` (and ``phi_tau``) triggers the precedence
    obligation. A B failing the guard is an unrelated event. Any A
    discharges the obligation for subsequent B's.

    States:

    * ``q0`` (accept) — no activation seen yet. A guarded B here has no
      preceding A → violation.
    * ``q1`` (accept) — at least one activation seen; every B is now
      allowed.
    * ``dead`` — a guarded target appeared before any activation.

    ``q0`` is also accepting because the empty trace and traces with
    no (guarded) targets vacuously satisfy precedence.
    """
    _check_distinct_binary(activation, target)
    alpha = _alphabet(activation, target, other_activities)
    sfa = SFA(alphabet=tuple(alpha))
    q0, q1, dead = ("q0",), ("q1",), ("dead",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)
    sfa.mark_accepting(q1)

    # q0: no activation seen
    # — A (any) → q1 (an activation is now available)
    # — guarded B (φ_a ∧ φ_τ) → dead (no preceding A yet!)
    # — non-guarded B → q0 (unrelated event)
    # — others → q0
    sfa.add_edge(q0, Predicate(activation, ConjPred.universal()), q1)
    _add_target_split(sfa, q0, dead, q0, target, phi_a, phi_tau)
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)

    # q1: ≥ 1 activation seen
    # — anything → q1 (the obligation has been discharged)
    for a in alpha:
        sfa.add_edge(q1, Predicate(a, ConjPred.universal()), q1)

    # dead: sink
    for a in alpha:
        sfa.add_edge(dead, Predicate(a, ConjPred.universal()), dead)

    return sfa


# ---------------------------------------------------------------------------
# ChainPrecedence — every B is *immediately* preceded by an A
# ---------------------------------------------------------------------------


def encode_chain_precedence(
    activation: str,
    target: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
    phi_tau: ConjPred | None = None,
) -> SFA:
    """``ChainPrecedence(A → B)``: every target is *immediately* preceded by an activation.

    Mirror of :func:`encode_chain_response` with the obligation
    flipped: ChainResponse says "after an A, the *next* event must
    be a B"; ChainPrecedence says "before a (guarded) B, the *previous*
    event must be an A". The decision point therefore sits on the event
    *before* B rather than the one *after* A.

    By the encoder convention used here (see module docstring): the
    name ``activation`` is the *satisfier* of the obligation (A —
    the qualifying preceding event), the name ``target`` is the
    *activator* (B — the event whose obligation must be discharged).
    Per the SFA figures the guard ``phi_a`` qualifies the **target B**:
    only a B satisfying ``phi_a`` (and ``phi_tau``) must be immediately
    preceded by an A. Every A is a qualifying predecessor.

    States:

    * ``q_other`` (accept) — initial; the last event was not an A
      (or no event has been read yet). A guarded B at this state has
      no immediately-preceding A → violation.
    * ``q_after_a`` (accept) — last event was an A. A guarded B here is
      fine; a further A keeps us here; any other event drops us back to
      ``q_other``.
    * ``dead`` — non-accepting sink; reached when a guarded B appears
      without an immediately-preceding A.

    Empty-trace semantics: vacuously satisfied (no B to violate);
    both reachable accept states cover the case (initial state is
    ``q_other``, which is accepting).

    With ``phi_a`` / ``phi_tau``: a target failing either guard is an
    unrelated event — it does not trigger the chain obligation and
    drops us to ``q_other`` (the last event is no longer an A).
    """
    _check_distinct_binary(activation, target)
    alpha = _alphabet(activation, target, other_activities)
    sfa = SFA(alphabet=tuple(alpha))
    q_other, q_after_a, dead = ("q_other",), ("q_after_a",), ("dead",)
    sfa.set_initial(q_other)
    sfa.mark_accepting(q_other)
    sfa.mark_accepting(q_after_a)

    # q_other: last event wasn't an A.
    # — A → q_after_a (an A is now the immediate predecessor).
    sfa.add_edge(q_other, Predicate(activation, ConjPred.universal()), q_after_a)
    # — guarded B → dead (no A immediately preceded it);
    #   non-guarded B → q_other (unrelated event).
    _add_target_split(sfa, q_other, dead, q_other, target, phi_a, phi_tau)
    # — other activities self-loop on q_other.
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q_other, Predicate(a, ConjPred.universal()), q_other)

    # q_after_a: previous event was an A.
    # — A → q_after_a (still immediately preceded by an A).
    sfa.add_edge(q_after_a, Predicate(activation, ConjPred.universal()), q_after_a)
    # — guarded B → q_other (obligation discharged; the next event after
    #   B is no longer an A predecessor); non-guarded B → q_other (the
    #   latest-event-was-A invariant breaks either way).
    _add_target_split(sfa, q_after_a, q_other, q_other, target, phi_a, phi_tau)
    # — other activities → q_other.
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q_after_a, Predicate(a, ConjPred.universal()), q_other)

    # dead: sink.
    for a in alpha:
        sfa.add_edge(dead, Predicate(a, ConjPred.universal()), dead)

    return sfa


# ---------------------------------------------------------------------------
# AlternatePrecedence — every B preceded by A, no other B in between
# ---------------------------------------------------------------------------


def encode_alternate_precedence(
    activation: str,
    target: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
    phi_tau: ConjPred | None = None,
) -> SFA:
    """``AlternatePrecedence(A → B)``: every B is preceded by some A,
    with no other B in between.

    Equivalently: between any two consecutive (guarded) B's there is at
    least one A; before the first guarded B there must be at least one A.

    Mirror of :func:`encode_alternate_response`. By encoder
    convention, ``activation`` is the *satisfier* (A), ``target`` is
    the *activator* (B). Per the SFA figures the guard ``phi_a``
    qualifies the **target B**: only a B satisfying ``phi_a`` (and
    ``phi_tau``) triggers the alternation obligation; every A is a
    qualifying predecessor.

    States:

    * ``q0`` (accept, initial) — no A has been seen since the last
      guarded B (or trace start). A guarded B here is illegal
      (no A preceding it since last guarded B / start) → violation.
    * ``q1`` (accept) — at least one A has been seen since the last
      guarded B; a guarded B is now legal exactly once.
    * ``dead`` — non-accepting sink; reached when a guarded B appears
      without a preceding A.

    Empty-trace semantics: vacuously satisfied (no B to violate);
    initial state is accepting.

    Transitions sketch:

    * From ``q0``: A → ``q1``; guarded B → ``dead``; non-guarded B →
      ``q0`` (unrelated); other activities self-loop on ``q0``.
    * From ``q1``: A → ``q1`` (more A's are fine); guarded B → ``q0``
      (the A is "used up", another required before next guarded B);
      non-guarded B → ``q1`` (unrelated); other activities self-loop
      on ``q1``.
    """
    _check_distinct_binary(activation, target)
    alpha = _alphabet(activation, target, other_activities)
    sfa = SFA(alphabet=tuple(alpha))
    q0, q1, dead = ("q0",), ("q1",), ("dead",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q0)
    sfa.mark_accepting(q1)

    # q0: no A since last guarded B / start.
    # — A → q1 (an A is now available).
    sfa.add_edge(q0, Predicate(activation, ConjPred.universal()), q1)
    # — guarded B → dead (no A preceded it); non-guarded B → q0 (unrelated).
    _add_target_split(sfa, q0, dead, q0, target, phi_a, phi_tau)
    # — others → q0.
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)

    # q1: at least one A since last guarded B.
    # — A → q1 (extra A's are harmless).
    sfa.add_edge(q1, Predicate(activation, ConjPred.universal()), q1)
    # — guarded B → q0 (A "used up"; another required before next guarded B);
    #   non-guarded B → q1 (unrelated, doesn't consume the A).
    _add_target_split(sfa, q1, q0, q1, target, phi_a, phi_tau)
    # — others → q1 (other activities don't affect the obligation).
    for a in alpha:
        if a not in (activation, target):
            sfa.add_edge(q1, Predicate(a, ConjPred.universal()), q1)

    # dead: sink.
    for a in alpha:
        sfa.add_edge(dead, Predicate(a, ConjPred.universal()), dead)

    return sfa


# ---------------------------------------------------------------------------
# ChainSuccession — ChainResponse(A→B) ∧ ChainPrecedence(A→B)
# ---------------------------------------------------------------------------


def encode_chain_succession(
    activation: str,
    target: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
    phi_tau: ConjPred | None = None,
) -> SFA:
    """``ChainSuccession(A → B)``: ``ChainResponse(A → B) ∧ ChainPrecedence(A → B)``.

    Every A is immediately followed by B AND every B is immediately
    preceded by A. Equivalently, A's and B's only occur as adjacent
    ``A,B`` pairs with nothing else between them.

    Implementation: language intersection of the two component
    encoders, followed by minimisation. Direct construction is
    possible (a 4-state SFA: q_neutral, q_after_a, q_after_b, dead)
    but composition reuses tested machinery and keeps the Succession
    family uniform with the other Both-activation templates.
    Minimisation collapses the post-product state space, so the
    final automaton is no larger than the direct construction.

    The same ``phi_a`` is passed to both component encoders'
    *qualifying-A* slot and the same ``phi_tau`` to both *target-B*
    slots — this matches the Both-activation convention.
    """
    from mpdeclare.sfa.product import intersection, minimise

    forward = encode_chain_response(
        activation, target, other_activities, phi_a=phi_a, phi_tau=phi_tau
    )
    backward = encode_chain_precedence(
        activation, target, other_activities, phi_a=phi_a, phi_tau=phi_tau
    )
    return minimise(intersection(forward, backward))


# ---------------------------------------------------------------------------
# AlternateSuccession — AlternateResponse(A→B) ∧ AlternatePrecedence(A→B)
# ---------------------------------------------------------------------------


def encode_alternate_succession(
    activation: str,
    target: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
    phi_tau: ConjPred | None = None,
) -> SFA:
    """``AlternateSuccession(A → B)``: ``AlternateResponse(A → B) ∧ AlternatePrecedence(A → B)``.

    Every A is followed by B with no other A between (forward) AND
    every B is preceded by A with no other B between (backward).
    Equivalently, A's and B's strictly alternate in the trace as
    ``A, B, A, B, ...`` (with arbitrary other-activity events
    interspersed).

    Same composition rationale as :func:`encode_chain_succession`:
    intersect the two component encoders and minimise.
    """
    from mpdeclare.sfa.product import intersection, minimise

    forward = encode_alternate_response(
        activation, target, other_activities, phi_a=phi_a, phi_tau=phi_tau
    )
    backward = encode_alternate_precedence(
        activation, target, other_activities, phi_a=phi_a, phi_tau=phi_tau
    )
    return minimise(intersection(forward, backward))


# ---------------------------------------------------------------------------
# Existence(n=1) — at least one occurrence of `activity`
# ---------------------------------------------------------------------------


def encode_existence_n1(
    activity: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
) -> SFA:
    """``Existence(activity, n=1)``: at least one (qualifying) occurrence.

    States:

    * ``q0`` — no qualifying occurrence yet.
    * ``q1`` (accept) — at least one qualifying occurrence seen.

    ``phi_a`` qualifies the activity occurrence: only events with the
    activity *and* matching ``phi_a`` count. Other-activity self-loops
    on q0 do not advance to q1.

    No ``phi_tau`` here — Existence is unary, no ordering or
    inter-event time delta to constrain.
    """
    alpha_seen = {activity}
    alpha = [activity]
    for x in other_activities:
        if x not in alpha_seen:
            alpha_seen.add(x)
            alpha.append(x)
    sfa = SFA(alphabet=tuple(alpha))
    q0, q1 = ("q0",), ("q1",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q1)

    # q0 transitions:
    # — activity satisfying φ_a → q1
    # — activity failing φ_a → q0 (doesn't count)
    # — other activities → q0
    _add_activation_split(sfa, q0, q1, q0, activity, phi_a, alpha)
    for a in alpha:
        if a != activity:
            sfa.add_edge(q0, Predicate(a, ConjPred.universal()), q0)

    # q1 transitions: anything → q1 (sink-of-acceptance).
    for a in alpha:
        sfa.add_edge(q1, Predicate(a, ConjPred.universal()), q1)

    return sfa


def encode_existence_n1_vacuous(
    activity: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
) -> SFA:
    """Vacuous-activation variant of ``Existence(activity, n=1)``.

    Treats ``φ_a`` as an activation gate (Response-style) rather than a
    witness narrower (Schönig-2016-style):

    * Schönig 2016 (the standard, what ``encode_existence_n1`` does):
      ``⊤ → ∃ event with activity = X AND φ_a holding``. A non-qualifying
      X-event (φ_a fails on it) is **not** the witness; we still need
      one. Adding φ_a strengthens the constraint.
    * Vacuous (this function): ``φ_a holds on case → ∃ event with
      activity = X``. When the case fails φ_a, the constraint is
      vacuously satisfied. φ_a now weakens the constraint: with φ_a,
      fewer cases are bound by it.

    Per-event note: φ_a is over case attributes that are constant
    within a case. So "case satisfies φ_a" is determined by the first
    event we see; subsequent events agree.

    States (4):

    * ``q_init`` (accept) — empty trace; vacuous; no events seen yet.
    * ``q_pending`` — we saw a φ_a-satisfying event that wasn't the
      target activity, so the constraint is active and we still need
      a witness X.
    * ``q_done`` (accept, sink) — we saw an X event with φ_a holding;
      witness obtained; constraint satisfied.
    * ``q_vacuous`` (accept, sink) — we saw an event with φ_a failing;
      case doesn't satisfy φ_a; constraint vacuously satisfied.

    When ``phi_a`` is None or universal, this collapses to the same
    semantics as the standard encoder (no vacuous case possible).

    Soundness: when φ_a is None, all events satisfy φ_a; we never go
    to q_vacuous; behaviour matches the standard. When φ_a is non-
    trivial, we accept *more* traces than the Schönig version (those
    where the case fails φ_a are now accepted vacuously). So the
    vacuous version's language is a *superset* of the Schönig
    version's. The language relationships are:

    * L_schoenig(φ_a) ⊆ L_unguarded ⊆ L_vacuous(φ_a)

    Under vacuous semantics, the unguarded version is **stricter than
    the guarded** (subset of L_vacuous). So an unguarded
    `Existence(X)` already in the kept set ⇒ adding `Existence(X, φ_a)`
    is redundant.
    """
    alpha_seen = {activity}
    alpha = [activity]
    for x in other_activities:
        if x not in alpha_seen:
            alpha_seen.add(x)
            alpha.append(x)
    sfa = SFA(alphabet=tuple(alpha))
    q_init = ("q_init",)
    q_pending = ("q_pending",)
    q_done = ("q_done",)
    q_vacuous = ("q_vacuous",)
    sfa.set_initial(q_init)
    sfa.mark_accepting(q_init)
    sfa.mark_accepting(q_done)
    sfa.mark_accepting(q_vacuous)

    # If phi_a is trivial, fall back to the standard encoder semantics
    # (q0/q1 only). Every case is active, so vacuous and standard semantics
    # coincide; q_vacuous is unreachable.
    if phi_a is None or phi_a.is_universal():
        # q_init transitions
        sfa.add_edge(q_init, Predicate(activity, ConjPred.universal()), q_done)
        for a in alpha:
            if a != activity:
                sfa.add_edge(q_init, Predicate(a, ConjPred.universal()), q_pending)
        # q_pending: target X → q_done. Other → q_pending.
        sfa.add_edge(q_pending, Predicate(activity, ConjPred.universal()), q_done)
        for a in alpha:
            if a != activity:
                sfa.add_edge(q_pending, Predicate(a, ConjPred.universal()), q_pending)
        # q_done: anything → q_done.
        for a in alpha:
            sfa.add_edge(q_done, Predicate(a, ConjPred.universal()), q_done)
        # q_vacuous unreachable, but completeness requires self-loops.
        for a in alpha:
            sfa.add_edge(q_vacuous, Predicate(a, ConjPred.universal()), q_vacuous)
        return sfa

    # With non-trivial φ_a: split on whether the first observed event
    # satisfies φ_a. Once we've decided (vacuous or not), the case is
    # determined.
    #
    # q_init transitions — first event:
    # - activity X with φ_a holding: → q_done (witness obtained, φ_a ok)
    # - activity X with ¬φ_a: → q_vacuous (case fails φ_a, vacuous)
    # - other activity with φ_a holding: → q_pending (need a witness)
    # - other activity with ¬φ_a: → q_vacuous
    sfa.add_edge(q_init, Predicate(activity, phi_a), q_done)
    for q in Predicate(activity, phi_a).negation([activity]):
        sfa.add_edge(q_init, q, q_vacuous)
    for a in alpha:
        if a != activity:
            sfa.add_edge(q_init, Predicate(a, phi_a), q_pending)
            for q in Predicate(a, phi_a).negation([a]):
                sfa.add_edge(q_init, q, q_vacuous)

    # q_pending — case is known to satisfy φ_a (we got here from a
    # φ_a-satisfying non-X event); we need a witness X. Note we don't
    # have to re-check φ_a on subsequent events: case attribute is
    # constant.
    # - activity X (any φ_a value, but consistent with case): → q_done
    # - other activity: stay at q_pending
    sfa.add_edge(q_pending, Predicate(activity, ConjPred.universal()), q_done)
    for a in alpha:
        if a != activity:
            sfa.add_edge(q_pending, Predicate(a, ConjPred.universal()), q_pending)

    # q_done sink (accepting)
    for a in alpha:
        sfa.add_edge(q_done, Predicate(a, ConjPred.universal()), q_done)

    # q_vacuous sink (accepting)
    for a in alpha:
        sfa.add_edge(q_vacuous, Predicate(a, ConjPred.universal()), q_vacuous)

    return sfa


__all__ = [
    "encode_alternate_precedence",
    "encode_alternate_response",
    "encode_alternate_succession",
    "encode_chain_precedence",
    "encode_chain_response",
    "encode_chain_succession",
    "encode_end",
    "encode_end_vacuous",
    "encode_existence_n1",
    "encode_existence_n1_vacuous",
    "encode_init",
    "encode_init_vacuous",
    "encode_precedence",
    "encode_response",
]


# ---------------------------------------------------------------------------
# Init — first event of the trace is the given activity
# ---------------------------------------------------------------------------


def encode_init(
    activity: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
) -> SFA:
    """``Init(activity)``: the *first* event of the trace must be the
    given activity (and satisfy ``phi_a`` if given).

    Empty-trace semantics: a case with no events is **non-conforming**
    (no boundary event exists, so no row qualifies). Therefore ``q0``
    (the initial state, before reading any event) is **non-accepting**.
    The first symbol read decides:

    * qualifying first symbol → ``q1`` (sink-of-accept).
    * non-qualifying first symbol → ``dead`` (non-accepting sink).

    With ``phi_a``: the first event must satisfy both the activity
    check AND the data guard. A first event that is the right
    activity but fails ``phi_a`` is non-qualifying and routes to
    ``dead`` — there is no second chance.
    """
    alpha_seen = {activity}
    alpha = [activity]
    for x in other_activities:
        if x not in alpha_seen:
            alpha_seen.add(x)
            alpha.append(x)
    sfa = SFA(alphabet=tuple(alpha))
    q0, q1, dead = ("q0",), ("q1",), ("dead",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q1)

    # q0: first event decision.
    # — activity satisfying phi_a → q1
    # — activity failing phi_a → dead
    # — any other activity → dead
    _add_activation_split(sfa, q0, q1, dead, activity, phi_a, alpha)
    for a in alpha:
        if a != activity:
            sfa.add_edge(q0, Predicate(a, ConjPred.universal()), dead)

    # q1: sink-of-accept; any subsequent event → q1.
    for a in alpha:
        sfa.add_edge(q1, Predicate(a, ConjPred.universal()), q1)

    # dead: non-accepting sink.
    for a in alpha:
        sfa.add_edge(dead, Predicate(a, ConjPred.universal()), dead)

    return sfa


# ---------------------------------------------------------------------------
# End — last event of the trace is the given activity
# ---------------------------------------------------------------------------


def encode_end(
    activity: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
) -> SFA:
    """``End(activity)``: the *last* event of the trace must be the
    given activity (and satisfy ``phi_a`` if given).

    Empty-trace semantics: a trace with no events has no last
    event, so it is **non-conforming**. The initial state ``q0``
    is therefore **non-accepting**.

    Two-state SFA (no dead state needed):

    * ``q0`` — initial, non-accepting; no qualifying event seen yet.
    * ``q1`` (accepting) — last event read was a qualifying one.

    Transitions:

    * Qualifying event → ``q1``.
    * Non-qualifying event → ``q0``.

    The accepting state ``q1`` is *not* a sink — a non-qualifying
    event after a qualifying one drops us back to ``q0`` because
    the last event is no longer qualifying. The trace is accepted
    iff the LAST event was qualifying — i.e., we end in ``q1``.
    """
    alpha_seen = {activity}
    alpha = [activity]
    for x in other_activities:
        if x not in alpha_seen:
            alpha_seen.add(x)
            alpha.append(x)
    sfa = SFA(alphabet=tuple(alpha))
    q0, q1 = ("q0",), ("q1",)
    sfa.set_initial(q0)
    sfa.mark_accepting(q1)

    # From either state, the next event decides.
    # — qualifying activity (incl. phi_a) → q1
    # — non-qualifying activity (or activity failing phi_a) → q0
    for source in (q0, q1):
        _add_activation_split(sfa, source, q1, q0, activity, phi_a, alpha)
        for a in alpha:
            if a != activity:
                sfa.add_edge(source, Predicate(a, ConjPred.universal()), q0)

    return sfa


# ---------------------------------------------------------------------------
# Init (vacuous) — first event of the trace is the given activity, but
#                  guard-failing cases are accepted vacuously
# ---------------------------------------------------------------------------


def encode_init_vacuous(
    activity: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
) -> SFA:
    """**Vacuous-activation** variant of ``Init(activity)``.

    Treats ``φ_a`` as an activation gate (Response-style) rather than
    a witness narrower (Schönig-2016-style):

    * Strict Schönig (the standard ``encode_init``):
      ``⊤ → first event is X AND φ_a holds on it``. A first event
      that is X but fails φ_a is non-qualifying — the constraint
      is violated.
    * Vacuous (this function): ``φ_a holds on case → first event
      is X``. When the case fails φ_a, the constraint is vacuously
      satisfied. Adding φ_a *weakens* the constraint: with φ_a,
      fewer cases are bound by it.

    This aligns the SFA encoding with vacuous-activation semantics:
    φ_a *gates* the constraint — when the trace fails φ_a, the
    constraint is vacuously satisfied. Adding φ_a *weakens* the
    constraint: fewer cases are bound by it.

    Per-event note: φ_a is over case attributes that are constant
    within a case. So "case satisfies φ_a" is determined by the
    first event read; subsequent events agree.

    States (4):

    * ``q_init`` (accept) — empty trace; vacuously accepted, no
      events seen yet.
    * ``q_done`` (accept, sink) — first event was X with φ_a
      holding; constraint satisfied non-vacuously.
    * ``q_vacuous`` (accept, sink) — first event failed φ_a; case
      fails φ_a; constraint vacuously satisfied.
    * ``q_dead`` (non-accept, sink) — first event was non-X with
      φ_a holding; real Init violation.

    Soundness: ``L_strict(Init|φ_a) ⊆ L_unguarded(Init) ⊆
    L_vacuous(Init|φ_a)``. The vacuous encoder is *weaker* than the
    strict one (accepts more traces). This is the asymmetry that
    flips the redundancy lattice direction relative to strict
    semantics — guarded vacuous-Init becomes redundant under
    unguarded Init, not the other way around.

    When ``phi_a`` is None or universal, the encoder still differs
    from ``encode_init`` on the empty trace: this encoder accepts
    ε vacuously (matching ``encode_existence_n1_vacuous``'s
    convention), while strict ``encode_init`` rejects ε (no
    boundary event ⇒ non-conforming). On non-empty traces the two
    agree under no-guard.
    """
    alpha_seen = {activity}
    alpha = [activity]
    for x in other_activities:
        if x not in alpha_seen:
            alpha_seen.add(x)
            alpha.append(x)
    sfa = SFA(alphabet=tuple(alpha))
    q_init = ("q_init",)
    q_done = ("q_done",)
    q_vacuous = ("q_vacuous",)
    q_dead = ("q_dead",)
    sfa.set_initial(q_init)
    sfa.mark_accepting(q_init)
    sfa.mark_accepting(q_done)
    sfa.mark_accepting(q_vacuous)

    # Trivial-φ_a fallback: behaviour collapses to the strict Init
    # encoder. q_vacuous is unreachable but kept (with self-loops)
    # for SFA completeness.
    if phi_a is None or phi_a.is_universal():
        # q_init: X → q_done; non-X → q_dead.
        sfa.add_edge(q_init, Predicate(activity, ConjPred.universal()), q_done)
        for a in alpha:
            if a != activity:
                sfa.add_edge(q_init, Predicate(a, ConjPred.universal()), q_dead)
        # q_done sink (accepting)
        for a in alpha:
            sfa.add_edge(q_done, Predicate(a, ConjPred.universal()), q_done)
        # q_dead sink (non-accepting)
        for a in alpha:
            sfa.add_edge(q_dead, Predicate(a, ConjPred.universal()), q_dead)
        # q_vacuous unreachable but completeness requires self-loops.
        for a in alpha:
            sfa.add_edge(q_vacuous, Predicate(a, ConjPred.universal()), q_vacuous)
        return sfa

    # With non-trivial φ_a: split q_init's outgoing edges by
    # (activity vs other) × (φ_a holds vs fails).
    #
    # q_init transitions — first event:
    # - X with φ_a holding: → q_done (witness obtained)
    # - X with ¬φ_a:        → q_vacuous (case fails φ_a)
    # - other with φ_a:     → q_dead (real violation)
    # - other with ¬φ_a:    → q_vacuous
    sfa.add_edge(q_init, Predicate(activity, phi_a), q_done)
    for q in Predicate(activity, phi_a).negation([activity]):
        sfa.add_edge(q_init, q, q_vacuous)
    for a in alpha:
        if a != activity:
            sfa.add_edge(q_init, Predicate(a, phi_a), q_dead)
            for q in Predicate(a, phi_a).negation([a]):
                sfa.add_edge(q_init, q, q_vacuous)

    # q_done sink (accepting): any subsequent event keeps us here.
    for a in alpha:
        sfa.add_edge(q_done, Predicate(a, ConjPred.universal()), q_done)

    # q_vacuous sink (accepting)
    for a in alpha:
        sfa.add_edge(q_vacuous, Predicate(a, ConjPred.universal()), q_vacuous)

    # q_dead sink (non-accepting)
    for a in alpha:
        sfa.add_edge(q_dead, Predicate(a, ConjPred.universal()), q_dead)

    return sfa


# ---------------------------------------------------------------------------
# End (vacuous) — last event of the trace is the given activity, but
#                 guard-failing cases are accepted vacuously
# ---------------------------------------------------------------------------


def encode_end_vacuous(
    activity: str,
    other_activities: Iterable[str] = (),
    *,
    phi_a: ConjPred | None = None,
) -> SFA:
    """**Vacuous-activation** variant of ``End(activity)``.

    Mirrors :func:`encode_init_vacuous` for the End template:
    when φ_a fails on the case, the constraint is vacuously
    satisfied; when φ_a holds, the strict End requirement applies
    (the case's last event must be X).

    See :func:`encode_init_vacuous` for the rationale. Same lattice
    relationship: ``L_strict(End|φ_a) ⊆ L_unguarded(End) ⊆
    L_vacuous(End|φ_a)``.

    Per-event note: φ_a is over case attributes that are constant
    within a case. So the φ_a-truth of the case is determined by
    the *first* event read; subsequent events agree. This means
    the decision "vacuous or not" is made at q_init and never
    revisited — no need to re-evaluate φ_a on later events.

    States (4):

    * ``q_init`` (accept) — empty trace; vacuously accepted, no
      events seen yet.
    * ``q_pending_ok`` (non-accept) — at least one event seen,
      φ_a holds on the case, last event was *not* a qualifying X.
      Will accept iff the trace ends on an X.
    * ``q_pending_done`` (accept) — at least one event seen, φ_a
      holds, last event so far *is* X. Accepts iff trace ends here.
    * ``q_vacuous`` (accept, sink) — the first event observed
      failed φ_a; case fails φ_a; vacuous accept regardless of
      the rest.

    Note that End is unlike Init in that ``q_pending_*`` are not
    sinks: every new event re-decides whether the *running* last
    event is X. q_pending_done can demote to q_pending_ok and
    vice versa as the trace progresses. Only q_vacuous is a sink.

    When ``phi_a`` is None or universal, the encoder still differs
    from ``encode_end`` on the empty trace: this encoder accepts ε
    vacuously (matching ``encode_existence_n1_vacuous``'s
    convention), while strict ``encode_end`` rejects ε (no last
    event ⇒ non-conforming). On non-empty traces the two agree
    under no-guard.
    """
    alpha_seen = {activity}
    alpha = [activity]
    for x in other_activities:
        if x not in alpha_seen:
            alpha_seen.add(x)
            alpha.append(x)
    sfa = SFA(alphabet=tuple(alpha))
    q_init = ("q_init",)
    q_pending_ok = ("q_pending_ok",)
    q_pending_done = ("q_pending_done",)
    q_vacuous = ("q_vacuous",)
    sfa.set_initial(q_init)
    sfa.mark_accepting(q_init)
    sfa.mark_accepting(q_pending_done)
    sfa.mark_accepting(q_vacuous)

    # Trivial-φ_a fallback: behaviour collapses to strict End. We
    # use q_pending_ok / q_pending_done as the two-state strict-End
    # automaton; q_vacuous is unreachable but completeness requires
    # self-loops.
    if phi_a is None or phi_a.is_universal():
        # q_init: X → q_pending_done; non-X → q_pending_ok.
        sfa.add_edge(q_init, Predicate(activity, ConjPred.universal()), q_pending_done)
        for a in alpha:
            if a != activity:
                sfa.add_edge(q_init, Predicate(a, ConjPred.universal()), q_pending_ok)
        # From either pending state, the next event re-decides.
        for source in (q_pending_ok, q_pending_done):
            sfa.add_edge(source, Predicate(activity, ConjPred.universal()), q_pending_done)
            for a in alpha:
                if a != activity:
                    sfa.add_edge(source, Predicate(a, ConjPred.universal()), q_pending_ok)
        # q_vacuous unreachable but completeness requires self-loops.
        for a in alpha:
            sfa.add_edge(q_vacuous, Predicate(a, ConjPred.universal()), q_vacuous)
        return sfa

    # With non-trivial φ_a: split q_init's outgoing edges by
    # (activity vs other) × (φ_a holds vs fails). After the first
    # event, φ_a-truth of the case is known, and subsequent events
    # don't need re-checking (case attribute is constant).
    #
    # q_init transitions — first event:
    # - X with φ_a:     → q_pending_done (last event is X, φ_a known to hold)
    # - X with ¬φ_a:    → q_vacuous
    # - other with φ_a: → q_pending_ok (last event is non-X)
    # - other with ¬φ_a: → q_vacuous
    sfa.add_edge(q_init, Predicate(activity, phi_a), q_pending_done)
    for q in Predicate(activity, phi_a).negation([activity]):
        sfa.add_edge(q_init, q, q_vacuous)
    for a in alpha:
        if a != activity:
            sfa.add_edge(q_init, Predicate(a, phi_a), q_pending_ok)
            for q in Predicate(a, phi_a).negation([a]):
                sfa.add_edge(q_init, q, q_vacuous)

    # From either pending state (φ_a-truth is already known), the
    # next event re-decides whether the running last event is X.
    for source in (q_pending_ok, q_pending_done):
        sfa.add_edge(source, Predicate(activity, ConjPred.universal()), q_pending_done)
        for a in alpha:
            if a != activity:
                sfa.add_edge(source, Predicate(a, ConjPred.universal()), q_pending_ok)

    # q_vacuous sink (accepting)
    for a in alpha:
        sfa.add_edge(q_vacuous, Predicate(a, ConjPred.universal()), q_vacuous)

    return sfa
