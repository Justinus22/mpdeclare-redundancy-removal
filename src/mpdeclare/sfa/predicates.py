"""Predicate algebra for symbolic finite automata (SFA).

Quick recap of the contract this module implements:

* A **predicate** is a pair ``(activity_literal, ConjPred)`` where
  ``activity_literal`` is the activity type the transition fires on
  and ``ConjPred`` is a conjunction of atomic data constraints over
  event attributes.

* A ``ConjPred`` is a conjunction of **atoms**. Each atom is a
  categorical literal: :class:`EqLiteral` (equality ``attr = value``),
  :class:`NotEqLiteral` (inequality ``attr != value``), or
  :class:`NotInLiteral` (set-exclusion ``attr ∉ S``).

* Disjunctions live at the **transition layer** (multiple parallel
  edges between the same state pair), not inside a predicate. The
  algebra is therefore closed under conjunction but **not** under
  negation: ``Predicate.negation()`` returns a ``list[Predicate]``
  whose meaning is "this transition fires for any concrete symbol
  satisfying *any one* of the returned predicates" — De Morgan
  expanded out.

* Activity literals are special-cased on conjunction: two predicates
  with different activities are immediately unsatisfiable. This is
  the cheap, common case (most edges in a product fail the activity
  check before any data reasoning).

What is **not** in this module by design:

* No DNF normalisation inside a single predicate. OR is at the edge
  layer.
* No numeric / interval predicates. The algebra is categorical
  only (equality, inequality, set-exclusion); ordered comparisons
  are not representable.
* No symbolic-arithmetic predicates (``attr1 < attr2 + k`` etc.).
* No φ_c (correlation) predicates — those would require register
  automata and are out of scope.
* No "any other activity" / wildcard activity. Encoders expand the
  alphabet themselves; this module operates on concrete activity
  literals only.

Operations exposed:

============== ==============================================
Operation      Signature
============== ==============================================
conjunction    ``Predicate × Predicate → Predicate | None``
negation       ``Predicate × alphabet → list[Predicate]``
is_satisfiable ``Predicate → bool``
is_subset      ``Predicate × Predicate → bool``
is_universal   ``Predicate → bool``
is_equal       ``Predicate × Predicate → bool``
has_letter     ``Predicate × ConcreteSymbol → bool``
============== ==============================================

``ConcreteSymbol`` is a ``(activity, data_assignment)`` pair where
``data_assignment`` is a ``dict[str, Hashable]`` mapping attribute
names to observed values. The same shape is used by the bounded-
trace test oracle (:mod:`mpdeclare.sfa.oracle`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Iterable, Mapping, TypeAlias

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# A concrete data assignment for a single event: attribute → value.
# Values must be hashable so concrete symbols themselves can be hashed and
# put into sets / dicts for the bounded-trace oracle.
DataAssignment: TypeAlias = Mapping[str, Hashable]

# A concrete symbol the SFA reads: activity name + the event's data.
# Trace = sequence of these.
ConcreteSymbol: TypeAlias = tuple[str, "DataAssignment"]


# ---------------------------------------------------------------------------
# Atomic predicates
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class EqLiteral:
    """Categorical equality: ``event[attr] == value``.

    ``value`` must be hashable; for the typical case it is a string,
    int, bool, or float.

    NaN values are rejected at construction time: ``v != v`` for NaN
    means that ``EqLiteral(attr, NaN)`` would be unsatisfiable yet
    ``is_satisfiable`` would silently report True (the algebra has
    no per-literal "is satisfiable" check; satisfiability is decided
    at the ConjPred level via normalisation, which uses ``!=`` and
    would mis-handle NaN). Reject upstream rather than smuggling
    inconsistent invariants downstream.
    """

    attr: str
    value: Hashable

    def __post_init__(self) -> None:
        if isinstance(self.value, float) and self.value != self.value:
            raise ValueError(
                f"EqLiteral value is NaN; NaN comparisons are not "
                f"reflexive and would break the algebra's invariants. "
                f"Use a non-NaN value or hold the constraint back."
            )

    def __eq__(self, other: object) -> bool:
        # Inlined to avoid dataclass-generated tuple construction; this
        # __eq__ is on the hot path in :func:`sfa.product.minimise`'s
        # partition refinement (millions of calls on edge-heavy SFAs).
        if type(other) is not EqLiteral:
            return False
        return self.attr == other.attr and self.value == other.value

    def __hash__(self) -> int:
        return hash(self.attr) ^ hash(self.value)

    def implies(self, other: "Literal") -> bool:
        """``self ⊨ other`` for literals on the *same* attribute.

        Caller is responsible for the same-attr precondition; the check
        returns ``False`` when attributes differ rather than raising.

        ``EqLit(v)`` implies:

        * ``EqLit(w)`` iff ``v == w``.
        * ``NotEqLit(w)`` iff ``v != w``.
        * ``NotIn(S)`` iff ``v ∉ S``.
        """
        if self.attr != other.attr:
            return False
        if isinstance(other, EqLiteral):
            return self.value == other.value
        if isinstance(other, NotEqLiteral):
            return self.value != other.value
        if isinstance(other, NotInLiteral):
            return self.value not in other.values
        return False  # pragma: no cover - exhaustive guard

    def evaluate(self, assignment: DataAssignment) -> bool:
        """Does the data assignment satisfy this atom?

        A missing attribute (key absent or value ``None``) is treated as
        not satisfying.
        """
        v = assignment.get(self.attr)
        if v is None:
            return False
        return v == self.value

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.attr}={self.value!r}"


@dataclass(frozen=True, slots=True, eq=False)
class NotEqLiteral:
    """Categorical inequality: ``event[attr] != value``.

    The dual of :class:`EqLiteral`, and the **total complement** of it.
    ``evaluate`` returns ``True`` on a present value ``!= value`` **and**
    on a missing/``None`` attribute. This is deliberate: it is the exact
    Boolean negation of :class:`EqLiteral` over the closed value
    domain of the predicate theory, where ``¬(attr = v)`` is
    a *total* complement that covers every value other than ``v`` —
    including "no value" (absent), which in the closed domain simply means
    "some value that is not ``v``". This is what makes a guarded
    activation's ``¬φ_a`` fallback edge fire (route to the vacuous
    accepting state) when the guard attribute is absent, rather than
    leaving the activation event with no firing edge.

    NOTE: :class:`EqLiteral` keeps the opposite convention (absent =
    does not satisfy). The asymmetry is intentional — ``Eq`` and this
    ``NotEq`` must partition *every* concrete symbol (present-equal vs.
    present-unequal-or-absent) so the activation split is both disjoint
    and total.

    Conjunction with another literal on the *same* attribute uses
    the closure rules in :func:`_normalise`:

    ============== ====================== ================================
    self           other (same attr)      result
    ============== ====================== ================================
    NotEq(v)       EqLit(w)               EqLit(w) if v ≠ w, else UNSAT
    NotEq(v)       NotEq(w)               NotEq(v) if v == w, else NotIn({v,w})
    NotEq(v)       NotIn(S)               NotIn(S ∪ {v})
    ============== ====================== ================================
    """

    attr: str
    value: Hashable

    def __post_init__(self) -> None:
        if isinstance(self.value, float) and self.value != self.value:
            raise ValueError(
                f"NotEqLiteral value is NaN; NaN comparisons are not "
                f"reflexive and would break the algebra's invariants."
            )

    def __eq__(self, other: object) -> bool:
        # See EqLiteral.__eq__ for rationale (hot path in minimise()).
        if type(other) is not NotEqLiteral:
            return False
        return self.attr == other.attr and self.value == other.value

    def __hash__(self) -> int:
        return hash(self.attr) ^ hash(self.value) ^ 0x6e65  # 'ne'

    def implies(self, other: "Literal") -> bool:
        """``self ⊨ other`` for literals on the same attribute.

        Sound but not complete. ``NotEq(v)`` implies:

        * Another ``NotEq(v)`` (same).
        * ``NotIn(S)`` if ``S = {v}`` (degenerate: NotEq is a NotIn
          singleton).

        It does NOT imply:

        * ``EqLit(w)`` (NotEq admits any value other than v; that's
          a wider set than {w}).
        * ``NotIn(S)`` for ``S`` strictly containing more than {v}
          (NotEq admits values in S \\ {v}, which violate NotIn).
        """
        if self.attr != other.attr:
            return False
        if isinstance(other, NotEqLiteral):
            return self.value == other.value
        if isinstance(other, NotInLiteral):
            return other.values == frozenset({self.value})
        return False

    def evaluate(self, assignment: DataAssignment) -> bool:
        # Total complement of EqLiteral: a present value != self.value
        # satisfies it, AND an absent/None attribute satisfies it too
        # (closed-domain semantics — "no value" is "not self.value").
        # This is what makes the ¬φ_a activation-split fallback edge a
        # total complement, so an activation event whose guard attribute
        # is missing routes to the vacuous accepting state instead of
        # getting stuck. See the class docstring.
        v = assignment.get(self.attr)
        if v is None:
            return True
        return v != self.value

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.attr}≠{self.value!r}"


@dataclass(frozen=True, slots=True)
class NotInLiteral:
    """Set-exclusion: ``event[attr] ∉ values``.

    The merge type that arises when two :class:`NotEqLiteral` on the
    same attribute are conjoined: ``NotEq(a) ∧ NotEq(b) = NotIn({a, b})``.
    Carries a frozenset of forbidden values. Like :class:`NotEqLiteral`
    (of which it is a conjunction), it is a **total complement**: a
    missing/``None`` attribute **satisfies** it (absent is "not in" any
    set of concrete values). This keeps ``¬φ_a`` vacuous semantics total
    after ``intersection`` merges several same-attribute ``NotEqLiteral``
    fallback edges into one ``NotInLiteral``.

    A ``NotInLiteral`` with an empty ``values`` set is the universal
    constraint (excludes nothing) — :func:`_normalise` should
    eliminate it. A ``NotInLiteral`` whose ``values`` covers the
    entire observed value domain is unsatisfiable, but detecting
    that requires a value-domain parameter the caller may or may
    not pass; without it, we treat the literal as abstractly
    satisfiable.
    """

    attr: str
    values: frozenset[Hashable]

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError(
                "NotInLiteral with empty values is the universal "
                "constraint and should be expressed via the empty "
                "ConjPred (ConjPred.universal()) instead. _normalise "
                "drops empty NotInLiterals automatically; direct "
                "construction must provide at least one value."
            )
        for v in self.values:
            if isinstance(v, float) and v != v:
                raise ValueError(
                    f"NotInLiteral values contain NaN; NaN comparisons "
                    f"are not reflexive and would break the algebra."
                )

    def implies(self, other: "Literal") -> bool:
        """``self ⊨ other`` for literals on the same attribute.

        ``NotIn(S)`` implies:

        * Another ``NotIn(T)`` if ``T ⊆ S`` (excluding more is
          stricter; if self excludes everything in T, self ⊨ T).
        * ``NotEq(v)`` if ``v ∈ S`` (excluding v is implied by
          excluding the wider set S).
        * Nothing else in general.
        """
        if self.attr != other.attr:
            return False
        if isinstance(other, NotInLiteral):
            return other.values <= self.values
        if isinstance(other, NotEqLiteral):
            return other.value in self.values
        return False

    def evaluate(self, assignment: DataAssignment) -> bool:
        # Total complement, consistent with NotEqLiteral (which NotInLiteral
        # is a conjunction of): a present value not in the forbidden set
        # satisfies it, AND an absent/None attribute satisfies it too
        # ("no value" is not in any set of concrete values). This keeps the
        # ¬φ_a vacuous semantics total after `intersection` merges several
        # same-attribute NotEqLiterals into a NotInLiteral. See NotEqLiteral.
        v = assignment.get(self.attr)
        if v is None:
            return True
        return v not in self.values

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        items = ",".join(sorted(repr(x) for x in self.values))
        return f"{self.attr}∉{{{items}}}"


# Type alias for an atomic data predicate.
Literal: TypeAlias = EqLiteral | NotEqLiteral | NotInLiteral


# ---------------------------------------------------------------------------
# ConjPred — conjunction of atoms
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConjPred:
    """Conjunction of atomic predicates (data constraints).

    Internally normalises to per-attribute "tight" atoms: at most one
    :class:`EqLiteral` per attribute, and an accumulated set of
    forbidden values (from :class:`NotEqLiteral` / :class:`NotInLiteral`)
    per attribute. An ``EqLiteral`` whose value is forbidden collapses
    to the unsatisfiable conjunction; otherwise the eq subsumes the
    forbidden set on that attribute.

    The unsatisfiable conjunction is represented by the sentinel
    :data:`UNSAT`; any operation producing an unsatisfiable result
    returns ``UNSAT`` directly. Callers check via :func:`is_satisfiable`
    or by identity (``c is UNSAT``).
    """

    # Canonical form: frozenset of literals after normalisation. UNSAT is
    # a singleton with a special marker.
    literals: frozenset[Literal] = field(default_factory=frozenset)
    _unsat: bool = False

    @staticmethod
    def universal() -> "ConjPred":
        """The empty conjunction — true on every concrete assignment."""
        return ConjPred(frozenset())

    @staticmethod
    def unsat() -> "ConjPred":
        """The unsatisfiable conjunction — true on no concrete assignment."""
        return UNSAT

    @staticmethod
    def of(*literals: Literal) -> "ConjPred":
        """Build from a varargs list of literals, normalising on the way in."""
        return _normalise(literals)

    def is_universal(self) -> bool:
        return not self._unsat and not self.literals

    def is_satisfiable(self) -> bool:
        """A normalised ConjPred is satisfiable iff it isn't ``UNSAT``.

        Normalisation already collapses unsat conjunctions (range-vs-eq
        mismatch, two eq atoms with different values on the same attr,
        empty range) to ``UNSAT``. So this is effectively the unsat flag.
        """
        return not self._unsat

    def conjunction(self, other: "ConjPred") -> "ConjPred":
        """Return ``self ∧ other``, normalised to canonical form."""
        if self._unsat or other._unsat:
            return UNSAT
        # Fast paths: universal operand, identical operands. Both are
        # extremely common on the is_subset_on_the_fly / intersection
        # hot path and avoid the per-attribute normalisation cost.
        if not self.literals:
            return other
        if not other.literals:
            return self
        if self.literals == other.literals:
            return self
        return _normalise_chain(self.literals, other.literals)

    def is_subset(self, other: "ConjPred") -> bool:
        """``self ⊨ other``: every assignment satisfying ``self`` satisfies ``other``.

        Sound but not complete in the most general case (cf. the
        non-DNF design): for every atom in ``other`` we must find an
        atom in ``self`` (on the same attribute) that implies it.
        Universal ``other`` is implied by anything; ``self`` unsat
        vacuously implies anything.
        """
        if self._unsat:
            return True
        if other._unsat:
            return False
        for o_lit in other.literals:
            if not any(s_lit.implies(o_lit) for s_lit in self.literals):
                return False
        return True

    def evaluate(self, assignment: DataAssignment) -> bool:
        """Does the assignment satisfy every atom?"""
        if self._unsat:
            return False
        return all(a.evaluate(assignment) for a in self.literals)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        if self._unsat:
            return "⊥"
        if not self.literals:
            return "⊤"
        return "∧".join(sorted(str(a) for a in self.literals))


def _normalise_chain(a: Iterable[Literal], b: Iterable[Literal]) -> ConjPred:
    """``_normalise`` over the concatenation of two iterables.

    Avoids the ``tuple(a) + tuple(b)`` construction that
    :meth:`ConjPred.conjunction` previously paid for every conjunction
    on the hot path. Same semantics as ``_normalise(chain(a, b))``.
    """
    from itertools import chain
    return _normalise(chain(a, b))


def _normalise(literals: Iterable[Literal]) -> ConjPred:
    """Collapse a list of literals into canonical per-attribute form.

    Per-attribute closure rules (the algebra extension that makes
    categorical guards first-class):

    Within a single attribute we track two components:

    * one ``EqLiteral`` (the strongest possible equality binding);
    * one accumulated set of forbidden values from ``NotEqLiteral``
      and ``NotInLiteral`` (their union — the larger the set, the
      stricter the exclusion).

    Once collected, we cross-check for unsatisfiability:

    * Two ``EqLiteral``s with different values → UNSAT.
    * ``EqLiteral(v)`` + forbidden ``S`` → UNSAT iff ``v ∈ S``; else
      drop the forbidden set (eq subsumes it).

    A forbidden set that grew empty after merge collapses (it
    constrains nothing).
    """
    eq_by_attr: dict[str, EqLiteral] = {}
    forbidden_by_attr: dict[str, set] = {}

    for a in literals:
        if isinstance(a, EqLiteral):
            if a.attr in eq_by_attr:
                if eq_by_attr[a.attr].value != a.value:
                    return UNSAT
                # same eq, no-op
            else:
                eq_by_attr[a.attr] = a
        elif isinstance(a, NotEqLiteral):
            forbidden_by_attr.setdefault(a.attr, set()).add(a.value)
        elif isinstance(a, NotInLiteral):
            forbidden_by_attr.setdefault(a.attr, set()).update(a.values)
        else:  # pragma: no cover - exhaustive guard
            raise TypeError(f"unsupported literal type: {type(a).__name__}")

    # Cross-check.
    # EqLiteral vs forbidden set: eq's value must NOT be in the
    # forbidden set; if so, drop the forbidden set (eq subsumes).
    for attr, eq in eq_by_attr.items():
        if attr in forbidden_by_attr:
            if eq.value in forbidden_by_attr[attr]:
                return UNSAT
            del forbidden_by_attr[attr]

    canonical: list[Literal] = list(eq_by_attr.values())
    for attr, forbidden in forbidden_by_attr.items():
        if not forbidden:
            continue  # universal exclusion → constrains nothing
        if len(forbidden) == 1:
            (only,) = forbidden
            canonical.append(NotEqLiteral(attr, only))
        else:
            canonical.append(NotInLiteral(attr, frozenset(forbidden)))

    return ConjPred(frozenset(canonical))


#: Sentinel for the unsatisfiable conjunction.
UNSAT = ConjPred(frozenset(), _unsat=True)


# ---------------------------------------------------------------------------
# Predicate — (activity_literal, ConjPred)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Predicate:
    """An SFA transition guard: ``activity == act ∧ ConjPred(data)``.

    Construction never produces an unsatisfiable activity literal — an
    empty string is allowed and treated as a real literal. The
    satisfiability of the predicate is driven entirely by the
    ``data`` ConjPred.
    """

    activity: str
    data: ConjPred = field(default_factory=ConjPred.universal)

    @staticmethod
    def of(activity: str, *literals: Literal) -> "Predicate":
        """Convenience: ``Predicate.of("A", EqLiteral("amount", 1000))``."""
        return Predicate(activity, ConjPred.of(*literals))

    def conjunction(self, other: "Predicate") -> "Predicate | None":
        """Return ``self ∧ other``, or ``None`` if unsatisfiable.

        Activity short-circuit (cheap, common): different activity
        literals are immediately unsatisfiable. Otherwise data
        constraints are conjoined; the result is ``None`` if the data
        conjunction is unsatisfiable.
        """
        if self.activity != other.activity:
            return None
        merged = self.data.conjunction(other.data)
        if not merged.is_satisfiable():
            return None
        return Predicate(self.activity, merged)

    def is_satisfiable(self) -> bool:
        """A predicate is satisfiable iff its data conjunction is."""
        return self.data.is_satisfiable()

    def is_subset(self, other: "Predicate") -> bool:
        """``self ⊨ other``: every concrete symbol matching ``self`` matches ``other``.

        Different activities → ``False`` (they're disjoint). Same
        activity → reduce to data subset.
        """
        if self.activity != other.activity:
            return False
        return self.data.is_subset(other.data)

    def is_universal_for(self, alphabet: Iterable[str]) -> bool:
        """A predicate cannot be universal over a multi-activity alphabet.

        ``has_letter`` is per-symbol; "universal" only makes sense
        relative to a fixed alphabet. A predicate is universal *for an
        alphabet of one activity* iff its data constraint is universal.

        Provided as a convenience; encoders typically build a
        per-activity wildcard set rather than relying on this.
        """
        alpha = list(alphabet)
        if len(alpha) != 1 or alpha[0] != self.activity:
            return False
        return self.data.is_universal()

    def is_equal(self, other: "Predicate") -> bool:
        """Structural equality on activity + data atoms."""
        return self.activity == other.activity and self.data == other.data

    def has_letter(self, symbol: ConcreteSymbol) -> bool:
        """Does this predicate fire on a given concrete symbol?"""
        sym_activity, sym_data = symbol
        if sym_activity != self.activity:
            return False
        return self.data.evaluate(sym_data)

    def negation(self, alphabet: Iterable[str]) -> list["Predicate"]:
        """De Morgan negation, expanded over a fixed activity alphabet.

        Returns a list of predicates whose disjunction equals the
        negation of ``self``, **and whose pairwise conjunctions are
        unsatisfiable** (the disjuncts are disjoint by construction).
        The disjoint-partition property is required so that an
        encoder using this method to build a "guard fails" branch
        can preserve determinism — overlapping disjuncts would
        produce non-deterministic SFAs.

        **Precondition for the disjoint-partition contract.** Every
        concrete symbol ``(activity, data)`` fed to ``has_letter``
        must have ``data`` populated for any attribute referenced by
        the predicate or any of its negation branches. Real SFA
        traces produced by the encoder layer satisfy this by
        construction: encoders restrict the alphabet to
        ``activity × observed-attribute-domain``, and concrete
        events always carry the relevant data attributes. Synthetic
        test symbols with missing attributes (e.g. ``("A", {})``
        when the predicate references ``"x"``) violate the
        precondition: both ``has_letter(p, sym)`` and
        ``has_letter(¬p, sym)`` return False on a missing-attribute
        symbol because the convention is "missing attribute → False
        regardless of polarity" (see ``EqLiteral.evaluate``).

        For each activity ``b`` in the alphabet:

        * if ``b != self.activity``: emit ``Predicate(b, ⊤)`` —
          all concrete symbols with that activity are in the
          negation. Disjoint with everything else (different
          activity literal).

        * if ``b == self.activity``: use the **first-failing-atom**
          decomposition (canonical disjoint expansion of
          ``¬(a1 ∧ a2 ∧ … ∧ an)``):

          .. code-block:: text

              ¬a1 ∨ (a1 ∧ ¬a2) ∨ (a1 ∧ a2 ∧ ¬a3) ∨ …
                  ∨ (a1 ∧ … ∧ a_{n-1} ∧ ¬an)

          Each branch fixes the index of the first failing atom; the
          branches are mutually exclusive by construction.

        Per-literal negations:

        * ``¬EqLiteral(v)`` → ``[NotEqLiteral(v)]``
        * ``¬NotEqLiteral(v)`` → ``[EqLiteral(v)]``
        * ``¬NotInLiteral(S)`` → ``[EqLiteral(v) for v in S]``
          (one branch per disallowed value; pairwise disjoint).

        See :func:`_negate_literal` for the implementation.
        """
        # Special case: an unsatisfiable predicate matches nothing, so
        # its negation is the entire alphabet × all data assignments.
        if not self.data.is_satisfiable():
            return [Predicate(b, ConjPred.universal()) for b in alphabet]

        result: list[Predicate] = []
        for b in alphabet:
            if b != self.activity:
                result.append(Predicate(b, ConjPred.universal()))
            else:
                result.extend(_negate_same_activity(b, self.data))
        return result

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        if self.data.is_universal():
            return f"act={self.activity}"
        return f"act={self.activity}∧{self.data}"


# ---------------------------------------------------------------------------
# Helpers used by Predicate.negation
# ---------------------------------------------------------------------------


def _negate_literal(literal: Literal) -> list[Literal]:
    """Return disjoint literals that together form ``¬literal``.

    The negation of one literal is in general a *disjunction* of
    other literals — a single ConjPred can't represent it because
    the algebra is conjunction-only by design. We return a list
    whose disjunction equals the negation, and whose elements are
    pairwise disjoint by construction.

    Per literal type:

    * ``EqLiteral(v)``       → ``[NotEqLiteral(v)]``
    * ``NotEqLiteral(v)``    → ``[EqLiteral(v)]``
    * ``NotInLiteral(S)``    → ``[EqLiteral(v) for v in S]`` — one
      per disallowed value, disjoint.

    Used by :func:`_negate_same_activity` to build the same-activity
    branch of :meth:`Predicate.negation` via the first-failing-atom
    decomposition.
    """
    if isinstance(literal, EqLiteral):
        return [NotEqLiteral(literal.attr, literal.value)]
    if isinstance(literal, NotEqLiteral):
        return [EqLiteral(literal.attr, literal.value)]
    if isinstance(literal, NotInLiteral):
        return [EqLiteral(literal.attr, v) for v in literal.values]
    raise TypeError(  # pragma: no cover - exhaustive guard
        f"unknown literal: {type(literal).__name__}"
    )


def _negate_same_activity(
    activity: str, data: ConjPred
) -> list["Predicate"]:
    """Return the same-activity branch of ``Predicate(activity, data).negation``.

    Implements the **first-failing-atom decomposition** of
    ``¬(a_1 ∧ a_2 ∧ … ∧ a_n)``:

    .. code-block:: text

        ¬a_1 ∨ (a_1 ∧ ¬a_2) ∨ (a_1 ∧ a_2 ∧ ¬a_3) ∨ …
            ∨ (a_1 ∧ … ∧ a_{n-1} ∧ ¬a_n)

    Branches are pairwise disjoint by construction (each fixes a
    different "first failing" atom index); ``¬a_i`` is itself
    expanded into the disjoint disjunction returned by
    :func:`_negate_literal`.

    For a universal data (no atoms), returns ``[]`` — the same-
    activity contribution to the negation is empty (every concrete
    symbol with this activity satisfies the original predicate, so
    none satisfy its negation).
    """
    if data.is_universal():
        return []
    # Order matters for the prefix conjunction; sort by attr-name +
    # repr to get a deterministic order across runs.
    ordered_atoms = sorted(data.literals, key=lambda a: (a.attr, str(a)))
    result: list[Predicate] = []
    for i, atom_i in enumerate(ordered_atoms):
        prefix = ordered_atoms[:i]  # the a_1..a_{i-1} conjunction
        for negated_half in _negate_literal(atom_i):
            branch_atoms = list(prefix) + [negated_half]
            branch_data = ConjPred.of(*branch_atoms)
            if branch_data.is_satisfiable():
                result.append(Predicate(activity, branch_data))
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    "Literal",
    "ConcreteSymbol",
    "ConjPred",
    "DataAssignment",
    "EqLiteral",
    "NotEqLiteral",
    "NotInLiteral",
    "Predicate",
    "UNSAT",
]
