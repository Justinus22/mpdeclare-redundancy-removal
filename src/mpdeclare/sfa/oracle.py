"""Bounded-trace test oracle for SFAs.

Given an SFA and a "ground-truth" classifier (e.g. a hand-written
regex matcher or a different SFA encoding), enumerate every concrete
trace up to a fixed length over a fixed alphabet of concrete symbols,
and assert the SFA agrees with the classifier on each.

Used to validate:

* Encoder correctness (each Declare-template SFA agrees with its
  reference regex on traces up to length 6 — see ``tests/sfa/test_sfa.py``).
* Product correctness (intersection-of-SFAs agrees with intersection
  of classifier predicates).
* Complement / equivalence sanity (round-trips).

**Cost.** The trace count is ``|Σ|^≤max_len = 1 + |Σ| + |Σ|² + …``.
For a typical small test alphabet (``|Σ| = 9`` — three activities ×
three data values, ``max_len = 6``) this is ~1M traces; SFA acceptance
is ~30 ns per symbol, so the full pass runs in 1–2 seconds. Smaller
alphabets and lengths are faster; the oracle is meant to run on every
CI pass.

What the oracle does **not** catch:

* Performance regressions — separate benchmark layer.
* Bugs that only manifest on traces longer than ``max_len``.
* Predicate-evaluation bugs that only show up on data values absent
  from the test alphabet (e.g. interval bound mishandling at
  ±infinity if no such value is enumerated).

Workarounds: pick alphabet symbols that span the relevant predicate
boundaries, and bump ``max_len`` selectively for targeted edge cases.
"""

from __future__ import annotations

from itertools import product
from typing import Callable, Iterator, Sequence

from mpdeclare.sfa.automaton import SFA
from mpdeclare.sfa.predicates import ConcreteSymbol


def enumerate_traces(
    alphabet: Sequence[ConcreteSymbol],
    max_len: int,
) -> Iterator[list[ConcreteSymbol]]:
    """Yield every trace of length ``0..max_len`` (inclusive) over ``alphabet``.

    Order: shortest first (length 0, then 1, then 2, …). Within a
    length, lexicographic by alphabet position.
    """
    if max_len < 0:
        raise ValueError(f"max_len must be ≥ 0, got {max_len}")
    for n in range(max_len + 1):
        if n == 0:
            yield []
            continue
        for combo in product(alphabet, repeat=n):
            yield list(combo)


def assert_equivalent_to_oracle(
    sfa: SFA,
    oracle: Callable[[list[ConcreteSymbol]], bool],
    alphabet: Sequence[ConcreteSymbol],
    max_len: int = 6,
) -> None:
    """Assert ``sfa.accepts(t) == oracle(t)`` for every bounded trace.

    On disagreement, raises :class:`AssertionError` with the first
    offending trace and both verdicts. The trace is short by
    construction (≤ ``max_len`` symbols) so the failure message is
    actionable.
    """
    for trace in enumerate_traces(alphabet, max_len):
        sfa_verdict = sfa.accepts(trace)
        oracle_verdict = oracle(trace)
        if sfa_verdict != oracle_verdict:
            raise AssertionError(
                f"SFA disagrees with oracle on trace {trace!r}: "
                f"SFA={sfa_verdict}, oracle={oracle_verdict}"
            )


def find_disagreement(
    sfa_a: SFA,
    sfa_b: SFA,
    alphabet: Sequence[ConcreteSymbol],
    max_len: int = 6,
) -> list[ConcreteSymbol] | None:
    """Return the first bounded trace where ``sfa_a`` and ``sfa_b`` disagree, or ``None``.

    Symmetric counterpart to :func:`assert_equivalent_to_oracle`;
    used by product / equivalence tests to compare two SFAs without
    a hand-rolled oracle classifier.
    """
    for trace in enumerate_traces(alphabet, max_len):
        if sfa_a.accepts(trace) != sfa_b.accepts(trace):
            return trace
    return None


__all__ = [
    "assert_equivalent_to_oracle",
    "enumerate_traces",
    "find_disagreement",
]
