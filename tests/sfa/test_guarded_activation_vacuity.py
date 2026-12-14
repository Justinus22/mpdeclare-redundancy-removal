"""Regression tests for guarded-activation vacuity (the absent-attribute bug).

Ground truth: the SFA drawings of the guarded templates. The
guarded edge (``act = A ∧ φ_a`` for the Response family, ``act = B ∧ φ_a``
for the Precedence family) is drawn with its ``¬φ_a`` / ``else`` branch as a
**total complement** that keeps the run in an accepting state (vacuous
satisfaction). The complement is total over the closed value domain, so a
guard event whose attribute is **absent** must be treated as *not firing the
guard* → vacuously satisfied.

The bug these tests pin: guarded templates used to REJECT a trace whose guard
event lacked the attribute, because the ``¬φ_a`` fallback edge (built from
``NotEqLiteral``) evaluated ``False`` on a missing attribute just like the
positive edge, leaving the event with no firing edge. The fix makes
``NotEqLiteral.evaluate`` return ``True`` on an absent attribute (a total
complement of ``EqLiteral``), so the fallback fires and the event is vacuous.

These tests use the oracle-free ``SFA.accepts`` path on explicit traces — they
do NOT route through ``is_subset_on_the_fly`` (which shares the encoding and
would be circular).
"""

import pytest

from mpdeclare.sfa import ConjPred, EqLiteral
from mpdeclare.sfa.encode import (
    encode_alternate_precedence,
    encode_alternate_response,
    encode_chain_precedence,
    encode_chain_response,
    encode_precedence,
    encode_response,
)

GUARD = ConjPred.of(EqLiteral("role", "manager"))

# Response-family: guard gates the activation A; B must follow a qualifying A.
RESPONSE_ENCODERS = [
    encode_response,
    encode_chain_response,
    encode_alternate_response,
]
# Precedence-family: guard gates the TARGET B; a B satisfying φ_a must be
# preceded by an A. A B failing/absent φ_a is unrelated (vacuous). See
# tests/sfa/test_precedence_target_guard.py for the full guard-on-B semantics.
PRECEDENCE_ENCODERS = [
    encode_precedence,
    encode_chain_precedence,
    encode_alternate_precedence,
]


@pytest.mark.parametrize("enc", RESPONSE_ENCODERS, ids=lambda f: f.__name__)
def test_response_family_absent_guard_is_vacuous(enc):
    sfa = enc("A", "B", [], phi_a=GUARD, phi_tau=None)
    # Guard PRESENT-MATCHING: A activates, needs a following B.
    assert sfa.accepts([("A", {"role": "manager"}), ("B", {})])
    assert not sfa.accepts([("A", {"role": "manager"})])  # no B → violated
    # Guard PRESENT-MISMATCHED: A does not activate → vacuous accept.
    assert sfa.accepts([("A", {"role": "clerk"})])
    # Guard ABSENT (the bug): A has no `role` → must NOT activate → vacuous.
    assert sfa.accepts([("A", {})]), f"{enc.__name__}: absent guard must be vacuous"
    assert sfa.accepts([("A", {}), ("A", {})]), (
        f"{enc.__name__}: repeated absent-guard A must stay vacuous (no obligation)"
    )


@pytest.mark.parametrize("enc", PRECEDENCE_ENCODERS, ids=lambda f: f.__name__)
def test_precedence_family_absent_guard_is_vacuous(enc):
    sfa = enc("A", "B", [], phi_a=GUARD, phi_tau=None)
    # A guarded B (role=manager) preceded by an A satisfies precedence.
    assert sfa.accepts([("A", {}), ("B", {"role": "manager"})])
    # Guard PRESENT-MISMATCHED on B: a Low-ish B is not the activator →
    # unrelated event → accepted even without a preceding A.
    assert sfa.accepts([("B", {"role": "clerk"})])
    # Guard ABSENT on B: B has no `role` → not the activator → vacuous even
    # without a preceding A.
    assert sfa.accepts([("B", {})]), f"{enc.__name__}: absent-guard B must be vacuous"


@pytest.mark.parametrize(
    "enc", RESPONSE_ENCODERS + PRECEDENCE_ENCODERS, ids=lambda f: f.__name__
)
def test_guarded_split_is_deterministic_and_complete(enc):
    """The activation split must partition every symbol (disjoint + total).

    A missing-attribute symbol previously fired NO edge (the hole). After the
    fix every activation symbol fires exactly one edge, so the encoder output
    stays deterministic and complete over its alphabet.
    """
    sfa = enc("A", "B", [], phi_a=GUARD, phi_tau=None)
    assert sfa.is_deterministic(), f"{enc.__name__}: guarded split broke determinism"
    assert sfa.is_complete(["A", "B"]), (
        f"{enc.__name__}: guarded split left a gap (incomplete) — the absent-"
        f"attribute hole"
    )
