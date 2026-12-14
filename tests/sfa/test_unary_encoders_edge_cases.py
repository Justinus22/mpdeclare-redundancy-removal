"""Oracle-free tests for the unary encoders (existence / init / end, strict +
vacuous) and their boundary conventions.

GROUND TRUTH is raw Declare LTLf-on-finite-traces semantics computed BY HAND
for each explicit trace, plus the empty-trace conventions stated verbatim in
each encoder's docstring in ``encode.py``:

* ``encode_existence_n1`` (strict/Schönig): φ_a NARROWS the witness. Accepts ε?
  No — needs at least one qualifying occurrence. The vacuous variant
  accepts ε, the STRICT existence_n1 rejects it (no occurrence). Both are pinned
  from the encoders' documented semantics.
* ``encode_init`` / ``encode_end`` (strict): REJECT ε (no boundary event).
* ``encode_init_vacuous`` / ``encode_end_vacuous`` / ``encode_existence_n1_vacuous``:
  ACCEPT ε (vacuous).

All assertions go through ``SFA.accepts`` on explicit concrete traces — never
``is_subset_on_the_fly``.
"""

from __future__ import annotations

import pytest

from mpdeclare.sfa import ConjPred, EqLiteral
from mpdeclare.sfa.encode import (
    encode_end,
    encode_end_vacuous,
    encode_existence_n1,
    encode_existence_n1_vacuous,
    encode_init,
    encode_init_vacuous,
)

CAT = ConjPred.of(EqLiteral("role", "mgr"))
HI = {"role": "mgr"}
LO = {"role": "clerk"}
NO: dict = {}


# ---------------------------------------------------------------------------
# Existence(n=1) strict — empty trace, witness, φ_a narrows
# ---------------------------------------------------------------------------


def test_existence_strict_empty_trace_rejected():
    """Strict Existence(X): ε rejected (no occurrence).

    Hand truth: "at least one X" is false on the empty trace. The initial
    state q0 is NON-accepting; only q1 (≥1 witness) accepts.
    """
    assert not encode_existence_n1("X", []).accepts([])


def test_existence_strict_witness():
    """One X occurrence → accepted; a trace of only others → rejected."""
    sfa = encode_existence_n1("X", ["Y"])
    assert sfa.accepts([("X", NO)])
    assert sfa.accepts([("Y", NO), ("X", NO)])  # witness after pending others
    assert not sfa.accepts([("Y", NO), ("Y", NO)])  # no X at all


def test_existence_strict_phi_a_narrows_witness():
    """Strict Existence(X | role=mgr): φ_a NARROWS — only a matching X counts.

    Hand truth (Schönig): the witness must be an X AND satisfy φ_a. An X with
    role=clerk is NOT a witness; a trace with only such X's is rejected.
    """
    sfa = encode_existence_n1("X", [], phi_a=CAT)
    assert sfa.accepts([("X", HI)])  # qualifying witness
    assert not sfa.accepts([("X", LO)])  # non-qualifying X → still need a witness
    assert not sfa.accepts([("X", NO)])  # absent guard attr → not a witness
    assert sfa.accepts([("X", LO), ("X", HI)])  # second X qualifies


# ---------------------------------------------------------------------------
# Existence(n=1) vacuous — empty trace, gate-case vacuity
# ---------------------------------------------------------------------------


def test_existence_vacuous_empty_trace_accepted():
    """Vacuous Existence: ε accepted (q_init is accepting)."""
    assert encode_existence_n1_vacuous("X", []).accepts([])
    assert encode_existence_n1_vacuous("X", [], phi_a=CAT).accepts([])


def test_existence_vacuous_gate_case_vacuity():
    """Vacuous Existence(X | role=mgr): φ_a GATES the case.

    Hand truth: when the case fails φ_a (first observed event has role=clerk),
    the constraint is vacuously satisfied — NO witness X required. When the
    case satisfies φ_a, a witness X is required.
    """
    sfa = encode_existence_n1_vacuous("X", ["Y"], phi_a=CAT)
    # Case fails φ_a (a Y with role=clerk): vacuous, no X needed.
    assert sfa.accepts([("Y", LO)])
    # Case satisfies φ_a (a Y with role=mgr): witness X now required.
    assert not sfa.accepts([("Y", HI)])  # φ_a case, no witness → reject
    assert sfa.accepts([("Y", HI), ("X", NO)])  # witness obtained
    # A qualifying X directly obtains the witness.
    assert sfa.accepts([("X", HI)])


def test_existence_strict_vs_vacuous_language_asymmetry():
    """Concrete trace that the vacuous accepts but the strict rejects.

    Hand truth: trace [Y with role=clerk] (one non-X event, case fails φ_a).
      - strict Existence(X | mgr): no qualifying X witness → REJECT.
      - vacuous Existence(X | mgr): case fails φ_a → vacuously ACCEPT.
    This demonstrates L_strict ⊊ L_vacuous WITHOUT is_subset_on_the_fly.
    """
    strict = encode_existence_n1("X", ["Y"], phi_a=CAT)
    vac = encode_existence_n1_vacuous("X", ["Y"], phi_a=CAT)
    trace = [("Y", LO)]
    assert not strict.accepts(trace)
    assert vac.accepts(trace)


# ---------------------------------------------------------------------------
# Init strict — empty trace rejected; first event decides
# ---------------------------------------------------------------------------


def test_init_strict_empty_trace_rejected():
    """Strict Init(X): ε rejected (no boundary event)."""
    assert not encode_init("X", []).accepts([])


def test_init_strict_first_event_decides():
    """Hand truth: accepted iff the FIRST event is X; no second chance."""
    sfa = encode_init("X", ["Y"])
    assert sfa.accepts([("X", NO)])
    assert sfa.accepts([("X", NO), ("Y", NO)])  # first is X, rest irrelevant
    assert not sfa.accepts([("Y", NO), ("X", NO)])  # first is Y → dead


def test_init_strict_phi_a_on_first_event():
    """Strict Init(X | role=mgr): first event must be X AND satisfy φ_a.

    Hand truth: an X-first failing φ_a is non-qualifying → dead (no second
    chance), because strict φ_a narrows.
    """
    sfa = encode_init("X", ["Y"], phi_a=CAT)
    assert sfa.accepts([("X", HI)])
    assert not sfa.accepts([("X", LO)])  # X-first but φ_a fails → dead
    assert not sfa.accepts([("X", NO)])  # X-first, guard absent → dead


# ---------------------------------------------------------------------------
# Init vacuous — empty trace accepted; gate-case vacuity
# ---------------------------------------------------------------------------


def test_init_vacuous_empty_trace_accepted():
    """Vacuous Init: ε accepted (q_init accepting)."""
    assert encode_init_vacuous("X", []).accepts([])
    assert encode_init_vacuous("X", [], phi_a=CAT).accepts([])


def test_init_vacuous_gate_case_vacuity():
    """Vacuous Init(X | role=mgr): φ_a GATES the case.

    Hand truth:
      - First event X with role=mgr → satisfied (q_done).
      - First event X with role=clerk → case fails φ_a → vacuous accept.
      - First event Y with role=mgr → real Init violation (q_dead) → reject.
      - First event Y with role=clerk → case fails φ_a → vacuous accept.
    """
    sfa = encode_init_vacuous("X", ["Y"], phi_a=CAT)
    assert sfa.accepts([("X", HI)])  # X-first, φ_a holds
    assert sfa.accepts([("X", LO)])  # φ_a fails → vacuous
    assert not sfa.accepts([("Y", HI)])  # non-X first, φ_a holds → violation
    assert sfa.accepts([("Y", LO)])  # φ_a fails → vacuous


def test_init_strict_vs_vacuous_asymmetry():
    """Concrete trace vacuous accepts but strict rejects (no is_subset).

    Trace [Y with role=clerk]: non-X first.
      - strict Init(X | mgr): first event is not a qualifying X → reject.
      - vacuous Init(X | mgr): case fails φ_a → vacuous accept.
    Also ε: strict rejects, vacuous accepts.
    """
    strict = encode_init("X", ["Y"], phi_a=CAT)
    vac = encode_init_vacuous("X", ["Y"], phi_a=CAT)
    assert not strict.accepts([("Y", LO)])
    assert vac.accepts([("Y", LO)])
    assert not strict.accepts([])
    assert vac.accepts([])


# ---------------------------------------------------------------------------
# End strict — empty trace rejected; last event decides (q1 not a sink)
# ---------------------------------------------------------------------------


def test_end_strict_empty_trace_rejected():
    """Strict End(X): ε rejected (no last event)."""
    assert not encode_end("X", []).accepts([])


def test_end_strict_last_event_decides():
    """Hand truth: accepted iff the LAST event is X. q1 is NOT a sink — a
    non-X after an X demotes back to q0.
    """
    sfa = encode_end("X", ["Y"])
    assert sfa.accepts([("X", NO)])
    assert sfa.accepts([("Y", NO), ("X", NO)])  # ends on X
    assert not sfa.accepts([("X", NO), ("Y", NO)])  # ends on Y
    assert sfa.accepts([("X", NO), ("Y", NO), ("X", NO)])  # back to X at the end


def test_end_strict_phi_a_on_last_event():
    """Strict End(X | role=mgr): the last event must be X AND satisfy φ_a.

    Hand truth: an X-last failing φ_a is not qualifying → the "last qualifying"
    status is not set → reject.
    """
    sfa = encode_end("X", ["Y"], phi_a=CAT)
    assert sfa.accepts([("X", HI)])
    assert not sfa.accepts([("X", LO)])  # X-last but φ_a fails
    assert not sfa.accepts([("X", NO)])  # X-last, guard absent


# ---------------------------------------------------------------------------
# End vacuous — empty trace accepted; gate-case vacuity; pending re-decides
# ---------------------------------------------------------------------------


def test_end_vacuous_empty_trace_accepted():
    """Vacuous End: ε accepted."""
    assert encode_end_vacuous("X", []).accepts([])
    assert encode_end_vacuous("X", [], phi_a=CAT).accepts([])


def test_end_vacuous_gate_case_vacuity_and_pending_redecide():
    """Vacuous End(X | role=mgr): φ_a GATES the case (decided by first event).

    Hand truth:
      - First event fails φ_a (role=clerk) → q_vacuous sink → accept regardless
        of the rest.
      - First event satisfies φ_a → strict End applies: accept iff LAST event is
        X. The pending state re-decides as the trace progresses.
    """
    sfa = encode_end_vacuous("X", ["Y"], phi_a=CAT)
    # Case fails φ_a on first event: vacuous accept regardless of tail.
    assert sfa.accepts([("Y", LO)])
    assert sfa.accepts([("Y", LO), ("Y", NO)])  # still vacuous sink
    # Case satisfies φ_a on first event: strict End now applies.
    assert sfa.accepts([("X", HI)])  # first (and last) is X
    assert not sfa.accepts([("X", HI), ("Y", NO)])  # φ_a case, ends on Y → reject
    assert sfa.accepts([("X", HI), ("Y", NO), ("X", NO)])  # re-decides back to X


def test_end_strict_vs_vacuous_asymmetry():
    """Concrete trace vacuous accepts but strict rejects.

    Trace [Y with role=clerk]: ends on Y, and φ_a fails on the case.
      - strict End(X | mgr): last event is not a qualifying X → reject.
      - vacuous End(X | mgr): case fails φ_a → vacuous accept.
    """
    strict = encode_end("X", ["Y"], phi_a=CAT)
    vac = encode_end_vacuous("X", ["Y"], phi_a=CAT)
    assert not strict.accepts([("Y", LO)])
    assert vac.accepts([("Y", LO)])


# ---------------------------------------------------------------------------
# No-guard: vacuous variants still differ from strict on ε, agree otherwise.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strict_enc,vac_enc",
    [(encode_init, encode_init_vacuous), (encode_end, encode_end_vacuous)],
    ids=["init", "end"],
)
def test_unguarded_vacuous_differs_only_on_empty_trace(strict_enc, vac_enc):
    """With no φ_a: vacuous accepts ε, strict rejects ε; they agree on non-ε.

    Hand truth from the docstrings: the vacuous encoders adopt the
    existence-vacuous ε convention (accept) even unguarded, while strict
    Init/End reject ε; on non-empty traces they coincide under no guard.
    """
    s = strict_enc("X", ["Y"])
    v = vac_enc("X", ["Y"])
    assert not s.accepts([])
    assert v.accepts([])
    for trace in (
        [("X", NO)],
        [("Y", NO), ("X", NO)],
        [("X", NO), ("Y", NO)],
    ):
        assert s.accepts(trace) == v.accepts(trace), trace


# ---------------------------------------------------------------------------
# Determinism + completeness for the unary guarded encoders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "enc",
    [encode_existence_n1, encode_init, encode_end],
    ids=lambda f: f.__name__,
)
def test_unary_strict_guarded_deterministic_complete(enc):
    sfa = enc("X", ["Y"], phi_a=CAT)
    assert sfa.is_deterministic(), f"{enc.__name__}: guard split broke determinism"
    assert sfa.is_complete(["X", "Y"]), f"{enc.__name__}: guard split left a gap"


@pytest.mark.parametrize(
    "enc",
    [encode_existence_n1_vacuous, encode_init_vacuous, encode_end_vacuous],
    ids=lambda f: f.__name__,
)
def test_unary_vacuous_guarded_deterministic_complete(enc):
    sfa = enc("X", ["Y"], phi_a=CAT)
    assert sfa.is_deterministic(), f"{enc.__name__}: guard split broke determinism"
    assert sfa.is_complete(["X", "Y"]), f"{enc.__name__}: guard split left a gap"
