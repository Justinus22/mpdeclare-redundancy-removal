"""Symbolic Finite Automata (SFA) engine.

Self-contained: knows nothing about MP-Declare constraints. Can be
used independently as a generic SFA library.

Key types and functions
-----------------------
SFA, State, Edge           — automaton data structure
Predicate, ConjPred        — transition-guard algebra
EqLiteral, NotEqLiteral, NotInLiteral — atomic predicates
intersection, complement   — language operations
is_empty, is_trivial_language — acceptance tests
minimise                   — state minimisation (Hopcroft partition refinement)
is_subset_on_the_fly       — efficient subset check without materialising complement
canonical_minterm_rewrite  — edge compaction (Eq/NotEq Cartesian cover)

Encoders (one per Declare template)
------------------------------------
encode_response, encode_chain_response, encode_alternate_response
encode_precedence, encode_chain_precedence, encode_alternate_precedence
encode_chain_succession, encode_alternate_succession
encode_existence_n1, encode_existence_n1_vacuous
encode_init, encode_init_vacuous
encode_end, encode_end_vacuous
"""

from mpdeclare.sfa.automaton import Edge, SFA, State
from mpdeclare.sfa.canonical_minterm import (
    CollapseStats,
    canonical_minterm_rewrite,
)
from mpdeclare.sfa.encode import (
    encode_alternate_precedence,
    encode_alternate_response,
    encode_alternate_succession,
    encode_chain_precedence,
    encode_chain_response,
    encode_chain_succession,
    encode_end,
    encode_end_vacuous,
    encode_existence_n1,
    encode_existence_n1_vacuous,
    encode_init,
    encode_init_vacuous,
    encode_precedence,
    encode_response,
)
from mpdeclare.sfa.oracle import (
    assert_equivalent_to_oracle,
    enumerate_traces,
    find_disagreement,
)
from mpdeclare.sfa.predicates import (
    UNSAT,
    ConcreteSymbol,
    ConjPred,
    DataAssignment,
    EqLiteral,
    Literal,
    NotEqLiteral,
    NotInLiteral,
    Predicate,
)
from mpdeclare.sfa.product import (
    complement,
    extend_alphabet,
    intersection,
    is_empty,
    is_subset_on_the_fly,
    is_trivial_language,
    language_equivalent,
    language_subset,
    minimise,
)

__all__ = [
    "UNSAT",
    "CollapseStats",
    "ConcreteSymbol",
    "ConjPred",
    "DataAssignment",
    "Edge",
    "EqLiteral",
    "Literal",
    "NotEqLiteral",
    "NotInLiteral",
    "Predicate",
    "SFA",
    "State",
    "assert_equivalent_to_oracle",
    "canonical_minterm_rewrite",
    "complement",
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
    "enumerate_traces",
    "extend_alphabet",
    "find_disagreement",
    "intersection",
    "is_empty",
    "is_subset_on_the_fly",
    "is_trivial_language",
    "language_equivalent",
    "language_subset",
    "minimise",
]
