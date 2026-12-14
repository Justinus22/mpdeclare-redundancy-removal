"""Di Ciccio 2017 §5.2 sort framework for the incremental SFA reducer.

The paper defines four partial orders over MP-Declare constraints and
builds a strict total order by lexicographic composition (eq. 13). This
module implements those four orders plus a fifth (``locality``) that
improves SFA-product compactness by clustering constraints with the same
activity-pair × φ_a structure.

Partial orders
==============

``locality``
    Predicate-structure clustering (this paper, not in Di Ciccio 2017).
    Groups constraints whose successive merges keep the running SFA
    product compact. Two constraints are locality-equivalent iff they
    share the same sorted-events tuple AND the same φ_a predicate.
    Locality does not pick a winner *within* a class; it only ensures
    constraints in the same class sort consecutively.

    NOT part of the default sequence. This is an optional SFA-compactness
    lead available to callers who pass it explicitly; it is this paper's
    own key, not in Di Ciccio 2017.

``linkage``
    Degree-of-activation-linkage ``≤_⊞`` (Di Ciccio eq. 8/9).
    For a constraint C, count the target tasks a such that some other
    constraint shares C's activation. Higher count = preserved first
    (more downstream constraints depend on this activation).

``template``
    Template-type hierarchy ``≤_T`` (Di Ciccio §5.2).
    Preserved-first ranking:
    5. Position (Init, End)
    4. Cardinality (Existence)
    3. Coupling (Succession family — ActivationSide.Both)
    2. Unidirectional (Response / Precedence families)
    1. Negative (not in the current type system)

``subsumption``
    Within-template subsumption ``≤_w`` (Di Ciccio eq. 10).
    ``C ≤_w C'`` iff C's language is a subset of C''s language — i.e.,
    C is more specific and should be preserved first. For binary
    constraints: Direct ⊆ Alternate ⊆ Indirect. For unary: Init/End ⊆
    Existence(n=1).

``sigma_kappa_iota``
    Statistical fitness ``≤_σκι`` (Di Ciccio eq. 12). Pareto
    dominance on (σ, κ, ι). For the sort key, a lex refinement over
    (σ, κ, ι) is used — any Pareto-dominated pair is also lex-dominated
    under (σ, κ, ι).

    σ = ``support``, κ = ``confidence``,
    ι = ``population_support``.

``catalog_index``
    Catalog-position order. Lower index = preserved first.
    Used as the final tie-breaker to produce a deterministic total order.

Recommended composition::

    # Di Ciccio 2017's performance ordering ⟨≼_⤳, ≼_T⊑⟩: activation linkage
    # first (fastest product-automaton construction, IS2017 p. 47), then the
    # fused type+subsumption relation expanded into its two components.
    DI_CICCIO_SORT_SEQUENCE = ("linkage", "template", "subsumption")

Usage
=====

::

    from mpdeclare.redundancy.sort_framework import sort_constraints, DI_CICCIO_SORT_SEQUENCE
    sorted_constraints = sort_constraints(constraints, DI_CICCIO_SORT_SEQUENCE)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from mpdeclare.constraints import (
    ActivationSide,
    BinaryConstraint,
    BinaryTemplateType,
    AnnotatedConstraint,
    UnaryConstraint,
    UnaryTemplateType,
)

# Keep the old name importable for existing code.
MinedConstraint = AnnotatedConstraint


# Di Ciccio 2017's performance-oriented ordering: ⟨≼_⤳, ≼_T⊑⟩ — activation
# linkage first, then the fused type+subsumption relation (≼_T⊑, Di Ciccio
# eq. 11, expanded here into its two lexicographic components ``template``
# then ``subsumption``). Di Ciccio recommends linkage-first for the fastest
# computation: constraints with high activation linkage keep the product
# automaton small (IS2017 p. 47). No σκι key — that is his *fitness*-oriented
# lead, not the performance one. Ties beyond these keys fall back to Python's
# stable sort (input/catalog order).
DI_CICCIO_SORT_SEQUENCE: tuple[str, ...] = (
    "linkage",
    "template",
    "subsumption",
)


# ---------------------------------------------------------------------------
# Activation key — used by ≤_⊞ to group constraints by "same activation"
# ---------------------------------------------------------------------------


def _phi_a_key(cond) -> tuple | None:
    if cond is None:
        return None
    return (cond.attribute, cond.operator.value, cond.value)


def _activation_key(c: BinaryConstraint | UnaryConstraint) -> tuple:
    if isinstance(c, BinaryConstraint):
        if c.activity_activation == ActivationSide.Source:
            events = c.source_events
        elif c.activity_activation == ActivationSide.Target:
            events = c.target_events
        else:
            events = c.source_events + c.target_events
        return ("binary", c.activity_activation.value, tuple(events), _phi_a_key(c.activation_condition))
    if isinstance(c, UnaryConstraint):
        return ("unary", tuple(c.events), _phi_a_key(c.activation_condition))
    return ("other", repr(c))


def _target_events(c: BinaryConstraint | UnaryConstraint) -> tuple[str, ...]:
    if isinstance(c, BinaryConstraint):
        if c.activity_activation == ActivationSide.Source:
            return c.target_events
        if c.activity_activation == ActivationSide.Target:
            return c.source_events
        return c.source_events + c.target_events
    if isinstance(c, UnaryConstraint):
        return c.events
    return ()


# ---------------------------------------------------------------------------
# Locality key — predicate-structure clustering
# ---------------------------------------------------------------------------


def _phi_a_canonical(cond) -> str | None:
    if cond is None:
        return None
    return f"{cond.attribute}{cond.operator.value}{cond.value!r}"


def locality_key(c: BinaryConstraint | UnaryConstraint) -> tuple:
    """Return the locality class key for ``c``.

    The key is ``(sorted_events_tuple, phi_a_canonical)`` — sorted so
    that a Response(A→B) and a Precedence(A→B) share the same key and
    cluster together during the incremental SFA product walk.
    """
    if isinstance(c, BinaryConstraint):
        events = tuple(sorted(c.source_events + c.target_events))
        return (events, _phi_a_canonical(c.activation_condition))
    if isinstance(c, UnaryConstraint):
        events = tuple(sorted(c.events))
        return (events, _phi_a_canonical(c.activation_condition))
    return (("__other__", repr(c)), None)


def locality_classes(
    constraints: Sequence[AnnotatedConstraint],
) -> dict[tuple, list[AnnotatedConstraint]]:
    """Group ``constraints`` by their :func:`locality_key`.

    Returns a dict keyed by locality key whose values are lists of
    :class:`~mpdeclare.constraints.AnnotatedConstraint` in that class.
    """
    out: dict[tuple, list[AnnotatedConstraint]] = {}
    for m in constraints:
        out.setdefault(locality_key(m.constraint), []).append(m)
    return out


def _locality_sort_key(key: tuple) -> tuple:
    events, phi_a = key
    return (events, phi_a is None, phi_a if phi_a is not None else "")


# ---------------------------------------------------------------------------
# Sort context — set-level info needed by the partial orders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SortContext:
    """Precomputed set-level information for the partial orders.

    Built once per :func:`make_sort_key` call via :meth:`build`.

    Attributes
    ----------
    linkage_count:
        For each activation key, the number of distinct target tasks
        across all constraints in Γ.
    locality_class_id:
        Stable integer id per distinct locality class, assigned by
        reverse-lex on the locality-key tuples.
    graph_dfs_rank:
        DFS traversal rank per ``id(AnnotatedConstraint)``.
    input_index:
        Input-list position per ``id(AnnotatedConstraint)``, used as a
        fallback when ``index`` is not set.
    """

    linkage_count: dict[tuple, int] = field(default_factory=dict)
    locality_class_id: dict[tuple, int] = field(default_factory=dict)
    graph_dfs_rank: dict[int, int] = field(default_factory=dict)
    input_index: dict[int, int] = field(default_factory=dict)

    @classmethod
    def build(cls, constraints: Sequence[AnnotatedConstraint]) -> "SortContext":
        # ≤_⊞: group target tasks by activation key
        by_act: dict[tuple, set[str]] = {}
        for m in constraints:
            key = _activation_key(m.constraint)
            targets = by_act.setdefault(key, set())
            for t in _target_events(m.constraint):
                targets.add(t)
        linkage = {k: len(v) for k, v in by_act.items()}

        # locality: assign stable class ids via reverse-lex on keys
        loc_keys = {locality_key(m.constraint) for m in constraints}
        ordered = sorted(loc_keys, key=_locality_sort_key, reverse=True)
        locality_id = {k: i for i, k in enumerate(ordered)}

        # graph_dfs
        dfs_rank = _build_graph_dfs_rank(constraints)

        # input_index fallback
        input_index = {id(m): i for i, m in enumerate(constraints)}

        return cls(
            linkage_count=linkage,
            locality_class_id=locality_id,
            graph_dfs_rank=dfs_rank,
            input_index=input_index,
        )


# ---------------------------------------------------------------------------
# Template-type ranks (≤_T)
# ---------------------------------------------------------------------------

_TEMPLATE_RANK_POSITION = 5
_TEMPLATE_RANK_CARDINALITY = 4
_TEMPLATE_RANK_COUPLING = 3
_TEMPLATE_RANK_UNIDIRECTIONAL = 2
_TEMPLATE_RANK_NEGATIVE = 1


def _template_rank(c: BinaryConstraint | UnaryConstraint) -> int:
    if isinstance(c, UnaryConstraint):
        if c.type.template in ("Init", "End"):
            return _TEMPLATE_RANK_POSITION
        if c.type.template == "Existence":
            return _TEMPLATE_RANK_CARDINALITY
        return _TEMPLATE_RANK_UNIDIRECTIONAL
    if isinstance(c, BinaryConstraint):
        if c.activity_activation == ActivationSide.Both:
            return _TEMPLATE_RANK_COUPLING
        return _TEMPLATE_RANK_UNIDIRECTIONAL
    return _TEMPLATE_RANK_NEGATIVE


# ---------------------------------------------------------------------------
# Subsumption ranks (≤_w)
# ---------------------------------------------------------------------------

_BINARY_SUBSUMPTION_RANK = {
    BinaryTemplateType.Direct: 3,    # ChainResponse ⊆ AlternateResponse ⊆ Response
    BinaryTemplateType.Alternate: 2,
    BinaryTemplateType.Indirect: 1,
}

_UNARY_SUBSUMPTION_RANK = {
    UnaryTemplateType.Init: 3,
    UnaryTemplateType.End: 3,
    UnaryTemplateType.Existence: 1,
    UnaryTemplateType.VacuousInit: 3,
    UnaryTemplateType.VacuousEnd: 3,
    UnaryTemplateType.VacuousExistence: 1,
}


def _subsumption_bucket(c: BinaryConstraint | UnaryConstraint) -> tuple | None:
    if isinstance(c, BinaryConstraint):
        return (
            "binary",
            tuple(c.source_events),
            tuple(c.target_events),
            c.activity_activation.value,
            _phi_a_key(c.activation_condition),
        )
    if isinstance(c, UnaryConstraint):
        return ("unary", tuple(c.events), _phi_a_key(c.activation_condition))
    return None


def _subsumption_rank(c: BinaryConstraint | UnaryConstraint) -> int:
    if isinstance(c, BinaryConstraint):
        return _BINARY_SUBSUMPTION_RANK.get(c.type, 0)
    if isinstance(c, UnaryConstraint):
        return _UNARY_SUBSUMPTION_RANK.get(c.type, 0)
    return 0


# ---------------------------------------------------------------------------
# Partial-order primitives
# ---------------------------------------------------------------------------


def partial_le_linkage(a: AnnotatedConstraint, b: AnnotatedConstraint, ctx: SortContext) -> Optional[bool]:
    """``True`` iff a's linkage count < b's (a pruned first)."""
    la = ctx.linkage_count.get(_activation_key(a.constraint), 0)
    lb = ctx.linkage_count.get(_activation_key(b.constraint), 0)
    if la < lb:
        return True
    if la > lb:
        return False
    return None


def partial_le_template(a: AnnotatedConstraint, b: AnnotatedConstraint, ctx: SortContext) -> Optional[bool]:
    """``True`` iff a's template rank < b's."""
    ra = _template_rank(a.constraint)
    rb = _template_rank(b.constraint)
    if ra < rb:
        return True
    if ra > rb:
        return False
    return None


def partial_le_subsumption(a: AnnotatedConstraint, b: AnnotatedConstraint, ctx: SortContext) -> Optional[bool]:
    """``True`` iff a is less specific than b (a pruned first)."""
    ka = _subsumption_bucket(a.constraint)
    kb = _subsumption_bucket(b.constraint)
    if ka is None or kb is None or ka != kb:
        return None
    ra = _subsumption_rank(a.constraint)
    rb = _subsumption_rank(b.constraint)
    if ra < rb:
        return True
    if ra > rb:
        return False
    return None


def _sigma_kappa_iota_tuple(m: AnnotatedConstraint) -> tuple[float, float, float]:
    sigma = float(m.support)
    kappa = float(m.confidence) if m.confidence is not None else 0.0
    iota = float(m.population_support) if m.population_support is not None else 0.0
    return sigma, kappa, iota


def partial_le_sigma_kappa_iota(
    a: AnnotatedConstraint, b: AnnotatedConstraint, ctx: SortContext
) -> Optional[bool]:
    """Pareto dominance on (σ, κ, ι). ``True`` iff a is dominated by b."""
    sa, ka, ia = _sigma_kappa_iota_tuple(a)
    sb, kb, ib = _sigma_kappa_iota_tuple(b)
    a_dom = (sa < sb) and (ka < kb) and (ia < ib)
    b_dom = (sb < sa) and (kb < ka) and (ib < ia)
    if a_dom and not b_dom:
        return True
    if b_dom and not a_dom:
        return False
    return None


def partial_le_locality(
    a: AnnotatedConstraint, b: AnnotatedConstraint, ctx: SortContext
) -> Optional[bool]:
    """``None`` for same-class pairs (incomparable); otherwise by class id."""
    ka = locality_key(a.constraint)
    kb = locality_key(b.constraint)
    if ka == kb:
        return None
    ia = ctx.locality_class_id.get(ka, -1)
    ib = ctx.locality_class_id.get(kb, -1)
    if ia < ib:
        return True
    if ia > ib:
        return False
    return None


def _catalog_index_for(m: AnnotatedConstraint, ctx: SortContext) -> int:
    if m.index is not None:
        return int(m.index)
    return ctx.input_index.get(id(m), 0)


def partial_le_catalog_index(
    a: AnnotatedConstraint, b: AnnotatedConstraint, ctx: SortContext
) -> Optional[bool]:
    """``True`` iff a's index > b's (b has lower index, preserved first)."""
    ea = _catalog_index_for(a, ctx)
    eb = _catalog_index_for(b, ctx)
    if ea > eb:
        return True
    if ea < eb:
        return False
    return None


# Backward-compat aliases
_emit_idx_for = _catalog_index_for
_partial_le_emit_idx = partial_le_catalog_index


# ---------------------------------------------------------------------------
# Composer — sequence of order names → sort key callable
# ---------------------------------------------------------------------------


_KEY_BUILDERS: dict[str, Callable[[AnnotatedConstraint, SortContext], tuple]] = {
    "locality": lambda m, ctx: (ctx.locality_class_id.get(locality_key(m.constraint), 0),),
    "linkage": lambda m, ctx: (ctx.linkage_count.get(_activation_key(m.constraint), 0),),
    "template": lambda m, ctx: (_template_rank(m.constraint),),
    "subsumption": lambda m, ctx: (_subsumption_rank(m.constraint),),
    "sigma_kappa_iota": lambda m, ctx: _sigma_kappa_iota_tuple(m),
    "sigma": lambda m, ctx: (float(m.support),),
    "graph_dfs": lambda m, ctx: (-ctx.graph_dfs_rank.get(id(m), 0),),
    "emit_idx": lambda m, ctx: (-_catalog_index_for(m, ctx),),
    "catalog_index": lambda m, ctx: (-_catalog_index_for(m, ctx),),
}


def make_sort_key(
    sequence: Sequence[str],
    constraints: Sequence[AnnotatedConstraint],
) -> Callable[[AnnotatedConstraint], tuple]:
    """Compose the partial orders in ``sequence`` into a sort key.

    Returns a callable suitable for ``sorted(constraints, key=...)``.
    Ascending lex-sort on the returned tuple produces constraints in
    **descending** order under the paper's composed partial order —
    highest-preserved (most confident) first.

    Parameters
    ----------
    sequence:
        Names of partial orders to compose, e.g.
        ``("locality", "template", "subsumption", "sigma_kappa_iota")``.
        See :data:`DI_CICCIO_SORT_SEQUENCE` for the recommended default.
    constraints:
        The full constraint list. Used once at composition time to build
        the :class:`SortContext`. Later additions to the list will not
        affect the returned key.

    Raises
    ------
    ValueError
        If any order name is not known.
    """
    unknown = [n for n in sequence if n not in _KEY_BUILDERS]
    if unknown:
        known = sorted(k for k in _KEY_BUILDERS if k not in {"emit_idx"})
        raise ValueError(
            f"unknown sort-order name(s): {unknown!r}. "
            f"Known: {known!r}"
        )

    ctx = SortContext.build(constraints)

    per_constraint_subsumption: dict[int, tuple] = {}
    if "subsumption" in sequence:
        for m in constraints:
            per_constraint_subsumption[id(m)] = (_subsumption_rank(m.constraint),)

    def key(m: AnnotatedConstraint) -> tuple:
        parts: list[float] = []
        for name in sequence:
            if name == "subsumption" and id(m) in per_constraint_subsumption:
                rk = per_constraint_subsumption[id(m)]
            else:
                rk = _KEY_BUILDERS[name](m, ctx)
            for v in rk:
                parts.append(-float(v))
        return tuple(parts)

    return key


def sort_constraints(
    constraints: Sequence[AnnotatedConstraint],
    sequence: Sequence[str] = DI_CICCIO_SORT_SEQUENCE,
) -> list[AnnotatedConstraint]:
    """Return ``constraints`` sorted descending under the composed order.

    Constraints equivalent under the composed order retain their input
    relative position (Python's stable sort).

    Parameters
    ----------
    constraints:
        The list of :class:`~mpdeclare.constraints.AnnotatedConstraint`
        instances to sort.
    sequence:
        Order names to compose. Defaults to
        :data:`DI_CICCIO_SORT_SEQUENCE`.
    """
    key = make_sort_key(sequence, constraints)
    return sorted(constraints, key=key)


# ---------------------------------------------------------------------------
# Activity-graph DFS partial order
# ---------------------------------------------------------------------------


def _constraint_edge(c: BinaryConstraint | UnaryConstraint) -> tuple[str, str] | None:
    if isinstance(c, BinaryConstraint):
        if not c.source_events or not c.target_events:
            return None
        return (c.source_events[0], c.target_events[0])
    if isinstance(c, UnaryConstraint):
        if not c.events:
            return None
        u = c.events[0]
        return (u, u)
    return None


def _build_graph_dfs_rank(constraints: Sequence[AnnotatedConstraint]) -> dict[int, int]:
    """Build activity graph and DFS-rank constraints by edge traversal order."""
    constraint_edge_norm: dict[int, tuple[str, str] | None] = {}
    nodes: set[str] = set()
    for m in constraints:
        e = _constraint_edge(m.constraint)
        if e is None:
            constraint_edge_norm[id(m)] = None
            continue
        u, v = e
        norm = (u, v) if u <= v else (v, u)
        constraint_edge_norm[id(m)] = norm
        nodes.add(u)
        nodes.add(v)

    unique_edges: set[tuple[str, str]] = {e for e in constraint_edge_norm.values() if e is not None}
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for u, v in unique_edges:
        if u == v:
            adj[u].append(u)
        else:
            adj[u].append(v)
            adj[v].append(u)
    for n in adj:
        adj[n].sort()

    def _degree(n: str) -> int:
        return len(adj.get(n, []))

    sorted_nodes = sorted(nodes, key=lambda n: (-_degree(n), n))

    edge_rank: dict[tuple[str, str], int] = {}
    next_rank = 0
    visited: set[str] = set()
    for start in sorted_nodes:
        if start in visited:
            continue
        visited.add(start)
        if start in adj.get(start, []):
            loop = (start, start)
            if loop not in edge_rank:
                edge_rank[loop] = next_rank
                next_rank += 1
        frames: list[list] = [[start, 0]]
        while frames:
            node, idx = frames[-1]
            neighbours = adj.get(node, [])
            if idx >= len(neighbours):
                frames.pop()
                continue
            frames[-1][1] = idx + 1
            nxt = neighbours[idx]
            edge = (node, nxt) if node <= nxt else (nxt, node)
            if edge not in edge_rank:
                edge_rank[edge] = next_rank
                next_rank += 1
            if nxt not in visited:
                visited.add(nxt)
                if nxt in adj.get(nxt, []):
                    loop = (nxt, nxt)
                    if loop not in edge_rank:
                        edge_rank[loop] = next_rank
                        next_rank += 1
                frames.append([nxt, 0])

    fallback = next_rank
    out: dict[int, int] = {}
    for m in constraints:
        norm = constraint_edge_norm.get(id(m))
        out[id(m)] = fallback if norm is None else edge_rank.get(norm, fallback)
    return out


__all__ = [
    "DI_CICCIO_SORT_SEQUENCE",
    "SortContext",
    "locality_classes",
    "locality_key",
    "make_sort_key",
    "partial_le_catalog_index",
    "partial_le_linkage",
    "partial_le_locality",
    "partial_le_sigma_kappa_iota",
    "partial_le_subsumption",
    "partial_le_template",
    "sort_constraints",
]
