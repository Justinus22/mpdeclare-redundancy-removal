# mpdeclare-redundancy-removal

Language-redundancy removal for Multi-Perspective Declare (MP-Declare) constraint catalogs.

This repository accompanies the paper:

> **Removing Redundancy in Multi-Perspective Declarative Process Models**  
> Justin Becker, Adrian Rebmann  
> *BPI Workshop, ICPM*

It contains the implementation, the 20 mined BPIC constraint catalogs, their conflict-free versions
(the reducer input), the reduced catalogs, the per-run verdict traces, and the scripts that
produce the paper's results table.

## Overview

An MP-Declare catalog Γ is a set of Declare constraints, each optionally guarded by an activation
condition φ_a on event attributes. A constraint C ∈ Γ is **language-redundant** iff removing it does
not change the language of the catalog: L(Γ) = L(Γ \ {C}).

The reducer encodes each constraint as a symbolic finite automaton (SFA) and processes the catalog
one constraint at a time in a configurable sort order. It keeps a *running product*, the SFA of the
constraints kept so far. A candidate C is **dropped** when L(running) ⊆ L(C), otherwise it is
**kept** and merged into the running product. A **structural cap** bounds the size of the running
product: merges that would exceed it are *deferred* to a later pass, and constraints still deferred
after the last pass are retained unchanged. The kept set therefore has the same language as the
input. It is not guaranteed to be minimal, so the removed share is a lower bound on the redundancy.

Scope: finite traces, activation conditions φ_a over single-event predicates (equalities and
half-open intervals). Correlation conditions (φ_c) and time conditions (φ_τ) are out of scope. The
reducer assumes a **consistent** input catalog and raises if the running product becomes empty.

## Installation

```bash
git clone https://github.com/Justinus22/mpdeclare-redundancy-removal
cd mpdeclare-redundancy-removal
pip install -e .          # needs Python >= 3.11, pydantic >= 2.0
pip install -e ".[dev]"   # + pytest
```

The paper's runs used CPython 3.13 on an Apple M2 Pro.

## Quick start

```python
from mpdeclare.redundancy import IncrementalSFAReducer, load_catalog

constraints = load_catalog("catalogs_conflict_free/bpic_2013_open_problems.json")

# Defaults: sort order linkage -> template -> subsumption, no cap
reducer = IncrementalSFAReducer()
report = reducer.reduce(constraints)

print(len(report.kept), len(report.dropped), f"{report.redundancy_ratio_supported:.1%}")
```

The paper's capped configuration is

```python
IncrementalSFAReducer(max_running_states=1000, max_growth_factor=1.7,
                      cheap_pre_check_factor=4.0, max_passes=1)
```

## Reproducing the paper

Stage names and the paper's terms:

| Config (`--config`, directory name) | Paper term | Cap | `max_passes` |
|---|---|---|---:|
| `revisit` | two-pass | yes | 1 |
| `single-pass` | single-pass | yes | 0 |
| `uncapped` | uncapped | no | 0 |

```
catalogs_base/<stem>.json            mined catalogs (conflicts, redundancy)
   |  conflict removal                (not part of this repository, see below)
   v
catalogs_conflict_free/<stem>.json   consistent input to the reducer
   |  scripts/overnight_sweep.py      all 20 catalogs x 3 configs, 3600 s budget each
   |  (runs scripts/reduce_from_cf.py once per catalog and config)
   v
catalogs_reduced/<config>/<stem>.json     kept constraints (output of the reducer)
traces/<config>/<stem>.jsonl              every verdict, streamed live
traces/<config>/<stem>.summary.json       per-run statistics
   |  scripts/make_results_table.py       -> the paper's results table
```

```bash
python scripts/make_results_table.py            # table from the stored summaries
python scripts/make_results_table.py --latex    # as LaTeX rows

# re-run the reduction: all 20 catalogs x 3 configs / one catalog
python scripts/overnight_sweep.py
python scripts/reduce_from_cf.py --config revisit --one bpic_2013_open_problems
```

The full sweep takes many hours (uncapped runs hit the 3600 s budget on 16 of 20 catalogs).
Runtimes depend on hardware.

### Conflict removal

The reducer assumes a consistent input catalog. The mined catalogs contain conflicting constraints,
so they were pruned first: while the in-scope constraints are jointly unsatisfiable, an unsat core is
extracted with z3 over LTLf traces of bounded length K and its lowest-support member is dropped;
constraints that turn out not to participate in a conflict are restored. Constraints carrying
φ_c or φ_τ pass through unchanged. K = 12 for most catalogs; the two densest catalogs where this
did not finish in time use a smaller bound (bpic_2011: K = 8, bpic_2020_international_declarations:
K = 6). The consistency this certifies is therefore bounded, not proven. The conflict-removal code is
not part of this repository; its result is `catalogs_conflict_free/`.

## Datasets

The 20 catalogs are mined from the [BPI Challenge](https://data.4tu.nl/) event logs with the
MP-Declare framework of Sturm et al. (`min_support` 0.5, `min_confidence` 0.1). The miner is not part
of this repository. Time-delta conditions were removed from the mined catalogs. "Reducer input" is
the number of in-scope constraints after conflict removal.

| Catalog | Mined | Reducer input |
|---|---:|---:|
| bpic_2011 | 2665 | 2359 |
| bpic_2012 | 497 | 453 |
| bpic_2013_closed_problems | 610 | 595 |
| bpic_2013_incidents | 460 | 449 |
| bpic_2013_open_problems | 135 | 132 |
| bpic_2014_incident_activities | 203 | 181 |
| bpic_2015_muni_1 | 2924 | 1974 |
| bpic_2015_muni_2 | 3123 | 2142 |
| bpic_2015_muni_3 | 3264 | 2187 |
| bpic_2015_muni_4 | 3405 | 2145 |
| bpic_2015_muni_5 | 2910 | 2010 |
| bpic_2017 | 1306 | 1124 |
| bpic_2017_offer_log | 990 | 938 |
| bpic_2018 | 5030 | 3480 |
| bpic_2019 | 1791 | 1773 |
| bpic_2020_domestic_declarations | 504 | 498 |
| bpic_2020_international_declarations | 1402 | 1112 |
| bpic_2020_prepaid_travel_costs | 2443 | 1904 |
| bpic_2020_request_for_payment | 1091 | 975 |
| bpic_2020_travel_permits | 1992 | 1497 |

### Catalog format

`catalogs_conflict_free/` (and `load_catalog()`) use records of this form:

```json
{
  "constraint": {
    "kind": "binary_constraint",
    "type": "Indirect",
    "source_events": ["submit application"],
    "target_events": ["approve application"],
    "activity_activation": "Source",
    "activation_condition": {"attribute": "org:role", "operator": "==", "value": "manager"},
    "correlation_condition": null
  },
  "support": 0.83,
  "activation_support": 0.91,
  "confidence": 0.78,
  "population_support": 0.83,
  "tags": [],
  "index": 0
}
```

`kind` is `"binary_constraint"` or `"unary_constraint"`. `type` for binary constraints is
`Indirect` (Response/Precedence), `Alternate`, or `Direct` (Chain). `catalogs_base/` uses older field
names (`plain_support`, `emit_idx`, ...) which `load_catalog()` also accepts.
`catalogs_reduced/` is different: it holds bare constraint dictionaries without support metrics (see
its README).

## Sort order

The default order is `DI_CICCIO_SORT_SEQUENCE = ("linkage", "template", "subsumption")`,
the fast-computation order recommended by Di Ciccio et al. (2017), realised as three sequential sort
keys: activation linkage, template type, within-template subsumption (specific before general).

## SFA encoding

Every in-scope Declare template has a deterministic, complete SFA encoder in
`src/mpdeclare/sfa/encode.py`:

| Family | Templates |
|---|---|
| Response (activation: source) | Response, AlternateResponse, ChainResponse |
| Precedence (activation: target) | Precedence, AlternatePrecedence, ChainPrecedence |
| Succession (activation: both) | Succession, AlternateSuccession, ChainSuccession |
| Unary | Existence, Init, End (plus vacuous-activation variants) |

The SFA layer (`mpdeclare.sfa`) is self-contained and can be used as a generic SFA library.

## Repository structure

```
src/mpdeclare/
  constraints.py          constraint model (BinaryConstraint, UnaryConstraint, AnnotatedConstraint)
  sfa/                    SFA data structure, predicate algebra, template encoders, product,
                          minimisation, canonical-minterm compaction, bounded-trace oracle
  redundancy/             reducer (IncrementalSFAReducer), sort framework, catalog loader, report types
tests/                    unit and integration tests (pytest)
scripts/                  reduction sweep, per-catalog driver, results table
catalogs_base/            stage 0: mined catalogs
catalogs_conflict_free/   stage 1: reducer input
catalogs_reduced/         stage 2: reducer output (kept constraints per config)
traces/                   verdict traces and run summaries per config and catalog
```

## Tests

```bash
pytest
```

## References

- Di Ciccio, C., Maggi, F. M., Montali, M., & Mendling, J. (2017). Resolving inconsistencies and
  redundancies in declarative process models. *Information Systems*, 64, 425-446.
  https://doi.org/10.1016/j.is.2016.09.005
- D'Antoni, L., & Veanes, M. (2017). The power of symbolic automata and transducers. In *CAV 2017*.
  https://doi.org/10.1007/978-3-319-63387-9_3
- Schönig, S., Di Ciccio, C., Maggi, F. M., & Mendling, J. (2016). Discovery of multi-perspective
  declarative process models. In *ICSOC 2016*. https://doi.org/10.1007/978-3-319-46295-0_6
- Sturm, C., Fichtner, M., & Schönig, S. (2019). Full support for efficiently mining
  multi-perspective declarative constraints from process logs. *Information*, 10(1), 29.
  https://doi.org/10.3390/info10010029

## License

MIT License. See `LICENSE`.
