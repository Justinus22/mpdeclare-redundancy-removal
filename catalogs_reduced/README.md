# `catalogs_reduced/` — stage 2: reducer output

The **output** of `scripts/reduce_from_cf.py`: for each catalog and cap configuration, the
constraints the reducer kept. The reducer's input is `catalogs_conflict_free/`.

```
catalogs_reduced/
  revisit/       two-pass   (max_passes = 1)
  single-pass/   single-pass (max_passes = 0)
  uncapped/      no cap
```

Each `<config>/<stem>.json` is the deployable reduced model: all constraints that were not dropped,
including deferred constraints retained unchanged and held-back constraints. For runs that hit the
3600 s budget, the file is reconstructed from the partial trace: every constraint not yet dropped is
retained.

## Format

Unlike the other catalog folders, files here are lists of **bare constraint dictionaries**
(`kind`, `type`, `source_events`, `target_events`, `activity_activation`, `activation_condition`,
...) without the `constraint` wrapper and without support metrics. `load_catalog()` therefore
cannot read them directly. The support metrics can be recovered by joining on `index` from
`traces/<config>/<stem>.jsonl` with `catalogs_conflict_free/<stem>.json`.

## Reducer configuration

- Sort: `DI_CICCIO_SORT_SEQUENCE = ("linkage", "template", "subsumption")`.
- `revisit` and `single-pass` use the cap `max_running_states=1000`, `max_growth_factor=1.7`,
  `cheap_pre_check_factor=4.0`. `uncapped` uses none.
- A constraint is dropped iff the running product's language is a subset of the constraint's
  language. Deferred constraints are conservatively retained.

Per-run statistics (counts, coverage, removed share, runtime) are in
`traces/<config>/<stem>.summary.json`.
