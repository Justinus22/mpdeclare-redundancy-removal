# `traces/` — per-run verdict traces and summaries

For each cap configuration (`revisit` = two-pass, `single-pass`, `uncapped`) and each catalog:

- `traces/<config>/<stem>.jsonl` — one JSON object per line, flushed as each verdict is decided
- `traces/<config>/<stem>.summary.json` — final statistics of the run

Written by `scripts/reduce_from_cf.py` (driven by `scripts/overnight_sweep.py`).
`scripts/make_results_table.py` turns the summaries into the paper's results table.

## `<stem>.jsonl`

Line 1 is a header:

```json
{"record": "header", "catalog": "...", "config": "...", "config_kwargs": {...},
 "t_abs_start": <unix>, "sort": ["linkage","template","subsumption"], "cf_input_records": N}
```

Every following line is one verdict, in decision order:

```json
{"t_abs": <unix seconds>, "t_rel_ms": <ms since reduction start>, "pass": <0|1>,
 "outcome": "keep" | "drop" | "defer", "index": <catalog index>,
 "running_states": <states of the running product after the verdict>,
 "constraint_label": "<human-readable>", "constraint": {...}}
```

- **keep**: not redundant, merged into the running product.
- **drop**: language-implied by the running product, removed.
- **defer**: a structural-cap check (`CapPre` or `CapPost`) fired, the constraint is re-checked in a
  later pass or retained unchanged after the last pass.

`index` is the constraint's identity (labels may repeat). A run killed by the 3600 s budget still
leaves a complete trace up to the cut.

## `<stem>.summary.json`

Completed run: `catalog, config, reduce_in, kept, dropped, held_back, deferred_kept, coverage,
redundancy_full, abort_reason, reduce_runtime_ms, reduced_records, completed: true`.

Timed-out run: `catalog, reduce_in, verdicted, kept, dropped, deferred, not_reached,
redundancy_full_partial, last_verdict_rel_ms, reduced_records, completed: false, timed_out: true`.
Partial numbers are lower bounds. `reduce_in` is the number of in-scope constraints.
