# `catalogs_base/` — stage 0: mined catalogs

The 20 mined MP-Declare catalogs, one per BPIC event log (flat JSON lists of annotated constraint
records, loadable with `mpdeclare.redundancy.load_catalog`). They still contain **conflicts and
redundancy** and are the input of conflict removal, which is not part of this repository (see the
main README).

```
catalogs_base/<stem>.json
   |  conflict removal             (not in this repository)
   v
catalogs_conflict_free/<stem>.json
   |  scripts/overnight_sweep.py   (redundancy reduction)
   v
catalogs_reduced/<config>/<stem>.json  +  traces/<config>/<stem>.{jsonl,summary.json}
```

## Provenance

- Mined from the BPIC event logs with the MP-Declare framework of Sturm et al.
  (`min_support` 0.5, `min_confidence` 0.1). The miner is not part of this repository.
- Time-delta fields (`time_condition_min_sec`, `time_condition_max_sec`) were removed because time
  conditions are out of scope. All other fields are the mined values.
- File stems are `bpic_<year>[_<log>]`.
- This folder uses the older field names (`plain_support`, `conditional_support`,
  `conditional_confidence`, `case_support`, `triggers`, `emit_idx`). `load_catalog` maps them to the
  names used elsewhere (`support`, `activation_support`, `confidence`, `population_support`, `tags`,
  `index`).
