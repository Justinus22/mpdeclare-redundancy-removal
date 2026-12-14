# `catalogs_conflict_free/` — stage 1: reducer input

The base catalogs after **conflict removal**, one JSON file per BPIC log. Each is intended to be
consistent but is still redundancy-rich. These files are the **input of the redundancy reducer**
(`scripts/reduce_from_cf.py`, driven by `scripts/overnight_sweep.py`).

Record schema: `{constraint, support, activation_support, confidence, population_support, tags,
index}` (see `src/mpdeclare/redundancy/io.py`). `index` is the constraint's index in
`catalogs_base/`.

## How they were produced

The conflict-removal code is not part of this repository. The procedure was:

- Engine: z3 over **bounded** LTLf traces (length up to K).
- Policy: while the in-scope set is unsatisfiable at trace bound K, extract an unsat core and drop its
  lowest-value member (least support, deterministic tie-break), then restore constraints that
  turn out not to participate in a conflict.
- Constraints carrying φ_c or φ_τ are held back and pass through unchanged.

The reducer assumes a consistent input and raises when the running product becomes empty. The
consistency certified here is **bounded**: satisfiability was checked for traces up to length K. The
paper states that it does not prove full consistency of the preprocessed catalogs.

## Trace bound K

K = 12 for most catalogs. Two dense catalogs did not finish at K = 12 within the time budget and were
pruned at a smaller bound:

| Catalog | K |
|---|---:|
| bpic_2011 | 8 |
| bpic_2020_international_declarations | 6 |
