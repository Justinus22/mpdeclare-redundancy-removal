"""Rebuild the paper's per-catalog results table from the trace summaries.

Reads ``traces/<config>/<catalog>.summary.json`` (written by
``reduce_from_cf.py``) and prints, for each catalog, the in-scope constraint
count and removed share, coverage and runtime under the three cap modes.

Config directory names map to the paper's modes:

    revisit      = two-pass   (t)
    single-pass  = single-pass (s)
    uncapped     = uncapped    (u)

Definitions (paper, Section 4):
  removed share = dropped / in-scope
  coverage      = (dropped + kept-in-product) / in-scope
  runtime       = wall-clock seconds, ">1h" when the run hit the budget.
For timed-out runs the removed share and coverage reflect progress at
termination.

Usage:
    python scripts/make_results_table.py            # plain text
    python scripts/make_results_table.py --latex    # LaTeX table rows
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODES = (("t", "revisit"), ("s", "single-pass"), ("u", "uncapped"))


def _row(traces: Path, config: str, stem: str):
    d = json.loads((traces / config / f"{stem}.summary.json").read_text())
    n = d["reduce_in"]
    removed = d["dropped"] / n
    if d.get("completed"):
        return n, removed, d["coverage"], d["reduce_runtime_ms"] / 1000.0
    return n, removed, (d["kept"] + d["dropped"]) / n, None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces", type=Path, default=REPO / "traces")
    ap.add_argument("--latex", action="store_true", help="emit LaTeX rows")
    args = ap.parse_args()

    stems = sorted(p.name.split(".")[0] for p in (args.traces / "revisit").glob("*.summary.json"))
    sep = " & " if args.latex else " "
    end = r" \\" if args.latex else ""

    head = ["catalog", "in-sc"] + [f"red-{m}" for m, _ in MODES] \
        + [f"cov-{m}" for m, _ in MODES] + [f"time-{m}" for m, _ in MODES]
    if not args.latex:
        print(sep.join(head))

    sums = {m: [0.0, 0.0, 0, 0] for m, _ in MODES}  # red, cov, completed, n
    for stem in stems:
        rows = {m: _row(args.traces, cfg, stem) for m, cfg in MODES}
        cells = [stem, str(rows["t"][0])]
        cells += [f"{rows[m][1]:.2f}" for m, _ in MODES]
        cells += [f"{rows[m][2]:.2f}" for m, _ in MODES]
        cells += [f"{rows[m][3]:.1f}" if rows[m][3] is not None else ">1h" for m, _ in MODES]
        print(sep.join(cells) + end)
        for m, _ in MODES:
            sums[m][0] += rows[m][1]
            sums[m][1] += rows[m][2]
            sums[m][2] += rows[m][3] is not None
            sums[m][3] += 1

    mean = ["mean", ""]
    mean += [f"{sums[m][0] / sums[m][3]:.2f}" for m, _ in MODES]
    mean += [f"{sums[m][1] / sums[m][3]:.2f}" for m, _ in MODES]
    mean += ["", "", ""]
    print(sep.join(mean) + end)
    done = ", ".join(f"{m}: {sums[m][2]}/{sums[m][3]}" for m, _ in MODES)
    print(f"completed within budget -> {done}")


if __name__ == "__main__":
    main()
