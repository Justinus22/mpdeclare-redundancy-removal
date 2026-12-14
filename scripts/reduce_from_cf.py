"""Redundancy-reduction-only driver over EXISTING conflict-free catalogs.

This is stage 2 in isolation. It **never** runs conflict removal and **never**
writes to ``catalogs_conflict_free/`` — it reads the already-conflict-free
catalog from there and only writes reduced output + verdict traces.

For each ``catalogs_conflict_free/<stem>.json`` it:

1. Loads the CF catalog (indices match the on-disk file).
2. Runs :class:`IncrementalSFAReducer` under the chosen *config* with the
   package-default sort ``DI_CICCIO_SORT_SEQUENCE``.
3. Streams every per-constraint verdict **live** to
   ``traces/<config>/<stem>.jsonl`` via the reducer's ``on_verdict`` callback,
   one flushed JSON line each. A killed run therefore leaves a complete trace of
   everything decided up to the cut, and :func:`finalize_from_trace` reconstructs
   a sound partial reduced catalog from it.
4. Writes the deployable reduced model ``kept ∪ held_back`` to
   ``catalogs_reduced/<config>/<stem>.json`` and a ``<stem>.summary.json``.

The pure reducer **raises on collapse**: a raise means the CF input still had a
conflict. We do not swallow it — the catalog is recorded with ``error`` in its
summary, its reduced output is left absent, and the sweep continues. So these
reduction runs double as a consistency check of the input.

Configs
-------
- ``revisit``    : the paper's "two-pass" mode. max_passes=1, caps (states=1000,
                   growth=1.7, pre=4.0). No edge cap, no per-decision timeout.
- ``single-pass``: same caps, max_passes=0 (deferred constraints retained unchanged).
- ``uncapped``   : all caps None, max_passes=0.

Output for a config goes under its own subfolder:
``catalogs_reduced/<config>/`` and ``traces/<config>/``.

Modes
-----
``--one <stem>``  : reduce a single catalog in-process (subprocess worker).

default (no --one): orchestrate catalogs smallest-first, each in its own
                    subprocess with a hard ``--timeout`` wall-clock cap; a killed
                    catalog is finalized from its trace, then the sweep continues.

Usage
-----
::

    # full revisit sweep, 1h per catalog, smallest-first
    uv run python scripts/reduce_from_cf.py --config revisit --timeout 3600

    # just the fast ones first
    uv run python scripts/reduce_from_cf.py --config revisit --timeout 3600 \\
        --only bpic_2013_open_problems,bpic_2013_incidents

    # one catalog, in-process
    uv run python scripts/reduce_from_cf.py --config revisit --one bpic_2013_incidents
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mpdeclare.redundancy.io import load_catalog  # noqa: E402
from mpdeclare.redundancy.reducer import IncrementalSFAReducer  # noqa: E402
from mpdeclare.redundancy.sort_framework import DI_CICCIO_SORT_SEQUENCE  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Reduction configs. Each is the full kwarg set for IncrementalSFAReducer.
#   revisit: the paper's two-pass mode — 1 pass, the three documented
#            caps (CapPre pre_factor, CapPost max_states, CapPost growth). No
#            edge cap. No per-decision timeout.
CONFIGS = {
    "revisit": dict(
        max_running_states=1000,
        max_growth_factor=1.7,
        cheap_pre_check_factor=4.0,
        max_passes=1,
    ),
    # single-pass: same three caps as revisit but NO revisit pass (deferred
    # constraints are folded into kept rather than retried). max_passes=0.
    "single-pass": dict(
        max_running_states=1000,
        max_growth_factor=1.7,
        cheap_pre_check_factor=4.0,
        max_passes=0,
    ),
    # uncapped: all three caps OFF, single pass (no revisit). The only bound is
    # the 1h wall-clock timeout applied by the orchestrator. Giants will usually
    # hit that wall and be finalized from trace.
    "uncapped": dict(
        max_running_states=None,
        max_growth_factor=None,
        cheap_pre_check_factor=None,
        max_passes=0,
    ),
}


def _constraint_record(c) -> dict:
    """Serialise a bare Constraint into the catalog record shape (no metrics)."""
    return c.model_dump(mode="json")


def _trace_line(pass_idx, outcome, constraint, running_states, index, t_start) -> dict:
    now = time.time()
    return {
        "t_abs": now,
        "t_rel_ms": round((time.perf_counter() - t_start) * 1000, 3),
        "pass": pass_idx,
        "outcome": outcome,
        "index": index,
        "running_states": running_states,
        "constraint_label": str(constraint),
        "constraint": _constraint_record(constraint),
    }


def run_one(stem: str, config: str, cf_dir: Path, reduced_dir: Path,
            trace_dir: Path) -> int:
    """Reduce a single CF catalog in-process; write reduced catalog + trace.

    Returns 0 on success, 3 if the reducer raised (residual conflict / collapse).
    """
    cf_path = cf_dir / f"{stem}.json"
    reduced_path = reduced_dir / f"{stem}.json"
    trace_path = trace_dir / f"{stem}.jsonl"
    summary_path = trace_dir / f"{stem}.summary.json"

    for d in (reduced_dir, trace_dir):
        d.mkdir(parents=True, exist_ok=True)

    revisit = CONFIGS[config]
    gamma = load_catalog(str(cf_path))
    reducer = IncrementalSFAReducer(
        sort_sequence=DI_CICCIO_SORT_SEQUENCE, **revisit
    )

    trace_f = trace_path.open("w")
    header = {
        "record": "header",
        "catalog": stem,
        "config": config,
        "config_kwargs": revisit,
        "t_abs_start": time.time(),
        "sort": list(DI_CICCIO_SORT_SEQUENCE),
        "cf_input_records": len(gamma),
    }
    trace_f.write(json.dumps(header) + "\n")
    trace_f.flush()

    t_start = time.perf_counter()

    def on_verdict(pass_idx, outcome, constraint, running_states, index):
        line = _trace_line(pass_idx, outcome, constraint, running_states,
                           index, t_start)
        trace_f.write(json.dumps(line) + "\n")
        trace_f.flush()

    # The pure reducer raises on collapse == residual conflict in the CF input.
    # Do not swallow: record the error in the summary, leave reduced output
    # absent, and let the caller/sweep move on.
    try:
        report = reducer.reduce(gamma, on_verdict=on_verdict)
    except Exception as exc:  # noqa: BLE001 — surface any collapse as a verdict
        trace_f.close()
        red_runtime_ms = int((time.perf_counter() - t_start) * 1000)
        summary = {
            "catalog": stem,
            "config": config,
            "reduce_in": len(gamma),
            "completed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "reduce_runtime_ms": red_runtime_ms,
        }
        summary_path.write_text(json.dumps(summary, indent=2))
        print(
            f"[{stem}] REDUCER RAISED ({type(exc).__name__}): {exc} — residual "
            f"conflict in CF input; no reduced output written ({red_runtime_ms}ms)",
            flush=True,
        )
        return 3
    finally:
        if not trace_f.closed:
            trace_f.close()

    red_runtime_ms = int((time.perf_counter() - t_start) * 1000)

    reduced_constraints = report.deployable  # kept ∪ held_back
    reduced_records = [_constraint_record(c) for c in reduced_constraints]
    reduced_path.write_text(json.dumps(reduced_records, indent=2))

    kept = len(report.kept)
    dropped = len(report.dropped)
    held = len(report.held_back)
    dk = report.deferred_kept
    in_scope = kept + dropped
    cov = (kept - dk + dropped) / in_scope if in_scope else 0.0
    red = report.redundancy_ratio_full

    summary = {
        "catalog": stem,
        "config": config,
        "reduce_in": kept + dropped + held,
        "kept": kept,
        "dropped": dropped,
        "held_back": held,
        "deferred_kept": dk,
        "coverage": round(cov, 4),
        "redundancy_full": round(red, 4),
        "abort_reason": report.abort_reason,
        "reduce_runtime_ms": red_runtime_ms,
        "reduced_records": len(reduced_records),
        "completed": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{stem}] reduction: in={kept + dropped + held} kept={kept} drop={dropped} "
        f"defer={dk} held={held} cov={cov:0.3f} red={red:0.3f} "
        f"abort={report.abort_reason} {red_runtime_ms}ms -> {reduced_path}",
        flush=True,
    )
    return 0


def finalize_from_trace(stem: str, cf_dir: Path, reduced_dir: Path,
                        trace_dir: Path) -> int:
    """Reconstruct a partial reduced catalog + summary from a killed run's trace.

    Called by the orchestrator when a catalog hit the wall-clock timeout before
    :func:`run_one` returned. The JSONL trace holds every verdict decided up to
    the cut; the deployable reduced model is (CF input) minus the atoms that were
    DROPped, since every non-dropped CF constraint — KEEP, DEFER, or
    never-reached — is retained in ``kept ∪ held_back`` and is sound.
    """
    cf_path = cf_dir / f"{stem}.json"
    reduced_path = reduced_dir / f"{stem}.json"
    trace_path = trace_dir / f"{stem}.jsonl"
    summary_path = trace_dir / f"{stem}.summary.json"

    cf = load_catalog(str(cf_path))
    cf_total = len(cf)

    dropped_idx: set = set()
    kept_idx: set = set()
    defer_idx: set = set()
    last_rel_ms = 0.0
    with trace_path.open() as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            if obj.get("record") == "header":
                continue
            out = obj["outcome"].lower()
            idx = obj.get("index")
            last_rel_ms = obj.get("t_rel_ms", last_rel_ms)
            if out == "drop":
                dropped_idx.add(idx)
            elif out == "keep":
                kept_idx.add(idx)
            else:
                defer_idx.add(idx)

    reduced_constraints = [
        ac.constraint for ac in cf if ac.index not in dropped_idx
    ]
    reduced_records = [_constraint_record(c) for c in reduced_constraints]
    reduced_path.write_text(json.dumps(reduced_records, indent=2))

    n_keep = len(kept_idx)
    n_drop = len(dropped_idx)
    n_defer = len(defer_idx - kept_idx - dropped_idx)
    verdicted = len(kept_idx | dropped_idx | defer_idx)
    red = n_drop / cf_total if cf_total else 0.0

    summary = {
        "catalog": stem,
        "reduce_in": cf_total,
        "verdicted": verdicted,
        "kept": n_keep,
        "dropped": n_drop,
        "deferred": n_defer,
        "not_reached": cf_total - verdicted,
        "redundancy_full_partial": round(red, 4),
        "last_verdict_rel_ms": last_rel_ms,
        "reduced_records": len(reduced_records),
        "completed": False,
        "timed_out": True,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(
        f"[{stem}] TIMEOUT finalize: cf_total={cf_total} verdicted="
        f"{verdicted} kept={n_keep} drop={n_drop} defer={n_defer} "
        f"not_reached={cf_total - verdicted} red(partial)={red:0.3f} "
        f"-> {reduced_path}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="revisit", choices=sorted(CONFIGS),
                    help="reduction config (own subfolder under reduced/ & traces/)")
    ap.add_argument("--one", default=None, help="reduce a single catalog in-process")
    ap.add_argument("--cf-dir", type=Path, default=ROOT / "catalogs_conflict_free")
    ap.add_argument("--reduced-base", type=Path, default=ROOT / "catalogs_reduced")
    ap.add_argument("--trace-base", type=Path, default=ROOT / "traces")
    ap.add_argument("--timeout", type=int, default=3600,
                    help="per-catalog wall-clock cap in seconds (orchestrator mode)")
    ap.add_argument("--finalize-from-trace", action="store_true",
                    help="reconstruct partial reduced catalog + summary from an "
                         "existing trace (used after a wall-clock kill)")
    ap.add_argument("--only", default=None,
                    help="comma-separated stems to process (orchestrator mode)")
    args = ap.parse_args()

    reduced_dir = args.reduced_base / args.config
    trace_dir = args.trace_base / args.config

    if args.finalize_from_trace:
        if not args.one:
            print("--finalize-from-trace requires --one <stem>", flush=True)
            return 2
        return finalize_from_trace(args.one, args.cf_dir, reduced_dir, trace_dir)

    if args.one:
        return run_one(args.one, args.config, args.cf_dir, reduced_dir, trace_dir)

    # ---- orchestrator: each catalog in its own subprocess, hard capped ----
    # Smallest-first: quick verifiable numbers up front; giants isolated at the
    # tail where the reducer is most likely to hit the wall-clock cap.
    def _size(p: Path) -> int:
        try:
            return len(json.loads(p.read_text()))
        except Exception:
            return 1 << 30

    paths = sorted(args.cf_dir.glob("*.json"), key=_size)
    stems = [p.stem for p in paths]
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        stems = [s for s in stems if s in wanted]
        missing = wanted - set(stems)
        if missing:
            print(f"WARNING: --only stems not found in CF dir: {sorted(missing)}",
                  flush=True)

    reduced_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    print(f"reduce sweep [{args.config}] (smallest-first): {len(stems)} catalogs, "
          f"timeout={args.timeout}s each\n"
          f"  reduced -> {reduced_dir}\n  traces  -> {trace_dir}\n", flush=True)

    results = []
    for stem in stems:
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--config", args.config, "--one", stem,
            "--cf-dir", str(args.cf_dir),
            "--reduced-base", str(args.reduced_base),
            "--trace-base", str(args.trace_base),
        ]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, timeout=args.timeout)
            dt = time.time() - t0
            if proc.returncode == 0:
                status = "ok"
            elif proc.returncode == 3:
                status = "CONFLICT"  # reducer raised: residual conflict in CF
            else:
                status = f"err({proc.returncode})"
        except subprocess.TimeoutExpired:
            dt = time.time() - t0
            status = "TIMEOUT"
            print(f"[{stem}] *** killed after {dt:.0f}s (> {args.timeout}s) — "
                  f"finalizing from trace ***", flush=True)
            finalize_from_trace(stem, args.cf_dir, reduced_dir, trace_dir)
        results.append((stem, status, dt))

    print("\n==================== SUMMARY ====================")
    print(f"{'catalog':<32} {'status':<10} {'time':>8}")
    print("-" * 54)
    for stem, status, dt in results:
        print(f"{stem:<32} {status:<10} {dt:>7.0f}s")
    ok = sum(1 for _, s, _ in results if s == "ok")
    conf = [stem for stem, s, _ in results if s == "CONFLICT"]
    to = [stem for stem, s, _ in results if s == "TIMEOUT"]
    bad = [stem for stem, s, _ in results if s not in ("ok", "CONFLICT", "TIMEOUT")]
    print("-" * 54)
    print(f"{ok}/{len(results)} reduced cleanly"
          + (f"; CONFLICT (raised): {', '.join(conf)}" if conf else "")
          + (f"; TIMEOUT (finalized): {', '.join(to)}" if to else "")
          + (f"; FAILED: {', '.join(bad)}" if bad else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
