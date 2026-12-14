"""Overnight 3-config reduction sweep over the existing conflict-free corpus.

Runs the redundancy reduction step ONLY (never conflict removal, never touches
``catalogs_conflict_free/``). For each config in ``CONFIG_ORDER`` it reduces
every CF catalog, each catalog in its own subprocess via
``reduce_from_cf.py --one`` (so the live verdict streaming + ``finalize_from_trace``
recovery path are reused verbatim). Output goes under
``catalogs_reduced/<config>/`` and ``traces/<config>/``.

Design
------
- **Configs & caps** live in ``reduce_from_cf.CONFIGS``:
  revisit (max_passes=1, caps 1000/1.7/4.0), single-pass (same caps,
  max_passes=0), uncapped (all caps None, max_passes=0).
- **1h wall-clock timeout per catalog** (every config). A killed catalog is
  finalized from its trace → sound partial, ``completed:false, timed_out:true``.
- **Skip-if-done**: a catalog×config whose summary already has
  ``completed:true`` OR ``timed_out:true`` is skipped. This makes the whole
  sweep resumable — re-launching picks up where it left off — and it folds in
  already-finished catalogs.
- **Order**: configs in ``CONFIG_ORDER`` (revisit → single-pass → uncapped);
  within a config, smallest catalog first so quick results land early and the
  giants are isolated at the tail.
- **Two-lane concurrency** (10-core / 32 GB Mac): small/medium catalogs run in a
  fast lane (``FAST_WORKERS`` concurrent); giants (CF records ≥ ``GIANT_RECORDS``)
  run in a giant lane capped at ``GIANT_WORKERS`` — an uncapped giant can balloon
  to multiple GB in a single SFA product, so we never let two collide into swap.
- **Manifest**: ``overnight_manifest.json`` at the repo root is rewritten after
  every catalog finishes — one row per catalog×config with status / cov / red /
  runtime — so the morning review is one file even if the night is cut short.

A reducer RAISE (residual conflict in the CF input) surfaces as returncode 3 →
status ``CONFLICT`` in the manifest; its reduced output is left absent. These
runs therefore double as a consistency check of the input.

Usage
-----
::

    # the whole overnight sweep, detached + sleep-proof (recommended):
    caffeinate -dimsu nohup uv run python scripts/overnight_sweep.py \\
        > overnight.log 2>&1 &

    # dry run — print the plan (what would run / be skipped) and exit:
    uv run python scripts/overnight_sweep.py --plan

    # restrict to a subset of configs:
    uv run python scripts/overnight_sweep.py --configs single-pass,uncapped
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reduce_from_cf import CONFIGS, finalize_from_trace  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

CONFIG_ORDER = ["revisit", "single-pass", "uncapped"]

TIMEOUT_S = 3600          # 1h wall-clock per catalog, every config
GIANT_RECORDS = 1000      # CF record count at/above which a catalog is a "giant"
FAST_WORKERS = 6          # concurrent small/medium catalogs (cores - 2, headroom)
GIANT_WORKERS = 2         # concurrent giants (guard against colliding GB balloons)

MANIFEST_PATH = ROOT / "overnight_manifest.json"
_manifest_lock = threading.Lock()


def _catalog_size(cf_dir: Path, stem: str) -> int:
    try:
        return len(json.loads((cf_dir / f"{stem}.json").read_text()))
    except Exception:
        return 1 << 30


def _summary_path(trace_base: Path, config: str, stem: str) -> Path:
    return trace_base / config / f"{stem}.summary.json"


def _already_done(trace_base: Path, config: str, stem: str) -> str | None:
    """Return 'completed'/'timeout' if this catalog×config is done, else None.

    A completed OR timed-out summary counts as done: a catalog that already hit
    its 1h wall should not burn another hour for the same partial. Delete its
    summary to force a clean re-run.
    """
    p = _summary_path(trace_base, config, stem)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
    except Exception:
        return None
    if d.get("completed"):
        return "completed"
    if d.get("timed_out"):
        return "timeout"
    return None


def _read_summary(trace_base: Path, config: str, stem: str) -> dict:
    p = _summary_path(trace_base, config, stem)
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _manifest_row(config: str, stem: str, status: str, dt: float,
                  trace_base: Path) -> dict:
    s = _read_summary(trace_base, config, stem)
    cov = s.get("coverage")
    # timed-out partials carry redundancy_full_partial, completed carry redundancy_full
    red = s.get("redundancy_full", s.get("redundancy_full_partial"))
    return {
        "config": config,
        "catalog": stem,
        "status": status,
        "wall_s": round(dt, 1),
        "completed": bool(s.get("completed")),
        "timed_out": bool(s.get("timed_out")),
        "coverage": cov,
        "redundancy": red,
        "kept": s.get("kept"),
        "dropped": s.get("dropped"),
        "deferred_kept": s.get("deferred_kept"),
        "abort_reason": s.get("abort_reason"),
        "error": s.get("error"),
    }


def _write_manifest(rows: list[dict]) -> None:
    with _manifest_lock:
        ordered = sorted(
            rows,
            key=lambda r: (CONFIG_ORDER.index(r["config"])
                           if r["config"] in CONFIG_ORDER else 99,
                           r["catalog"]),
        )
        MANIFEST_PATH.write_text(json.dumps(
            {"generated_t_abs": time.time(),
             "timeout_s": TIMEOUT_S,
             "rows": ordered}, indent=2))


def _run_one(config: str, stem: str, cf_dir: Path, reduced_base: Path,
             trace_base: Path) -> tuple[str, float]:
    """Run one catalog×config in its own subprocess, hard-capped at TIMEOUT_S.

    Returns (status, wall_seconds). On timeout the catalog is finalized from its
    trace (sound partial). Returncode 3 == reducer raised == residual conflict.
    """
    cmd = [
        sys.executable, str(Path(__file__).resolve().parent / "reduce_from_cf.py"),
        "--config", config, "--one", stem,
        "--cf-dir", str(cf_dir),
        "--reduced-base", str(reduced_base),
        "--trace-base", str(trace_base),
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, timeout=TIMEOUT_S)
        dt = time.time() - t0
        if proc.returncode == 0:
            return "ok", dt
        if proc.returncode == 3:
            return "CONFLICT", dt
        return f"err({proc.returncode})", dt
    except subprocess.TimeoutExpired:
        dt = time.time() - t0
        reduced_dir = reduced_base / config
        trace_dir = trace_base / config
        print(f"[{config}/{stem}] *** killed after {dt:.0f}s (>{TIMEOUT_S}s) — "
              f"finalizing from trace ***", flush=True)
        try:
            finalize_from_trace(stem, cf_dir, reduced_dir, trace_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"[{config}/{stem}] finalize_from_trace FAILED: {exc}", flush=True)
            return "TIMEOUT_NOFINAL", dt
        return "TIMEOUT", dt


def sweep(configs: list[str], cf_dir: Path, reduced_base: Path,
          trace_base: Path, plan_only: bool) -> int:
    paths = sorted(cf_dir.glob("*.json"),
                   key=lambda p: _catalog_size(cf_dir, p.stem))
    stems = [p.stem for p in paths]
    fast = [s for s in stems if _catalog_size(cf_dir, s) < GIANT_RECORDS]
    giants = [s for s in stems if _catalog_size(cf_dir, s) >= GIANT_RECORDS]

    print(f"overnight sweep: configs={configs}", flush=True)
    print(f"  {len(stems)} catalogs  ({len(fast)} fast / {len(giants)} giant "
          f"@ >={GIANT_RECORDS} recs)", flush=True)
    print(f"  fast lane {FAST_WORKERS} workers / giant lane {GIANT_WORKERS} "
          f"workers / {TIMEOUT_S}s timeout each", flush=True)
    print(f"  reduced -> {reduced_base}/<config>   traces -> {trace_base}/<config>",
          flush=True)

    rows: list[dict] = []
    # seed the manifest with every already-done catalog×config (so a --plan or a
    # fresh launch shows the folded-in revisit results immediately)
    for cfg in configs:
        for stem in stems:
            done = _already_done(trace_base, cfg, stem)
            if done:
                rows.append(_manifest_row(cfg, stem, f"skip({done})", 0.0, trace_base))

    todo: list[tuple[str, str, bool]] = []  # (config, stem, is_giant)
    for cfg in configs:
        for stem in fast:
            if not _already_done(trace_base, cfg, stem):
                todo.append((cfg, stem, False))
        for stem in giants:
            if not _already_done(trace_base, cfg, stem):
                todo.append((cfg, stem, True))

    print(f"\n  SKIP (already done): {len(rows)}   TO RUN: {len(todo)}", flush=True)
    if plan_only:
        print("\n  --- plan (--plan, nothing executed) ---", flush=True)
        for cfg in configs:
            for stem in stems:
                done = _already_done(trace_base, cfg, stem)
                tag = f"skip({done})" if done else (
                    "RUN-giant" if _catalog_size(cf_dir, stem) >= GIANT_RECORDS
                    else "RUN-fast")
                print(f"    {cfg:<12} {stem:<36} {tag}", flush=True)
        _write_manifest(rows)
        print(f"\n  manifest -> {MANIFEST_PATH}", flush=True)
        return 0

    _write_manifest(rows)

    fast_todo = [(c, s) for (c, s, g) in todo if not g]
    giant_todo = [(c, s) for (c, s, g) in todo if g]

    def worker(cfg: str, stem: str) -> None:
        print(f">>> START {cfg}/{stem}", flush=True)
        status, dt = _run_one(cfg, stem, cf_dir, reduced_base, trace_base)
        row = _manifest_row(cfg, stem, status, dt, trace_base)
        with _manifest_lock:
            rows.append(row)
        _write_manifest(rows)
        cov = row.get("coverage")
        red = row.get("redundancy")
        print(f"<<< DONE  {cfg}/{stem}  {status}  {dt:.0f}s  "
              f"cov={cov} red={red}", flush=True)

    # fast lane and giant lane run as two independent pools concurrently
    with ThreadPoolExecutor(max_workers=FAST_WORKERS) as fast_ex, \
         ThreadPoolExecutor(max_workers=GIANT_WORKERS) as giant_ex:
        futs = [fast_ex.submit(worker, c, s) for (c, s) in fast_todo]
        futs += [giant_ex.submit(worker, c, s) for (c, s) in giant_todo]
        for fut in as_completed(futs):
            exc = fut.exception()
            if exc is not None:
                print(f"!!! worker crashed: {exc}", flush=True)

    _write_manifest(rows)
    print("\n==================== OVERNIGHT SUMMARY ====================", flush=True)
    by_status: dict[str, int] = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    for st in sorted(by_status):
        print(f"  {st:<16} {by_status[st]}", flush=True)
    print(f"  manifest -> {MANIFEST_PATH}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", default=",".join(CONFIG_ORDER),
                    help="comma-separated configs to run (subset of "
                         f"{CONFIG_ORDER})")
    ap.add_argument("--cf-dir", type=Path, default=ROOT / "catalogs_conflict_free")
    ap.add_argument("--reduced-base", type=Path, default=ROOT / "catalogs_reduced")
    ap.add_argument("--trace-base", type=Path, default=ROOT / "traces")
    ap.add_argument("--plan", action="store_true",
                    help="print the plan (what runs / is skipped) and exit")
    args = ap.parse_args()

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    bad = [c for c in configs if c not in CONFIGS]
    if bad:
        print(f"unknown config(s): {bad}; known: {sorted(CONFIGS)}", flush=True)
        return 2
    # preserve CONFIG_ORDER regardless of CLI order
    configs = [c for c in CONFIG_ORDER if c in configs]

    return sweep(configs, args.cf_dir, args.reduced_base, args.trace_base,
                 args.plan)


if __name__ == "__main__":
    raise SystemExit(main())
