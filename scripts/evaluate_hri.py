#!/usr/bin/env python3
"""Benchmark: SSM stop-and-go vs prediction-aware replanning vs the proactive layer.

Every (task, scenario, seed) is run once per mode on the identical human walk(s).
Writes <out>/results.csv (one row per episode) and <out>/summary.json with
per-scenario statistics and paired comparisons of every mode against ``ssm``
(mean difference with a 95 % bootstrap CI, faster / equal / slower counts and an
exact two-sided sign test).

    python scripts/evaluate_hri.py --seeds 50 --first-seed 50 --out results/hri/round2
    python scripts/evaluate_hri.py --legacy --seeds 50   # round-1 setup (results/hri/)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from arm_planner.hri import LEGACY_SCENARIOS, MODES, SCENARIOS, TASKS, run_episode


def _job(args: tuple[str, str, str, int, dict[str, Any]]) -> dict[str, Any]:
    mode, task, scenario, seed, overrides = args
    t0 = time.perf_counter()
    row: dict[str, Any] = run_episode(mode, scenario, seed, task=task, **overrides).row()
    row["wall_time_s"] = round(time.perf_counter() - t0, 2)
    return row


def sign_test(n_pos: int, n_neg: int) -> float:
    """Exact two-sided sign test p-value (ties dropped)."""
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return float(min(1.0, 2.0 * p))


def paired(d: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    boot = rng.choice(d, size=(2000, len(d)), replace=True).mean(axis=1)
    faster, slower = int((d < -1e-6).sum()), int((d > 1e-6).sum())
    return {
        "mean": round(float(d.mean()), 3),
        "ci95": [
            round(float(np.percentile(boot, 2.5)), 3),
            round(float(np.percentile(boot, 97.5)), 3),
        ],
        "median": round(float(np.median(d)), 3),
        "faster": faster,
        "equal": int(len(d) - faster - slower),
        "slower": slower,
        "slower_by_more_than_0.5s": int((d > 0.5).sum()),
        "sign_test_p": round(sign_test(slower, faster), 5),
    }


def mode_stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
    def col(k: str) -> np.ndarray:
        return np.array([float(r[k]) for r in rs], dtype=np.float64)

    return {
        "episodes": len(rs),
        "success": int(col("success").sum()),
        "cycle_time_mean": round(float(col("cycle_time").mean()), 3),
        "cycle_time_median": round(float(np.median(col("cycle_time"))), 3),
        "cycle_time_p90": round(float(np.percentile(col("cycle_time"), 90)), 3),
        "stops_total": int(col("n_stops").sum()),
        "episodes_with_stop": int((col("n_stops") > 0).sum()),
        "stop_time_mean": round(float(col("stop_time").mean()), 3),
        "slow_time_mean": round(float(col("slow_time").mean()), 3),
        "anticipate_time_mean": round(float(col("anticipate_time").mean()), 3),
        "min_separation_moving_min": round(float(col("min_separation_moving").min()), 4),
        "min_ssm_margin_min": round(float(col("min_ssm_margin").min()), 4),
        "violations_total": int(col("violations").sum()),
        "replans_mean": round(float(col("n_replans").mean()), 3),
        "reorders_mean": round(float(col("n_reorders").mean()), 3),
        "plan_time_mean_ms": round(float(col("plan_time_mean_ms").mean()), 2),
        "plan_time_max_ms": round(float(col("plan_time_max_ms").max()), 2),
        "monitor_time_mean_ms": round(float(col("monitor_time_mean_ms").mean()), 2),
        "monitor_time_max_ms": round(float(col("monitor_time_max_ms").max()), 2),
    }


def summarize(rows: list[dict[str, Any]], modes: list[str]) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    out: dict[str, Any] = {}
    tasks = sorted({r["task"] for r in rows})
    scenarios = [s for s in SCENARIOS if any(r["scenario"] == s for r in rows)]
    for task in tasks:
        out[task] = {}
        for sc in [*scenarios, "all"]:
            sel = [r for r in rows if r["task"] == task and (sc == "all" or r["scenario"] == sc)]
            if not sel:
                continue
            res: dict[str, Any] = {}
            by_key = {
                m: {(r["scenario"], r["seed"]): r for r in sel if r["mode"] == m} for m in modes
            }
            for m in modes:
                if by_key[m]:
                    res[m] = mode_stats(list(by_key[m].values()))
            for m in modes:
                if m == "ssm" or "ssm" not in by_key:
                    continue
                keys = [k for k in by_key["ssm"] if k in by_key[m]]
                if keys:
                    d = np.array(
                        [by_key[m][k]["cycle_time"] - by_key["ssm"][k]["cycle_time"] for k in keys],
                        dtype=np.float64,
                    )
                    base = float(np.mean([by_key["ssm"][k]["cycle_time"] for k in keys]))
                    res[f"paired_{m}_minus_ssm"] = {
                        **paired(d, rng),
                        "mean_pct": round(100.0 * float(d.mean()) / base, 2),
                    }
            if "predictive" in by_key and "proactive" in by_key:
                keys = [k for k in by_key["predictive"] if k in by_key["proactive"]]
                if keys:
                    d = np.array(
                        [
                            by_key["proactive"][k]["cycle_time"]
                            - by_key["predictive"][k]["cycle_time"]
                            for k in keys
                        ],
                        dtype=np.float64,
                    )
                    res["paired_proactive_minus_predictive"] = paired(d, rng)
            out[task][sc] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--first-seed", type=int, default=50)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS)
    ap.add_argument("--legacy", action="store_true", help="round-1 setup: shuttle, 3 scenarios")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="HRIConfig overrides")
    ap.add_argument("--out", type=Path, default=Path("results/hri/round2"))
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if a.legacy:
        a.tasks, a.scenarios, a.modes = ["shuttle"], list(LEGACY_SCENARIOS), ["ssm", "predictive"]
    overrides: dict[str, Any] = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v) if v[:1] in "[{0123456789-tf" and v not in ("", "-") else v
        if isinstance(overrides[k], list):
            overrides[k] = tuple(overrides[k])
    jobs = [
        (mode, task, sc, seed, overrides)
        for task in a.tasks
        for sc in a.scenarios
        for seed in range(a.first_seed, a.first_seed + a.seeds)
        for mode in a.modes
    ]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=2))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "config": {
            "seeds": [a.first_seed, a.first_seed + a.seeds - 1],
            "tasks": a.tasks,
            "scenarios": a.scenarios,
            "modes": a.modes,
            "overrides": {k: list(v) if isinstance(v, tuple) else v for k, v in overrides.items()},
        },
        "results": summarize(rows, a.modes),
        "wall_time_s": round(time.time() - t0, 1),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for task, by_sc in summary["results"].items():
        for sc, res in by_sc.items():
            line = [f"{task:8s} {sc:12s}"]
            for m in a.modes:
                if m in res:
                    line.append(
                        f"{m}: {res[m]['cycle_time_mean']:6.2f}s"
                        f" stop {res[m]['stop_time_mean']:.2f} viol {res[m]['violations_total']}"
                    )
                pk = f"paired_{m}_minus_ssm"
                if pk in res:
                    p = res[pk]
                    line.append(
                        f"[{p['mean']:+.2f} ({p['mean_pct']:+.1f}%)"
                        f" f/e/s {p['faster']}/{p['equal']}/{p['slower']}]"
                    )
            print("  ".join(line))


if __name__ == "__main__":
    main()
