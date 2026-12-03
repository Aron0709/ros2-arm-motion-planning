#!/usr/bin/env python3
"""Benchmark: SSM stop-and-go vs prediction-aware replanning with a human in the cell.

Every (scenario, seed) pair is run once per mode on the identical human path.
Writes results/hri/results.csv (one row per episode) and results/hri/summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from arm_planner.hri import MODES, SCENARIOS, run_episode


def _job(args: tuple[str, str, int, str]) -> dict[str, Any]:
    mode, scenario, seed, predictor = args
    t0 = time.perf_counter()
    row: dict[str, Any] = run_episode(mode, scenario, seed, predictor=predictor).row()
    row["wall_time_s"] = round(time.perf_counter() - t0, 2)
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    groups = [*SCENARIOS, "all"]
    for sc in groups:
        out[sc] = {}
        for mode in MODES:
            rs = [r for r in rows if r["mode"] == mode and (sc == "all" or r["scenario"] == sc)]
            if not rs:
                continue

            def col(k: str, rs: list[dict[str, Any]] = rs) -> np.ndarray:
                return np.array([float(r[k]) for r in rs], dtype=np.float64)

            out[sc][mode] = {
                "episodes": len(rs),
                "success": int(col("success").sum()),
                "cycle_time_mean": round(float(col("cycle_time").mean()), 3),
                "cycle_time_median": round(float(np.median(col("cycle_time"))), 3),
                "cycle_time_p90": round(float(np.percentile(col("cycle_time"), 90)), 3),
                "stops_mean": round(float(col("n_stops").mean()), 3),
                "stops_total": int(col("n_stops").sum()),
                "stop_time_mean": round(float(col("stop_time").mean()), 3),
                "slow_time_mean": round(float(col("slow_time").mean()), 3),
                "episodes_with_stop": int((col("n_stops") > 0).sum()),
                "min_separation_moving_min": round(float(col("min_separation_moving").min()), 4),
                "min_separation_min": round(float(col("min_separation").min()), 4),
                "min_ssm_margin_min": round(float(col("min_ssm_margin").min()), 4),
                "violations_total": int(col("violations").sum()),
                "replans_mean": round(float(col("n_replans").mean()), 3),
                "plan_time_mean_ms": round(float(col("plan_time_mean_ms").mean()), 2),
                "plan_time_max_ms": round(float(col("plan_time_max_ms").max()), 2),
                "monitor_time_mean_ms": round(float(col("monitor_time_mean_ms").mean()), 2),
                "monitor_time_max_ms": round(float(col("monitor_time_max_ms").max()), 2),
            }
        if len(out[sc]) == 2:
            ssm = {(r["scenario"], r["seed"]): r for r in rows if r["mode"] == "ssm"}
            pred = {(r["scenario"], r["seed"]): r for r in rows if r["mode"] == "predictive"}
            keys = [k for k in ssm if k in pred and (sc == "all" or k[0] == sc)]
            d = np.array([pred[k]["cycle_time"] - ssm[k]["cycle_time"] for k in keys])
            out[sc]["paired_cycle_time_delta"] = {
                "mean": round(float(d.mean()), 3),
                "median": round(float(np.median(d)), 3),
                "predictive_faster": int((d < -1e-6).sum()),
                "equal": int((np.abs(d) <= 1e-6).sum()),
                "predictive_slower": int((d > 1e-6).sum()),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--predictor", default="cv_brake", choices=["cv", "cv_brake"])
    ap.add_argument("--out", type=Path, default=Path("results/hri"))
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = [
        (mode, sc, seed, a.predictor)
        for sc in SCENARIOS
        for seed in range(a.first_seed, a.first_seed + a.seeds)
        for mode in MODES
    ]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=4))
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "config": {
            "seeds": a.seeds,
            "first_seed": a.first_seed,
            "scenarios": list(SCENARIOS),
            "predictor": a.predictor,
        },
        "results": summarize(rows),
        "wall_time_s": round(time.time() - t0, 1),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["results"], indent=1))


if __name__ == "__main__":
    main()
