#!/usr/bin/env python3
"""Benchmark the planners over N random scenes; writes results/*.csv|json|md."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from arm_planner import PlanningPipeline, random_scene
from arm_planner.pipeline import ee_path_length, min_clearance
from arm_planner.planners.base import path_length

# Success is decided by an iteration budget (hardware independent); the wall-clock
# timeout is only a backstop. RRT* additionally refines for 1500 iterations after
# its first solution (RRTStar.refine_iterations).
MAX_ITERATIONS = 10_000

CONFIGS: dict[str, tuple[str, dict[str, object]]] = {
    "RRT-Connect": ("rrt_connect", {}),
    "RRT* (bidirectional)": ("rrt_star", {"mode": "bidirectional"}),
    "RRT* (goal-rooted)": ("rrt_star", {"mode": "goal"}),
    "RRT* (start-rooted)": ("rrt_star", {"mode": "start"}),
}


def run_scene(args: tuple[int, float, list[str]]) -> list[dict[str, Any]]:
    seed, timeout, labels = args
    scene = random_scene(seed)
    rows = []
    for label in labels:
        planner, kwargs = CONFIGS[label]
        kw = {"max_iterations": MAX_ITERATIONS, **kwargs}
        pp = PlanningPipeline(scene, planner=planner, seed=seed, planner_kwargs=kw)
        res = pp.plan(scene.start, scene.goal, timeout=timeout)
        row: dict[str, Any] = {
            "seed": seed,
            "planner": label,
            "success": res.success,
            "planning_time_s": res.raw.planning_time,
            "iterations": res.raw.iterations,
            "tree_nodes": res.raw.n_nodes,
            "collision_checks": res.raw.collision_checks,
        }
        if res.success:
            assert res.trajectory is not None
            row.update(
                raw_length_rad=path_length(res.raw.path),
                smoothed_length_rad=res.smoothed_length,
                raw_ee_length_m=ee_path_length(pp.checker, res.raw.path),
                smoothed_ee_length_m=ee_path_length(pp.checker, res.smoothed_path),
                raw_waypoints=len(res.raw.path),
                smoothed_waypoints=len(res.smoothed_path),
                smoothing_time_s=res.smoothing_time,
                min_clearance_m=min_clearance(pp.checker, res.smoothed_path),
                raw_min_clearance_m=min_clearance(pp.checker, res.raw.path),
                trajectory_duration_s=res.trajectory.duration,
            )
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for label in dict.fromkeys(x["planner"] for x in rows):
        r = [x for x in rows if x["planner"] == label]
        ok = [x for x in r if x["success"]]

        def med(k: str, ok: list[dict[str, Any]] = ok) -> float:
            return float(np.median([x[k] for x in ok])) if ok else float("nan")

        out[label] = {
            "n": len(r),
            "success_rate": len(ok) / len(r),
            "time_median_s": med("planning_time_s"),
            "collision_checks_median": med("collision_checks"),
            "time_p90_s": float(np.percentile([x["planning_time_s"] for x in ok], 90))
            if ok
            else float("nan"),
            "raw_length_median_rad": med("raw_length_rad"),
            "smoothed_length_median_rad": med("smoothed_length_rad"),
            "length_reduction_median_pct": float(
                np.median([100 * (1 - x["smoothed_length_rad"] / x["raw_length_rad"]) for x in ok])
            )
            if ok
            else float("nan"),
            "raw_ee_length_median_m": med("raw_ee_length_m"),
            "smoothed_ee_length_median_m": med("smoothed_ee_length_m"),
            "min_clearance_min_m": float(min(x["min_clearance_m"] for x in ok))
            if ok
            else float("nan"),
            "min_clearance_median_m": med("min_clearance_m"),
            "duration_median_s": med("trajectory_duration_s"),
            "smoothed_waypoints_median": med("smoothed_waypoints"),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=60)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(
            ex.map(
                run_scene,
                [(s, a.timeout, a.configs) for s in range(a.first_seed, a.first_seed + a.scenes)],
            )
        ):
            rows.extend(r)
            print(
                f"scene {i}: "
                + ", ".join(
                    f"{x['planner']}={'ok' if x['success'] else 'FAIL'} {x['planning_time_s']:.2f}s"
                    for x in r
                ),
                flush=True,
            )
    keys = list(dict.fromkeys(list(rows[0].keys()) + [k for r in rows for k in r]))
    with open(a.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    meta = {
        "scenes": a.scenes,
        "first_seed": a.first_seed,
        "configs": a.configs,
        "max_iterations": MAX_ITERATIONS,
        "timeout_s": a.timeout,
        "workers": a.workers,
        "wall_time_s": time.time() - t0,
        "machine": f"{platform.machine()} {platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    (a.out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    print(json.dumps({"meta": meta, "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
