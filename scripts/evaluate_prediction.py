#!/usr/bin/env python3
"""Open-loop prediction error of the human-motion predictors on held-out seeds.

For every (scenario, seed, person) the scripted walk is fed to a HumanTracker at the
control rate (50 Hz). Every 0.1 s, while the person is within the sensing range,
each predictor forecasts the position 0.5 s and 1.0 s ahead; the error is the
Euclidean distance to where the person actually is then. Reports mean / p90 error
per scenario and horizon, and how often the predictor was *worse* than the
braking-aware constant-velocity baseline (cv_brake) by more than 5 cm.

The learned predictor's shipped weights are trained on seeds >= 1000. With
``--leave-one-out`` it is additionally retrained without each scenario and tested on
that unseen scenario (held-out scenario, not only held-out seeds).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from arm_planner import human_prediction as hp
from arm_planner.hri import CELL_GOALS, HUMAN_MIN_RANGE, SCENARIOS, HumanTracker, make_humans

HORIZONS = (0.5, 1.0)
PREDICTORS = ("cv", "cv_brake", "intent", "learned")


def errors(
    scenario: str, seeds: range, predictors: tuple[str, ...], dt: float = 0.02
) -> dict[str, dict[float, list[float]]]:
    out: dict[str, dict[float, list[float]]] = {p: {h: [] for h in HORIZONS} for p in predictors}
    every = int(round(0.1 / dt))
    for seed in seeds:
        for path in make_humans(scenario, seed):
            trackers = {
                p: HumanTracker(predictor=p, goals=CELL_GOALS, edge_range=HUMAN_MIN_RANGE + 0.1)
                for p in predictors
            }
            n = int((path.duration - max(HORIZONS)) / dt)
            for k in range(n):
                t = k * dt
                pos = path.position(t)
                for tr in trackers.values():
                    tr.update(pos, t)
                if k % every or k < 10 or float(np.linalg.norm(pos[:2])) > 3.0:
                    continue
                for h in HORIZONS:
                    truth = path.position(t + h)[:2]
                    for p, tr in trackers.items():
                        pred = tr.state_at(h)[0][:2]
                        out[p][h].append(float(np.linalg.norm(pred - truth)))
    return out


def stats(err: dict[str, dict[float, list[float]]]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for p, by_h in err.items():
        res[p] = {}
        for h, e in by_h.items():
            a = np.asarray(e, dtype=np.float64)
            b = np.asarray(err["cv_brake"][h], dtype=np.float64)
            res[p][f"{h:.1f}s"] = {
                "mean_m": round(float(a.mean()), 4),
                "median_m": round(float(np.median(a)), 4),
                "p90_m": round(float(np.percentile(a, 90)), 4),
                "worse_than_cv_brake_by_5cm": round(float(np.mean(a > b + 0.05)), 4),
                "samples": len(a),
            }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--first-seed", type=int, default=50)
    ap.add_argument("--leave-one-out", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/hri/prediction"))
    a = ap.parse_args()
    seeds = range(a.first_seed, a.first_seed + a.seeds)
    summary: dict[str, Any] = {
        "config": {"seeds": [seeds.start, seeds.stop - 1], "horizons_s": list(HORIZONS)},
        "per_scenario": {},
    }
    pooled: dict[str, dict[float, list[float]]] = {p: {h: [] for h in HORIZONS} for p in PREDICTORS}
    for sc in SCENARIOS:
        e = errors(sc, seeds, PREDICTORS)
        summary["per_scenario"][sc] = stats(e)
        for p in PREDICTORS:
            for h in HORIZONS:
                pooled[p][h] += e[p][h]
        print(sc, json.dumps(summary["per_scenario"][sc]["intent"]))
    summary["all"] = stats(pooled)
    if a.leave_one_out:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "train_predictor", Path(__file__).with_name("train_predictor.py")
        )
        assert spec is not None and spec.loader is not None
        tp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tp)
        loo: dict[str, Any] = {}
        shipped = hp.default_ridge()
        for sc in SCENARIOS:
            hp._CACHE["default"] = tp.train([s for s in SCENARIOS if s != sc], 300)
            e = errors(sc, seeds, ("cv_brake", "learned"))
            loo[sc] = {f"{h:.1f}s": round(float(np.mean(e["learned"][h])), 4) for h in HORIZONS}
        hp._CACHE["default"] = shipped
        summary["learned_leave_one_scenario_out_mean_m"] = loo
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["all"], indent=1))


if __name__ == "__main__":
    main()
