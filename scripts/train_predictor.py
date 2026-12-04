#!/usr/bin/env python3
"""Train the learned (ridge) human-motion predictor on scripted walks of TRAINING seeds.

Training seeds start at 1000; every evaluation in this repo uses seeds < 1000, so
the predictor never sees an evaluation walk. Writes src/arm_planner/data/ridge_predictor.npz.

    python scripts/train_predictor.py                 # all scenarios, seeds 1000-1299
    python scripts/train_predictor.py --exclude hesitant --out w.npz   # leave one out
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from arm_planner.hri import SCENARIOS, make_humans
from arm_planner.human_prediction import WEIGHTS_FILE, RidgePredictor, training_samples

TRAIN_FIRST_SEED = 1000


def train(
    scenarios: list[str], seeds: int, first_seed: int = TRAIN_FIRST_SEED, l2: float = 1e-7
) -> RidgePredictor:
    feats, targets = [], []
    for sc in scenarios:
        for seed in range(first_seed, first_seed + seeds):
            for h in make_humans(sc, seed):
                f, y = training_samples(h.times, h.xy)
                feats.append(f)
                targets.append(y)
    return RidgePredictor.fit(np.vstack(feats), np.vstack(targets), l2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=300)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--l2", type=float, default=1e-7)
    ap.add_argument("--out", type=Path, default=WEIGHTS_FILE)
    a = ap.parse_args()
    scenarios = [s for s in SCENARIOS if s not in a.exclude]
    model = train(scenarios, a.seeds, l2=a.l2)
    model.save(a.out)
    print(f"trained on {scenarios} x {a.seeds} seeds -> {a.out}  {model.weights.shape}")


if __name__ == "__main__":
    main()
