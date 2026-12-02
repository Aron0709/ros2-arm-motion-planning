#!/usr/bin/env python3
"""Planner comparison figures from results/*/results.csv -> media/*.png."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# categorical slots in fixed order (one colour per planner, everywhere)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def style(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("media/planner_comparison.png"))
    a = ap.parse_args()
    rows = load(a.csv)
    labels = list(dict.fromkeys(r["planner"] for r in rows))
    color = {lab: COLORS[i % len(COLORS)] for i, lab in enumerate(labels)}
    by = {lab: [r for r in rows if r["planner"] == lab] for lab in labels}
    ok = {lab: [r for r in by[lab] if r["success"] == "True"] for lab in labels}
    y = np.arange(len(labels))[::-1]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=130)
    fig.patch.set_facecolor("white")

    ax = axes[0, 0]
    rates = [100 * len(ok[lab]) / len(by[lab]) for lab in labels]
    ax.barh(y, rates, color=[color[lab] for lab in labels], height=0.55)
    for yi, lab, r in zip(y, labels, rates):
        ax.text(
            r + 1,
            yi,
            f"{r:.0f}%  ({len(ok[lab])}/{len(by[lab])})",
            va="center",
            fontsize=9,
            color=TEXT,
        )
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 118)
    ax.set_xlabel("success rate (%)", color=TEXT2)
    style(ax, "Success rate (10k-iteration budget)")

    ax = axes[0, 1]
    for yi, lab in zip(y, labels):
        t = np.array([float(r["planning_time_s"]) for r in ok[lab]])
        if len(t) == 0:
            continue
        jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(t))
        ax.scatter(t, yi + jitter, s=12, color=color[lab], alpha=0.6, linewidths=0)
        ax.plot([np.median(t)] * 2, [yi - 0.3, yi + 0.3], color=TEXT, linewidth=2)
        ax.text(
            np.median(t),
            yi + 0.36,
            f"median {np.median(t):.2f} s",
            ha="center",
            fontsize=8,
            color=TEXT,
        )
    ax.set_xscale("log")
    ax.set_yticks(y, labels)
    ax.set_xlabel("planning time of successful runs (s, log)", color=TEXT2)
    style(ax, "Planning time (wall clock, shared machine)")

    ax = axes[1, 0]
    for yi, lab in zip(y, labels):
        raw = np.array([float(r["raw_length_rad"]) for r in ok[lab]])
        sm = np.array([float(r["smoothed_length_rad"]) for r in ok[lab]])
        if len(raw) == 0:
            continue
        for vals, dy, alpha, name in ((raw, 0.15, 0.35, "raw"), (sm, -0.15, 1.0, "smoothed")):
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            ax.plot(
                [q1, q3],
                [yi + dy] * 2,
                color=color[lab],
                alpha=alpha,
                linewidth=6,
                solid_capstyle="round",
            )
            ax.plot(
                med,
                yi + dy,
                "o",
                color="white",
                markeredgecolor=color[lab],
                markersize=7,
                markeredgewidth=2,
                alpha=1.0,
            )
            ax.text(q3 + 0.3, yi + dy, f"{name} {med:.1f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, labels)
    ax.set_xlabel("joint-space path length (rad): median and IQR", color=TEXT2)
    style(ax, "Path length before (faint) / after (solid) shortcutting")

    ax = axes[1, 1]
    bins = np.linspace(0.0085, 0.0145, 25)
    for lab in labels:
        c = np.array([float(r["min_clearance_m"]) for r in ok[lab]]) * 1000
        if len(c):
            ax.hist(
                np.clip(c, None, 14.4),
                bins=bins * 1000,
                histtype="step",
                linewidth=2,
                color=color[lab],
                label=lab,
            )
    ax.axvline(10, color=TEXT2, linestyle="--", linewidth=1)
    ax.text(10.1, ax.get_ylim()[1] * 0.92, "1 cm planning margin", fontsize=8, color=TEXT2)
    ax.set_xlabel("min. clearance of executed path (mm; >=14.5 clipped)", color=TEXT2)
    ax.set_ylabel("scenes", color=TEXT2)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style(ax, "Clearance (dense re-check at 0.005 rad)")

    n_scenes = len({r["seed"] for r in rows})
    fig.suptitle(
        f"UR5e shelf-reaching benchmark: {n_scenes} random scenes",
        x=0.01,
        ha="left",
        fontsize=13,
        color=TEXT,
    )
    fig.tight_layout()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, facecolor="white")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
