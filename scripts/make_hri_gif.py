#!/usr/bin/env python3
"""Side-by-side MuJoCo GIF: SSM stop-and-go (left) vs prediction-aware replanning (right).

Both panels replay the same scripted human (yellow capsule) and the same task.
Blue translucent capsules are the predicted occupancy the right-hand planner
avoids; the human turns red while the SSM layer holds the arm in a protective stop.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from arm_planner.hri import HUMAN_HALF_HEIGHT, HUMAN_RADIUS, EpisodeResult, run_episode

STATUS = {
    0: "moving",
    1: "SSM: slowed",
    2: "PROTECTIVE STOP",
    3: "replan: braking",
    4: "pick/place",
}
STATUS_RGB = {
    0: (120, 220, 120),
    1: (255, 200, 60),
    2: (255, 70, 70),
    3: (110, 170, 255),
    4: (200, 200, 200),
}


def capsule(scn: mujoco.MjvScene, p: np.ndarray, rgba: list[float], r: float) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.array([r, HUMAN_HALF_HEIGHT, 0.0]),
        np.asarray(p, dtype=np.float64),
        np.eye(3).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def sphere(scn: mujoco.MjvScene, p: np.ndarray, rgba: list[float], r: float) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(
        scn.geoms[scn.ngeom],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([r, 0.0, 0.0]),
        np.asarray(p, dtype=np.float64),
        np.eye(3).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def render_panel(
    res: EpisodeResult, label: str, times: np.ndarray, size: tuple[int, int], az: float
) -> list[np.ndarray]:
    from arm_planner.model import base_spec

    w, h = size
    spec = base_spec(visual=True)
    m = spec.compile()
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 640), max(h, 480)
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.45, 0.0, 0.35]
    cam.distance = 2.5
    cam.elevation = -42
    cam.azimuth = az
    log = res.log
    t_log = log["t"][:, 0]
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    ee = np.zeros((len(t_log), 3), dtype=np.float64)
    for k, q in enumerate(log["q"]):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        ee[k] = d.site_xpos[site]
    frames = []
    stops = 0
    for t in times:
        i = min(int(np.searchsorted(t_log, t)), len(t_log) - 1)
        done = t > t_log[-1]
        st = int(log["status"][i, 0])
        if not done:
            # count stops up to this frame
            seg = log["status"][: i + 1, 0]
            stops = int(np.sum((seg[1:] == 2) & (seg[:-1] != 2)) + (seg[0] == 2))
        d.qpos[:] = log["q"][i]
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, cam)
        scn = renderer.scene
        human_rgba = [0.95, 0.25, 0.2, 1.0] if st == 2 and not done else [0.95, 0.75, 0.2, 1.0]
        capsule(scn, log["human"][i], human_rgba, HUMAN_RADIUS)
        for p in ee[max(i - 100, 0) : i + 1 : 4]:  # flange trail, last 2 s
            sphere(scn, p, [0.2, 0.9, 0.4, 0.9], 0.012)
        if not done:
            for p in log["pred"][i][1:]:
                if p[2] > -1.0 and np.linalg.norm(p - log["human"][i]) > 0.05:
                    capsule(scn, p, [0.3, 0.6, 1.0, 0.18], HUMAN_RADIUS)
        img = Image.fromarray(renderer.render())
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, w, 36], fill=(0, 0, 0))
        dr.text((6, 4), label, fill=(255, 255, 255))
        if done:
            dr.text((6, 20), f"TASK DONE in {res.cycle_time:.1f} s", fill=(120, 220, 120))
        else:
            dr.text(
                (6, 20),
                f"t={t:5.1f}s  stops={stops}  {STATUS[st]}",
                fill=STATUS_RGB[st],
            )
        frames.append(np.asarray(img))
    renderer.close()
    return frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="approach")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--speedup", type=float, default=1.5)
    ap.add_argument("--width", type=int, default=420)
    ap.add_argument("--height", type=int, default=330)
    ap.add_argument("--azimuth", type=float, default=150.0)
    ap.add_argument("--out", type=Path, default=Path("media/hri_ssm_vs_predictive.gif"))
    a = ap.parse_args()
    runs = {
        mode: run_episode(mode, a.scenario, a.seed, record=True) for mode in ("ssm", "predictive")
    }
    for mode, r in runs.items():
        print(mode, r.row())
    t_end = max(r.cycle_time for r in runs.values()) + 1.0
    times = np.arange(0.0, t_end, a.speedup / a.fps)
    size = (a.width, a.height)
    left = render_panel(
        runs["ssm"], "BASELINE: ISO/TS 15066 SSM stop-and-go", times, size, a.azimuth
    )
    right = render_panel(
        runs["predictive"], "PREDICTION-AWARE replanning (+ same SSM layer)", times, size, a.azimuth
    )
    gap = np.full((a.height, 4, 3), 255, dtype=np.uint8)
    frames = [np.concatenate([lf, gap, rf], axis=1) for lf, rf in zip(left, right)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    swatch = np.zeros((64, frames[0].shape[1], 3), dtype=np.uint8)
    for i, c in enumerate([*STATUS_RGB.values(), (242, 191, 51), (242, 64, 51), (51, 230, 102)]):
        swatch[i * 8 : (i + 1) * 8] = c
    src = np.concatenate([*frames[:: max(len(frames) // 8, 1)], swatch], axis=0)
    pal = Image.fromarray(src).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    pil = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    pil[0].save(
        a.out,
        save_all=True,
        append_images=pil[1:],
        duration=int(1000 / a.fps),
        loop=0,
        optimize=True,
        disposal=1,
    )
    Image.fromarray(frames[len(frames) // 3]).save(a.out.with_suffix(".png"))
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.2f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
