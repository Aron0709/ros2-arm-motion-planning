#!/usr/bin/env python3
"""Render the planned trajectories in MuJoCo and write media/demo.gif."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from arm_planner import PlanningPipeline, random_scene
from arm_planner.model import build_model
from arm_planner.pipeline import densify


def add_capsule(
    scn: mujoco.MjvScene, a: np.ndarray, b: np.ndarray, r: float, rgba: list[float]
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.zeros(9),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, a, b)
    scn.ngeom += 1


def add_sphere(scn: mujoco.MjvScene, p: np.ndarray, r: float, rgba: list[float]) -> None:
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([r, 0, 0]),
        p,
        np.eye(3).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def render_scene(seed: int, fps: int, width: int, height: int) -> tuple[list[np.ndarray], dict]:
    scene = random_scene(seed)
    pp = PlanningPipeline(scene, planner="rrt_connect", seed=seed)
    res = pp.plan(scene.start, scene.goal, timeout=30)
    assert res.success and res.trajectory is not None
    traj = res.trajectory
    ee_raw = np.array([pp.checker.ee_position(q) for q in densify(res.raw.path, 0.05)])
    ee_smooth = np.array([pp.checker.ee_position(q) for q in densify(res.smoothed_path, 0.02)])

    m = build_model(scene, visual=True)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(width, 640), max(height, 480)
    for g in range(m.ngeom):  # translucent obstacles so the arm stays visible
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("obstacle_"):
            m.geom_rgba[g] = [0.9, 0.5, 0.2, 0.55]
    d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height, width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.35]
    cam.distance = 2.1
    cam.elevation = -28
    shelf_center = np.mean([b.center for b in scene.obstacles[:2]], axis=0)
    cam.azimuth = float(np.degrees(np.arctan2(shelf_center[1], shelf_center[0]))) + 35

    frames = []
    n = int(np.ceil(traj.duration * fps))
    times = list(np.linspace(0, traj.duration, n + 1)) + [traj.duration] * (fps // 2)
    trace: list[np.ndarray] = []
    for t in times:
        q, _, _ = traj.sample(t)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        trace.append(pp.checker.ee_position(q))
        renderer.update_scene(d, cam)
        scn = renderer.scene
        for a, b in zip(ee_raw[:-1], ee_raw[1:]):
            add_capsule(scn, a, b, 0.003, [0.9, 0.2, 0.2, 0.5])
        for a, b in zip(ee_smooth[:-1], ee_smooth[1:]):
            add_capsule(scn, a, b, 0.006, [0.1, 0.8, 0.3, 0.9])
        add_sphere(scn, ee_smooth[-1], 0.025, [0.1, 0.9, 0.3, 0.6])
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, width, 22], fill=(0, 0, 0))
        draw.text(
            (6, 5),
            f"scene {seed} | RRT-Connect + shortcut | "
            f"path {res.raw_length:.1f} -> {res.smoothed_length:.1f} rad | "
            f"t={t:4.2f}/{traj.duration:.2f}s",
            fill=(255, 255, 255),
        )
        draw.text(
            (6, height - 16),
            "red: raw RRT path   green: shortcut-smoothed (executed)",
            fill=(255, 255, 255),
        )
        frames.append(np.asarray(img))
    renderer.close()
    info = {
        "seed": seed,
        "plan_ms": res.raw.planning_time * 1e3,
        "raw": res.raw_length,
        "smooth": res.smoothed_length,
        "duration": traj.duration,
    }
    return frames, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 3, 12])
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--width", type=int, default=560)
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--out", type=Path, default=Path("media/demo.gif"))
    a = ap.parse_args()
    frames: list[np.ndarray] = []
    for s in a.seeds:
        f, info = render_scene(s, a.fps, a.width, a.height)
        print(info)
        frames += f
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # one shared adaptive palette keeps the GIF small and flicker-free
    # (plus a swatch of the overlay colours, which cover too few pixels to survive otherwise)
    swatch = np.zeros((40, frames[0].shape[1], 3), dtype=np.uint8)
    for i, c in enumerate([(230, 50, 50), (25, 200, 75), (40, 220, 80), (255, 255, 255)]):
        swatch[i * 10 : (i + 1) * 10] = c
    src = np.concatenate([*frames[:: max(len(frames) // 8, 1)], swatch], axis=0)
    pal = Image.fromarray(src).quantize(colors=160, method=Image.Quantize.MEDIANCUT)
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
    Image.fromarray(frames[len(frames) // 6]).save(a.out.with_name("demo_frame.png"))
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.2f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
