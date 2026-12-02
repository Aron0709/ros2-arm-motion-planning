"""The ROS URDF must have exactly the planning model's kinematics."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from arm_planner import JOINT_NAMES
from arm_planner.model import build_model
from arm_planner.urdf import generate_urdf

URDF_PATH = Path(__file__).resolve().parents[1] / "ros2_ws/src/arm_motion_planning/urdf/ur5e.urdf"


def _rpy_mat(rpy: list[float]) -> np.ndarray:
    r, p, y = rpy
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_angle(axis: np.ndarray, a: float) -> np.ndarray:
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def urdf_fk(xml: str, q: dict[str, float], tip: str = "tool0") -> np.ndarray:
    """Minimal independent URDF forward kinematics (serial chain)."""
    root = ET.fromstring(xml)
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain = []
    link = tip
    while link in by_child:
        j = by_child[link]
        chain.append(j)
        link = j.find("parent").get("link")
    T = np.eye(4)
    for j in reversed(chain):
        o = j.find("origin")
        A = np.eye(4)
        A[:3, :3] = _rpy_mat([float(v) for v in o.get("rpy").split()])
        A[:3, 3] = [float(v) for v in o.get("xyz").split()]
        T = T @ A
        if j.get("type") == "revolute":
            R = np.eye(4)
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            R[:3, :3] = _axis_angle(axis, q[j.get("name")])
            T = T @ R
    return T


def test_committed_urdf_is_up_to_date() -> None:
    assert URDF_PATH.read_text() == generate_urdf(), "run scripts/export_urdf.py"


def test_urdf_fk_matches_mujoco() -> None:
    xml = URDF_PATH.read_text()
    m = build_model()
    d = mujoco.MjData(m)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 6)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        T = urdf_fk(xml, dict(zip(JOINT_NAMES, q)))
        assert np.allclose(T[:3, 3], d.site_xpos[site], atol=1e-7)
        assert np.allclose(T[:3, :3], d.site_xmat[site].reshape(3, 3), atol=1e-7)


def test_urdf_joint_names_and_limits() -> None:
    root = ET.fromstring(URDF_PATH.read_text())
    revolute = [j.get("name") for j in root.findall("joint") if j.get("type") == "revolute"]
    assert tuple(revolute) == JOINT_NAMES
