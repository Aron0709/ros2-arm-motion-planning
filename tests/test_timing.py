import numpy as np
import pytest

from arm_planner import time_parameterize

VMAX = np.array([1.0, 1.0, 2.0])
AMAX = np.array([2.0, 1.0, 4.0])


@pytest.mark.parametrize(
    "path",
    [
        [[0, 0, 0], [2.0, 0.5, -1.0], [2.0, 1.5, 1.0]],
        [[0, 0, 0], [0.01, 0.0, 0.0]],  # short -> triangular profile
        [[0, 0, 0], [1, 1, 1], [1, 1, 1], [0, 0, 0]],  # duplicate waypoint
    ],
)
def test_limits_and_endpoints(path) -> None:
    traj = time_parameterize(np.array(path, float), VMAX, AMAX)
    t, q, qd, qdd = traj.sample_uniform(0.002)
    assert np.allclose(q[0], path[0]) and np.allclose(q[-1], path[-1])
    assert np.allclose(qd[0], 0) and np.allclose(qd[-1], 0)
    assert np.all(np.abs(qd) <= VMAX + 1e-9)
    assert np.all(np.abs(qdd) <= AMAX + 1e-9)
    # velocity is the derivative of position (finite differences)
    fd = np.diff(q, axis=0) / np.diff(t)[:, None]
    assert np.all(np.abs(fd) <= VMAX + 1e-6)


def test_passes_through_waypoints_and_is_time_optimal_for_one_segment() -> None:
    wp = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    traj = time_parameterize(wp, VMAX, AMAX)
    # joint 0: v=1, a=2 -> ramp 0.5 s covers 0.25 each; cruise 3.5 s => 4.5 s total
    assert traj.duration == pytest.approx(4.5)
    q_mid, qd_mid, _ = traj.sample(2.25)
    assert np.allclose(q_mid, [2.0, 0, 0]) and np.allclose(qd_mid, [1.0, 0, 0])
