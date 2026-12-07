"""
Tests für die Stoß-Bedingung "push" in compare/benchmark.py (Phase 8).

Ausführen:  python -m pytest tests/test_push.py -v
"""

import numpy as np
import pytest

from compare.benchmark import CONDITIONS, IKPolicy, push_force, run_episode
from envs.ur5e_reach_env import UR5eReachEnv

PUSH = {"step": 3, "steps": 2, "force": 400.0}


@pytest.fixture
def env():
    e = UR5eReachEnv()
    yield e
    e.close()


def test_push_force_is_horizontal_and_perpendicular():
    start, goal = np.array([0.0, 0.5, 0.4]), np.array([0.3, 0.5, 0.6])
    f = push_force(start, goal, seed=0, force=100.0)
    assert np.linalg.norm(f) == pytest.approx(100.0)
    assert f[2] == pytest.approx(0.0)                       # waagerecht
    assert f @ (goal - start) == pytest.approx(0.0)         # senkrecht zur Fahrtrichtung


def test_push_direction_depends_on_seed_parity():
    start, goal = np.zeros(3), np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(push_force(start, goal, 2, 1.0), -push_force(start, goal, 3, 1.0))


def test_push_force_vertical_motion_does_not_crash():
    f = push_force(np.zeros(3), np.array([0.0, 0.0, 0.5]), seed=0, force=10.0)
    assert np.linalg.norm(f) == pytest.approx(10.0)


class Recorder(IKPolicy):
    """IKPolicy, die bei jedem act() die gerade anliegende Kraft mitschreibt."""

    def __init__(self):
        super().__init__()
        self.forces = []

    def act(self, env, obs):
        self.forces.append(env.data.xfrc_applied.copy())
        return super().act(env, obs)


def test_push_only_inside_window(env):
    policy = Recorder()
    run_episode(env, policy, seed=1, hold=True, push=PUSH)
    active = [np.any(f != 0) for f in policy.forces]
    expected = [PUSH["step"] <= k < PUSH["step"] + PUSH["steps"] for k in range(len(active))]
    assert active == expected
    assert np.all(env.data.xfrc_applied == 0)               # nach dem Fenster wieder weg


def test_push_moves_the_arm(env):
    a = run_episode(env, IKPolicy(), seed=1, hold=True)
    b = run_episode(env, IKPolicy(), seed=1, hold=True, push=PUSH)
    np.testing.assert_allclose(a["ee"][:PUSH["step"] + 1], b["ee"][:PUSH["step"] + 1])
    assert np.max(np.linalg.norm(a["ee"] - b["ee"], axis=1)) > 0.003


def test_no_push_leaves_episode_unchanged(env):
    a = run_episode(env, IKPolicy(), seed=4)
    b = run_episode(env, IKPolicy(), seed=4, push=None)
    np.testing.assert_allclose(a["ee"], b["ee"])


def test_push_condition_registered():
    c = CONDITIONS["push"]
    assert c["hold"] and c["push"]["force"] > 0
