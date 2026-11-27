"""
Tests für envs/ur5e_obstacle_env.py und compare/obstacle_ik.py (Phase 8, Hindernis).

Ausführen:  python -m pytest tests/test_obstacle.py -v
"""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from compare.benchmark import IKPolicy, compatible, run_episode
from compare.obstacle_ik import IKAvoidPolicy
from envs.ur5e_obstacle_env import OBS_DIM, ObstacleReachEnv
from envs.ur5e_reach_env import UR5eReachEnv
from rl.residual import ResidualIKWrapper


@pytest.fixture(scope="module")
def env():
    e = ObstacleReachEnv()
    yield e
    e.close()


def test_env_checker():
    e = ObstacleReachEnv()
    check_env(e, skip_render_check=True)
    e.close()


def test_obs_layout(env):
    """Die ersten 21 Werte wie in UR5eReachEnv, danach Hindernis-Mitte, Radius, Mitte − ee."""
    obs, _ = env.reset(seed=1)
    assert obs.shape == (OBS_DIM,)
    np.testing.assert_allclose(obs[15:18], env.goal_pos, atol=1e-6)
    np.testing.assert_allclose(obs[21:24], env.obstacle_pos, atol=1e-6)
    assert obs[24] == pytest.approx(env.obstacle_radius, abs=1e-6)
    np.testing.assert_allclose(obs[25:28], env.obstacle_pos - env.ee_pos(), atol=1e-6)


def test_placement_between_start_and_goal(env):
    for seed in range(20):
        obs, info = env.reset(seed=seed)
        start, goal, c, r = env.ee_pos(), env.goal_pos, env.obstacle_pos, env.obstacle_radius
        assert info["clearance"] > 0.02, "Hindernis berührt den Arm schon beim Start"
        assert np.linalg.norm(c - goal) > r + env.clearance_start_goal
        assert np.linalg.norm(c - start) > r + env.clearance_start_goal
        # Mitte liegt nah an der Strecke Start → Ziel (seitlich höchstens 3 cm)
        d = goal - start
        t = (c - start) @ d / (d @ d)
        assert 0.3 < t < 0.7
        assert np.linalg.norm(start + t * d - c) < 0.031


def test_same_seed_same_obstacle(env):
    env.reset(seed=5)
    c1, r1 = env.obstacle_pos.copy(), env.obstacle_radius
    env.reset(seed=6)
    env.reset(seed=5)
    np.testing.assert_allclose(env.obstacle_pos, c1)
    assert env.obstacle_radius == r1


def test_obstacle_blocks_plain_ik_and_avoid_policy_avoids_it(env):
    """Das Hindernis liegt wirklich im Weg, und die klassische Vermeidung funktioniert."""
    n = 20
    plain = [run_episode(env, IKPolicy(), seed=20_000 + i)["collided"] for i in range(n)]
    avoid = [run_episode(env, IKAvoidPolicy(), seed=20_000 + i) for i in range(n)]
    assert np.mean(plain) > 0.8
    assert np.mean([t["collided"] for t in avoid]) <= 0.1
    assert np.mean([t["success"] for t in avoid]) >= 0.7


def test_collision_penalty(env):
    """Mit der reinen IK gegen das Hindernis fahren: Belohnung = Basis-Belohnung − Strafe."""
    policy = IKPolicy()
    for seed in range(20_000, 20_020):
        obs, _ = env.reset(seed=seed)
        policy.reset(env, obs)
        for _ in range(env.max_steps):
            action = policy.act(env, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            if info["collision"]:
                expected = (-info["distance"] - 0.01 * np.sum(np.clip(action, -1, 1) ** 2)
                            + 10 * info["is_success"] - env.collision_penalty)
                assert reward == pytest.approx(expected)
                return
            if terminated or truncated:
                break
    pytest.fail("Keine Kollision in 20 Episoden mit der reinen IK")


def test_benchmark_skips_incompatible_policies():
    class Dim21:
        obs_dim = 21
    assert compatible(IKPolicy(), ObstacleReachEnv())
    assert not compatible(Dim21(), ObstacleReachEnv())
    assert not compatible(IKAvoidPolicy(), UR5eReachEnv())


def test_residual_wrapper_on_obstacle_env():
    e = ResidualIKWrapper(ObstacleReachEnv(), base="open")
    obs, _ = e.reset(seed=2)
    assert obs.shape == (OBS_DIM + 6,)
    e.step(np.zeros(6))
    e.close()
