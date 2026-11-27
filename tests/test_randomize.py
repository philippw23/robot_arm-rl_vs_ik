"""
Tests für rl/randomize.py: Domain Randomization (Phase 8).

Ausführen:  python -m pytest tests/test_randomize.py -v
"""

import numpy as np
from gymnasium.utils.env_checker import check_env

from compare.benchmark import IKPolicy
from envs.ur5e_obstacle_env import ObstacleReachEnv
from envs.ur5e_reach_env import UR5eReachEnv
from rl.randomize import DomainRandomization
from rl.residual import ResidualIKWrapper


def test_env_checker():
    env = DomainRandomization(UR5eReachEnv())
    check_env(env, skip_render_check=True)
    env.close()


def test_both_conditions_occur_and_cover_benchmark():
    env = DomainRandomization(UR5eReachEnv())
    stds, gravcomp = [], []
    for seed in range(200):
        _, info = env.reset(seed=seed)
        stds.append(info["noise_std"])
        gravcomp.append(info["gravity_compensation"])
    stds, gravcomp = np.array(stds), np.array(gravcomp)
    assert 0.35 < np.mean(stds == 0) < 0.65            # p_noise = 0.5
    assert 0.35 < np.mean(gravcomp) < 0.65             # p_no_gravcomp = 0.5
    assert stds.max() > 0.005                          # deckt die Benchmark-Bedingung (5 mm) ab
    assert stds.max() <= env.max_noise
    env.close()


def test_gravity_compensation_actually_switched():
    """Die Einstellung landet im Env und wirkt auf die Physik."""
    env = DomainRandomization(UR5eReachEnv())
    for seed in range(50):
        _, info = env.reset(seed=seed)
        assert env.unwrapped.gravity_compensation == info["gravity_compensation"]
        if not info["gravity_compensation"]:
            break
    q0 = env.unwrapped.data.qpos.copy()
    for _ in range(25):
        env.step(np.zeros(6))
    assert np.abs(env.unwrapped.data.qpos - q0).max() > 1e-3, "ohne Kompensation hängt der Arm durch"
    env.close()


def test_noise_on_obs_and_reproducible():
    env = DomainRandomization(UR5eReachEnv())
    for seed in range(50):
        obs, info = env.reset(seed=seed)
        if info["noise_std"] > 0.004:
            break
    clean = env.unwrapped._get_obs()
    assert np.abs(obs - clean).max() > 1e-3
    obs_again, _ = env.reset(seed=seed)
    np.testing.assert_array_equal(obs, obs_again)
    env.close()


def test_noise_reaches_ik_base_in_residual_wrapper():
    """Die IK-Basis bekommt die verrauschte Beobachtung (wie im Benchmark)."""
    for env_cls in (UR5eReachEnv, ObstacleReachEnv):
        dr = DomainRandomization(env_cls())
        env = ResidualIKWrapper(dr, base="open")
        for seed in range(50):
            obs, info = env.reset(seed=seed)
            if info["noise_std"] > 0.004:
                break
        base_obs, a_ik = obs[:-6], obs[-6:]
        assert np.abs(base_obs[15:18] - env.unwrapped.goal_pos).max() > 1e-4   # wirklich verrauscht
        ik = IKPolicy()                                 # IK auf der verrauschten obs nachrechnen
        ik.reset(env.unwrapped, base_obs)
        np.testing.assert_allclose(ik.act(env.unwrapped, base_obs), a_ik, atol=1e-5)
        env.close()
