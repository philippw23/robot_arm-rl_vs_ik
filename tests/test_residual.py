"""
Tests für rl/residual.py: Residual RL auf der IK (Phase 8).

Ausführen:  python -m pytest tests/test_residual.py -v
"""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from compare.benchmark import IKPolicy, ResidualPolicy, load_policy, run_episode
from envs.ur5e_reach_env import UR5eReachEnv
from rl.residual import ResidualIKWrapper, combine, save_config, zero_init_residual


@pytest.mark.parametrize("base", ["open", "closed"])
def test_wrapper_passes_env_checker(base):
    env = ResidualIKWrapper(UR5eReachEnv(), base=base)
    check_env(env, skip_render_check=True)
    env.close()


def test_obs_contains_next_ik_action():
    env = ResidualIKWrapper(UR5eReachEnv(), base="open", beta=0.5)
    obs, info = env.reset(seed=3)
    assert obs.shape == (27,)
    np.testing.assert_allclose(obs[21:], info["a_ik"], atol=1e-6)
    obs, *_, info = env.step(np.zeros(6))
    np.testing.assert_allclose(obs[21:], info["a_ik"], atol=1e-6)
    env.close()


def test_combine_clips_and_scales():
    a = combine(np.array([0.9, -0.9, 0, 0, 0, 0]), np.array([1, -1, 1, -1, 0, 0]), beta=0.5)
    np.testing.assert_allclose(a, [1.0, -1.0, 0.5, -0.5, 0, 0])


def test_zero_residual_is_exactly_the_ik():
    """Korrektur 0 → dieselbe Trajektorie wie die reine IK-Policy."""
    ik_env, res_env = UR5eReachEnv(), ResidualIKWrapper(UR5eReachEnv(), base="open")
    traj_ik = run_episode(ik_env, IKPolicy(), seed=7)
    res_env.reset(seed=7)
    ee = [res_env.unwrapped.ee_pos()]
    for _ in range(len(traj_ik["ee"]) - 1):
        res_env.step(np.zeros(6))
        ee.append(res_env.unwrapped.ee_pos())
    np.testing.assert_allclose(np.array(ee), traj_ik["ee"], atol=1e-9)
    ik_env.close()
    res_env.close()


def test_zero_init_model_acts_like_ik(tmp_path):
    """Frisch initialisiertes Residual-Modell + Benchmark-Policy = reine IK."""
    from stable_baselines3 import SAC
    env = ResidualIKWrapper(UR5eReachEnv(), base="open")
    model = SAC("MlpPolicy", env, seed=0, device="cpu")
    zero_init_residual(model)
    model.save(tmp_path / "best_model")
    save_config(tmp_path, "open", 0.5)

    policy = load_policy(tmp_path / "best_model.zip")
    assert isinstance(policy, ResidualPolicy)
    bench_env = UR5eReachEnv()
    traj_res = run_episode(bench_env, policy, seed=11)
    traj_ik = run_episode(bench_env, IKPolicy(), seed=11)
    np.testing.assert_allclose(traj_res["ee"], traj_ik["ee"], atol=1e-6)
    env.close()
    bench_env.close()
