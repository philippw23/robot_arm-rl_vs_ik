"""
Tests für rl/history.py: Beobachtungs-Historie (Phase 8).

Ausführen:  python -m pytest tests/test_history.py -v
"""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import SAC

from compare.benchmark import ResidualPolicy, SACPolicy, load_policy, run_episode
from envs.ur5e_reach_env import UR5eReachEnv
from rl.history import HistoryBuffer, ObsHistory
from rl.residual import ResidualIKWrapper, save_config


def test_buffer_order_newest_first():
    buf = HistoryBuffer(3)
    np.testing.assert_array_equal(buf.reset(np.array([1.0])), [1, 1, 1])
    np.testing.assert_array_equal(buf.push(np.array([2.0])), [2, 1, 1])
    np.testing.assert_array_equal(buf.push(np.array([3.0])), [3, 2, 1])
    np.testing.assert_array_equal(buf.push(np.array([4.0])), [4, 3, 2])
    buf.clear()
    assert buf.empty


def test_wrapper_env_checker_and_shape():
    env = ObsHistory(ResidualIKWrapper(UR5eReachEnv(), base="open"), k=4)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (4 * 27,)
    np.testing.assert_array_equal(obs[:27], obs[27:54])       # nach Reset: k gleiche Kopien
    obs, *_ = env.step(np.zeros(6))
    assert not np.array_equal(obs[:27], obs[27:54])           # neueste vorne
    env.close()


@pytest.mark.parametrize("residual", ["open", None])
def test_benchmark_rebuilds_same_history_as_training(tmp_path, residual):
    """Trainings-Wrapper und Benchmark-Policy müssen dieselbe Eingabe bauen.

    Ungelerntes Modell OHNE Null-Initialisierung: Dann hängt die Aktion wirklich von der
    ganzen Historie ab, und jeder Unterschied im Stapel ändert die Trajektorie.
    """
    k, seed = 3, 21
    env = UR5eReachEnv()
    if residual:
        env = ResidualIKWrapper(env, base=residual, beta=0.5)
    env = ObsHistory(env, k=k)
    model = SAC("MlpPolicy", env, seed=0, device="cpu")
    model.save(tmp_path / "best_model")
    save_config(tmp_path, residual, 0.5, history=k)

    obs, _ = env.reset(seed=seed)
    ee = [env.unwrapped.ee_pos()]
    for _ in range(40):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        ee.append(env.unwrapped.ee_pos())
        if terminated or truncated:
            break

    policy = load_policy(tmp_path / "best_model.zip")
    assert isinstance(policy, ResidualPolicy if residual else SACPolicy)
    traj = run_episode(UR5eReachEnv(), policy, seed=seed)
    n = min(len(ee), len(traj["ee"]))
    np.testing.assert_allclose(traj["ee"][:n], np.array(ee)[:n], atol=1e-6)
    env.close()
