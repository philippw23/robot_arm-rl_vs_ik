"""
Tests für envs/ur5e_reach_env.py: das Gymnasium-Environment für die Reaching-Aufgabe.

Ausführen:  python -m pytest tests/test_reach_env.py -v
Nur eine Übung:  ... -k spaces  /  -k obs  /  -k reset  /  -k step  /  -k reward  /  -k policy
"""

import numpy as np
import pytest

from envs.ur5e_reach_env import UR5eReachEnv, HOME
from kinematics.fk import fk


@pytest.fixture
def env():
    e = UR5eReachEnv()
    yield e
    e.close()


def ik_policy(env):
    """'Schummel-Policy': kennt die Ziel-Gelenkwinkel und fährt den Sollwert dorthin."""
    return np.clip((env.goal_q - env.data.ctrl) / env.max_delta, -1.0, 1.0)


def run_episode(env, policy, seed):
    env.reset(seed=seed)
    for _ in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(policy(env))
        if terminated or truncated:
            break
    return info


# --- Übung 1: Szene ------------------------------------------------------------
def test_scene_has_mocap_target(env):
    assert env.model.nmocap == 1, "scene_reach.xml braucht genau einen Mocap-Body (das Ziel)"
    assert env.model.body("target").mocapid[0] == 0


# --- Übung 2: Spaces und Beobachtung ------------------------------------------
def test_spaces(env):
    assert env.action_space.shape == (6,)
    assert env.action_space.dtype == np.float32
    np.testing.assert_array_equal(env.action_space.low, -1.0)
    np.testing.assert_array_equal(env.action_space.high, 1.0)
    assert env.observation_space.shape == (21,)
    assert env.observation_space.dtype == np.float32


def test_obs_layout(env):
    """obs = [qpos (6), qvel (6), ee_pos (3), goal_pos (3), goal_pos − ee_pos (3)]"""
    obs, _ = env.reset(seed=0)
    ee = env.data.site_xpos[env.model.site("attachment_site").id]
    np.testing.assert_allclose(obs[0:6], env.data.qpos, atol=1e-6)
    np.testing.assert_allclose(obs[6:12], env.data.qvel, atol=1e-6)
    np.testing.assert_allclose(obs[12:15], ee, atol=1e-6)
    np.testing.assert_allclose(obs[15:18], env.goal_pos, atol=1e-6)
    np.testing.assert_allclose(obs[18:21], env.goal_pos - ee, atol=1e-6)


def test_obs_is_in_space(env):
    obs, _ = env.reset(seed=0)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    obs, *_ = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)


# --- Übung 3: reset -------------------------------------------------------------
def test_reset_returns_info(env):
    _, info = env.reset(seed=0)
    assert set(info) >= {"distance", "is_success"}
    np.testing.assert_allclose(
        info["distance"], np.linalg.norm(env.goal_pos - env.data.site_xpos[env.site_id]))


def test_reset_start_near_home(env):
    for seed in range(20):
        env.reset(seed=seed)
        assert np.all(np.abs(env.data.qpos - HOME) <= env.start_noise + 1e-12)
        np.testing.assert_allclose(env.data.ctrl, env.data.qpos)   # Servo hält die Startpose
        np.testing.assert_allclose(env.data.qvel, 0.0)


def test_reset_goal_is_reachable(env):
    """Ziel = FK eines zufälligen q: damit ist es garantiert erreichbar."""
    for seed in range(20):
        env.reset(seed=seed)
        np.testing.assert_allclose(env.goal_pos, fk(env.goal_q)[:3, 3], atol=1e-12)
        assert env.goal_pos[2] > 0.15, "Ziel zu nah am Boden"
        np.testing.assert_allclose(env.data.mocap_pos[0], env.goal_pos)   # rote Kugel am Ziel


def test_reset_is_deterministic_with_seed(env):
    obs_a, _ = env.reset(seed=42)
    obs_b, _ = env.reset(seed=42)
    np.testing.assert_array_equal(obs_a, obs_b)
    obs_c, _ = env.reset(seed=43)
    assert not np.allclose(obs_a, obs_c)


# --- Übung 4: step --------------------------------------------------------------
def test_step_zero_action_keeps_target(env):
    env.reset(seed=0)
    ctrl_before = env.data.ctrl.copy()
    env.step(np.zeros(6, dtype=np.float32))
    np.testing.assert_allclose(env.data.ctrl, ctrl_before)


def test_step_action_moves_target_by_max_delta(env):
    env.reset(seed=0)
    ctrl_before = env.data.ctrl.copy()
    a = np.array([1, -1, 0.5, 0, -0.5, 1], dtype=np.float32)
    env.step(a)
    np.testing.assert_allclose(env.data.ctrl, ctrl_before + env.max_delta * a, atol=1e-6)


def test_step_clips_actions(env):
    env.reset(seed=0)
    ctrl_before = env.data.ctrl.copy()
    env.step(np.full(6, 5.0, dtype=np.float32))       # außerhalb von [-1, 1]
    np.testing.assert_allclose(env.data.ctrl, ctrl_before + env.max_delta, atol=1e-6)


def test_step_advances_time(env):
    env.reset(seed=0)
    env.step(np.zeros(6, dtype=np.float32))
    assert env.data.time == pytest.approx(env.frame_skip * env.model.opt.timestep)
    assert env.dt == pytest.approx(env.frame_skip * env.model.opt.timestep)


def test_step_truncates_at_max_steps(env):
    env.reset(seed=0)
    for k in range(env.max_steps):
        _, _, terminated, truncated, _ = env.step(np.zeros(6, dtype=np.float32))
        assert not terminated
        assert truncated == (k == env.max_steps - 1)


# --- Übung 4: reward ------------------------------------------------------------
def test_reward_is_negative_distance_for_zero_action(env):
    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(np.zeros(6, dtype=np.float32))
    assert not terminated
    assert reward == pytest.approx(-info["distance"])


def test_reward_penalizes_large_actions(env):
    env.reset(seed=0)
    _, r_small, *_ = env.step(np.zeros(6, dtype=np.float32))
    env.reset(seed=0)
    _, r_big, *_ = env.step(np.ones(6, dtype=np.float32))
    assert r_big < r_small


def test_success_terminates_with_bonus(env):
    env.reset(seed=0)
    for _ in range(env.max_steps):
        _, reward, terminated, truncated, info = env.step(ik_policy(env))
        if terminated or truncated:
            break
    assert terminated and info["is_success"]
    assert info["distance"] < env.success_threshold
    assert reward > 0, "Erfolg sollte einen Bonus geben, der die Strafe übersteigt"


# --- Übung 5: Gymnasium-Check und Baselines -----------------------------------
def test_gymnasium_env_checker(env):
    from gymnasium.utils.env_checker import check_env
    check_env(env, skip_render_check=True)


def test_ik_policy_reaches_goals(env):
    """Checkpoint: Die IK-Policy schafft (fast) alle Ziele. Sonst stimmt am Env etwas nicht."""
    successes = sum(run_episode(env, ik_policy, seed)["is_success"] for seed in range(20))
    assert successes >= 19, f"IK-Policy nur {successes}/20"


def test_random_policy_fails(env):
    """Checkpoint: Zufällige Aktionen erreichen das Ziel (praktisch) nie."""
    env.action_space.seed(0)
    successes = sum(run_episode(env, lambda e: e.action_space.sample(), seed)["is_success"]
                    for seed in range(20))
    assert successes <= 1, f"Zufalls-Policy {successes}/20, ist die Aufgabe zu leicht?"
