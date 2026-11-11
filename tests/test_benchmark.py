"""
Tests für compare/benchmark.py: der faire Vergleich IK vs. RL.

Ausführen:  python -m pytest tests/test_benchmark.py -v
Nur eine Übung:  ... -k ik_position  /  -k ik_policy  /  -k noise  /  -k metrics
"""

import numpy as np
import pytest

from compare.benchmark import (IKPolicy, OraclePolicy, add_obs_noise, compute_metrics,
                               run_episode, solve_ik_position)
from envs.ur5e_reach_env import HOME, UR5eReachEnv
from kinematics.fk import fk


@pytest.fixture
def env():
    e = UR5eReachEnv()
    yield e
    e.close()


# --- Übung 1: IK nur für die Position --------------------------------------------
def test_ik_position_reaches_target():
    rng = np.random.default_rng(0)
    for _ in range(30):
        p_goal = fk(HOME + rng.uniform(-0.8, 0.8, 6))[:3, 3]
        q0 = HOME + rng.uniform(-0.3, 0.3, 6)
        q, converged, iterations = solve_ik_position(p_goal, q0)
        assert converged, "solve_ik_position konvergiert nicht"
        assert np.linalg.norm(fk(q)[:3, 3] - p_goal) < 1e-4
        assert 0 < iterations < 200


def test_ik_position_does_not_modify_q0():
    q0 = HOME.copy()
    solve_ik_position(fk(HOME + 0.3)[:3, 3], q0)
    np.testing.assert_array_equal(q0, HOME)


def test_ik_position_already_there():
    q, converged, iterations = solve_ik_position(fk(HOME)[:3, 3], HOME)
    assert converged and iterations == 0
    np.testing.assert_allclose(q, HOME)


def test_ik_position_ignores_orientation():
    """Nur 3 Bedingungen für 6 Gelenke: die Lösung muss NICHT goal_q sein, nur dorthin führen."""
    q_goal = HOME + np.array([0.5, -0.4, 0.6, 0.8, -0.7, 1.0])
    q, converged, _ = solve_ik_position(fk(q_goal)[:3, 3], HOME)
    assert converged
    assert not np.allclose(q, q_goal, atol=1e-2), "Hast du die Orientierung mit gelöst?"


def test_ik_position_respects_max_step():
    """Ein Schritt darf kein Gelenk um mehr als max_step ändern."""
    p_goal = fk(HOME + 0.8)[:3, 3]
    q, _, _ = solve_ik_position(p_goal, HOME, max_iter=1, max_step=0.05)
    assert np.max(np.abs(q - HOME)) <= 0.05 + 1e-12


# --- Übung 2: Die faire IK-Policy ---------------------------------------------------
def test_ik_policy_does_not_cheat(env):
    """goal_q und goal_pos werden nach reset() unbrauchbar gemacht: die Policy darf nur obs nutzen."""
    policy = IKPolicy()
    successes = []
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        env.goal_q = np.full(6, np.nan)
        policy.reset(env, obs)
        for _ in range(env.max_steps):
            action = policy.act(env, obs)
            assert np.all(np.isfinite(action)), "Policy liest env.goal_q statt obs"
            assert action.shape == (6,)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        successes.append(info["is_success"])
    assert np.mean(successes) >= 0.95


def test_ik_policy_stores_solution(env):
    policy = IKPolicy()
    obs, _ = env.reset(seed=0)
    policy.reset(env, obs)
    assert policy.q_goal is not None and policy.q_goal.shape == (6,)
    assert policy.converged
    np.testing.assert_allclose(fk(policy.q_goal)[:3, 3], obs[15:18], atol=1e-4)


def test_ik_policy_holds_target(env):
    """Mit hold=True: IK bleibt am Ziel stehen und ist viel genauer als die Erfolgsschwelle."""
    traj = run_episode(env, IKPolicy(), seed=0, hold=True)
    assert traj["steps"] == env.max_steps
    assert traj["final_dist"] < 1e-3


# --- Übung 3: Sensorrauschen -------------------------------------------------------
def test_noise_zero_is_identity():
    obs = np.arange(21, dtype=np.float32)
    np.testing.assert_array_equal(add_obs_noise(obs, np.random.default_rng(0), 0.0), obs)


def test_noise_statistics():
    obs = np.zeros(21, dtype=np.float32)
    rng = np.random.default_rng(0)
    samples = np.array([add_obs_noise(obs, rng, 0.01) for _ in range(2000)])
    assert samples.dtype == np.float32
    assert samples.shape == (2000, 21)
    assert abs(samples.mean()) < 1e-3
    assert abs(samples.std() - 0.01) < 1e-3


def test_noise_does_not_modify_input():
    obs = np.ones(21, dtype=np.float32)
    add_obs_noise(obs, np.random.default_rng(0), 0.1)
    np.testing.assert_array_equal(obs, 1.0)


def test_noise_reproducible():
    obs = np.zeros(21, dtype=np.float32)
    a = add_obs_noise(obs, np.random.default_rng(5), 0.1)
    b = add_obs_noise(obs, np.random.default_rng(5), 0.1)
    np.testing.assert_array_equal(a, b)


# --- Übung 4: Metriken (mit künstlichen Trajektorien, Ergebnis bekannt) --------------
def fake_traj(ee, q, qvel, dist, threshold=0.01, dt=0.02):
    n = len(ee) - 1
    return {
        "ee": np.asarray(ee, float), "q": np.asarray(q, float), "qvel": np.asarray(qvel, float),
        "dist": np.asarray(dist, float), "act_time": np.full(n, 1e-3), "reset_time": 0.0,
        "success": dist[-1] < threshold, "final_dist": dist[-1], "threshold": threshold,
        "steps": n, "dt": dt,
    }


def straight_line_traj():
    """EE fährt 5 Schritte zu je 0.1 m in x; Gelenk 0 dreht konstant 0.2 rad pro Schritt."""
    n = 5
    ee = [[0.1 * k, 0, 0] for k in range(n + 1)]
    q = [[0.2 * k, 0, 0, 0, 0, 0] for k in range(n + 1)]
    qvel = [[10.0, 0, 0, 0, 0, 0]] * (n + 1)       # konstante Geschwindigkeit
    dist = [0.5 - 0.1 * k for k in range(n + 1)]   # Ziel bei x = 0.5
    return fake_traj(ee, q, qvel, dist)


def test_metrics_path_lengths():
    m = compute_metrics(straight_line_traj())
    assert m["ee_path"] == pytest.approx(0.5)
    assert m["straightness"] == pytest.approx(1.0)
    assert m["joint_path"] == pytest.approx(1.0)


def test_metrics_detour_is_less_straight():
    ee = [[0, 0, 0], [0.3, 0.4, 0], [0.6, 0, 0]]   # 0.5 + 0.5 = 1.0 m Weg, 0.6 m Luftlinie
    m = compute_metrics(fake_traj(ee, np.zeros((3, 6)), np.zeros((3, 6)), [0.6, 0.3, 0.0]))
    assert m["ee_path"] == pytest.approx(1.0)
    assert m["straightness"] == pytest.approx(0.6)


def test_metrics_no_motion():
    m = compute_metrics(fake_traj(np.zeros((4, 3)), np.zeros((4, 6)), np.zeros((4, 6)),
                                  [0.2] * 4))
    assert m["ee_path"] == 0.0
    assert m["straightness"] == 0.0


def test_metrics_time_to_goal():
    m = compute_metrics(straight_line_traj())       # dist < 0.01 erst bei Index 5
    assert m["success"]
    assert m["time_to_goal"] == pytest.approx(5 * 0.02)


def test_metrics_time_to_goal_first_arrival():
    """hold=True: das Ziel wird bei Index 2 erreicht, danach driftet die Policy wieder weg."""
    dist = [0.3, 0.1, 0.005, 0.02, 0.03]
    m = compute_metrics(fake_traj(np.zeros((5, 3)), np.zeros((5, 6)), np.zeros((5, 6)), dist))
    assert m["time_to_goal"] == pytest.approx(2 * 0.02)
    assert not m["success"]


def test_metrics_time_to_goal_never():
    m = compute_metrics(fake_traj(np.zeros((3, 3)), np.zeros((3, 6)), np.zeros((3, 6)),
                                  [0.3, 0.2, 0.1]))
    assert np.isnan(m["time_to_goal"])


def test_metrics_peak_qvel():
    qvel = np.zeros((4, 6))
    qvel[2, 3] = -2.5
    qvel[1, 0] = 1.0
    m = compute_metrics(fake_traj(np.zeros((4, 3)), np.zeros((4, 6)), qvel, [0.1] * 4))
    assert m["peak_qvel"] == pytest.approx(2.5)


def test_metrics_jerk():
    m = compute_metrics(straight_line_traj())       # konstante Geschwindigkeit → kein Ruck
    assert m["jerk_rms"] == pytest.approx(0.0)
    # qvel = t² (Gelenk 0): 2. Ableitung = 2 überall → Gelenk 0 hat Ruck 2, die anderen 0
    dt = 0.02
    t = np.arange(6) * dt
    qvel = np.zeros((6, 6))
    qvel[:, 0] = t**2
    m = compute_metrics(fake_traj(np.zeros((6, 3)), np.zeros((6, 6)), qvel, [0.1] * 6, dt=dt))
    assert m["jerk_rms"] == pytest.approx(np.sqrt(4 / 6))


def test_metrics_jerk_too_short():
    m = compute_metrics(fake_traj(np.zeros((2, 3)), np.zeros((2, 6)), np.zeros((2, 6)),
                                  [0.1, 0.005]))
    assert np.isnan(m["jerk_rms"])


# --- Gesamtablauf -------------------------------------------------------------------
def test_oracle_and_ik_on_same_targets(env):
    """Beide Policies bekommen dasselbe Ziel: gleicher Startpunkt der Bahn."""
    a = run_episode(env, OraclePolicy(), seed=3)
    b = run_episode(env, IKPolicy(), seed=3)
    np.testing.assert_array_equal(a["ee"][0], b["ee"][0])
    assert a["success"] and b["success"]
