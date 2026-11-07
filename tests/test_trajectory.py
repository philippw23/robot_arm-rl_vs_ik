"""
Tests für planning/trajectory.py: Minimum-Jerk-Timing, Gelenkraum- und kartesische Trajektorien.

Ausführen:  python -m pytest tests/test_trajectory.py -v
Nur eine Übung:  ... -k min_jerk  /  -k joint  /  -k rotation  /  -k pose  /  -k cartesian
"""

import numpy as np
import pytest

from planning import trajectory as tr
from kinematics.fk import fk, axis_angle_to_mat, rot_z, make_transform
from kinematics.ik_numerical import rot_to_axis_angle

HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
Q_GOAL = HOME + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.7])
RNG = np.random.default_rng(4)


def random_rotation():
    k = RNG.normal(size=3)
    return axis_angle_to_mat(k / np.linalg.norm(k), RNG.uniform(0, 3))


# --- Übung 1: Minimum-Jerk-Profil ----------------------------------------------
def test_min_jerk_endpoints():
    assert tr.min_jerk(0.0) == pytest.approx(0.0)
    assert tr.min_jerk(1.0) == pytest.approx(1.0)
    assert tr.min_jerk(0.5) == pytest.approx(0.5)      # symmetrisch


def test_min_jerk_clips_outside_0_1():
    assert tr.min_jerk(-0.3) == pytest.approx(0.0)
    assert tr.min_jerk(1.7) == pytest.approx(1.0)


def test_min_jerk_works_on_arrays():
    tau = np.linspace(0, 1, 11)
    s = tr.min_jerk(tau)
    assert s.shape == (11,)
    assert np.all(np.diff(s) > 0), "s muss streng monoton steigen"


def test_min_jerk_dot_matches_numerical_derivative():
    h = 1e-6
    for tau in np.linspace(0.05, 0.95, 10):
        numeric = (tr.min_jerk(tau + h) - tr.min_jerk(tau - h)) / (2 * h)
        assert tr.min_jerk_dot(tau) == pytest.approx(numeric, abs=1e-6)


def test_min_jerk_starts_and_stops_smoothly():
    """Geschwindigkeit UND Beschleunigung sind an beiden Enden 0."""
    assert tr.min_jerk_dot(0.0) == pytest.approx(0.0)
    assert tr.min_jerk_dot(1.0) == pytest.approx(0.0)
    h = 1e-5
    acc_start = (tr.min_jerk_dot(h) - tr.min_jerk_dot(0.0)) / h
    acc_end = (tr.min_jerk_dot(1.0) - tr.min_jerk_dot(1.0 - h)) / h
    assert abs(acc_start) < 1e-3 and abs(acc_end) < 1e-3


# --- Übung 2: Zeitachse und Gelenkraum-Trajektorie ----------------------------
def test_time_grid():
    t = tr.time_grid(2.0, 0.01)
    assert len(t) == 201
    assert t[0] == 0.0 and t[-1] == pytest.approx(2.0)
    np.testing.assert_allclose(np.diff(t), 0.01)


def test_joint_trajectory_shape_and_endpoints():
    t, Q = tr.joint_trajectory(HOME, Q_GOAL, duration=2.0, dt=0.01)
    assert Q.shape == (len(t), 6)
    np.testing.assert_allclose(Q[0], HOME, atol=1e-12)
    np.testing.assert_allclose(Q[-1], Q_GOAL, atol=1e-12)


def test_joint_trajectory_follows_min_jerk():
    """Jedes Gelenk legt zur Zeit t den Anteil s(t/T) seines Weges zurück."""
    t, Q = tr.joint_trajectory(HOME, Q_GOAL, duration=2.0, dt=0.01)
    s = tr.min_jerk(t / 2.0)
    np.testing.assert_allclose(Q, HOME + np.outer(s, Q_GOAL - HOME), atol=1e-12)


def test_joint_trajectory_does_not_modify_inputs():
    q_start, q_goal = HOME.copy(), Q_GOAL.copy()
    tr.joint_trajectory(q_start, q_goal, 1.0, 0.1)
    np.testing.assert_array_equal(q_start, HOME)
    np.testing.assert_array_equal(q_goal, Q_GOAL)


# --- Übung 3: Rotationen interpolieren ----------------------------------------
def test_rotation_endpoints():
    for _ in range(20):
        R0, R1 = random_rotation(), random_rotation()
        np.testing.assert_allclose(tr.interpolate_rotation(R0, R1, 0.0), R0, atol=1e-9)
        np.testing.assert_allclose(tr.interpolate_rotation(R0, R1, 1.0), R1, atol=1e-9)


def test_rotation_simple_case():
    """Von rot_z(0) nach rot_z(1.0): bei s = 0.3 genau rot_z(0.3)."""
    np.testing.assert_allclose(
        tr.interpolate_rotation(np.eye(3), rot_z(1.0), 0.3), rot_z(0.3), atol=1e-12)


def test_rotation_constant_axis_and_linear_angle():
    """Die Zwischenrotation dreht um DIESELBE Achse, der Winkel wächst linear mit s."""
    for _ in range(20):
        R0, R1 = random_rotation(), random_rotation()
        r_total = rot_to_axis_angle(R1 @ R0.T)
        for s in [0.25, 0.5, 0.8]:
            R_s = tr.interpolate_rotation(R0, R1, s)
            np.testing.assert_allclose(rot_to_axis_angle(R_s @ R0.T), s * r_total, atol=1e-9)


def test_rotation_stays_a_rotation():
    R_s = tr.interpolate_rotation(random_rotation(), random_rotation(), 0.37)
    np.testing.assert_allclose(R_s @ R_s.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R_s) == pytest.approx(1.0)


def test_pose_interpolation():
    T0 = make_transform(random_rotation(), RNG.normal(size=3))
    T1 = make_transform(random_rotation(), RNG.normal(size=3))
    T_mid = tr.interpolate_pose(T0, T1, 0.5)
    np.testing.assert_allclose(T_mid[:3, 3], (T0[:3, 3] + T1[:3, 3]) / 2, atol=1e-12)
    np.testing.assert_allclose(T_mid[:3, :3], tr.interpolate_rotation(T0[:3, :3], T1[:3, :3], 0.5))
    np.testing.assert_allclose(T_mid[3], [0, 0, 0, 1])
    np.testing.assert_allclose(tr.interpolate_pose(T0, T1, 0.0), T0, atol=1e-9)
    np.testing.assert_allclose(tr.interpolate_pose(T0, T1, 1.0), T1, atol=1e-9)


# --- Übung 4: Kartesische Trajektorie -----------------------------------------
@pytest.fixture(scope="module")
def cartesian():
    return tr.cartesian_trajectory(HOME, fk(Q_GOAL), duration=2.0, dt=0.02)


def distance_to_line(points, a, b):
    """Abstand jedes Punktes zur Geraden durch a und b."""
    d = (b - a) / np.linalg.norm(b - a)
    rel = points - a
    return np.linalg.norm(rel - np.outer(rel @ d, d), axis=1)


def test_cartesian_shape_and_success(cartesian):
    t, Q, ok = cartesian
    assert ok
    assert Q.shape == (len(t), 6)
    np.testing.assert_allclose(Q[0], HOME, atol=1e-6)


def test_cartesian_reaches_goal(cartesian):
    _, Q, _ = cartesian
    T_end = fk(Q[-1])
    T_goal = fk(Q_GOAL)
    np.testing.assert_allclose(T_end[:3, 3], T_goal[:3, 3], atol=1e-5)
    np.testing.assert_allclose(T_end[:3, :3], T_goal[:3, :3], atol=1e-5)


def test_cartesian_moves_in_a_straight_line(cartesian):
    _, Q, _ = cartesian
    P = np.array([fk(q)[:3, 3] for q in Q])
    assert np.max(distance_to_line(P, fk(HOME)[:3, 3], fk(Q_GOAL)[:3, 3])) < 1e-5


def test_cartesian_joints_move_smoothly(cartesian):
    """Warm Start: zwischen zwei Wegpunkten springt kein Gelenk um mehr als 0.1 rad."""
    _, Q, _ = cartesian
    assert np.max(np.abs(np.diff(Q, axis=0))) < 0.1


def test_joint_space_path_is_curved():
    """Zum Vergleich: Im Gelenkraum ist der Weg des Endeffektors KEINE Gerade."""
    _, Q = tr.joint_trajectory(HOME, Q_GOAL, duration=2.0, dt=0.02)
    P = np.array([fk(q)[:3, 3] for q in Q])
    assert np.max(distance_to_line(P, fk(HOME)[:3, 3], fk(Q_GOAL)[:3, 3])) > 0.01
