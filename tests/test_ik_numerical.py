"""
Tests für kinematics/ik_numerical.py: numerische IK (Transponierte, Pseudoinverse, DLS).

Ausführen:  python -m pytest tests/test_ik_numerical.py -v
Nur eine Übung:  ... -k axis_angle   /  -k pose_error  /  -k step  /  -k solve
"""

import numpy as np
import pytest

from kinematics import ik_numerical as ik
from kinematics.fk import fk, rot_x, rot_z, axis_angle_to_mat, make_transform
from kinematics.jacobian import jacobian_geometric

HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
RNG = np.random.default_rng(3)


def random_axis():
    k = RNG.normal(size=3)
    return k / np.linalg.norm(k)


# --- Übung 1: rot_to_axis_angle ----------------------------------------------
def test_axis_angle_identity():
    np.testing.assert_allclose(ik.rot_to_axis_angle(np.eye(3)), np.zeros(3), atol=1e-12)


def test_axis_angle_elementary():
    np.testing.assert_allclose(ik.rot_to_axis_angle(rot_x(0.3)), [0.3, 0, 0], atol=1e-12)
    np.testing.assert_allclose(ik.rot_to_axis_angle(rot_z(-1.2)), [0, 0, -1.2], atol=1e-12)


def test_axis_angle_roundtrip():
    """axis_angle_to_mat(k, θ)  →  rot_to_axis_angle  →  θ·k   (für θ in (0, 3.1))."""
    for _ in range(200):
        k, theta = random_axis(), RNG.uniform(1e-3, 3.1)
        R = axis_angle_to_mat(k, theta)
        np.testing.assert_allclose(ik.rot_to_axis_angle(R), theta * k, atol=1e-9)


def test_axis_angle_tiny_rotation():
    """θ = 1e-10: keine Division durch 0, kein nan."""
    r = ik.rot_to_axis_angle(axis_angle_to_mat([0, 0, 1], 1e-10))
    assert np.all(np.isfinite(r))
    np.testing.assert_allclose(r, [0, 0, 1e-10], atol=1e-9)


@pytest.mark.skip(reason="Bonus aus Übung 1: diese Zeile löschen, wenn du θ ≈ π behandelst")
def test_axis_angle_near_pi():
    for _ in range(50):
        k = random_axis()
        r = ik.rot_to_axis_angle(axis_angle_to_mat(k, np.pi))
        # bei θ = π sind k und −k dieselbe Rotation
        assert np.allclose(r, np.pi * k, atol=1e-6) or np.allclose(r, -np.pi * k, atol=1e-6)


# --- Übung 2: pose_error ------------------------------------------------------
def test_pose_error_zero():
    T = fk(HOME)
    np.testing.assert_allclose(ik.pose_error(T, T), np.zeros(6), atol=1e-12)


def test_pose_error_translation_only():
    T = fk(HOME)
    T_goal = T.copy()
    T_goal[:3, 3] += [0.1, -0.2, 0.05]
    np.testing.assert_allclose(ik.pose_error(T, T_goal), [0.1, -0.2, 0.05, 0, 0, 0], atol=1e-12)


def test_pose_error_rotation_is_in_world_frame():
    """Drehe die Ziel-Orientierung um 0.2 rad um die Welt-z-Achse: e_rot muss [0, 0, 0.2] sein."""
    T = fk(HOME)
    T_goal = T.copy()
    T_goal[:3, :3] = rot_z(0.2) @ T[:3, :3]
    np.testing.assert_allclose(ik.pose_error(T, T_goal), [0, 0, 0, 0, 0, 0.2], atol=1e-12)


def test_pose_error_rotation_roundtrip():
    """axis_angle_to_mat(e_rot) dreht R_current genau auf R_goal."""
    for _ in range(50):
        T = make_transform(axis_angle_to_mat(random_axis(), RNG.uniform(0, 3)), RNG.normal(size=3))
        T_goal = make_transform(axis_angle_to_mat(random_axis(), RNG.uniform(0, 3)), RNG.normal(size=3))
        e = ik.pose_error(T, T_goal)
        theta = np.linalg.norm(e[3:])
        R_err = axis_angle_to_mat(e[3:] / theta, theta)
        np.testing.assert_allclose(R_err @ T[:3, :3], T_goal[:3, :3], atol=1e-9)
        np.testing.assert_allclose(T[:3, 3] + e[:3], T_goal[:3, 3], atol=1e-12)


# --- Übung 3: Schrittfunktionen -----------------------------------------------
def test_step_transpose():
    J, e = RNG.normal(size=(6, 6)), RNG.normal(size=6)
    np.testing.assert_allclose(ik.step_transpose(J, e, 0.3), 0.3 * J.T @ e, atol=1e-12)


def test_step_pinv_solves_linear_system():
    """Weit weg von Singularitäten: J · Δq = e exakt."""
    J, e = jacobian_geometric(HOME), RNG.normal(size=6)
    np.testing.assert_allclose(J @ ik.step_pinv(J, e), e, atol=1e-9)


def test_step_dls_equals_pinv_for_zero_damping():
    J, e = jacobian_geometric(HOME), RNG.normal(size=6)
    np.testing.assert_allclose(ik.step_dls(J, e, 0.0), ik.step_pinv(J, e), atol=1e-9)


def test_step_dls_is_bounded_at_singularity():
    """q5 = 0 (Handgelenk-Singularität): DLS bleibt klein, auch wenn e in die singuläre Richtung zeigt."""
    q = HOME.copy()
    q[4] = 0.0
    J = jacobian_geometric(q)
    U, _, _ = np.linalg.svd(J)
    e = 0.01 * U[:, -1]                       # Fehler genau in der "verbotenen" Richtung
    dq = ik.step_dls(J, e, 0.05)
    assert np.all(np.isfinite(dq))
    assert np.linalg.norm(dq) < 1.0, f"DLS-Schritt zu groß: {np.linalg.norm(dq):.3g}"


# --- Übung 4: solve_ik --------------------------------------------------------
def nearby_goal():
    q_goal = HOME + RNG.uniform(-0.5, 0.5, size=6)
    return q_goal, fk(q_goal)


def test_solve_does_not_modify_q0():
    q0 = HOME.copy()
    ik.solve_ik(fk(HOME + 0.1), q0)
    np.testing.assert_array_equal(q0, HOME)


def test_solve_returns_immediately_at_goal():
    q, converged, errors = ik.solve_ik(fk(HOME), HOME)
    assert converged
    assert len(errors) == 1
    np.testing.assert_allclose(q, HOME, atol=1e-12)


@pytest.mark.parametrize("method", ["dls", "pinv"])
def test_solve_reaches_nearby_goals(method):
    hits = 0
    for _ in range(20):
        _, T_goal = nearby_goal()
        q, converged, errors = ik.solve_ik(T_goal, HOME, method=method, tol=1e-6)
        if converged:
            hits += 1
            # Selbst prüfen statt dem Rückgabewert zu glauben:
            assert np.linalg.norm(ik.pose_error(fk(q), T_goal)) < 1e-6
            assert errors[-1] < 1e-6
    assert hits >= 19, f"{method}: nur {hits}/20 Ziele erreicht"


def test_solve_dls_is_fast():
    """Newton-artig: in der Nähe reichen ein paar Dutzend Iterationen."""
    _, T_goal = nearby_goal()
    _, converged, errors = ik.solve_ik(T_goal, HOME, method="dls")
    assert converged and len(errors) < 50


def test_solve_transpose_reduces_error():
    """Die Transponierte ist langsam, aber der Fehler muss deutlich sinken."""
    q_goal = HOME + np.array([0.1, -0.1, 0.1, 0.1, -0.1, 0.1])
    _, _, errors = ik.solve_ik(fk(q_goal), HOME, method="transpose", max_iter=300)
    assert errors[-1] < 0.1 * errors[0]


def test_solve_unreachable_goal_does_not_converge():
    """2 m vor dem Roboter: unerreichbar, also converged = False und kein Absturz."""
    T_goal = fk(HOME)
    T_goal[:3, 3] = [0.0, 2.0, 0.5]
    q, converged, errors = ik.solve_ik(T_goal, HOME, method="dls", max_iter=100)
    assert not converged
    assert len(errors) == 100
    assert np.all(np.isfinite(q))


def test_solve_respects_max_step():
    """Kein Gelenk springt pro Iteration weiter als max_step."""
    _, T_goal = nearby_goal()
    q_prev = HOME.copy()
    # Schritte nachvollziehen: immer genau 1 Iteration, Warm Start mit dem letzten q
    for _ in range(5):
        q, _, _ = ik.solve_ik(T_goal, q_prev, method="pinv", max_iter=1, max_step=0.05)
        assert np.max(np.abs(q - q_prev)) <= 0.05 + 1e-12
        q_prev = q
