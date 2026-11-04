"""
Tests für kinematics/fk.py: deine FK gegen MuJoCo als Referenz.

Ausführen:  .venv\\Scripts\\python -m pytest tests/test_fk.py -v
Nur einen Test:  ... -k quat
"""

import numpy as np
import pytest
import mujoco

from kinematics import fk as F

SCENE = "assets/universal_robots_ur5e/scene.xml"
HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def model():
    m = mujoco.MjModel.from_xml_path(SCENE)
    return m, mujoco.MjData(m)


def mujoco_site_pose(m, d, q):
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    s = d.site("attachment_site")
    return s.xpos.copy(), s.xmat.reshape(3, 3).copy()


def assert_rotation(R):
    assert R.shape == (3, 3)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12, err_msg="R^T R != I")
    assert np.isclose(np.linalg.det(R), 1.0), "det(R) != 1"


# --- Übung 1 -----------------------------------------------------------------
@pytest.mark.parametrize("rot", [F.rot_x, F.rot_y, F.rot_z])
def test_rot_is_rotation(rot):
    for theta in RNG.uniform(-np.pi, np.pi, 20):
        assert_rotation(rot(theta))


def test_rot_90_degrees():
    # Drehtabelle aus der Lektion: Spalten = neue Achsen im alten Frame
    np.testing.assert_allclose(F.rot_x(np.pi / 2)[:, 1], [0, 0, 1], atol=1e-12)   # neue y = alte z
    np.testing.assert_allclose(F.rot_y(np.pi / 2)[:, 0], [0, 0, -1], atol=1e-12)  # neue x = alte -z
    np.testing.assert_allclose(F.rot_z(np.pi / 2)[:, 0], [0, 1, 0], atol=1e-12)   # neue x = alte y


# --- Übung 2 -----------------------------------------------------------------
def test_quat_to_mat():
    quats = [[1, 0, 0, 0], [1, 0, 1, 0], [0, 0, 0, -1], [-1, 1, 0, 0]]
    quats += list(RNG.normal(size=(20, 4)))
    for q in quats:
        q = np.asarray(q, float)
        expected = np.zeros(9)
        mujoco.mju_quat2Mat(expected, q / np.linalg.norm(q))
        np.testing.assert_allclose(F.quat_to_mat(q), expected.reshape(3, 3), atol=1e-12,
                                   err_msg=f"quat = {q}")


# --- Übung 3 -----------------------------------------------------------------
def test_skew():
    for _ in range(10):
        k, v = RNG.normal(size=3), RNG.normal(size=3)
        np.testing.assert_allclose(F.skew(k) @ v, np.cross(k, v), atol=1e-12)


def test_axis_angle_matches_elementary():
    for theta in RNG.uniform(-np.pi, np.pi, 10):
        np.testing.assert_allclose(F.axis_angle_to_mat([1, 0, 0], theta), F.rot_x(theta), atol=1e-12)
        np.testing.assert_allclose(F.axis_angle_to_mat([0, 1, 0], theta), F.rot_y(theta), atol=1e-12)
        np.testing.assert_allclose(F.axis_angle_to_mat([0, 0, 1], theta), F.rot_z(theta), atol=1e-12)


def test_axis_angle_random_vs_mujoco():
    for _ in range(20):
        axis, theta = RNG.normal(size=3), RNG.uniform(-np.pi, np.pi)
        quat, expected = np.zeros(4), np.zeros(9)
        mujoco.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), theta)
        mujoco.mju_quat2Mat(expected, quat)
        np.testing.assert_allclose(F.axis_angle_to_mat(axis, theta), expected.reshape(3, 3), atol=1e-12)


# --- Übung 4 -----------------------------------------------------------------
def test_make_transform():
    R, p = F.rot_z(0.3), np.array([1.0, 2.0, 3.0])
    T = F.make_transform(R, p)
    assert T.shape == (4, 4)
    np.testing.assert_allclose(T[:3, :3], R)
    np.testing.assert_allclose(T[:3, 3], p)
    np.testing.assert_allclose(T[3], [0, 0, 0, 1])


# --- Übung 5 -----------------------------------------------------------------
def test_fk_zero():
    T = F.fk(np.zeros(6))
    assert T.shape == (4, 4)
    np.testing.assert_allclose(T[:3, 3], [-0.817, -0.234, 0.063], atol=1e-9)
    # Achsen aus Tabelle B, Zeile 7: x -> +x, y -> +z, z -> -y
    np.testing.assert_allclose(T[:3, :3], [[1, 0, 0], [0, 0, -1], [0, 1, 0]], atol=1e-9)


def test_fk_home(model):
    m, d = model
    p, R = mujoco_site_pose(m, d, HOME)
    T = F.fk(HOME)
    np.testing.assert_allclose(T[:3, 3], p, atol=1e-9)
    np.testing.assert_allclose(T[:3, :3], R, atol=1e-9)


# --- Übung 6 -----------------------------------------------------------------
def test_fk_random_vs_mujoco(model):
    m, d = model
    lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
    worst = 0.0
    for _ in range(1000):
        q = RNG.uniform(lo, hi)
        p, R = mujoco_site_pose(m, d, q)
        T = F.fk(q)
        worst = max(worst, np.abs(T[:3, 3] - p).max(), np.abs(T[:3, :3] - R).max())
    assert worst < 1e-9, f"größte Abweichung: {worst:.2e}"


# --- Übung 7 -----------------------------------------------------------------
def test_fk_all_vs_mujoco(model):
    m, d = model
    for _ in range(50):
        q = RNG.uniform(-np.pi, np.pi, 6)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        frames = F.fk_all(q)
        assert len(frames) == 7, "erwartet 7 Frames: base ... wrist_3"
        for i, T in enumerate(frames):
            body = i + 1  # MuJoCo-Body 0 ist "world"
            np.testing.assert_allclose(T[:3, 3], d.xpos[body], atol=1e-9, err_msg=m.body(body).name)
            np.testing.assert_allclose(T[:3, :3], d.xmat[body].reshape(3, 3), atol=1e-9,
                                       err_msg=m.body(body).name)
