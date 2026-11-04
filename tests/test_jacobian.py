"""
Tests für kinematics/jacobian.py: deine Jacobi-Matrix gegen MuJoCos mj_jacSite.

Ausführen:  .venv\\Scripts\\python -m pytest tests/test_jacobian.py -v
"""

import numpy as np
import pytest
import mujoco

from kinematics import jacobian as J_
from kinematics.fk import skew

SCENE = "assets/universal_robots_ur5e/scene.xml"
HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
RNG = np.random.default_rng(1)


@pytest.fixture(scope="module")
def model():
    m = mujoco.MjModel.from_xml_path(SCENE)
    return m, mujoco.MjData(m)


def mujoco_jacobian(m, d, q):
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jacp, jacr, m.site("attachment_site").id)
    return np.vstack([jacp, jacr])


def random_qs(n):
    return RNG.uniform(-np.pi, np.pi, size=(n, 6))


# --- Übung 1 -----------------------------------------------------------------
def test_vee():
    for _ in range(10):
        k = RNG.normal(size=3)
        np.testing.assert_allclose(J_.vee(skew(k)), k, atol=1e-12)


# --- Übung 2 -----------------------------------------------------------------
def test_numerical_vs_mujoco(model):
    m, d = model
    for q in random_qs(30):
        J = J_.jacobian_numerical(q)
        assert J.shape == (6, 6)
        np.testing.assert_allclose(J, mujoco_jacobian(m, d, q), atol=1e-5)


def test_numerical_does_not_modify_q():
    q = HOME.copy()
    J_.jacobian_numerical(q)
    np.testing.assert_array_equal(q, HOME)


# --- Übung 3 -----------------------------------------------------------------
def test_joint_frames(model):
    m, d = model
    for q in random_qs(20):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        positions, axes = J_.joint_frames(q)
        assert positions.shape == (6, 3) and axes.shape == (6, 3)
        np.testing.assert_allclose(positions, d.xanchor, atol=1e-9, err_msg="Gelenkpositionen")
        np.testing.assert_allclose(axes, d.xaxis, atol=1e-9, err_msg="Gelenkachsen")


# --- Übung 4 -----------------------------------------------------------------
def test_geometric_vs_mujoco(model):
    m, d = model
    for q in [HOME, np.zeros(6), *random_qs(100)]:
        np.testing.assert_allclose(J_.jacobian_geometric(q), mujoco_jacobian(m, d, q), atol=1e-9)


def test_geometric_vs_numerical():
    for q in random_qs(20):
        np.testing.assert_allclose(J_.jacobian_geometric(q), J_.jacobian_numerical(q), atol=1e-5)


# --- Übung 5 -----------------------------------------------------------------
def test_manipulability_regular():
    w = J_.manipulability(J_.jacobian_geometric(HOME))
    assert w > 1e-3, f"home sollte nicht singulär sein, w = {w}"


@pytest.mark.parametrize("joint, name", [(4, "Handgelenk q5 = 0"), (2, "Ellbogen q3 = 0")])
def test_manipulability_singular(joint, name):
    for q in random_qs(10):
        q[joint] = 0.0
        w = J_.manipulability(J_.jacobian_geometric(q))
        # det ist hier nur Rundungsrauschen (~1e-17), die Wurzel macht daraus ~1e-9
        assert w < 1e-6, f"{name}: erwartet w ≈ 0, bekommen {w}"
