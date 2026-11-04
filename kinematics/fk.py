"""
Vorwärtskinematik (FK) für den UR5e, nur mit NumPy.

Lektion: docs/phase1_forward_kinematics.md
Tests:   .venv\\Scripts\\python -m pytest tests/test_fk.py -v

Ersetze jedes `raise NotImplementedError` durch deine Implementierung.
"""

import numpy as np


# ==========================================================================
# Übung 1: Elementare Rotationen  (Lektion Abschnitt 1)
# ==========================================================================
def rot_x(theta: float) -> np.ndarray:
    """3x3-Rotationsmatrix für eine Drehung um theta [rad] um die x-Achse."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]])


def rot_y(theta: float) -> np.ndarray:
    """3x3-Rotationsmatrix für eine Drehung um theta [rad] um die y-Achse."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]])


def rot_z(theta: float) -> np.ndarray:
    """3x3-Rotationsmatrix für eine Drehung um theta [rad] um die z-Achse."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])


# ==========================================================================
# Übung 2: Quaternion -> Rotationsmatrix  (Lektion Abschnitt 2)
# ==========================================================================
def quat_to_mat(quat) -> np.ndarray:
    """
    Wandelt eine Quaternion (w, x, y, z) in eine 3x3-Rotationsmatrix um.
    Die Quaternion muss NICHT normiert übergeben werden (z. B. [1, 0, 1, 0]),
    normiere sie also zuerst selbst.
         ┌ 1 − 2(y² + z²)    2(xy − wz)       2(xz + wy)     ┐
    R =  │ 2(xy + wz)        1 − 2(x² + z²)   2(yz − wx)     │
         └ 2(xz − wy)        2(yz + wx)       1 − 2(x² + y²) ┘
    """
    w, x, y, z = np.asarray(quat, dtype=float) / np.linalg.norm(quat)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                     [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                     [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])
    


# ==========================================================================
# Übung 3: Drehung um beliebige Achse, Rodrigues  (Lektion Abschnitt 3)
# ==========================================================================
def skew(k) -> np.ndarray:
    """Kreuzprodukt-Matrix K von k, sodass K @ v == np.cross(k, v)."""
    return np.array([[0, -k[2], k[1]],
                     [k[2], 0, -k[0]],
                     [-k[1], k[0], 0]])


def axis_angle_to_mat(axis, theta: float) -> np.ndarray:
    """
    3x3-Rotationsmatrix für eine Drehung um theta [rad] um `axis`.
    `axis` muss nicht normiert sein, normiere sie zuerst.
    Formel: R = I + sin(theta) K + (1 - cos(theta)) K^2
    """
    I = np.identity(3)
    K = np.identity(3)
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = skew(axis)
    R = I + np.sin(theta) * K + (1 - np.cos(theta))*(K@K)
    return R


# ==========================================================================
# Übung 4: Homogene Transformation  (Lektion Abschnitt 4)
# ==========================================================================
def make_transform(R: np.ndarray, p) -> np.ndarray:
    """Baut die 4x4-Matrix [[R, p], [0 0 0 1]]."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


# ==========================================================================
# Übung 5-7: Die FK-Kette  (Lektion Abschnitt 5)
# ==========================================================================
# Trage hier die Werte aus deiner Tabelle A ein (docs/ex1_body_tree.md).
# Jeder Eintrag: (Name, pos, quat, Gelenkachse oder None)
# Zeile 0 (base) und die Site sind schon als Beispiel eingetragen.

# 1 base            pos=[0. 0. 0.]  x=[-1.  0. -0.]  y=[ 0. -1.  0.]  z=[ 0. -0.  1.]
# 2 shoulder_link   pos=[0.    0.    0.163]  x=[-1.  0. -0.]  y=[ 0. -1.  0.]  z=[ 0. -0.  1.]
# 3 upper_arm_link  pos=[ 0.    -0.138  0.163]  x=[ 0.  0. -1.]  y=[ 0. -1.  0.]  z=[-1. -0.  0.]
# 4 forearm_link    pos=[-0.425 -0.007  0.163]  x=[ 0.  0. -1.]  y=[ 0. -1.  0.]  z=[-1. -0.  0.]
# 5 wrist_1_link    pos=[-0.817 -0.007  0.163]  x=[1. 0. 0.]  y=[ 0. -1.  0.]  z=[ 0.  0. -1.]
# 6 wrist_2_link    pos=[-0.817 -0.134  0.163]  x=[1. 0. 0.]  y=[ 0. -1.  0.]  z=[ 0.  0. -1.]
# 7 wrist_3_link    pos=[-0.817 -0.134  0.063]  x=[1. 0. 0.]  y=[ 0. -1.  0.]  z=[ 0.  0. -1.]

UR5E_CHAIN = [
    ("base",            [0.0, 0.0, 0.0],         [0, 0, 0, -1], None),
    ("shoulder_link",   [0.0, 0.0, 0.163],       [1, 0, 0, 0], [0, 0, 1]),
    ("upper_arm_link",  [0.0, 0.138, 0.0],       [1, 0, 1, 0], [0, 1, 0]),
    ("forearm_link",    [0.0, -0.131, 0.425],    [1, 0, 0, 0], [0, 1, 0]),
    ("wrist_1_link",    [0.0, 0.0, 0.392],       [1, 0, 1, 0], [0, 1, 0]),
    ("wrist_2_link",    [0.0, 0.127, 0.0],       [1, 0, 0, 0], [0, 0, 1]),
    ("wrist_3_link",    [0.0, 0.0, 0.1],         [1, 0, 0, 0], [0, 1, 0]),
]
UR5E_SITE = ("attachment_site", [0.0, 0.1, 0.0], [-1, 1, 0, 0])


def fk_all(q) -> list[np.ndarray]:
    """
    Berechnet die Welt-Pose (4x4) aller 7 Bodies für die Gelenkwinkel q (Länge 6).

    Rückgabe: Liste [T_base, T_shoulder, T_upper_arm, T_forearm, T_wrist_1, T_wrist_2, T_wrist_3]

    Vorgehen (siehe Lektion Abschnitt 5):
        T = Einheitsmatrix (Welt)
        für jeden Body in UR5E_CHAIN:
            T = T @ T_offset(pos, quat)
            falls der Body ein Gelenk hat:
                T = T @ T_joint(axis, nächstes q)
            T merken

    T_offset = [[R(quat), pos], [0, 1]]
    T_joint(q) = [[Rodrigues(axis, q), 0], [0, 1]]
    """
    def T_offset(index: int) -> np.ndarray:
        return make_transform(quat_to_mat(UR5E_CHAIN[index][2]), UR5E_CHAIN[index][1])
    def T_joint(axis: int, q) -> np.ndarray:
        return make_transform(axis_angle_to_mat(UR5E_CHAIN[axis][3], q), np.zeros(3))
    T = np.identity(4)
    T_base      = T @ T_offset(0)                                 # (kein Gelenk)
    T_shoulder  = T_base @ T_offset(1) @ T_joint(1, q[0])
    T_upper_arm  = T_shoulder @ T_offset(2) @ T_joint(2, q[1])
    T_forearm   = T_upper_arm @ T_offset(3) @ T_joint(3, q[2])
    T_wrist_1    = T_forearm @ T_offset(4) @ T_joint(4, q[3])
    T_wrist_2    = T_wrist_1 @ T_offset(5) @ T_joint(5, q[4])
    T_wrist_3    = T_wrist_2 @ T_offset(6) @ T_joint(6, q[5])
    return [T_base, T_shoulder, T_upper_arm, T_forearm, T_wrist_1, T_wrist_2, T_wrist_3]
    


def fk(q) -> np.ndarray:
    """
    Welt-Pose (4x4) des Endeffektors (attachment_site) für die Gelenkwinkel q.
    Tipp: letzter Frame aus fk_all(q), dann noch der feste Versatz der Site.
    """
    _, _, _, _, _, _, T_wrist_3 = fk_all(q)
    T_welt_ee        = T_wrist_3 @ make_transform(quat_to_mat(UR5E_SITE[2]), UR5E_SITE[1])    # (Site: kein Gelenk)
    return T_welt_ee


# ==========================================================================
# Zum schnellen Ausprobieren: python -m kinematics.fk
# ==========================================================================
if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    T = fk(np.zeros(6))
    print("q = 0  ->  pos", T[:3, 3], "   (erwartet: [-0.817 -0.234  0.063])")
    T = fk([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0])
    print("home   ->  pos", T[:3, 3], "   (erwartet: [-0.134  0.492  0.488])")
