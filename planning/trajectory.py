"""
Phase 4: Trajektorien vom Start zum Ziel.

Lektion: docs/phase4_trajectory.md
Tests:   python -m pytest tests/test_trajectory.py -v

Eine Trajektorie ist eine Folge von Gelenkwinkeln Q[k] zu den Zeiten t[k].
Zwei Strategien:
  - Gelenkraum:   jedes Gelenk fährt "gerade" von q_start nach q_goal
  - Kartesisch:   der Endeffektor fährt gerade von T_start nach T_goal (IK an jedem Wegpunkt)
"""

import numpy as np

from kinematics.fk import fk, axis_angle_to_mat, make_transform
from kinematics.ik_numerical import rot_to_axis_angle, solve_ik


# --- Übung 1: Minimum-Jerk-Profil ---------------------------------------------
def min_jerk(tau):
    """s(τ) = 10τ³ − 15τ⁴ + 6τ⁵  für τ ∈ [0, 1]  (s geht von 0 nach 1).

    τ außerhalb von [0, 1] wird vorher auf [0, 1] begrenzt (np.clip).
    Muss mit einer Zahl UND mit einem Array funktionieren.
    """
    tau = np.clip(tau, 0, 1)
    return 10*tau**3 - 15*tau**4 + 6*tau**5


def min_jerk_dot(tau):
    """Ableitung ds/dτ. Selbst ableiten! (ebenfalls mit np.clip)"""
    tau = np.clip(tau, 0, 1)
    return 30*tau**2 - 60*tau**3 + 30*tau**4


# --- Übung 2: Zeitachse und Gelenkraum ----------------------------------------
def time_grid(duration, dt):
    """Zeitpunkte 0, dt, 2·dt, ..., duration (inklusive beider Enden).

    Tipp: erst die Anzahl Schritte n = round(duration / dt) bestimmen, dann np.linspace.
    (np.arange(0, duration + dt, dt) hat Rundungsprobleme am Ende!)
    """
    n = int(np.round(duration / dt))
    res = np.linspace(0, duration, n+1)
    return res


def joint_trajectory(q_start, q_goal, duration, dt):
    """Gelenkraum-Trajektorie:  q(t) = q_start + s(t/T) · (q_goal − q_start)

    Returns:
        t: Zeitpunkte, Form (N,)
        Q: Gelenkwinkel, Form (N, 6), Zeile k = q(t[k])
    """
    q_start = np.asarray(q_start, dtype=float)     # erlaubt auch Listen als Eingabe
    q_goal = np.asarray(q_goal, dtype=float)

    t = time_grid(duration, dt)                    # (N,)
    s = min_jerk(t / duration)                     # (N,)   Anteil des Weges zu jedem Zeitpunkt
    Q = q_start + s[:, None] * (q_goal - q_start)  # (N,1) * (6,) → (N,6)
    return t, Q


# --- Übung 3: Posen interpolieren ---------------------------------------------
def interpolate_rotation(R0, R1, s):
    """Rotation, die den Anteil s ∈ [0, 1] des Weges von R0 nach R1 gegangen ist.

    1. Fehler-Rotation wie in pose_error:  R1 · R0ᵀ  → Rotationsvektor r = θ·k
    2. Nur den Anteil s davon drehen:  Drehung um k mit Winkel s·θ
    3. Diese Drehung auf R0 anwenden (von links!)

    Sonderfall θ ≈ 0 (R0 == R1): einfach R0 zurückgeben.
    """
    R_err = R1 @ R0.T
    r = rot_to_axis_angle(R_err)
    theta = np.linalg.norm(r)
    if theta < 1e-12:              # R0 == R1: nichts zu drehen (und kein 0/0)
        return R0.copy()
    k = r / theta
    R_teil = axis_angle_to_mat(k, s * theta)   # Anteil s des GESAMTEN Winkels θ
    return R_teil @ R0


def interpolate_pose(T0, T1, s):
    """4×4-Pose: Position linear, Orientierung mit interpolate_rotation."""
    p0, p1 = T0[:3, 3], T1[:3, 3]
    p = p0 + s * (p1 - p0)                                    # Gerade von p0 nach p1
    R = interpolate_rotation(T0[:3, :3], T1[:3, :3], s)       # Drehung um feste Achse
    return make_transform(R, p)


# --- Übung 4: Kartesische Trajektorie -----------------------------------------
def cartesian_trajectory(q_start, T_goal, duration, dt):
    """Der Endeffektor fährt auf einer Geraden von fk(q_start) nach T_goal.

    Für jeden Zeitpunkt t[k]:
        1. s = min_jerk(t[k] / duration)
        2. Zwischen-Pose T_k = interpolate_pose(T_start, T_goal, s)
        3. q = solve_ik(T_k, q_vorher)        ← Warm Start mit der vorherigen Lösung!

    Returns:
        t:  Zeitpunkte (N,)
        Q:  Gelenkwinkel (N, 6)
        ok: True, wenn die IK an ALLEN Wegpunkten konvergiert ist
    """
    q = np.asarray(q_start, dtype=float).copy()
    T_start = fk(q)
    t = time_grid(duration, dt)
    s = min_jerk(t / duration)
    Q = np.empty((len(t), q.size), dtype=float)
    ok = True

    for k, fraction in enumerate(s):
        T_k = interpolate_pose(T_start, T_goal, fraction)
        q, converged, _ = solve_ik(T_k, q)
        Q[k] = q
        ok = ok and converged

    return t, Q, ok


if __name__ == "__main__":
    HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
    Q_GOAL = HOME + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.7])

    t, Q = joint_trajectory(HOME, Q_GOAL, duration=2.0, dt=0.5)
    print("Gelenkraum, Endeffektor-Positionen:")
    for tk, qk in zip(t, Q):
        print(f"  t={tk:.1f}s  p={np.round(fk(qk)[:3, 3], 3)}")

    t, Q, ok = cartesian_trajectory(HOME, fk(Q_GOAL), duration=2.0, dt=0.5)
    print(f"Kartesisch (IK ok={ok}), Endeffektor-Positionen:")
    for tk, qk in zip(t, Q):
        print(f"  t={tk:.1f}s  p={np.round(fk(qk)[:3, 3], 3)}")
