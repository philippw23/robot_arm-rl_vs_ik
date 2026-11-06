"""
Phase 3A: Numerische inverse Kinematik für den UR5e.

Lektion: docs/phase3_inverse_kinematics.md
Tests:   python -m pytest tests/test_ik_numerical.py -v

Idee: Starte bei q0 und verbessere q in einer Schleife mit kleinen Schritten Δq,
die aus dem Pose-Fehler e und der Jacobi-Matrix J berechnet werden.
"""

import numpy as np

from kinematics.fk import fk
from kinematics.jacobian import jacobian_geometric, vee


# --- Übung 1 -----------------------------------------------------------------
def rot_to_axis_angle(R):
    """Rotationsmatrix (3×3) → Rotationsvektor θ·k (3,), die Umkehrung von Rodrigues.

    θ = arccos((trace(R) − 1) / 2)        (np.clip gegen nan!)
    k = vee(R − Rᵀ) / (2·sin θ)

    Sonderfall θ ≈ 0: keine Rotation → [0, 0, 0].
    Bonus θ ≈ π: siehe Lektion, Übung 1.
    """
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if theta < 1e-9:
        return np.zeros(3)
    
    k = vee(R - R.T) / (2*np.sin(theta))
    return theta*k



# --- Übung 2 -----------------------------------------------------------------
def pose_error(T_current, T_goal):
    """6-Vektor [e_pos; e_rot] in Weltkoordinaten (passend zu J).

    e_pos = p_goal − p_current
    e_rot = Rotationsvektor von R_goal · R_currentᵀ
    """
    e_pos = T_goal[:3,3] - T_current[:3,3]
    e_rot = T_goal[:3,:3] @ T_current[:3,:3].T
    return np.concatenate([e_pos, rot_to_axis_angle(e_rot)])


# --- Übung 3: je eine Zeile ---------------------------------------------------
def step_transpose(J, e, alpha):
    """Jacobi-Transponierte (Gradientenabstieg): Δq = α · Jᵀ e"""
    return alpha * J.T @ e


def step_pinv(J, e):
    """Pseudoinverse: Δq = J⁺ e"""
    return np.linalg.pinv(J) @ e


def step_dls(J, e, lam):
    """Damped Least Squares: Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e"""
    return J.T @ np.linalg.inv(J @ J.T + lam**2 * np.eye(6)) @ e


# --- Übung 4 -----------------------------------------------------------------
def solve_ik(T_goal, q0, method="dls", tol=1e-6, max_iter=500,
             alpha=0.5, lam=0.05, max_step=0.2):
    """Iterative IK: finde q mit fk(q) ≈ T_goal, Start bei q0.

    Args:
        T_goal:   4×4 Ziel-Pose des Endeffektors (attachment_site)
        q0:       Startwerte der 6 Gelenke (darf NICHT verändert werden)
        method:   "transpose", "pinv" oder "dls"
        tol:      fertig, sobald |e| < tol
        max_iter: maximale Anzahl Iterationen
        alpha:    Schrittweite für "transpose"
        lam:      Dämpfung λ für "dls"
        max_step: größte erlaubte Änderung eines Gelenks pro Iteration [rad].
                  Ist max(|Δq|) größer, wird der ganze Δq-Vektor herunterskaliert.

    Returns:
        q:         gefundene Gelenkwinkel (6,)
        converged: True, wenn |e| < tol erreicht wurde
        errors:    Liste mit |e| zu Beginn jeder Iteration
                   (Länge = Anzahl ausgeführter Iterationen)
    """
    q = q0
    converged = False
    errors = []
    for _ in range(max_iter):
        e  = pose_error(fk(q), T_goal)      #(6-Vektor)
        errors.append(np.linalg.norm(e))
        if (np.linalg.norm(e) < tol):
            converged = True
            break
        J  = jacobian_geometric(q)
        if method == "dls":
            delta_q = step_dls(J, e, lam)
        elif method == "pinv":
            delta_q = step_pinv(J, e)
        elif method == "transpose":
            delta_q = step_transpose(J, e, alpha)
        else:
            raise ValueError()
        
        largest = np.max(np.abs(delta_q))
        if largest > max_step:
            delta_q = delta_q * (max_step / largest)   # gleiche Richtung, nur kürzer
        q  = q + delta_q

    return q, converged, errors

    


if __name__ == "__main__":
    HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
    q_goal = HOME + np.array([0.3, -0.2, 0.3, 0.2, -0.4, 0.3])
    T_goal = fk(q_goal)

    for m in ["transpose", "pinv", "dls"]:
        q, ok, errs = solve_ik(T_goal, HOME, method=m)
        print(f"{m:10s} converged={ok}  iterations={len(errs):4d}  final |e|={errs[-1]:.2e}")
