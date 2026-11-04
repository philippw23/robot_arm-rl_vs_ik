"""
Jacobi-Matrix für den UR5e, nur mit NumPy und deiner FK.

Lektion: docs/phase2_jacobian.md
Tests:   .venv\\Scripts\\python -m pytest tests/test_jacobian.py -v

Konvention: J ist 6x6, Zeilen 0-2 = lineare Geschwindigkeit v, Zeilen 3-5 = Winkelgeschwindigkeit ω
(gleiche Reihenfolge wie MuJoCos jacp / jacr).
"""

import numpy as np

from kinematics.fk import fk, fk_all, UR5E_CHAIN


# ==========================================================================
# Übung 1: vee, die Umkehrung von skew  (Lektion Abschnitt 2)
# ==========================================================================
def vee(S: np.ndarray) -> np.ndarray:
    """
    Holt den Vektor k aus einer schiefsymmetrischen Matrix S = skew(k).
    vee(skew(k)) == k
    """
    # TODO
    raise NotImplementedError


# ==========================================================================
# Übung 2: Numerische Jacobi-Matrix  (Lektion Abschnitt 2)
# ==========================================================================
def jacobian_numerical(q, h: float = 1e-6) -> np.ndarray:
    """
    6x6-Jacobi-Matrix per zentraler Differenz.

    Für jedes Gelenk i:
        q_plus  = q mit q[i] + h
        q_minus = q mit q[i] - h
        Positionsteil:    (p_plus - p_minus) / (2h)
        Rotationsteil:    dR = R_plus @ R_minus.T
                          vee((dR - dR.T) / 2) / (2h)

    Achtung: q als float-Array kopieren, sonst veränderst du das q des Aufrufers!
    """
    # TODO
    raise NotImplementedError


# ==========================================================================
# Übung 3: Gelenkachsen und -positionen in Weltkoordinaten  (Lektion Abschnitt 3)
# ==========================================================================
def joint_frames(q) -> tuple[np.ndarray, np.ndarray]:
    """
    Gibt (positions, axes) zurück, beide mit Form (6, 3):
        positions[i] = Punkt p_i auf der Achse von Gelenk i (Weltkoordinaten)
        axes[i]      = Einheitsvektor z_i der Achse von Gelenk i (Weltkoordinaten)

    Tipp: fk_all(q) liefert 7 Frames, nur die Bodies mit Gelenk (axis is not None
    in UR5E_CHAIN) zählen. Achse in Welt = R_body @ axis_lokal.
    """
    # TODO
    raise NotImplementedError


# ==========================================================================
# Übung 4: Geometrische Jacobi-Matrix  (Lektion Abschnitt 3)
# ==========================================================================
def jacobian_geometric(q) -> np.ndarray:
    """
    6x6-Jacobi-Matrix, exakt:
        Spalte i = [ z_i x (p_ee - p_i) ;  z_i ]
    """
    # TODO
    raise NotImplementedError


# ==========================================================================
# Übung 5: Manipulierbarkeit  (Lektion Abschnitt 4)
# ==========================================================================
def manipulability(J: np.ndarray) -> float:
    """
    Yoshikawa-Manipulierbarkeit w = sqrt(det(J @ J.T)).
    w = 0 in einer Singularität.
    Tipp: Rundungsfehler können det minimal negativ machen, also vorher auf >= 0 begrenzen.
    """
    # TODO
    raise NotImplementedError


# ==========================================================================
# Zum schnellen Ausprobieren: python -m kinematics.jacobian
# ==========================================================================
if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    home = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
    J = jacobian_geometric(home)
    print("J(home) =\n", J)
    print("Singulärwerte:", np.linalg.svd(J, compute_uv=False))
    print("w(home)  =", manipulability(J))
    print("w(q = 0) =", manipulability(jacobian_geometric(np.zeros(6))), " (singulär!)")
