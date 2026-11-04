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
    np.array([[0, -k[2], k[1]],
             [k[2], 0, -k[0]],
             [-k[1], k[0], 0]])
    """
    return np.array([-S[1][2], S[0][2], S[1][0]])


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
    q = np.array(q, dtype=float)       # Kopie als float, das q des Aufrufers bleibt unverändert
    J = np.zeros((6, 6))

    for i in range(6):
        # nur Gelenk i um +h bzw. -h verändern, jedes Mal frisch von q kopieren
        q_plus = q.copy()
        q_plus[i] += h
        q_minus = q.copy()
        q_minus[i] -= h

        # FK je einmal auswerten
        T_plus = fk(q_plus)
        T_minus = fk(q_minus)

        # Positionsteil: Differenzenquotient der Positionen
        J[:3, i] = (T_plus[:3, 3] - T_minus[:3, 3]) / (2 * h)

        # Rotationsteil: relative Drehung zwischen den beiden Stellungen
        dR = T_plus[:3, :3] @ T_minus[:3, :3].T
        J[3:, i] = vee((dR - dR.T) / 2) / (2 * h)

    return J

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
    T = fk_all(q)
    positions = np.zeros((6,3))
    axes = np.zeros((6,3))
    for i in range(6):
        positions[i] = T[i+1][:3, 3]
        axis_lokal = UR5E_CHAIN[i+1][3]
        R_body = T[i+1][:3, :3]
        axes[i] = R_body @ axis_lokal         

    return (positions, axes)


# ==========================================================================
# Übung 4: Geometrische Jacobi-Matrix  (Lektion Abschnitt 3)
# ==========================================================================
def jacobian_geometric(q) -> np.ndarray:
    """
    6x6-Jacobi-Matrix, exakt:
        Spalte i = [ z_i x (p_ee - p_i) ;  z_i ]
    """
    positions, axes = joint_frames(q)    # p_i und z_i aller 6 Gelenke (Welt)
    p_ee = fk(q)[:3, 3]                  # Position des Endeffektors (Welt)

    J = np.zeros((6, 6))
    for i in range(6):
        z_i = axes[i]
        p_i = positions[i]
        J[:3, i] = np.cross(z_i, p_ee - p_i)   # lineare Geschwindigkeit: Kreisbewegung um die Achse
        J[3:, i] = z_i                         # Winkelgeschwindigkeit: Drehung um die Achse
    return J


# ==========================================================================
# Übung 5: Manipulierbarkeit  (Lektion Abschnitt 4)
# ==========================================================================
def manipulability(J: np.ndarray) -> float:
    """
    Yoshikawa-Manipulierbarkeit w = sqrt(det(J @ J.T)).
    w = 0 in einer Singularität.
    Tipp: Rundungsfehler können det minimal negativ machen, also vorher auf >= 0 begrenzen.
    """
    w = np.sqrt(np.abs(np.linalg.det(J @ J.T)))
    return w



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
