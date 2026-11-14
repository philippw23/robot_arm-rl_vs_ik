"""
Phase 3A, Übung 5: Die drei IK-Methoden im Vergleich.

Ausführen:  python src/scripts/ik_compare.py

Plottet |e| über die Iterationen für transpose, pinv und dls in zwei Szenarien:
  (a) Start in HOME, Ziel weit weg
  (b) Start in einer Singularität (q5 ≈ 0), OHNE Schrittbegrenzung
"""

import numpy as np
import matplotlib.pyplot as plt

from kinematics.fk import fk
from kinematics.jacobian import jacobian_geometric
from kinematics.ik_numerical import solve_ik, pose_error, step_pinv, step_dls

HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
METHODS = ["transpose", "pinv", "dls"]

# --- Szenarien ----------------------------------------------------------------
# Jedes Szenario: (Titel, Startwerte q0, Zielwinkel q_goal, max_step)
q0_singular = HOME.copy()
q0_singular[4] = 1e-4          # Handgelenk fast gestreckt → Singularität

SCENARIOS = [
    ("(a) weit weg",
     HOME,
     HOME + np.array([0.8, -0.5, 0.7, 0.4, -0.6, 0.9]),
     0.2),
    ("(b) Start in Singularität, max_step = inf",
     q0_singular,
     HOME + np.array([0.3, -0.2, 0.3, 0.2, -0.4, 0.3]),
     np.inf),
]


def first_step_sizes(q0, T_goal, lam=0.05):
    """Wie groß ist der allererste Schritt |Δq| bei pinv und bei dls?

    Returns: (norm_pinv, norm_dls)
    """
    # TODO: J und e am Startpunkt q0 berechnen,
    #       dann step_pinv und step_dls aufrufen und jeweils die Norm zurückgeben
    raise NotImplementedError


def main():
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(12, 4.5))

    for ax, (title, q0, q_goal, max_step) in zip(axes, SCENARIOS):
        T_goal = fk(q_goal)
        print(f"\n=== {title} ===")

        for method in METHODS:
            q, converged, errors = solve_ik(
                T_goal, q0, method=method, max_step=max_step
            )
            print(
                f"{method:10s} converged={converged}  iterations={len(errors):4d}  "
                f"final |e|={errors[-1]:.2e}  |q - q_goal|={np.linalg.norm(q - q_goal):.2e}"
            )
            # 3: errors in die Achse ax plotten, logarithmische y-Achse:
            ax.semilogy(errors, label=method)

        # TODO 4: nur für Szenario (b) interessant: first_step_sizes ausgeben

        ax.axhline(1e-6, color="gray", linestyle="--", linewidth=0.8)   # tol
        ax.set_title(title)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("|e|")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

# --- Fragen (Antworten hier als Kommentar notieren) ---------------------------
# 1. Wie viele Iterationen braucht jede Methode in (a)? Warum ist transpose so langsam?
#
# 2. (b): Wie groß ist der erste Schritt bei pinv vs. dls?
#
# 3. (b): pinv erreicht die Pose, aber |q - q_goal| ist riesig. Wie kann das sein?
#    (Tipp: Was passiert mit einem Gelenk, das sich um 2π·n dreht?)
#
# 4. (b) nochmal mit max_step = 0.2: Was ändert sich?
#
# 5. DLS mit lam = 0.001, 0.05, 0.5 (solve_ik(..., lam=...)): Was beobachtest du?
#    Und mit Ziel q_goal = [0.3, -1.2, 1.5, -1.0, 0.02, 0.5]?
