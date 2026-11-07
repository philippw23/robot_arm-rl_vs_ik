"""
Phase 4, Übung 5 + 6: Trajektorien im Simulator abfahren und vergleichen.

Ausführen:  python scripts/run_trajectory.py            (nur Plots)
            python scripts/run_trajectory.py --viewer   (zusätzlich live im Viewer)

Ablauf für jede Strategie (Gelenkraum / kartesisch):
  1. Trajektorie (t, Q) planen
  2. Simulieren: in jedem Simulationsschritt den passenden Sollwert Q[k] an d.ctrl geben
  3. Ist-Position des Endeffektors (d.site_xpos) und Soll-Position (fk(Q[k])) aufzeichnen
Danach: 3D-Plot beider Pfade + Tracking-Fehler über die Zeit.
"""

import sys
import time

import numpy as np
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer

from kinematics.fk import fk
from planning.trajectory import joint_trajectory, cartesian_trajectory

SCENE = "assets/universal_robots_ur5e/scene.xml"
HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
Q_GOAL = HOME + np.array([0.6, -0.4, 0.5, 0.3, -0.5, 0.7])

DURATION = 2.0              # Dauer der Bewegung [s]
SETTLE = 1.0                # danach noch so lange weitersimulieren [s]
GRAVITY_COMPENSATION = False  # Übung 6


def simulate(m, d, t, Q, viewer=None):
    """Fährt die Trajektorie im Simulator ab.

    Returns:
        times:   Simulationszeit jedes Schritts (M,)
        p_des:   Soll-Position des Endeffektors fk(Q[k]) in jedem Schritt (M, 3)
        p_act:   Ist-Position d.site_xpos[site_id] in jedem Schritt (M, 3)
    """
    site_id = m.site("attachment_site").id
    mujoco.mj_resetDataKeyframe(m, d, 0)     # Start in "home"
    mujoco.mj_forward(m, d)

    times, p_des, p_act = [], [], []
    n_steps = int((DURATION + SETTLE) / m.opt.timestep)

    for _ in range(n_steps):
        # 1: Index k des aktuellen Sollwerts finden.
        #         Der letzte Zeitpunkt t[k], der <= d.time ist. Nach dem Ende: der letzte.
        #         Tipp: np.searchsorted(t, d.time), danach mit min(...) begrenzen.
        k = np.searchsorted(t, d.time, side="right") - 1
        k = min(max(k, 0), len(t) - 1)

        # 2: Sollwert an die Aktuatoren geben (d.ctrl)
        d.ctrl[:] = Q[k]

        # 3: falls GRAVITY_COMPENSATION:
        #         d.qfrc_applied[:] = d.qfrc_bias   (warum funktioniert das?)
        if GRAVITY_COMPENSATION:
            d.qfrc_applied[:] = d.qfrc_bias

        mujoco.mj_step(m, d)

        # 4: d.time, fk(Q[k])[:3, 3] und d.site_xpos[site_id] an die Listen anhängen
        #         (.copy() bei site_xpos! Warum?)
        times.append(d.time)
        p_des.append(fk(Q[k])[:3, 3])
        p_act.append(d.site_xpos[site_id].copy())

        if viewer is not None:
            viewer.sync()
            time.sleep(m.opt.timestep)

    return np.array(times), np.array(p_des), np.array(p_act)


def main():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    use_viewer = "--viewer" in sys.argv

    # 5: beide Trajektorien planen
    #   Gelenkraum:  dt = m.opt.timestep  (billig, einfach jeden Simulationsschritt)
    #   Kartesisch:  dt = 0.02            (IK an jedem Wegpunkt ist teuer)
    t_joint, Q_joint = joint_trajectory(HOME, Q_GOAL, DURATION, m.opt.timestep)
    t_cart, Q_cart, ok = cartesian_trajectory(HOME, fk(Q_GOAL), DURATION, 0.02)
    print(f"Kartesische IK an allen Wegpunkten konvergiert: {ok}")

    plans = {
        "Gelenkraum": (t_joint, Q_joint),
        "Kartesisch": (t_cart, Q_cart),
    }

    results = {}
    for name, (t, Q) in plans.items():
        if use_viewer:
            with mujoco.viewer.launch_passive(m, d) as viewer:
                results[name] = simulate(m, d, t, Q, viewer)
        else:
            results[name] = simulate(m, d, t, Q)

    # --- Plot 1: Pfade in 3D -------------------------------------------------
    fig = plt.figure(figsize=(12, 5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    for name, (times, p_des, p_act) in results.items():
        ax3d.plot(*p_des.T, "--", label=f"{name} (Soll)")
        ax3d.plot(*p_act.T, label=f"{name} (Ist)")
    ax3d.set_xlabel("x [m]")
    ax3d.set_ylabel("y [m]")
    ax3d.set_zlabel("z [m]")
    ax3d.legend()
    ax3d.set_title("Endeffektor-Pfad")

    # --- Plot 2: Tracking-Fehler ---------------------------------------------
    ax_err = fig.add_subplot(1, 2, 2)
    for name, (times, p_des, p_act) in results.items():
        # 6: Fehler |p_act − p_des| pro Zeitschritt berechnen und plotten (in mm)
        #         Den Endfehler (letzter Wert) zusätzlich mit print ausgeben.
        err_mm = 1000 * np.linalg.norm(p_act - p_des, axis=1)
        ax_err.plot(times, err_mm, label=name)
        print(f"{name:11s} max. Fehler: {err_mm.max():6.2f} mm   Endfehler: {err_mm[-1]:6.3f} mm")
    ax_err.legend()
    ax_err.axvline(DURATION, color="gray", linestyle="--", linewidth=0.8)
    ax_err.set_xlabel("t [s]")
    ax_err.set_ylabel("|Ist − Soll| [mm]")
    ax_err.set_title("Tracking-Fehler")
    ax_err.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

# --- Fragen (Antworten hier als Kommentar notieren) ---------------------------
# 1. Wie sehen die beiden Soll-Pfade im 3D-Plot aus? Warum ist der Gelenkraum-Pfad gekrümmt?
#
# 2. Wie groß ist der Tracking-Fehler WÄHREND der Bewegung? Warum hinkt der Arm hinterher?
#    (Tipp: Phase 0, τ = kp·(ctrl − q) − kv·q̇. Wann entsteht überhaupt eine Kraft?)
#
# 3. Wie groß ist der Fehler am ENDE (nach SETTLE)? Woher kommt er?
#
# 4. Übung 6: Mit GRAVITY_COMPENSATION = True: Was ändert sich am Endfehler, was nicht?
#
# 5. Was passiert mit DURATION = 0.5 statt 2.0?
