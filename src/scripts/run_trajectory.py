"""
Phase 4, Übung 5 + 6: Trajektorien im Simulator abfahren und vergleichen.

Ausführen:  python src/scripts/run_trajectory.py                  Rundfahrt durch alle 19 Ziele
            python src/scripts/run_trajectory.py --viewer         zusätzlich live im Viewer
            python src/scripts/run_trajectory.py --goals 3        nur Start → Ziel 0 → 1 → 2
            python src/scripts/run_trajectory.py --goals 3 --viewer

Erklärung der Plots: docs/phase4_results.md

Der Arm fährt eine Rundfahrt: START → Ziel 0 → Ziel 1 → ... → Ziel 18.
Jedes Segment beginnt dort, wo das vorherige aufgehört hat, und die Simulation läuft
durchgehend (kein Zurücksetzen zwischen den Zielen). An jedem Ziel hält der Arm kurz an (PAUSE).

Ablauf für jede Strategie (Gelenkraum / kartesisch):
  1. Ganze Rundfahrt (t, Q) planen: Segmente aneinanderhängen
  2. Simulieren: in jedem Simulationsschritt den passenden Sollwert Q[k] an d.ctrl geben
  3. Ist-Position des Endeffektors (d.site_xpos) und Soll-Position (fk(Q[k])) aufzeichnen
Danach: 3D-Plot beider Pfade + Tracking-Fehler über die Zeit.
"""

import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer

from kinematics.fk import fk
from planning.trajectory import joint_trajectory, cartesian_trajectory

SCENE = str(Path(__file__).resolve().parents[2] / "assets/universal_robots_ur5e/scene.xml")
HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])

# Startposition (Gelenkwinkel): die "home"-Pose
START = HOME.copy()

# 19 zufällige Ziele (Gelenkwinkel, gerundet). Einmal mit festem Seed erzeugt:
#   HOME + Zufall in [-0.8, 0.8] rad pro Gelenk, und nur behalten, wenn
#   - der Endeffektor mindestens 15 cm über dem Boden liegt,
#   - die Pose weit genug von einer Singularität ist (Manipulierbarkeit w >= 0.02),
#   - das Ziel mindestens 15 cm vom Start entfernt ist,
#   - die kartesische IK an allen Wegpunkten ohne Gelenksprünge konvergiert.
# Die Endeffektor-Positionen stehen in docs/phase4_results.md.
GOALS = np.array([
    [-1.38, -0.79, 1.12, -2.11, -1.39, -0.73],   #  0
    [-2.31, -1.55, 1.52, -0.90, -1.36, 0.02],    #  1
    [-1.56, -0.98, 1.35, -1.41, -2.28, -0.18],   #  2
    [-1.85, -2.13, 2.08, -1.76, -0.80, 0.14],    #  3
    [-1.40, -1.35, 1.85, -2.13, -1.67, -0.42],   #  4
    [-1.73, -2.22, 2.32, -2.03, -1.30, -0.32],   #  5
    [-0.97, -1.31, 0.98, -1.02, -0.86, 0.65],    #  6
    [-0.96, -1.34, 1.68, -1.77, -1.71, -0.42],   #  7
    [-2.31, -0.97, 1.52, -1.49, -1.86, 0.40],    #  8
    [-1.69, -1.53, 2.17, -1.82, -1.43, 0.29],    #  9
    [-1.80, -1.54, 2.00, -0.92, -2.13, 0.69],    # 10
    [-2.35, -1.37, 2.04, -1.55, -1.21, -0.44],   # 11
    [-2.05, -1.79, 1.06, -1.82, -0.85, 0.12],    # 12
    [-1.83, -1.94, 2.29, -1.66, -0.80, 0.02],    # 13
    [-1.71, -0.89, 0.88, -1.68, -1.54, 0.72],    # 14
    [-1.84, -1.73, 1.10, -2.29, -2.03, 0.66],    # 15
    [-1.03, -2.19, 1.74, -1.60, -1.42, 0.25],    # 16
    [-2.27, -1.71, 1.99, -1.07, -1.20, -0.62],   # 17
    [-2.31, -1.43, 1.04, -1.29, -2.34, -0.30],   # 18
])

DURATION = 2.0              # Dauer der Bewegung zu EINEM Ziel [s]
PAUSE = 0.5                 # so lange hält der Arm an jedem Ziel an [s]
SETTLE = 1.0                # nach dem letzten Ziel noch so lange weitersimulieren [s]
GRAVITY_COMPENSATION = False  # Übung 6

MARKER_RGBA = [1.0, 0.0, 0.0, 1.0]   # rot
MARKER_RADIUS = 0.03                  # [m], Kugeln im Viewer


def add_markers(viewer, points):
    """Zeichnet rote Kugeln an die gegebenen Positionen im Viewer.

    viewer.user_scn ist eine Extra-Szene für eigene Geometrie: nur zum Anzeigen,
    ohne Masse und ohne Kollision, sie beeinflusst die Physik also nicht.
    """
    viewer.user_scn.ngeom = 0
    for p in points:
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[viewer.user_scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[MARKER_RADIUS, 0, 0],
            pos=np.asarray(p, dtype=float),
            mat=np.eye(3).flatten(),
            rgba=np.array(MARKER_RGBA, dtype=np.float32),
        )
        viewer.user_scn.ngeom += 1


def plan_tour(strategy, goal_ids, dt):
    """Plant die ganze Rundfahrt START → Ziel → Ziel → ... als EINE Trajektorie.

    Jedes Segment startet bei den Gelenkwinkeln, mit denen das vorherige geendet hat.
    Nach jeder Bewegung wird der Sollwert PAUSE Sekunden lang festgehalten.

    Returns:
        t, Q:      Zeitpunkte (N,) und Gelenkwinkel (N, 6) der ganzen Fahrt
        segments:  Liste von (goal_id, t_beginn, t_ende), t_ende = Ende der Pause
    """
    q = START.copy()
    t_parts, Q_parts = [np.array([0.0])], [q[None, :]]
    segments = []
    t0 = 0.0

    for g in goal_ids:
        if strategy == "Gelenkraum":
            t, Q = joint_trajectory(q, GOALS[g], DURATION, dt)
        else:
            t, Q, ok = cartesian_trajectory(q, fk(GOALS[g]), DURATION, dt)
            if not ok:
                print(f"Ziel {g:2d}: WARNUNG, kartesische IK nicht an allen Wegpunkten konvergiert")

        # t[0]/Q[0] ist der Endpunkt des vorherigen Segments → weglassen (sonst doppelt)
        t_parts.append(t[1:] + t0)
        Q_parts.append(Q[1:])
        # Pause: denselben Sollwert bis t_ende festhalten
        t_end = t0 + DURATION + PAUSE
        t_parts.append(np.array([t_end]))
        Q_parts.append(Q[-1][None, :])

        segments.append((g, t0, t_end))
        t0 = t_end
        q = Q[-1]                 # nächstes Segment startet hier

    return np.concatenate(t_parts), np.concatenate(Q_parts), segments


def simulate(m, d, t, Q, viewer=None, markers=None):
    """Fährt die Trajektorie im Simulator ab.

    markers: optional, Liste von (t_beginn, [p_von, p_nach]). Ab t_beginn zeigt der Viewer
             genau diese zwei roten Kugeln (Start und Ziel des aktuellen Segments).

    Returns:
        times:   Simulationszeit jedes Schritts (M,)
        p_des:   Soll-Position des Endeffektors fk(Q[k]) in jedem Schritt (M, 3)
        p_act:   Ist-Position d.site_xpos[site_id] in jedem Schritt (M, 3)
    """
    site_id = m.site("attachment_site").id
    mujoco.mj_resetData(m, d)                # Zeit = 0, alle Geschwindigkeiten = 0
    d.qpos[:] = Q[0]                         # Start in der ersten Pose der Trajektorie
    d.ctrl[:] = Q[0]
    mujoco.mj_forward(m, d)

    times, p_des, p_act = [], [], []
    n_steps = int((t[-1] + SETTLE) / m.opt.timestep)
    next_marker = 0               # Index des nächsten Marker-Wechsels

    for _ in range(n_steps):
        # Neues Segment erreicht? Dann die zwei Kugeln umsetzen.
        if viewer is not None and markers and next_marker < len(markers) \
                and d.time >= markers[next_marker][0]:
            add_markers(viewer, markers[next_marker][1])
            next_marker += 1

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


def parse_goal_indices():
    """--goals N fährt nur die ersten N Ziele an, sonst alle."""
    if "--goals" in sys.argv:
        n = int(sys.argv[sys.argv.index("--goals") + 1])
        return list(range(min(n, len(GOALS))))
    return list(range(len(GOALS)))


def main():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    use_viewer = "--viewer" in sys.argv
    goal_ids = parse_goal_indices()
    p_start = fk(START)[:3, 3]
    goal_points = np.array([fk(GOALS[g])[:3, 3] for g in goal_ids])

    # 5: beide Rundfahrten planen
    #   Gelenkraum:  dt = m.opt.timestep  (billig, einfach jeden Simulationsschritt)
    #   Kartesisch:  dt = 0.02            (IK an jedem Wegpunkt ist teuer)
    plans = {
        "Gelenkraum": plan_tour("Gelenkraum", goal_ids, m.opt.timestep),
        "Kartesisch": plan_tour("Kartesisch", goal_ids, 0.02),
    }

    viewer = mujoco.viewer.launch_passive(m, d) if use_viewer else None

    # Im Viewer immer nur ZWEI Kugeln: Start und Ziel des aktuellen Segments.
    # Segment i fährt von Punkt i nach Punkt i+1 (Punkt 0 = START).
    points = [p_start, *goal_points]

    # results[name] = (times, p_des, p_act, segments) für die ganze Rundfahrt
    results = {}
    for name, (t, Q, segments) in plans.items():
        print(f"Simuliere {name} ({t[-1]:.1f} s) ...")
        markers = [(t_begin, [points[i], points[i + 1]])
                   for i, (_, t_begin, _) in enumerate(segments)]
        results[name] = (*simulate(m, d, t, Q, viewer, markers), segments)

    if viewer is not None:
        viewer.close()

    colors = {"Gelenkraum": "tab:blue", "Kartesisch": "tab:green"}   # rot bleibt für Start/Ziel

    # --- Plot 1: Pfade in 3D -------------------------------------------------
    fig = plt.figure(figsize=(14, 5.5))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    for name, (times, p_des, p_act, _) in results.items():
        ax3d.plot(*p_des.T, "--", color=colors[name], alpha=0.5, linewidth=0.8,
                  label=f"{name} (Soll)")
        ax3d.plot(*p_act.T, color=colors[name], linewidth=1.2, label=f"{name} (Ist)")

    ax3d.scatter(*p_start, color="red", s=250, depthshade=False, label="Start")
    ax3d.scatter(*goal_points.T, color="red", s=120, marker="X", depthshade=False, label="Ziele")
    ax3d.text(*p_start, "  Start", color="red", fontsize=11, fontweight="bold")
    for g, p in zip(goal_ids, goal_points):
        ax3d.text(*p, f" {g}", color="red", fontsize=9, fontweight="bold")
    ax3d.set_xlabel("x [m]")
    ax3d.set_ylabel("y [m]")
    ax3d.set_zlabel("z [m]")
    ax3d.legend(loc="upper left", fontsize=8)
    ax3d.set_title("Endeffektor-Pfade (Rundfahrt)")

    # --- Plot 2: Tracking-Fehler ---------------------------------------------
    ax_err = fig.add_subplot(1, 2, 2)
    print(f"\n{'Ziel':>4}  {'Strategie':11s} {'max. Fehler':>12} {'Fehler am Ziel':>15}")
    summary = {}
    for name, (times, p_des, p_act, segments) in results.items():
        # 6: Fehler |p_act − p_des| pro Zeitschritt berechnen und plotten (in mm)
        #         Den Endfehler (letzter Wert) zusätzlich mit print ausgeben.
        err_mm = 1000 * np.linalg.norm(p_act - p_des, axis=1)
        ax_err.plot(times, err_mm, color=colors[name], linewidth=0.8, label=name)

        # pro Segment: größter Fehler, und Fehler am Ende der Pause (= "angekommen")
        max_errs, goal_errs = [], []
        for g, t_begin, t_end in segments:
            in_segment = (times > t_begin) & (times <= t_end)
            max_errs.append(err_mm[in_segment].max())
            goal_errs.append(err_mm[in_segment][-1])
            print(f"{g:4d}  {name:11s} {max_errs[-1]:9.2f} mm {goal_errs[-1]:11.3f} mm")
        summary[name] = (np.mean(max_errs), np.mean(goal_errs), err_mm[-1])

    print("\nMittelwert über alle Segmente:")
    for name, (mean_max, mean_goal, final) in summary.items():
        print(f"  {name:11s} max. Fehler {mean_max:6.2f} mm   am Ziel {mean_goal:6.3f} mm"
              f"   ganz am Ende {final:6.3f} mm")

    # Segmentgrenzen markieren: an jeder grauen Linie beginnt die Fahrt zum nächsten Ziel
    y_top = 1.3 * ax_err.get_ylim()[1]          # oben Platz für Nummern und Legende
    ax_err.set_ylim(0, y_top)
    for g, t_begin, _ in next(iter(results.values()))[3]:
        ax_err.axvline(t_begin, color="gray", linestyle=":", linewidth=0.6)
        ax_err.text(t_begin + 0.1, 0.98 * y_top, str(g), color="red", fontsize=8, va="top")
    ax_err.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93), ncol=2, fontsize=8)
    ax_err.set_xlabel("t [s]")
    ax_err.set_ylabel("|Ist − Soll| [mm]")
    ax_err.set_title("Tracking-Fehler (rote Zahl = Fahrt zu Ziel Nr.)")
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
