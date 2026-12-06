"""
Übung 2: Das UR5e-Modell per Code untersuchen.

Ausführen (aus dem Projektordner):
    .venv\\Scripts\\python src/scripts/explore_model.py

Fülle die Stellen mit TODO aus. Die erwarteten Werte stehen in den Kommentaren,
damit du dein Ergebnis prüfen kannst.
"""

from pathlib import Path

import numpy as np
import mujoco

np.set_printoptions(precision=4, suppress=True)

SCENE = str(Path(__file__).resolve().parents[2] / "assets/universal_robots_ur5e/scene.xml")

# --------------------------------------------------------------------------
# 1. Modell laden und Grundgrößen ausgeben
# --------------------------------------------------------------------------
m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)

print("=== 1. Modell ===")
# TODO: gib nq, nv, nu, nbody und den Zeitschritt aus
# Hinweis: m.nq, m.nv, m.nu, m.nbody, m.opt.timestep
# Erwartet: nq=6 nv=6 nu=6 nbody=8 timestep=0.002
# Frage: Warum ist nbody = 8 und nicht 7? (Welcher Body fehlt in deiner Tabelle?)
print(f"nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody} timestep={m.opt.timestep}")

# --------------------------------------------------------------------------
# 2. Alle Gelenke: Name, Achse (lokal), Bereich
# --------------------------------------------------------------------------
print("\n=== 2. Gelenke ===")
# TODO: Schleife über alle Gelenke (m.njnt)
# Hinweis: m.joint(i).name, m.jnt_axis[i], m.jnt_range[i]
# Vergleiche die Achsen mit Tabelle A (Spalte "Gelenkachse lokal").
# Vergleiche die Bereiche mit der XML: welches Gelenk ist auf ±π begrenzt?
for i in range(m.njnt):
    print(f"Joint-Name: {m.joint(i).name}")
    print(f"Joint-Axe: {m.jnt_axis[i]}")
    print(f"Joint-Range: {m.jnt_range[i]}")

# --------------------------------------------------------------------------
# 3. Alle Aktuatoren: Name, kp, kv, Kraftgrenze
# --------------------------------------------------------------------------
print("\n=== 3. Aktuatoren ===")
# TODO: Schleife über alle Aktuatoren (m.nu)
# Hinweis: m.actuator(i).name
#          kp = m.actuator_gainprm[i, 0]
#          kv = -m.actuator_biasprm[i, 2]   (warum das Minus? siehe Lektion 2.3)
#          m.actuator_forcerange[i]
# Erwartet: große Gelenke kp=2000 kv=400 ±150 Nm, Handgelenk kp=500 kv=100 ±28 Nm
for i in range(m.nu):
    kp = m.actuator_gainprm[i, 0]
    kv = -m.actuator_biasprm[i, 2]
    print(f"{m.actuator(i).name:15s} kp={kp}  kv={kv}  force={m.actuator_forcerange[i]}")

# --------------------------------------------------------------------------
# Hilfsfunktion: Pose des Endeffektors ausgeben
# --------------------------------------------------------------------------
def print_ee_pose(m, d, label):
    site = d.site("attachment_site")
    # Hinweis: d.site("attachment_site").xpos und .xmat (Form (9,) → reshape(3, 3))
    # Die Spalten der Rotationsmatrix sind die x-, y-, z-Achse des Endeffektors in Weltkoordinaten.
    print(f"{label} Position: {site.xpos}")
    print(f"{label} Rotationsmatrix:\n{site.xmat.reshape(3, 3)}")


# --------------------------------------------------------------------------
# 4. Home-Pose (Keyframe)
# --------------------------------------------------------------------------
print("\n=== 4. Home-Pose ===")
# TODO: auf den Keyframe "home" zurücksetzen
# Hinweis: mujoco.mj_resetDataKeyframe(m, d, key_id), key_id = m.key("home").id
key_id = m.key("home").id
mujoco.mj_resetDataKeyframe(m, d, key_id)
# TODO: die richtige Funktion aufrufen, damit die Weltpositionen aktuell sind
#       (welche? mj_step, mj_forward oder mj_kinematics? Probier auch aus, was ohne passiert.)
mujoco.mj_forward(m,d)
# TODO: qpos und Endeffektor-Pose ausgeben (print_ee_pose)
# Erwartet: Position ≈ (-0.134, 0.492, 0.488)
print_ee_pose(m, d, "attachment_site")


# --------------------------------------------------------------------------
# 5. Null-Pose (alle Gelenke = 0)
# --------------------------------------------------------------------------
print("\n=== 5. Null-Pose ===")
# TODO: alle Gelenkwinkel auf 0 setzen, neu berechnen, Endeffektor-Pose ausgeben
# Erwartet (aus deiner Tabelle B): Position (-0.817, -0.234, 0.063)
#                                  Achsen x→+x, y→+z, z→-y
d.qpos[:] = 0
mujoco.mj_forward(m,d)
print_ee_pose(m, d, "attachment_site")

# --------------------------------------------------------------------------
# 6. Bonus: Tabelle B komplett per Code
# --------------------------------------------------------------------------
print("\n=== 6. Bonus: alle Bodies bei q = 0 ===")
# TODO: Schleife über alle Bodies (m.nbody) und Name, d.xpos[i] und die
#       drei Spalten von d.xmat[i].reshape(3, 3) ausgeben.
#       Vergleiche Zeile für Zeile mit Tabelle B.
for i in range(m.nbody):
    name = m.body(i).name
    pos = d.xpos[i]                  # world position, shape (3,)
    R = d.xmat[i].reshape(3, 3)      # world orientation; columns = body's x, y, z axes
    print(f"{i} {name:15s} pos={pos}  x={R[:, 0]}  y={R[:, 1]}  z={R[:, 2]}")
