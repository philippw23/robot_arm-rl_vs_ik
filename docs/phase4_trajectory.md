# Phase 4: Trajektorien vom Start zum Ziel

**Ziel:** Die IK sagt dir nur, **wo** der Arm am Ende stehen soll (q_goal). Jetzt geht es darum,
**wie** er dorthin kommt: auf welchem Weg und mit welchem Tempo.

**Dateien:**
- [`src/planning/trajectory.py`](../src/planning/trajectory.py): Code-Gerüst mit TODOs (Übungen 1–4)
- [`tests/test_trajectory.py`](../tests/test_trajectory.py): fertige Tests
- [`src/scripts/run_trajectory.py`](../src/scripts/run_trajectory.py): Simulation + Plots (Übungen 5–6)

```powershell
python -m pytest tests/test_trajectory.py -v
```

---

## 1. Warum nicht einfach `d.ctrl = q_goal`?

Probier es gedanklich (oder im Viewer mit den Control-Slidern): Springt der Sollwert sofort auf
q_goal, dann

- erzeugen die PD-Servos sofort ihre **maximale Kraft** (großer Fehler `ctrl − q`),
- reißt der Arm ruckartig los und **schwingt** am Ziel nach,
- ist der **Weg** des Endeffektors völlig unkontrolliert: Er könnte durch einen Tisch fahren.

Eine **Trajektorie** gibt stattdessen für **jeden Zeitpunkt** einen Sollwert vor, der sich
sanft ändert.

---

## 2. Pfad und Timing trennen

Ein schöner Trick: Man zerlegt die Trajektorie in zwei unabhängige Teile.

```
q(t) = Pfad( s(t) )

Pfad(s):  WO bin ich, wenn ich den Anteil s ∈ [0, 1] des Weges gegangen bin?
s(t):     WIE WEIT bin ich zur Zeit t?   (das Timing-Profil)
```

Für eine Gerade im Gelenkraum ist der Pfad einfach:

```
Pfad(s) = q_start + s · (q_goal − q_start)        s = 0 → Start,  s = 1 → Ziel
```

Jetzt muss man nur noch entscheiden, **wie s von 0 nach 1 wächst**.

---

## 3. Timing-Profile: wie s von 0 nach 1 wächst

Wir normieren die Zeit: τ = t / T (T = Dauer), also τ ∈ [0, 1].

| Profil | s(τ) | Geschwindigkeit am Start/Ende | Beschleunigung am Start/Ende |
|---|---|---|---|
| Linear | τ | **springt** von 0 auf 1/T → unendliche Beschleunigung | ∞ |
| Kubisch | 3τ² − 2τ³ | 0 ✓ | **springt** → Ruck |
| **Quintisch (Minimum Jerk)** ⭐ | 10τ³ − 15τ⁴ + 6τ⁵ | 0 ✓ | 0 ✓ |

**Jerk** (Ruck) ist die Ableitung der Beschleunigung. Ein Sprung in der Beschleunigung fühlt sich
an wie ein Schlag und regt Schwingungen an. Das quintische Profil minimiert den Ruck über die
ganze Bewegung. Menschliche Armbewegungen folgen übrigens ziemlich genau diesem Profil (Flash &
Hogan, 1985).

### Woher kommen die Zahlen 10, −15, 6?

Ein Polynom 5. Grades hat 6 Koeffizienten: `s(τ) = a₀ + a₁τ + a₂τ² + a₃τ³ + a₄τ⁴ + a₅τ⁵`.
Wir haben genau 6 Bedingungen:

```
s(0) = 0     s'(0) = 0     s''(0) = 0        (in Ruhe am Start)
s(1) = 1     s'(1) = 0     s''(1) = 0        (in Ruhe am Ziel)
```

Die drei Bedingungen bei τ = 0 ergeben sofort a₀ = a₁ = a₂ = 0. Die drei bei τ = 1 sind ein
lineares Gleichungssystem für a₃, a₄, a₅, mit der Lösung 10, −15, 6.
*(Rechne es nach, wenn du magst: 3 Gleichungen, 3 Unbekannte.)*

### Geschwindigkeit

Kettenregel: `ds/dt = ds/dτ · dτ/dt = s'(τ) / T`. Die höchste Geschwindigkeit ist in der Mitte:
`s'(0.5) = 1.875`. Also ist die maximale Gelenkgeschwindigkeit:

```
q̇_max = 1.875 · |q_goal − q_start| / T
```

Damit kann man T so wählen, dass ein Geschwindigkeitslimit eingehalten wird (Bonus B1).

---

## 4. Strategie A: Gelenkraum (joint space)

```
1. q_goal = IK(T_goal)                      (einmal)
2. q(t)   = q_start + s(t/T) · (q_goal − q_start)
```

| + | − |
|---|---|
| Billig: nur **eine** IK | Endeffektor fährt einen **gekrümmten** Weg |
| Alle Gelenke starten und stoppen gleichzeitig | Weg im Raum schwer vorherzusagen (Kollisionen!) |
| Keine Singularitäten unterwegs möglich | |

**Warum ist der Weg gekrümmt?** Die FK ist nichtlinear (sin/cos). Eine Gerade in q wird durch
die FK auf eine Kurve im Raum abgebildet. Beispiel: Dreht sich nur Gelenk 1, fährt der
Endeffektor einen **Kreisbogen** um die Basis, keine Gerade.

---

## 5. Strategie B: Kartesisch (Cartesian space)

Hier plant man direkt den Weg des **Endeffektors**:

```
für jeden Zeitpunkt t:
    s   = s(t/T)
    T_s = Zwischen-Pose zwischen T_start und T_goal beim Anteil s
    q   = IK(T_s, Startwert = q vom vorherigen Zeitpunkt)      ← Warm Start
```

### Position interpolieren: einfach

```
p(s) = p_start + s · (p_goal − p_start)          → eine Gerade
```

### Orientierung interpolieren: der knifflige Teil

**Was NICHT geht:**
- **Matrizen elementweise mischen** (`(1−s)·R0 + s·R1`): Das Ergebnis ist im Allgemeinen keine
  Rotationsmatrix mehr (Spalten nicht mehr senkrecht/normiert).
- **Euler-Winkel linear mischen:** Ergibt seltsame Umwege und hat Probleme an Singularitäten
  (Gimbal Lock).

**Was geht: der Rotationsvektor, den du schon hast!** Aus Phase 3 kennst du:

```
R_err = R1 · R0ᵀ          (die Drehung, die R0 nach R1 bringt)
r     = θ · k              (= rot_to_axis_angle(R_err))
```

Für den Anteil s drehst du nur um **den Anteil s des Winkels**, um **dieselbe Achse**:

```
R(s) = Rot(k, s·θ) · R0
```

- s = 0: Rot(k, 0) = I → R(0) = R0 ✓
- s = 1: Rot(k, θ) = R_err → R(1) = R_err · R0 = R1 ✓
- dazwischen: Drehung mit **konstanter Winkelgeschwindigkeit um eine feste Achse**, also der
  kürzeste Weg zwischen den Orientierungen.

> Das ist genau dasselbe wie **slerp** (spherical linear interpolation), das man oft mit
> Quaternionen sieht: `slerp(q0, q1, s) = sin((1−s)Ω)/sin Ω · q0 + sin(sΩ)/sin Ω · q1`.
> Nur geschrieben mit Rotationsmatrizen statt Quaternionen (Bonus B2).

Alle Bausteine hast du schon: `rot_to_axis_angle` (Phase 3) und `axis_angle_to_mat` (Phase 1).

### Warum Warm Start?

Die IK findet die Lösung, die dem **Startwert am nächsten** liegt. Startet man jeden Wegpunkt mit
der Lösung des vorherigen:
- ist man schon fast am Ziel → **1–3 Iterationen** statt 10+,
- bleibt man auf **derselben** der 8 Lösungen (kein plötzliches Umklappen von Ellbogen oder
  Handgelenk mitten in der Bewegung).

| + | − |
|---|---|
| Endeffektor fährt eine **Gerade** (vorhersagbar, wichtig für z. B. Schweißen, Einführen) | Teuer: IK an **jedem** Wegpunkt |
| | Die Gerade kann durch eine **Singularität** oder aus dem Arbeitsraum führen → Gelenke rasen oder IK scheitert |

---

## 6. Ausführen in MuJoCo

Die Aktuatoren des UR5e sind **Positions-Servos** (Phase 0):

```
τ = kp · (ctrl − q) − kv · q̇
```

Du gibst also in jedem Simulationsschritt den aktuellen Sollwert `q(t)` an `d.ctrl`. Zwei
Effekte wirst du sehen:

**1. Nachlaufen während der Bewegung.** Kraft entsteht nur, wenn `ctrl − q ≠ 0`. Damit der
Arm sich bewegt, muss er also **hinter dem Sollwert her** sein. Außerdem bremst der Term
`−kv·q̇` jede Bewegung. → Tracking-Fehler von mehreren Zentimetern während der Fahrt.

**2. Absacken am Ende.** Im Stillstand muss der Servo die **Schwerkraft** halten. Das geht nur
mit einem bleibenden Fehler: `kp · (ctrl − q) = Gewichtskraft`. → Ein paar Millimeter zu tief.

### Schwerkraftkompensation (Übung 6)

MuJoCo berechnet in jedem Schritt `d.qfrc_bias`: die Gelenkmomente durch **Schwerkraft +
Coriolis/Zentrifugalkräfte**. Diese Kräfte "ziehen" am Arm. Gibt man genau dasselbe Moment
**zusätzlich** auf die Gelenke (`d.qfrc_applied`), heben sie sich auf: Der Servo muss nur noch
die Bewegung regeln, nicht mehr das Gewicht tragen.

```python
d.qfrc_applied[:] = d.qfrc_bias       # vor mj_step
```

> Auf einem echten Roboter macht der Hersteller-Controller genau das, mit einem Modell der
> Massen. Im Simulator ist das Modell perfekt, deshalb funktioniert es hier fast ideal.

---

## 7. Übungen

### Übung 1: `min_jerk(tau)` und `min_jerk_dot(tau)`
Abschnitt 3. Leite `min_jerk_dot` selbst ab. **Beide** sollen mit Zahlen und mit Arrays
funktionieren (das tun sie automatisch, wenn du nur NumPy-Operationen benutzt).
**Test:** `-k min_jerk`

### Übung 2: `time_grid` und `joint_trajectory`
`Q` hat die Form (N, 6): eine Zeile pro Zeitpunkt. **Test:** `-k "time_grid or joint"`

> **Broadcasting-Tipp:** `s` hat Form (N,), `q_goal − q_start` hat Form (6,). Was ergibt
> `s[:, None] * (q_goal − q_start)`? Probier es mit kleinen Arrays aus, das ist der
> NumPy-Trick dieser Phase. (Alternative: `np.outer`.)

### Übung 3: `interpolate_rotation` und `interpolate_pose`
Abschnitt 5. **Test:** `-k "rotation or pose"`

### Übung 4: `cartesian_trajectory`
Abschnitt 5, mit Warm Start. **Test:** `-k cartesian`. Danach laufen alle Tests:
```powershell
python -m pytest tests/test_trajectory.py -v
python src/planning/trajectory.py      # Demo: vergleiche die Positionen beider Strategien
```

### Übung 5: Im Simulator abfahren ([`src/scripts/run_trajectory.py`](../src/scripts/run_trajectory.py))
TODOs 1, 2, 4, 5, 6 ausfüllen. Starten mit:
```powershell
python src/scripts/run_trajectory.py            # nur Plots
python src/scripts/run_trajectory.py --viewer   # zusätzlich live zusehen
```
Beantworte die Fragen 1–3 am Ende des Skripts.

### Übung 6: Schwerkraftkompensation
TODO 3, dann `GRAVITY_COMPENSATION = True`. Fragen 4–5.

### Bonus
- **B1, Geschwindigkeitslimit:** Der UR5e darf seine Gelenke mit max. ~π rad/s drehen. Schreibe
  `min_duration(q_start, q_goal, qdot_max)`, das das kleinste T mit `q̇_max ≤ qdot_max` liefert
  (Formel in Abschnitt 3).
- **B2, Quaternion-slerp:** Implementiere slerp mit Quaternionen (`mujoco.mju_mat2Quat` zum
  Umwandeln) und prüfe, dass es dieselben Rotationen wie `interpolate_rotation` liefert. Achtung:
  q und −q sind dieselbe Rotation. Wann muss man eines davon umdrehen?
- **B3, Zielkugel im Viewer:** Phase 0, Übung 5 (`scene_reach.xml` mit Mocap-Ziel). Setze
  die Zielkugel auf die Zielposition, dann siehst du im Viewer, wohin der Arm fährt.
- **B4, Kartesische Fahrt durch eine Singularität:** Finde Start und Ziel, deren Verbindungsgerade
  nahe an q5 = 0 vorbeiführt. Was passiert mit den Gelenkgeschwindigkeiten?

---

## 8. Checkpoint

- [ ] Alle Tests in `tests/test_trajectory.py` grün
- [ ] 3D-Plot: beide Pfade für denselben Start und dasselbe Ziel. Du kannst erklären, warum der
      eine gerade und der andere gekrümmt ist
- [ ] Du kannst erklären, warum der simulierte Arm hinterherläuft und am Ende leicht durchhängt,
      und was die Schwerkraftkompensation daran ändert

Danach: **Phase 5, die Gymnasium-Umgebung**, in der die RL-Policy später genau dieselbe
Aufgabe lösen soll.
