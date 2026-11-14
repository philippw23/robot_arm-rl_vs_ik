# Phase 1: Vorwärtskinematik (FK)

**Ziel:** Eine Funktion `fk(q)`, die aus den 6 Gelenkwinkeln die Pose (Position + Orientierung)
des Endeffektors berechnet, **nur mit NumPy**, ohne MuJoCo zu fragen. MuJoCo dient nur noch als
Referenz für die Tests.

Du hast das in Übung 1 schon von Hand gemacht (Tabelle B), allerdings nur für q = 0. Jetzt kommt
dazu, dass sich jedes Gelenk um den Winkel qᵢ dreht.

**Dateien:**
- [`src/kinematics/fk.py`](../src/kinematics/fk.py): Code-Gerüst mit TODOs, das füllst du aus
- [`tests/test_fk.py`](../tests/test_fk.py): fertige Tests, die dein Ergebnis gegen MuJoCo prüfen

Tests ausführen (im Projektordner):
```powershell
.venv\Scripts\python -m pytest tests/test_fk.py -v
```
Am Anfang schlagen alle Tests fehl (`NotImplementedError`). Mit jeder Funktion, die du fertig hast,
werden mehr Tests grün.

---

## 1. Rotationsmatrizen

Eine Rotationsmatrix R (3×3) beschreibt die Orientierung eines Frames B relativ zu einem Frame A.

> **Die wichtigste Regel:** Die **Spalten** von R sind die x-, y- und z-Achse von B, ausgedrückt in A.

```
        ┌                    ┐
R_AB =  │  x_B    y_B    z_B │      (jede Spalte ein Einheitsvektor in A-Koordinaten)
        └                    ┘
```

Genau das hast du in Tabelle B gemacht. Für upper_arm_link (x → −z, y → −y, z → −x):

```
          x    y    z
R = [  [  0,   0,  -1 ],
       [  0,  -1,   0 ],
       [ -1,   0,   0 ] ]
```

**Eigenschaften** (gut zum Testen):
- Spalten sind Einheitsvektoren und stehen senkrecht aufeinander: **Rᵀ R = I**
- daraus folgt: **R⁻¹ = Rᵀ** (Invertieren = Transponieren, billig!)
- **det(R) = +1** (rechtshändig; −1 wäre eine Spiegelung)

**Was R mit einem Vektor macht:** Ist v ein Vektor in B-Koordinaten, dann ist `R_AB @ v` derselbe
Vektor in A-Koordinaten. Das ist genau deine Regel „`pos` entlang der Eltern-Achsen abtragen“:

```
R @ pos = pos_x · (Spalte x) + pos_y · (Spalte y) + pos_z · (Spalte z)
```

### Elementare Rotationen

Drehung um den Winkel θ um eine Koordinatenachse (c = cos θ, s = sin θ):

```
         ┌ 1  0   0 ┐          ┌  c  0  s ┐          ┌ c  -s  0 ┐
Rx(θ) =  │ 0  c  -s │  Ry(θ) = │  0  1  0 │  Rz(θ) = │ s   c  0 │
         └ 0  s   c ┘          └ -s  0  c ┘          └ 0   0  1 ┘
```

Probe mit deiner Drehtabelle: Ry(90°) hat die Spalten (0, 0, −1), (0, 1, 0), (1, 0, 0), also
neue x = alte −z, neue y = alte y, neue z = alte x. ✓

> 🤔 Warum steht bei Ry das Minus **unten links**, bei Rx und Rz aber **oben rechts**?
> (Tipp: zyklische Reihenfolge x → y → z → x.)

### Verkettung

Frame C relativ zu B, und B relativ zu A: **R_AC = R_AB · R_BC**. Die Reihenfolge ist wichtig,
Matrixmultiplikation ist nicht kommutativ. Lesen von links nach rechts = von außen (Welt) nach innen
(Endeffektor).

---

## 2. Quaternion → Rotationsmatrix

Für die Einheitsquaternion q = (w, x, y, z), vorher normieren:

```
     ┌ 1 − 2(y² + z²)    2(xy − wz)       2(xz + wy)     ┐
R =  │ 2(xy + wz)        1 − 2(x² + z²)   2(yz − wx)     │
     └ 2(xz − wy)        2(yz + wx)       1 − 2(x² + y²) ┘
```

Probe mit `1 0 1 0` → normiert (0.707, 0, 0.707, 0): w·y = 0.5, y² = 0.5, alles andere 0:

```
R = [[1 − 1,  0,  2·0.5 ],     [[ 0, 0, 1],
     [0,      1,  0     ],  =   [ 0, 1, 0],    = Ry(90°) ✓
     [−2·0.5, 0,  1 − 1 ]]      [-1, 0, 0]]
```

---

## 3. Drehung um eine beliebige Achse (Rodrigues-Formel)

Die Gelenke drehen um ihre `axis` (beim UR5e immer y oder z, aber allgemein beliebig). Für eine
Einheitsachse k = (kx, ky, kz) und Winkel θ:

```
R = I + sin θ · K + (1 − cos θ) · K²

          ┌  0   −kz   ky ┐
mit  K =  │  kz   0   −kx │     („Kreuzprodukt-Matrix“: K @ v = k × v)
          └ −ky   kx   0  ┘
```

Für k = (0, 1, 0) kommt genau Ry(θ) heraus. Das kannst du von Hand nachrechnen oder testen.

**Warum allgemein statt nur Ry/Rz?** Dann funktioniert dein Code für jeden Roboter, nicht nur den UR5e.
Und in Phase 2 brauchst du K (das Kreuzprodukt) sowieso wieder.

---

## 4. Homogene Transformationen: Position und Rotation in einer Matrix

Bisher brauchst du zwei Formeln, eine für die Position und eine für die Rotation:

```
p_kind = p_eltern + R_eltern @ pos
R_kind = R_eltern @ R_lokal
```

Packt man beides in eine 4×4-Matrix, wird daraus **eine** Multiplikation:

```
      ┌ R   p ┐       (R: 3×3, p: 3×1)
T  =  │       │
      └ 0   1 ┘       (letzte Zeile immer 0 0 0 1)

T_AC = T_AB · T_BC
```

> 🤔 Multipliziere zwei solche Blockmatrizen von Hand aus. Du solltest genau die beiden Formeln
> von oben erhalten.

**Punkt transformieren:** Hänge eine 1 an: `[p; 1]`. Dann ist `T_AB @ [p_B; 1] = [p_A; 1]`.

**Inverse** (brauchst du später): `T⁻¹ = [[Rᵀ, −Rᵀ p], [0, 1]]`

---

## 5. Die FK-Kette in MuJoCo

Jeder Body hat **zwei** Anteile:

1. **fester Versatz** aus der XML: `T_offset = [[R(quat), pos], [0, 1]]`
2. **Gelenkdrehung** um die lokale Achse: `T_joint(q) = [[Rodrigues(axis, q), 0], [0, 1]]`

und zwar **in dieser Reihenfolge**: erst zum Body-Ursprung verschieben und drehen, dann dort um das
Gelenk drehen. (Das Gelenk sitzt am Ursprung des Bodys, weil die `<joint>`-Elemente im UR5e kein
eigenes `pos` haben.)

```
T_welt_base      = T_offset(base)                                 (kein Gelenk)
T_welt_shoulder  = T_welt_base     · T_offset(shoulder)  · T_joint(axis₁, q₁)
T_welt_upperarm  = T_welt_shoulder · T_offset(upperarm)  · T_joint(axis₂, q₂)
   …
T_welt_wrist3    = T_welt_wrist2   · T_offset(wrist3)    · T_joint(axis₆, q₆)
T_welt_ee        = T_welt_wrist3   · T_offset(attachment_site)    (Site: kein Gelenk)
```

Jede Zeile entspricht einer Zeile deiner Tabelle A. Bei q = 0 ist jedes `T_joint` die
Einheitsmatrix, und du bekommst genau Tabelle B.

> 🤔 Was würde sich ändern, wenn man die Reihenfolge vertauscht, also `T_joint · T_offset`?
> Bei welchen Bodies macht das einen Unterschied, bei welchen nicht?

---

## 6. Übungen

Arbeite in [`src/kinematics/fk.py`](../src/kinematics/fk.py) und prüfe nach jedem Schritt mit pytest.

| # | Funktion | Test | Was du lernst |
|---|---|---|---|
| 1 | `rot_x`, `rot_y`, `rot_z` | `test_rot_*` | Elementare Rotationen, Rᵀ R = I, det = 1 |
| 2 | `quat_to_mat` | `test_quat_to_mat` | Quaternion-Formel, Vergleich mit `mju_quat2Mat` |
| 3 | `axis_angle_to_mat` | `test_axis_angle_*` | Rodrigues-Formel |
| 4 | `make_transform` | `test_make_transform` | Homogene 4×4-Matrix |
| 5 | `fk(q)` | `test_fk_zero`, `test_fk_home` | Die Kette, mit den Werten aus Tabelle A **fest im Code** |
| 6 | `fk(q)` | `test_fk_random_vs_mujoco` | 1000 zufällige Gelenkwinkel, Abweichung < 1e-9 |
| 7 | `fk_all(q)` | `test_fk_all_vs_mujoco` | Alle Zwischen-Frames zurückgeben (brauchst du für die Jacobi-Matrix in Phase 2) |

### Bonus-Übungen

**B1: FK direkt aus dem MjModel lesen.** Statt die Zahlen aus Tabelle A abzutippen, liest du sie aus
`m.body_pos`, `m.body_quat`, `m.body_parentid`, `m.jnt_axis`, `m.body_jntadr`. Dann funktioniert
deine FK für jedes Modell ohne Verzweigungen, zum Beispiel später auch für den Panda.

**B2: Arbeitsraum visualisieren.** Ziehe 5000 zufällige q, berechne mit deiner FK die
Endeffektor-Position und zeichne sie als 3D-Punktwolke (matplotlib). Wie groß ist die Reichweite?
Wo gibt es Lücken (z. B. direkt über der Basis)?

**B3: DH-Parameter.** Implementiere `fk_dh(q)` mit der offiziellen DH-Tabelle aus der
[ROADMAP](../ROADMAP.md#phase-1-forward-kinematics):
`T_i = Rz(θᵢ) · Tz(dᵢ) · Tx(aᵢ) · Rx(αᵢ)`. Die Ergebnisse stimmen **nicht direkt** mit MuJoCo
überein. Finde heraus, welche feste Transformation am Anfang (Basis) und am Ende (Werkzeug) fehlt,
und ob die Gelenk-Nullstellungen gleich sind. Das ist die schwierigste Übung dieser Phase.

---

## ✅ Checkpoint: Phase 1 ist geschafft, wenn

- [ ] alle Tests in `tests/test_fk.py` grün sind
- [ ] du erklären kannst, warum die Spalten von R die Achsen des Kind-Frames sind
- [ ] du `T_AB · T_BC` von Hand ausmultiplizieren kannst und weißt, was oben rechts herauskommt
- [ ] du erklären kannst, warum `T_offset` vor `T_joint` steht
- [ ] (Bonus) deine FK aus `MjModel` liest statt aus fest eingetippten Zahlen

**Lesetipp:** Lynch & Park, *Modern Robotics*, Kapitel 3 (Rotationen, homogene Transformationen)
und Kapitel 4 (Vorwärtskinematik). Frei als PDF auf der Website des Buchs, dazu gibt es kurze Videos.
