# Phase 2: Jacobi-Matrix und Singularitäten

**Ziel:** Die Jacobi-Matrix J(q) berechnen, auf zwei unabhängige Arten, und damit die
Singularitäten des UR5e finden. J ist das Werkzeug, mit dem in Phase 3 jede numerische IK arbeitet.

**Dateien:**
- [`src/kinematics/jacobian.py`](../src/kinematics/jacobian.py): Code-Gerüst mit TODOs
- [`tests/test_jacobian.py`](../tests/test_jacobian.py): fertige Tests gegen MuJoCos `mj_jacSite`

```powershell
.venv\Scripts\python -m pytest tests/test_jacobian.py -v
```

---

## 1. Die Idee: FK für kleine Bewegungen

Die FK sagt: **Wo** ist der Endeffektor bei den Gelenkwinkeln q?
Die Jacobi-Matrix sagt: **Wie bewegt** sich der Endeffektor, wenn sich die Gelenke ein kleines Stück drehen?

```
ẋ = J(q) · q̇            bzw. für kleine Schritte:   Δx ≈ J(q) · Δq
```

- q̇ (6×1): Gelenkgeschwindigkeiten [rad/s]
- ẋ (6×1): Geschwindigkeit des Endeffektors, aufgeteilt in
  - **v** (3×1): lineare Geschwindigkeit [m/s] (wie schnell bewegt sich der Punkt?)
  - **ω** (3×1): Winkelgeschwindigkeit [rad/s] (wie schnell dreht sich der Frame, um welche Achse?)

```
┌ v ┐   ┌ J_v ┐                 J_v: 3×6  (Position)
│   │ = │     │ · q̇             J_ω: 3×6  (Orientierung)
└ ω ┘   └ J_ω ┘
```

> **Wichtigste Einsicht:** **Spalte i von J** ist die Bewegung des Endeffektors, wenn **nur
> Gelenk i** sich mit 1 rad/s dreht und alle anderen stillstehen.

J hängt von q ab: In jeder Stellung zeigen die Gelenkachsen woanders hin, also bewegt eine
Gelenkdrehung den Endeffektor auch in eine andere Richtung.

**Warum braucht die IK das?** Die IK fragt umgekehrt: Der Endeffektor soll sich um Δx bewegen,
welches Δq brauche ich dafür? Antwort: Δq ≈ J⁻¹ · Δx. Das ist der Kern von Phase 3.

---

## 2. Weg A: Numerisch (finite Differenzen)

Man „wackelt“ an jedem Gelenk einzeln und schaut, was mit dem Endeffektor passiert. Das braucht
nur deine `fk(q)`.

**Positionsteil:** zentrale Differenz mit kleinem h (z. B. 1e-6):

```
Spalte i von J_v  ≈  ( p(q + h·eᵢ) − p(q − h·eᵢ) ) / (2h)
```

eᵢ ist der Einheitsvektor, der nur an Stelle i eine 1 hat.

**Orientierungsteil:** etwas trickreicher, weil man Rotationsmatrizen nicht einfach subtrahiert.
Man berechnet die **relative Drehung** zwischen den beiden Stellungen:

```
ΔR = R(q + h·eᵢ) · R(q − h·eᵢ)ᵀ
```

Für kleine Winkel gilt ΔR ≈ I + skew(ω · 2h). Den Vektor holt man mit der Umkehrung von `skew`
(„vee“) aus dem schiefsymmetrischen Anteil heraus:

```
S = (ΔR − ΔRᵀ) / 2                      (schiefsymmetrischer Anteil)
vee(S) = (S[2,1], S[0,2], S[1,0])       (die Umkehrung von skew)
Spalte i von J_ω  ≈  vee(S) / (2h)
```

> 🤔 Warum die **zentrale** Differenz (q + h und q − h) und nicht die einfachere
> Vorwärtsdifferenz (q + h und q)? Probier beide aus und vergleiche den Fehler gegenüber MuJoCo.

**Vorteil:** funktioniert für jede FK, ohne nachzudenken. **Nachteil:** 12 FK-Aufrufe pro J,
und nur näherungsweise genau (Rundungsfehler vs. Abbruchfehler bei der Wahl von h).

---

## 3. Weg B: Geometrisch (exakt)

Ein Drehgelenk i hat in der Welt eine **Achse zᵢ** (Einheitsvektor) durch einen **Punkt pᵢ**.
Dreht es sich mit Winkelgeschwindigkeit q̇ᵢ, dann:

- **dreht sich alles dahinter** (auch der Endeffektor) mit ω = zᵢ · q̇ᵢ
- bewegt sich ein Punkt p_ee wie auf einem Kreis um die Achse: v = (zᵢ × (p_ee − pᵢ)) · q̇ᵢ

```
              ┌ zᵢ × (p_ee − pᵢ) ┐      ← lineare Geschwindigkeit
Spalte i  =   │                  │
              └        zᵢ        ┘      ← Winkelgeschwindigkeit
```

```
        zᵢ (Drehachse)
        ↑
        │      v = zᵢ × r   (senkrecht zur Achse UND zu r)
        │    ↗
        │   ● p_ee
        │  /
        │ /  r = p_ee − pᵢ
        │/
        ● pᵢ
```

> 🤔 Warum hängt v nur vom Anteil von r **senkrecht** zur Achse ab? (Tipp: Kreuzprodukt von
> parallelen Vektoren.) Was heißt das für einen Endeffektor, der genau auf einer Gelenkachse liegt?

### Woher bekommst du zᵢ und pᵢ?

Aus deinem `fk_all(q)`. Für den Body von Gelenk i mit Weltpose T = [R, p]:
- **pᵢ = p**: Das Gelenk sitzt im Ursprung seines Bodys (kein `pos` am `<joint>`).
- **zᵢ = R @ axis_lokal**: die lokale Achse aus `UR5E_CHAIN`, in Weltkoordinaten gedreht.
  (Das ist genau die Spalte „Gelenkachse in Welt“ aus deiner Tabelle B.)

Achtung: `fk_all` liefert 7 Frames (base … wrist_3), aber nur 6 haben ein Gelenk. Gelenk 1 gehört
zu shoulder_link (Frame 1), Gelenk 6 zu wrist_3_link (Frame 6). base (Frame 0) hat keins.

> 🤔 Für den Frame des Gelenks: Ist es egal, ob du T **vor** oder **nach** `T_joint` nimmst?
> (Tipp: Ändert eine Drehung um die Achse die Achse selbst? Und den Ursprung?)

---

## 4. Singularitäten

Eine Stellung heißt **singulär**, wenn J **Rang < 6** hat. Dann gibt es Richtungen, in die sich der
Endeffektor **gar nicht** bewegen kann, egal wie schnell die Gelenke drehen. Und in der Nähe davon
braucht man für kleine Bewegungen riesige Gelenkgeschwindigkeiten. Für die IK ist das gefährlich:
J⁻¹ „explodiert“.

### Werkzeuge

**Singulärwertzerlegung (SVD):** `U, sigma, Vt = np.linalg.svd(J)`
- `sigma` (6 Werte, absteigend): wie stark J in den 6 Hauptrichtungen „verstärkt“
- kleinster Singulärwert σ_min → 0: singulär
- Konditionszahl σ_max / σ_min → ∞: schlecht konditioniert

**Manipulierbarkeit (Yoshikawa):**
```
w = √det(J · Jᵀ)  =  σ₁ · σ₂ · … · σ₆
```
w = 0 in einer Singularität, groß = „beweglich in alle Richtungen“.

### Die drei Singularitäten des UR5e

| Name | Bedingung (MuJoCo-Nullstellung) | Anschaulich |
|---|---|---|
| **Handgelenk** | q₅ = 0 (bzw. ±π) | Achsen von Gelenk 4 und 6 liegen auf einer Linie, beide machen dasselbe |
| **Ellbogen** | q₃ = 0 (bzw. ±π) | Arm ganz gestreckt (oder ganz gefaltet), Rand des Arbeitsraums |
| **Schulter** | Handgelenkszentrum liegt auf der Achse von Gelenk 1 | Gelenk 1 dreht dann nur, statt zu verschieben |

Bei q = 0 (deine Tabelle B!) sind übrigens **zwei** davon gleichzeitig aktiv: Der Arm ist gestreckt
(q₃ = 0) und die Achsen von wrist_1 und wrist_3 sind beide −y (q₅ = 0).

---

## 5. Übungen

| # | Funktion | Test | Was du lernst |
|---|---|---|---|
| 1 | `vee` | `test_vee` | Umkehrung von `skew` |
| 2 | `jacobian_numerical(q)` | `test_numerical_vs_mujoco` | Finite Differenzen, auch für die Rotation |
| 3 | `joint_frames(q)` | `test_joint_frames` | Gelenkachsen und -positionen in der Welt aus `fk_all` |
| 4 | `jacobian_geometric(q)` | `test_geometric_vs_mujoco`, `test_geometric_vs_numerical` | Die exakte Formel |
| 5 | `manipulability(J)` | `test_manipulability_*` | Singularitäten erkennen |

### Übung 6: Singularitäten sichtbar machen (eigenes Skript)

Schreibe `src/scripts/singularity_sweep.py`:
1. Starte bei home. Variiere **nur q₅** von −π bis π (z. B. 400 Werte), berechne jeweils w und σ_min.
2. Das Gleiche für **q₃**.
3. Plotte beides mit matplotlib (x-Achse: Winkel, y-Achse: w).

Wo fällt w auf 0? Passt das zur Tabelle oben?

### Übung 7 (Bonus): Was bedeutet eine Singularität konkret?

Nimm eine singuläre Stellung (z. B. home mit q₅ = 0). Die **letzte Zeile von Uᵀ** aus der SVD (bzw.
die letzte Spalte von U) ist die Richtung, in die sich der Endeffektor **nicht** bewegen kann.
Welche Richtung ist es? Kannst du das am Roboter im Viewer nachvollziehen?

---

## ✅ Checkpoint: Phase 2 ist geschafft, wenn

- [ ] alle Tests in `tests/test_jacobian.py` grün sind
- [ ] du erklären kannst, was Spalte i von J physikalisch bedeutet
- [ ] du die Formel zᵢ × (p_ee − pᵢ) anschaulich begründen kannst
- [ ] du die drei Singularitäten des UR5e benennen und im Plot aus Übung 6 zeigen kannst
- [ ] du erklären kannst, warum Singularitäten für die IK ein Problem sind

**Lesetipp:** Lynch & Park, *Modern Robotics*, Kapitel 5 (Velocity Kinematics and Statics).
