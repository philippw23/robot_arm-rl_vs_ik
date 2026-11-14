# Phase 3: Inverse Kinematik

**Ziel:** Gegeben eine Ziel-Pose T_goal (Position + Orientierung des Endeffektors), finde
Gelenkwinkel q mit `fk(q) = T_goal`.

Phase 3 hat zwei Teile:
- **Teil A, numerische IK (diese Lektion):** iterativ, mit deiner Jacobi-Matrix. Funktioniert für
  jeden Roboter.
- **Teil B, analytische IK (kommt danach):** geschlossene Formel speziell für UR-Arme, liefert
  alle 8 Lösungen auf einmal.

Wir machen A zuerst, weil es direkt auf Phase 2 aufbaut.

**Dateien:**
- [`src/kinematics/ik_numerical.py`](../src/kinematics/ik_numerical.py): Code-Gerüst mit TODOs
- [`tests/test_ik_numerical.py`](../tests/test_ik_numerical.py): fertige Tests

```powershell
python -m pytest tests/test_ik_numerical.py -v
```

---

## 1. Warum ist IK schwer?

FK ist eine **Funktion**: ein q → genau eine Pose. Einfach Matrizen multiplizieren.

IK ist die **Umkehrung**, und die ist unangenehm:

| Problem | Beispiel beim UR5e |
|---|---|
| **Mehrere Lösungen** | Dieselbe Pose mit Ellbogen oben/unten, Schulter links/rechts, Handgelenk gedreht: bis zu 8 |
| **Keine Lösung** | Ziel außerhalb der Reichweite (~0.85 m) |
| **Unendlich viele Lösungen** | In Singularitäten (z. B. q5 = 0: q4 und q6 drehen um dieselbe Achse) |
| **Nichtlinear** | sin/cos überall, man kann nicht einfach „nach q auflösen“ |

---

## 2. Die Grundidee: kleine Schritte mit J

Aus Phase 2 weißt du: Für kleine Schritte gilt

```
Δx ≈ J(q) · Δq
```

Die IK dreht das um: Ich weiß, **wohin** der Endeffektor soll (Fehler e = „Ziel minus jetzt“).
Welches Δq bringt mich dorthin?

```
Δq ≈ J⁻¹ · e
```

Weil das nur **näherungsweise** stimmt (J ändert sich, sobald sich q ändert), macht man das in
einer Schleife:

```
q = q0
wiederhole:
    e  = Fehler zwischen fk(q) und T_goal      (6-Vektor)
    wenn |e| < tol:  fertig ✓
    J  = jacobian(q)
    Δq = (irgendeine Umkehrung von J) · e      ← hier unterscheiden sich die Methoden
    q  = q + Δq
```

Das ist im Kern das **Newton-Verfahren**, nur in 6 Dimensionen. Nahe an der Lösung konvergiert
es sehr schnell (die Fehlerzahl der Stellen verdoppelt sich ungefähr pro Schritt).

---

## 3. Der Pose-Fehler e

e muss zu J passen: J liefert `[v; ω]` in **Weltkoordinaten**, also muss e auch
`[Positionsfehler; Rotationsfehler]` in Weltkoordinaten sein.

### Positionsfehler: einfach

```
e_pos = p_goal − p_current          (3-Vektor, in m)
```

### Rotationsfehler: die Achse-Winkel-Darstellung

Rotationen kann man nicht subtrahieren. Stattdessen fragt man: **Welche Rotation R_err bringt
mich von der aktuellen Orientierung zur Ziel-Orientierung?**

```
R_err · R_current = R_goal     →     R_err = R_goal · R_currentᵀ
```

(Beachte die Reihenfolge: R_err steht **links**, also ist es eine Drehung um eine Achse im
**Welt**-Frame. Das passt zu J_ω.)

R_err ist eine 3×3-Matrix, wir brauchen aber einen 3-Vektor. Jede Rotation ist eine Drehung um
eine Achse **k** um einen Winkel **θ** (Rodrigues aus Phase 1!). Der Vektor `θ·k` heißt
**Rotationsvektor** (axis-angle vector), und genau den nehmen wir:

```
e_rot = θ · k
```

Das ist die **Umkehrung von Rodrigues** (Fachbegriff: Logarithmus-Abbildung, `log(R)`).

#### Wie bekommt man θ und k aus R?

Aus der Rodrigues-Formel `R = I + sin θ·K + (1−cos θ)·K²` kann man zwei Dinge ablesen:

**1. Der Winkel aus der Spur** (Summe der Diagonale):

```
trace(R) = 1 + 2·cos θ      →      θ = arccos( (trace(R) − 1) / 2 )
```

**2. Die Achse aus dem schiefsymmetrischen Teil:** `K²` ist symmetrisch, `K` ist schiefsymmetrisch.
In `R − Rᵀ` fallen I und K² weg:

```
R − Rᵀ = 2·sin θ · K      →      k = vee(R − Rᵀ) / (2·sin θ)
```

`vee` hast du schon in `jacobian.py`!

#### Sonderfälle (wichtig!)

| Fall | Problem | Lösung |
|---|---|---|
| θ ≈ 0 | sin θ ≈ 0, Division durch 0 | Keine Rotation, gib `[0, 0, 0]` zurück |
| θ ≈ π | sin θ ≈ 0, und `R − Rᵀ ≈ 0` enthält keine Info über k | Achse aus `(R + I)/2 = k·kᵀ` holen (Bonus, siehe Übung 1) |

> **Tipp:** `(trace(R) − 1)/2` kann durch Rundungsfehler minimal über 1 liegen (z. B.
> 1.0000000000000002), und dann gibt `np.arccos` **nan**. Benutze `np.clip(..., -1, 1)`.

---

## 4. Drei Methoden, J umzukehren

J ist zwar 6×6, aber nicht immer invertierbar (Singularitäten!). Deshalb gibt es drei Varianten.
Jede behebt eine Schwäche der vorherigen.

### 4.1 Jacobi-Transponierte

```
Δq = α · Jᵀ · e
```

**Woher kommt das?** Wir wollen den Fehler `E(q) = ½ |e|²` minimieren. Der Gradient davon ist
(bis aufs Vorzeichen) genau `Jᵀ e`. Das ist also **Gradientenabstieg** mit Schrittweite α.

**Intuition:** Spalte i von J sagt, wohin Gelenk i den Endeffektor bewegt. `(Jᵀe)ᵢ = Jᵢ · e` ist
das Skalarprodukt: Wie sehr zeigt die Bewegung von Gelenk i in Richtung Ziel? Gelenke, die
„in die richtige Richtung schieben“, drehen sich stärker.

| + | − |
|---|---|
| Keine Inversion, immer definiert | Langsam, braucht oft Hunderte Iterationen |
| Stabil auch in Singularitäten | α muss man wählen (zu groß → Schwingen, zu klein → Schneckentempo) |

### 4.2 Pseudoinverse

```
Δq = J⁺ · e
```

J⁺ ist die **Moore-Penrose-Pseudoinverse**. Wenn J invertierbar ist, ist `J⁺ = J⁻¹`. Wenn nicht,
gibt J⁺ das Δq, das `|J Δq − e|` minimiert (und unter allen solchen das kleinste).

Mit der SVD `J = U Σ Vᵀ` (Phase 2!) sieht man, was passiert:

```
J⁺ = V · diag(1/σᵢ) · Uᵀ
```

> **Das Problem:** Nahe einer Singularität wird ein σᵢ winzig, und 1/σᵢ **riesig**. Ein kleiner
> Fehler in dieser Richtung erzeugt einen gigantischen Gelenksprung. Der Arm „flippt“.

| + | − |
|---|---|
| Sehr schnell (Newton: wenige Iterationen) | Explodiert nahe Singularitäten |

In NumPy: `np.linalg.pinv(J)`.

### 4.3 Damped Least Squares (DLS, Levenberg–Marquardt) ⭐

Idee: Wir wollen nicht nur den Fehler klein machen, sondern auch den **Schritt** klein halten:

```
minimiere   |J Δq − e|²  +  λ² |Δq|²
```

λ (Dämpfung) bestimmt, wie sehr große Schritte bestraft werden. Ableiten und = 0 setzen gibt:

```
Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e
```

**Warum hilft das?** In der SVD-Sicht wird aus `1/σ` jetzt:

```
σ / (σ² + λ²)
```

| σ | Pseudoinverse 1/σ | DLS σ/(σ²+λ²), λ = 0.05 |
|---|---|---|
| 1.0 | 1.0 | 0.998 (fast gleich) |
| 0.1 | 10 | 8.0 |
| 0.01 | 100 | 3.8 |
| 0.0001 | 10 000 | 0.04 (gedämpft!) |

Für große σ (gute Richtungen) ist DLS praktisch die Pseudoinverse. Für winzige σ (singuläre
Richtungen) geht der Faktor gegen 0 statt gegen ∞. Bei λ = 0 ist DLS genau die Pseudoinverse.

| + | − |
|---|---|
| Robust **und** schnell, der Standard in der Praxis | λ wählen: zu groß → langsam, zu klein → wie pinv |

> **NumPy-Tipp:** Statt `np.linalg.inv(A) @ e` lieber `np.linalg.solve(A, e)`. Das ist schneller
> und numerisch genauer, und das Ergebnis ist dasselbe.

---

## 5. Die Schleife robust machen

| Baustein | Warum |
|---|---|
| **Abbruch bei `|e| < tol`** | Sonst rechnet man ewig weiter |
| **`max_iter`** | Falls das Ziel unerreichbar ist, nicht endlos laufen. Dann `converged = False` zurückgeben |
| **Schrittweite begrenzen** (`max_step`) | Linearisierung gilt nur für **kleine** Δq. Ist `max(|Δq|) > max_step`, skaliere den ganzen Vektor herunter (Richtung bleibt gleich!) |
| **Fehlerverlauf speichern** | Für Plots und zum Debuggen |
| **q0 nicht verändern** | `q = np.array(q0, dtype=float)` macht eine Kopie (kennst du aus Phase 2) |

**Warm start:** Der Startwert q0 entscheidet, **welche** der bis zu 8 Lösungen man findet (die
„nächstgelegene“). Später, bei Trajektorien (Phase 4), startet man jeden Schritt mit der Lösung
des vorherigen, dann sind es nur 1–3 Iterationen.

**Einheiten:** e mischt Meter (Position) und Radiant (Orientierung). 1 rad ≈ 57° ist ein großer
Winkelfehler, 1 m ein riesiger Positionsfehler. Für den Anfang ist das ok. Später kann man mit
einer Gewichtsmatrix W gewichten (Bonus).

---

## 6. Übungen

Alle in [`src/kinematics/ik_numerical.py`](../src/kinematics/ik_numerical.py). Nach jeder Übung die
passenden Tests laufen lassen:

```powershell
python -m pytest tests/test_ik_numerical.py -v -k axis_angle
```

### Übung 1: `rot_to_axis_angle(R)`
Rotationsmatrix → Rotationsvektor θ·k (Abschnitt 3). Behandle θ ≈ 0.
**Test:** `-k axis_angle`. Der Test prüft u. a. `axis_angle_to_mat(k, θ)` → deine Funktion → θ·k.

*Bonus:* Behandle auch θ ≈ π (Test `test_axis_angle_near_pi`, wird übersprungen, bis du ihn
aktivierst). Hinweis: Bei θ = π ist `R = I + 2K²` und `K² = k kᵀ − I`, also `(R + I)/2 = k kᵀ`.
Welche Spalte davon nimmst du am besten?

### Übung 2: `pose_error(T_current, T_goal)`
6-Vektor `[e_pos; e_rot]` (Abschnitt 3). **Test:** `-k pose_error`

### Übung 3: Die drei Schrittfunktionen
`step_transpose(J, e, alpha)`, `step_pinv(J, e)`, `step_dls(J, e, lam)`, jeweils **eine Zeile**
(Abschnitt 4). **Test:** `-k step`

### Übung 4: `solve_ik(...)`
Die Schleife aus Abschnitt 2 mit den Bausteinen aus Abschnitt 5. Gibt `(q, converged, errors)`
zurück. **Test:** `-k solve`

### Übung 5: Methoden vergleichen (`src/scripts/ik_compare.py`, selbst schreiben)
Plotte mit matplotlib `errors` über die Iterationen für alle drei Methoden (logarithmische
y-Achse: `plt.semilogy`), in zwei Szenarien:
- **(a) Weit weg:** Start in `HOME`, Ziel `fk(q_goal)` mit z. B. `q_goal = HOME + [0.8, -0.5, 0.7, 0.4, -0.6, 0.9]`.
- **(b) Start in einer Singularität:** `q0 = HOME` aber mit `q0[4] = 1e-4` (Handgelenk fast
  gestreckt), Ziel `fk(HOME + [0.3, -0.2, 0.3, 0.2, -0.4, 0.3])`. Rufe `solve_ik` hier mit
  `max_step=np.inf` auf (also **ohne** Schrittbegrenzung).

Fragen zum Beantworten:
- Wie viele Iterationen braucht jede Methode in (a)?
- (b): Wie groß ist der **erste** Schritt `|Δq|` bei pinv und bei DLS? Und wie weit liegt das
  gefundene q von `q_goal` entfernt (`np.linalg.norm(q - q_goal)`)? Erreicht pinv trotzdem die Pose? Wie kann das sein?
- (b) nochmal mit `max_step=0.2`: Was ändert sich?
- Was passiert mit DLS, wenn du λ = 0.001, 0.05 und 0.5 probierst? Probier auch ein **Ziel**
  nahe der Singularität, z. B. `q_goal = [0.3, -1.2, 1.5, -1.0, 0.02, 0.5]`: Warum wird DLS hier
  mit großem λ so langsam?

### Übung 6: IK im Simulator
Bring den echten (simulierten) Arm mit deiner IK zu einem Ziel:
1. Berechne `q_sol` mit `solve_ik` für eine Ziel-Pose.
2. Lade die Szene, starte in `home`, setze `d.ctrl[:] = q_sol` und simuliere mit dem Viewer
   (README, „Option 2“).
3. Lies nach ein paar Sekunden `d.site_xpos` aus und vergleiche mit der Zielposition.

Frage: Warum ist der Fehler im Simulator größer als `tol`? (Tipp: Phase 0, wie arbeiten die
Aktuatoren, und was fehlt?)

### Bonus
- **B1, Adaptive Dämpfung:** λ abhängig von der Manipulierbarkeit w (Phase 2): groß nahe
  Singularitäten, ~0 weit weg. Z. B. `λ² = λ_max² · (1 − w/w0)²` für w < w0, sonst 0.
- **B2, Optimales α für die Transponierte** (Buss 2004): `α = (e · J Jᵀ e) / |J Jᵀ e|²`. Wie
  viel schneller wird es?
- **B3, Gewichtung:** Position in m und Orientierung in rad gewichten.
- **B4, Gelenkgrenzen:** Der Ellbogen (Gelenk 3) ist auf ±π begrenzt. Was tun, wenn die IK eine
  Lösung außerhalb liefert?

---

## 7. Checkpoint

- [ ] Alle Tests in `tests/test_ik_numerical.py` grün
- [ ] Du kannst erklären, warum die Pseudoinverse nahe Singularitäten explodiert und DLS nicht
- [ ] Plot aus Übung 5 gemacht, die drei Methoden im Vergleich verstanden
- [ ] Arm im Simulator per IK zu einem Ziel gefahren (Übung 6)

Danach: **Teil B, analytische IK** mit allen 8 Lösungen, und die numerische IK dagegen
prüfen.
