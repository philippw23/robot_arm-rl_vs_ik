# Phase 4: Ergebnisse und Erklärungen

Begleitdokument zu [`src/scripts/run_trajectory.py`](../src/scripts/run_trajectory.py) und der Lektion
[`phase4_trajectory.md`](phase4_trajectory.md). Hier steht, **was die Plots zeigen**, **warum
Gelenkraum und kartesisch verschieden sind**, und was bei den 19 Testzielen herauskommt.

```powershell
python src/scripts/run_trajectory.py                    # Rundfahrt durch alle 19 Ziele
python src/scripts/run_trajectory.py --viewer           # zusätzlich live im Viewer
python src/scripts/run_trajectory.py --goals 3          # nur Start → Ziel 0 → 1 → 2
python src/scripts/run_trajectory.py --goals 3 --viewer
```

---

## 1. Start, Ziele und die Rundfahrt

**Start:** die `home`-Pose, `START = [−π/2, −π/2, π/2, −π/2, −π/2, 0]`
→ Endeffektor bei **(−0.134, 0.492, 0.488) m**.

**Rundfahrt:** Der Arm fährt **nacheinander** alle Ziele an:

```
START → Ziel 0 → Ziel 1 → Ziel 2 → ... → Ziel 18
```

- Jedes Segment **beginnt dort, wo das vorherige aufgehört hat** (keine Rückkehr nach Home).
- Pro Segment: **2 s Fahrt** (`DURATION`) + **0.5 s Halt** am Ziel (`PAUSE`), nach dem letzten
  Ziel noch 1 s Ausschwingen (`SETTLE`). Gesamt: 19 × 2.5 s + 1 s = **48.5 s**.
- Die **Simulation läuft durchgehend**, ohne Zurücksetzen. Der Arm startet jedes Segment also
  mit dem Fehler, den er vom vorherigen Ziel "mitbringt".
- `plan_tour` hängt die Segmente zu **einer** langen Trajektorie (t, Q) zusammen. Beim
  kartesischen Plan startet jedes Segment mit den Gelenkwinkeln, mit denen das vorherige endete
  (Warm Start über die Segmentgrenze hinweg).

**19 Ziele:** einmal zufällig erzeugt (fester Seed) und fest ins Skript eingetragen (`GOALS`), damit
jeder Lauf dieselben Ziele benutzt. Erzeugung: `HOME + Zufall in [−0.8, 0.8] rad` pro Gelenk,
und ein Ziel wurde nur behalten, wenn

- der Endeffektor mindestens **15 cm über dem Boden** liegt,
- die Pose **nicht nahe einer Singularität** ist (Manipulierbarkeit w ≥ 0.02, siehe Phase 2),
- das Ziel mindestens **15 cm vom Start** entfernt ist,
- die **kartesische IK an allen Wegpunkten konvergiert**, ohne Gelenksprünge > 0.1 rad.

Für die Rundfahrt wurde zusätzlich geprüft, dass auch **jeder Übergang Ziel i → Ziel i+1**
funktioniert: IK konvergiert überall, Endeffektor bleibt ≥ 17 cm über dem Boden, Manipulierbarkeit
bleibt ≥ 0.023, und die kartesische Fahrt endet in genau denselben Gelenkwinkeln wie das Ziel.

Die letzte Spalte ist die Länge der **Fahrt zu diesem Ziel** (vom vorherigen Ziel aus, bei Ziel 0
vom Start aus).

| Nr. | Gelenkwinkel q [rad] | Endeffektor-Position [m] | Fahrt dorthin [m] |
|---:|---|---|---:|
| 0 | −1.38, −0.79, 1.12, −2.11, −1.39, −0.73 | (−0.299, 0.745, 0.262) | 0.377 |
| 1 | −2.31, −1.55, 1.52, −0.90, −1.36, 0.02 | (0.170, 0.417, 0.461) | 0.606 |
| 2 | −1.56, −0.98, 1.35, −1.41, −2.28, −0.18 | (−0.076, 0.649, 0.258) | 0.395 |
| 3 | −1.85, −2.13, 2.08, −1.76, −0.80, 0.14 | (−0.119, 0.325, 0.497) | 0.405 |
| 4 | −1.40, −1.35, 1.85, −2.13, −1.67, −0.42 | (−0.215, 0.514, 0.296) | 0.291 |
| 5 | −1.73, −2.22, 2.32, −2.03, −1.30, −0.32 | (−0.117, 0.283, 0.407) | 0.274 |
| 6 | −0.97, −1.31, 0.98, −1.02, −0.86, 0.65 | (−0.482, 0.350, 0.605) | 0.420 |
| 7 | −0.96, −1.34, 1.68, −1.77, −1.71, −0.42 | (−0.415, 0.383, 0.334) | 0.281 |
| 8 | −2.31, −0.97, 1.52, −1.49, −1.86, 0.40 | (0.325, 0.513, 0.172) | 0.769 |
| 9 | −1.69, −1.53, 2.17, −1.82, −1.43, 0.29 | (−0.101, 0.401, 0.224) | 0.444 |
| 10 | −1.80, −1.54, 2.00, −0.92, −2.13, 0.69 | (−0.003, 0.342, 0.287) | 0.130 |
| 11 | −2.35, −1.37, 2.04, −1.55, −1.21, −0.44 | (0.167, 0.410, 0.200) | 0.203 |
| 12 | −2.05, −1.79, 1.06, −1.82, −0.85, 0.12 | (−0.031, 0.374, 0.880) | 0.709 |
| 13 | −1.83, −1.94, 2.29, −1.66, −0.80, 0.02 | (−0.122, 0.335, 0.330) | 0.559 |
| 14 | −1.71, −0.89, 0.88, −1.68, −1.54, 0.72 | (−0.029, 0.782, 0.410) | 0.463 |
| 15 | −1.84, −1.73, 1.10, −2.29, −2.03, 0.66 | (0.009, 0.370, 0.891) | 0.635 |
| 16 | −1.03, −2.19, 1.74, −1.60, −1.42, 0.25 | (−0.252, 0.130, 0.638) | 0.436 |
| 17 | −2.27, −1.71, 1.99, −1.07, −1.20, −0.62 | (0.078, 0.357, 0.339) | 0.500 |
| 18 | −2.31, −1.43, 1.04, −1.29, −2.34, −0.30 | (0.309, 0.435, 0.672) | 0.413 |

In den Plots ist der Start ein **großer roter Punkt**, die Ziele sind **rote Kreuze mit ihrer
Nummer**. Im Viewer sind immer nur **zwei rote Kugeln** zu sehen: der Startpunkt und das Ziel
des **aktuellen** Segments. Sobald die Fahrt zum nächsten Ziel beginnt, springen sie weiter
(3 cm Radius, nur zum Anzeigen, ohne Masse und ohne Kollision).

---

## 2. Was zeigen die Plots?

Der Graph beantwortet zwei Fragen: **Welchen Weg** fährt der Greifer (links), und **wie genau**
folgt der simulierte Arm dem Plan (rechts)?

### Links: Endeffektor-Pfade (3D)

| Linie | Bedeutung |
|---|---|
| Blau durchgezogen | tatsächlich gefahrener Weg, **Gelenkraum** |
| Grün durchgezogen | tatsächlich gefahrener Weg, **kartesisch** |
| Gestrichelt (dünn) | der **Plan** `fk(Q[k])` der jeweiligen Strategie |

**Ablesen:**
1. **Grün besteht aus Geraden, Blau aus Bögen.** Zwischen zwei Zielen fährt Grün immer die
   direkte Linie, Blau holt teilweise weit aus. Beide treffen sich aber an jedem Ziel. Das ist
   der Checkpoint der Phase (Abschnitt 3).
2. **Plan und echter Weg liegen nicht genau aufeinander.** Wie stark sie abweichen, zeigt der
   rechte Plot.
3. Mit `--goals 3` sieht man das am besten: dann sind es nur drei Segmente.

### Rechts: Tracking-Fehler über die Zeit

Für jeden Zeitpunkt der Abstand zwischen **wo der Arm sein soll** (`fk(Q[k])`) und **wo er
wirklich ist** (`d.site_xpos`), in Millimetern. Die grauen gepunkteten Linien sind die
Segmentgrenzen, die rote Zahl darüber sagt, **zu welchem Ziel** ab dort gefahren wird.

Jedes Segment hat dieselbe Form, ein "Buckel" pro Fahrt:

```
Fehler
 60 mm │        ╭──╮              ← größter Fehler bei ~1.2 s nach Segmentbeginn
       │      ╱      ╲
       │    ╱          ╲
  4 mm │──╱              ╲____    ← Rest am Ziel, wird ins nächste Segment mitgenommen
       └──────────┬──────────┬─── t
     Segment-    1 s        2 s  2.5 s
     beginn               Fahrt   Pause
                          endet   endet → nächstes Segment
```

**Ablesen:**
1. **Der Fehler ist in der Mitte jeder Fahrt am größten**, wenn der Arm am schnellsten ist
   (Minimum-Jerk: höchste Geschwindigkeit bei τ = 0.5).
2. **Unterschiedlich hohe Buckel:** Lange Fahrten (z. B. zu Ziel 8, 12, 15) haben hohe Buckel,
   kurze (zu Ziel 10, 11) niedrige.
3. **In der Pause** geht der Fehler fast auf 0, aber nicht ganz: Es bleibt ein Rest durch die
   Schwerkraft. Mit diesem Rest **startet** das nächste Segment. Deshalb beginnen die Kurven
   nicht immer bei 0.
3. **Beide Strategien haben fast denselben Fehler.** Der Fehler hängt also nicht vom geplanten
   Weg ab, sondern davon, wie die Servos dem Sollwert folgen.
4. **Grün zittert, Blau nicht.** Der kartesische Plan hat `dt = 0.02 s`, die Simulation läuft mit
   0.002 s. Der Sollwert bleibt also 10 Schritte gleich und springt dann (eine "Treppe"), und der
   Arm reagiert auf jeden Sprung. Der Gelenkraum-Plan hat dasselbe `dt` wie die Simulation, also
   keine Treppe.

---

## 3. Warum ist der Gelenkraum-Weg anders als der kartesische?

Der Unterschied liegt darin, **was** gleichmäßig von Start nach Ziel interpoliert wird.

| Strategie | Was wird linear interpoliert? | Was ist dann *nicht* gerade? |
|---|---|---|
| **Gelenkraum** | die **Gelenkwinkel** q | der Weg des **Greifers** |
| **Kartesisch** | die **Greifer-Position** p | der Verlauf der **Gelenkwinkel** |

Beides gleichzeitig gerade geht nicht, weil zwischen beiden die FK steckt, und die ist
**nichtlinear** (sin, cos).

```python
# Gelenkraum: q ist linear in s, der Greifer ergibt sich über die FK
q = q_start + s · (q_goal − q_start)
p = fk(q)                 ← nichtlinear → Kurve

# Kartesisch: p ist linear in s, die Gelenke ergeben sich über die IK
p = p_start + s · (p_goal − p_start)
q = IK(p)                 ← nichtlinear → Gelenke bewegen sich ungleichmäßig
```

### Das einfachste Beispiel: nur Gelenk 1 dreht sich

Gelenk 1 dreht den ganzen Arm um die senkrechte Achse der Basis, um 90°:

```
            Ziel
             ●
          ·  ↑
       ·     ¦  kartesisch: gerade Linie
     ·       ¦
    ·        ¦
   ·         ¦
  Basis ─────●  Start
     Gelenkraum: Kreisbogen
```

- **Gelenkraum:** Der Winkel wächst gleichmäßig. Der Greifer bleibt im gleichen Abstand zur Basis
  und fährt einen **Kreisbogen**.
- **Kartesisch:** Der Greifer fährt die **Gerade**. Dafür muss der Arm unterwegs näher an die Basis
  (Ellbogen einknicken) und sich am Ende wieder strecken. Die Gelenke bewegen sich
  **ungleichmäßig**, auch solche, die am Start und am Ziel denselben Winkel haben.

**Mit dem eigenen Arm:** Dreh nur die Schulter gleichmäßig, dann fährt die Hand einen Bogen
(Gelenkraum). Wisch dagegen mit der Hand gerade über einen Tisch, dann müssen Schulter, Ellbogen
und Handgelenk fein abgestimmt zusammenarbeiten (kartesisch). Das Abstimmen übernimmt die IK an
jedem Wegpunkt.

### Was ist besser?

| | Gelenkraum | Kartesisch |
|---|---|---|
| Rechenaufwand | eine IK | IK an **jedem** Wegpunkt |
| Weg des Greifers | Kurve, schwer vorherzusagen | Gerade, vorhersagbar |
| Singularitäten unterwegs | unmöglich | möglich (Gelenke rasen, IK scheitert) |
| Gut für | freie Bewegungen im leeren Raum | Einstecken, Schweißen, um Hindernisse herum |

---

## 4. Ziel, Sollwert, Drehmoment: wer macht was?

Das **Ziel** bleibt fest. Was sich in jedem Schritt ändert, ist der **Sollwert**, das Ziel für
genau *jetzt*.

| Was | Wann | Wer berechnet es |
|---|---|---|
| Ziel `q_goal` | einmal | IK (bzw. hier fest vorgegeben) |
| Sollwerte `Q[k]` | alle auf einmal, **vor** der Simulation | der Trajektorien-Planer |
| Drehmomente τ | in jedem 2-ms-Schritt | der PD-Servo in MuJoCo: `τ = kp·(ctrl − q) − kv·q̇` |
| Bewegung `q(t)` | in jedem 2-ms-Schritt | MuJoCos Physik: `M(q)·q̈ + C(q,q̇)·q̇ + g(q) = τ` |

```
      Ziel (fest)
         ★
        ↗
  Q[k] ●         ← Sollwert wandert den Plan entlang ("Karotte an der Angel")
      ↗
     ◉           ← echter Arm, wird vom Servo zum Sollwert gezogen
```

**s** ist dabei der **Anteil des Weges** (0 = Start, 1 = Ziel). Die Zeit t wird erst normiert
(τ = t/T) und dann über das Minimum-Jerk-Profil in s umgerechnet: `s = min_jerk(t / T)`. Deshalb
fährt der Arm langsam an, ist in der Mitte am schnellsten und bremst sanft.

---

## 5. Ergebnisse der Rundfahrt

Pro Segment 2 s Fahrt + 0.5 s Halt, nach dem letzten Ziel 1 s Ausschwingen. "Am Ziel" ist der
Fehler am Ende der 0.5 s Pause, also direkt bevor die nächste Fahrt beginnt.

| | max. Fehler (Mittel) | max. Fehler (Bereich) | am Ziel (Mittel) | am Ziel (Bereich) |
|---|---:|---:|---:|---:|
| Gelenkraum, ohne Schwerkraftkomp. | 82.6 mm | 26.5 – 151.8 mm | 8.66 mm | 2.3 – 19.8 mm |
| Kartesisch, ohne Schwerkraftkomp. | 81.0 mm | 26.7 – 139.3 mm | 8.68 mm | 2.5 – 20.0 mm |
| Gelenkraum, **mit** Schwerkraftkomp. | 81.6 mm | | **1.08 mm** | |
| Kartesisch, **mit** Schwerkraftkomp. | 80.4 mm | | **1.08 mm** | |

Mit Schwerkraftkompensation ist der Fehler nach dem letzten Ziel (nach der vollen Sekunde
`SETTLE`) nur noch **0.006 mm**. Die 1.08 mm "am Ziel" zeigen: 0.5 s Pause reichen nicht ganz,
bis der Arm komplett zur Ruhe gekommen ist.

**Beobachtungen:**

1. **Der maximale Fehler wächst mit der Strecke.** Die längsten Fahrten (zu Ziel 8: 0.77 m, zu
   Ziel 12: 0.71 m) haben die größten Fehler (~140–150 mm). Die kürzeste Fahrt (zu Ziel 10:
   0.13 m) hat nur ~27 mm. Bei fester Dauer heißt längere Strecke höhere Geschwindigkeit, und der
   Servo hinkt umso mehr hinterher. Gegenüber der Version "immer ab Home" sind die Fahrten hier
   im Mittel länger, deshalb ist auch der mittlere max. Fehler größer (~81 statt ~60 mm).
2. **Der Fehler am Ziel hängt von der Pose ab, nicht vom Weg dorthin.** Am größten ist er bei
   den Zielen 0 und 14 (~20 mm), egal ob man von Home oder vom vorherigen Ziel kommt. Beide
   liegen weit vorne (y ≈ 0.75–0.78 m), der Arm ist also fast gestreckt. Dann hat die
   Schwerkraft den längsten Hebel, und der Servo muss am meisten Moment halten. Das geht nur mit
   einem größeren bleibenden Fehler (`kp · (ctrl − q) = Gewichtsmoment`).
3. **Die Schwerkraftkompensation entfernt den Fehler am Ziel fast komplett** (von 2–20 mm auf
   ~1 mm nach 0.5 s bzw. 0.006 mm nach 1 s), **aber nicht den Fehler während der Bewegung.** Der
   kommt von der Trägheit (`M·q̈`) und vom Dämpfungsterm `−kv·q̇`, die `qfrc_bias` nicht enthält.
4. **Beide Strategien sind gleich genau.** Der Unterschied zwischen ihnen ist der **Weg**, nicht
   die Genauigkeit.

### Wie könnte man den Fehler während der Bewegung entfernen?

Mit **Computed-Torque-Regelung**: Man berechnet vorab, welches Moment der Plan braucht
(Feedforward), und regelt nur noch den Rest mit PD nach:

```
τ = M(q)·q̈_des + C(q,q̇)·q̇_des + g(q)          ← Feedforward: was der Plan braucht
  + Kp·(q_des − q) + Kd·(q̇_des − q̇)              ← Feedback: Restfehler korrigieren
```

MuJoCo liefert die Bausteine (`mj_inverse`, `mj_fullM`, `d.qfrc_bias`). Die Schwerkraftkompensation
ist nur der `g(q)`-Teil davon. Deshalb hilft sie am Ende, aber nicht unterwegs.

---

## 6. Bezug zu Phase 7

Im Vergleich IK vs. RL kommen genau diese Fragen wieder: Welchen **Weg** wählt die RL-Policy
(eher gerade, eher gekrümmt, ganz anders)? Wie **genau** und wie **schnell** erreicht sie das Ziel?
Dieselbe Rundfahrt (Start + 19 Ziele) kann man dort wiederverwenden.
