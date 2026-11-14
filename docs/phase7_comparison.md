# Phase 7: IK und RL im fairen Vergleich

**Ziel:** Beide Ansätze auf **denselben Zielen**, mit **derselben Schnittstelle** und
**denselben Kennzahlen** gegeneinander antreten lassen, auch unter Störungen. Am Ende kannst du
begründet sagen, wann man IK nimmt und wann RL, und zwar mit Zahlen, nicht mit Bauchgefühl.

**Dateien:**
- [`src/compare/benchmark.py`](../src/compare/benchmark.py): Benchmark mit TODOs (Übungen 1–4)
- [`tests/test_benchmark.py`](../tests/test_benchmark.py): fertige Tests
- `src/compare/results/`: Tabelle als CSV und Plots (wird beim Ausführen erzeugt)

```powershell
python -m pytest tests/test_benchmark.py -v
python -m compare.benchmark runs/sac_seed0/best_model.zip
```

---

## 1. Was heißt "fair"?

Ein Vergleich ist nur so viel wert wie seine Regeln. Vier Regeln, und warum sie wichtig sind:

| Regel | Umsetzung im Benchmark | Was sonst schiefgeht |
|---|---|---|
| **Gleiche Ziele** | Seeds 20 000 … 20 199 für alle Policies | Eine Policy hat zufällig leichtere Ziele |
| **Gleiche Schnittstelle** | Beide geben *delta joint targets* aus, 50 Hz, `max_delta` gleich | IK dürfte z. B. direkt `qpos` setzen und "teleportieren" |
| **Gleiche Information** | Beide sehen nur die Beobachtung `obs` | Die IK kennt die Lösung schon (siehe unten) |
| **Ungesehene Ziele** | Seeds, die im Training nie vorkamen | Der Agent hat die Ziele auswendig gelernt |

### Orakel vs. IK

Die `ik_policy` aus Phase 5 und 6 **schummelt**: Sie liest `env.goal_q`, also die Gelenkwinkel,
aus denen das Ziel per FK erzeugt wurde. Sie muss gar keine IK lösen. Im Benchmark heißt sie
deshalb ehrlich **Orakel** und ist die *obere Schranke*: besser geht es mit dieser Schnittstelle
kaum.

Die faire **IK-Policy** bekommt nur die Zielposition aus `obs` und muss die Gelenkwinkel selbst
ausrechnen, mit deinem Solver aus Phase 3. Sie darf auch nicht `env.data.qpos` lesen, sondern
nur `obs[0:6]`. Sonst würde sie in der Bedingung `noise` am Sensorrauschen vorbeischauen.

> Der Test `test_ik_policy_does_not_cheat` setzt `env.goal_q` nach dem Reset auf `nan`. Liest
> deine Policy es trotzdem, werden die Aktionen `nan` und der Test schlägt fehl.

---

## 2. IK nur für die Position

### Das Problem

`solve_ik` aus Phase 3 löst die **ganze Pose**: 3 Positions- und 3 Orientierungs-Bedingungen
für 6 Gelenke. Das Env gibt aber nur eine **Position** vor. Welche Orientierung soll man
verlangen? Jede Wahl wäre willkürlich, und eine schlechte Wahl macht ein erreichbares Ziel
unerreichbar.

Die saubere Lösung: Orientierung einfach weglassen.

```
e   = p_goal − p(q)                 3 Werte  (statt 6)
J_v = J(q)[:3, :]                   3 × 6    (nur der lineare Teil)
Δq  = J_vᵀ (J_v J_vᵀ + λ² I₃)⁻¹ e     6 Werte
```

### Redundanz: 6 Gelenke, 3 Bedingungen

Jetzt hat der Arm **3 Freiheitsgrade zu viel**. Es gibt nicht 8 Lösungen wie bei der vollen
Pose, sondern unendlich viele (eine 3-dimensionale Lösungsmenge). Welche findet DLS?

Für kleines λ ist `J_vᵀ (J_v J_vᵀ)⁻¹` die **Pseudoinverse** von J_v. Sie liefert unter allen
Δq, die den Fehler beheben, das **kürzeste**. Deshalb landet die IK bei einer Lösung, die
nah am Startpunkt q0 liegt: Der Arm bewegt sich so wenig wie möglich. Das ist genau, was
man will, und der Grund, warum der Start aus `obs[0:6]` (die aktuelle Pose) kommt.

> `I₃`, nicht `I₆`: J_v J_vᵀ ist 3 × 3. Mit der falschen Größe bekommst du sofort einen
> Shape-Fehler, das ist also leicht zu finden.

### Open-loop

Die IK-Policy rechnet **einmal** am Anfang der Episode und fährt dann stur auf `q_goal` zu. Sie
schaut während der Fahrt nicht mehr hin, ob der Endeffektor wirklich ankommt. Das nennt man
*open-loop*. SAC dagegen ist *closed-loop*: Es sieht in jedem Schritt `goal − ee` und
korrigiert. Behalte das für Abschnitt 3 im Kopf.

---

## 3. Die Bedingungen

| Bedingung | Was sich ändert | Welche Frage sie beantwortet |
|---|---|---|
| `nominal` | nichts, wie im Training | Wer ist unter Idealbedingungen besser? |
| `hold` | Episode endet **nicht** bei Erfolg, läuft immer 4 s | Wie **genau** ist jede Policy, und bleibt sie am Ziel stehen? |
| `noise` | Gaußsches Rauschen σ = 5 mm / 5 mrad auf jeder Beobachtung | Was passiert mit ungenauen Sensoren? |
| `no_gravcomp` | Schwerkraftkompensation aus | Was passiert, wenn das Modell nicht stimmt? |
| `far` | Ziele aus `goal_range = 1.2` statt 0.8 | Was passiert außerhalb des Trainingsbereichs? |

### Warum `hold` so wichtig ist

Das Env beendet die Episode, **sobald** der Abstand unter 1 cm fällt. Der End-Abstand ist also
bei allen Policies knapp unter 10 mm, egal wie genau sie eigentlich sein könnten. Der Wert
misst dann nur die Schwelle, nicht die Policy. Mit `hold` läuft die Episode weiter, und erst
dann sieht man, wo jede Policy wirklich **stehen bleibt**.

> Allgemeine Lektion: Prüfe bei jeder Kennzahl, ob sie etwas über die Methode aussagt oder
> über die Messvorschrift. Ein Agent, der mit Abbruch bei Erfolg trainiert wurde, hat nie
> gelernt, was *nach* dem Erfolg zu tun ist.

### Sensorrauschen

`add_obs_noise` addiert auf jeden der 21 Einträge unabhängig N(0, σ²). Damit die Policies
vergleichbar bleiben, bekommt jede Policy beim selben Ziel **dasselbe** Rauschen (der
Generator wird mit dem Episoden-Seed erzeugt).

**Vorher überlegen:** Die IK-Policy liest das Ziel genau einmal, verrauscht. Wie groß ist der
Fehler im Ziel dann im Mittel, bei σ = 5 mm pro Achse? (Tipp: Länge eines 3D-Vektors mit drei
unabhängigen N(0, σ²)-Komponenten, ungefähr σ·√3.) Was heißt das bei einer Schwelle von 10 mm?
Und SAC sieht in jedem Schritt eine neue verrauschte Messung: Hilft ihm das oder schadet es?

---

## 4. Die Kennzahlen

| Kennzahl | Formel | Was sie zeigt |
|---|---|---|
| Erfolg | End-Abstand < 1 cm | Zuverlässigkeit |
| End-Abstand | Median und 90 %-Perzentil | Genauigkeit; p90 zeigt die schlechten Fälle |
| `time_to_goal` | erster Index mit `dist < 1 cm`, mal `dt` | Schnelligkeit |
| `ee_path` | Σ ‖ee[k+1] − ee[k]‖ | Wie weit fährt der Endeffektor? |
| `straightness` | ‖ee[T] − ee[0]‖ / `ee_path` | 1 = gerade Linie, kleiner = Umweg |
| `joint_path` | Σₖ Σᵢ \|q[k+1]ᵢ − q[k]ᵢ\| | Wie viel bewegen sich die Gelenke? (Verschleiß, Energie) |
| `peak_qvel` | max \|q̇\| | Sicherheit, Motorgrenzen |
| `jerk_rms` | √mean((Δ²q̇ / dt²)²) | Ruhe der Bewegung. Ruck belastet Getriebe und Bauteile |
| Rechenzeit | Mittel und Maximum pro Schritt | Echtzeitfähig? |

### Ruck mit endlichen Differenzen

Der Ruck (*jerk*) ist die dritte Ableitung der Position, also die zweite der Geschwindigkeit:

```
jerk[k] ≈ (q̇[k+2] − 2·q̇[k+1] + q̇[k]) / dt²       = np.diff(qvel, n=2, axis=0) / dt²
```

Bei konstanter Geschwindigkeit ist er 0, und genau das prüft ein Test. Erinnerst du dich an
das Minimum-Jerk-Profil aus Phase 4? Das war genau dafür gedacht.

### Rechenzeit: Mittel und Maximum

Die IK rechnet einmal viel (im Reset), dann fast nichts. SAC rechnet in jedem Schritt gleich viel
(ein Durchlauf durchs Netz). Das Mittel allein versteckt den teuren ersten Schritt. Für einen
Echtzeitregler mit festem Takt (hier 20 ms) zählt aber das **Maximum**: Ein einziger zu langer
Schritt verpasst den Takt. Deshalb zeigt die Tabelle beides, und `benchmark.py` setzt PyTorch auf
einen Thread, damit SAC nicht mehr Kerne bekommt als die IK.

### Statistik

- **Median statt Mittelwert** für den Abstand: Ein einziger Ausreißer (Arm hängt fest, 300 mm)
  verschiebt den Mittelwert stark, den Median nicht.
- **Zeit nur über Erfolge**: Bei Misserfolg gibt es keine Ankunftszeit (`nan`), deshalb
  `np.nanmean`.
- **Gepaarter Vergleich**: Weil beide Policies dieselben Ziele bekommen, kannst du pro Ziel
  vergleichen ("bei wie vielen Zielen ist SAC schneller?"). Das ist aussagekräftiger als zwei
  Mittelwerte. Die CSV-Datei enthält dafür jede Episode einzeln.
- **Ein Seed ist eine Anekdote.** Gib mehrere SAC-Modelle an, dann bekommt jedes eine eigene Zeile.

---

## 5. Übungen

### Übung 1: `solve_ik_position`
Implementiere die Positions-IK (Abschnitt 2). Nimm `solve_ik` als Vorlage.
```powershell
python -m pytest tests/test_benchmark.py -v -k ik_position
```

### Übung 2: `IKPolicy`
`reset` und `act`, je eine bis zwei Zeilen.
```powershell
python -m pytest tests/test_benchmark.py -v -k ik_policy
```

### Übung 3: `add_obs_noise`
```powershell
python -m pytest tests/test_benchmark.py -v -k noise
```

### Übung 4: `compute_metrics`
Die Tests bauen künstliche Trajektorien, bei denen das Ergebnis bekannt ist (gerade Linie,
Umweg 3-4-5, konstante Geschwindigkeit).
```powershell
python -m pytest tests/test_benchmark.py -v -k metrics
```

### Übung 5: Vorhersagen, dann messen
**Bevor** du den Benchmark startest, schreib für jede Bedingung auf, wer gewinnt und warum.
Dann:
```powershell
python -m compare.benchmark runs/sac_seed0/best_model.zip
```
Die Tabelle steht im Terminal, die Plots in `src/compare/results/`. Mit `--n 50` geht es schneller,
mit `--conditions nominal hold` nur ein Teil.

Zur Kontrolle, ob deine Implementierung stimmt (Referenzlauf, `nominal`, 200 Ziele):

| Policy | Erfolg | Zeit | Gelenkweg | Ruck |
|---|---|---|---|---|
| Orakel | 100 % | 0.84 s | 2.41 rad | ≈ 80 |
| IK | 100 % | 0.82 s | 1.43 rad | ≈ 70 |

(SAC hängt von deinem Training ab.)

### Übung 6: Fragen
Beantworte schriftlich, mit Zahlen aus deinem Lauf:
1. **Gelenkweg:** Warum bewegt die IK die Gelenke viel weniger als das Orakel, obwohl beide
   dasselbe Ziel erreichen? (Abschnitt 2, Redundanz)
2. **Geschwindigkeit:** Ist SAC schneller als die IK? Wie kann das sein, wenn beide dieselbe
   Höchständerung `max_delta` pro Schritt haben? (Tipp: Der Servo ist ein P-Regler. Was passiert,
   wenn man den Sollwert *über* das Ziel hinaus schiebt? Schau dir `ctrl` und `qpos` im Viewer
   an.) Was kostet das bei Ruck und Genauigkeit?
3. **`hold`:** Wie genau ist jede Policy wirklich? Bleibt SAC am Ziel stehen? Warum (nicht)?
   Was müsste man am Training ändern, damit SAC das lernt?
4. **`noise`:** Wer verliert mehr Erfolgsquote, und warum? Passt das zu deiner Rechnung aus
   Abschnitt 3?
5. **`no_gravcomp`:** Warum leiden Orakel und IK, obwohl die Kinematik stimmt? Warum leidet
   SAC weniger? (Phase 5, Frage 3 aus `env_baselines.py`)
6. **`far`:** Wer bricht ein? Warum ist das für die IK kein Problem, für SAC schon?
7. **Rechenzeit:** Was ist bei IK teuer, was bei SAC? Wären beide mit 50 Hz echtzeitfähig?
   Mit 1 kHz?
8. **Fazit:** Wann würdest du in einem echten Projekt IK nehmen, wann RL? Was hat dich
   überrascht?

### Bonus
- **B1, Closed-loop IK:** Löse die IK nicht nur einmal, sondern in jedem Schritt neu (oder alle
  N Schritte), mit dem aktuellen `obs`. Wie ändert sich das Ergebnis bei `noise` und
  `no_gravcomp`? Was kostet es an Rechenzeit? (Tipp: Warmstart vom letzten `q_goal`.)
- **B2, Mehrere Seeds:** Benchmark mit allen drei SAC-Modellen. Wie stark streuen sie
  pro Bedingung?
- **B3, Gepaarter Vergleich:** Lies `src/compare/results/benchmark.csv` ein und zähle pro Bedingung,
  bei wie vielen Zielen SAC schneller ankommt als die IK.
- **B4, Singularitäten:** Neue Bedingung mit Zielen nahe q5 = 0 (Handgelenk-Singularität).
  Dafür eine Unterklasse von `UR5eReachEnv` mit eigenem `_sample_goal` schreiben. Wer hat
  dort Probleme, und warum ist es bei reiner Positions-IK weniger schlimm als bei der vollen
  Pose?
- **B5, Stoß:** Neue Bedingung, bei der in der Mitte der Episode für 0.1 s eine Kraft auf den
  Endeffektor wirkt (`data.xfrc_applied`). Wer erholt sich? (Open-loop vs. closed-loop!)
- **B6, Residual RL:** Ein Agent, der eine *Korrektur* auf die IK-Aktion lernt. Bekommt man
  die Genauigkeit der IK und die Robustheit von SAC?

---

## 6. Checkpoint

- [ ] Alle Tests in `tests/test_benchmark.py` grün
- [ ] Benchmark gelaufen, Tabelle und Plots für alle 5 Bedingungen
- [ ] Vorhersagen aus Übung 5 mit den Messungen verglichen
- [ ] Fragen aus Übung 6 beantwortet, mit Zahlen
- [ ] Ergebnis aufgeschrieben in `docs/phase7_results.md` (wie `phase4_results.md`): Tabelle,
      die zwei Plots, und dein Fazit in wenigen Sätzen

**Lesestoff:** Henderson et al., *Deep Reinforcement Learning that Matters* (2018), über Seeds,
Streuung und faire Vergleiche; Agarwal et al., *Deep RL at the Edge of the Statistical
Precipice* (2021), über Konfidenzintervalle statt Mittelwerten; Johannink et al., *Residual
Reinforcement Learning for Robot Control* (2019).
