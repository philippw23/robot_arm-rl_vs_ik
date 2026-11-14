# Phase 6: Der RL-Agent (SAC)

**Ziel:** Einen Agenten trainieren, der die Reaching-Aufgabe aus Phase 5 lernt, ohne Kinematik,
ohne IK, nur durch Ausprobieren. Danach verstehst du, was in jedem Teil von SAC passiert.

**Dateien:**
- [`src/rl/train.py`](../src/rl/train.py): Trainingsskript mit TODOs (Übung 2)
- [`src/rl/evaluate.py`](../src/rl/evaluate.py): Auswertung und Viewer mit TODOs (Übung 3)
- Ergebnisse landen in `runs/` (TensorBoard-Logs und gespeicherte Modelle, nicht in Git)

---

## 1. Die Grundbegriffe

### Return: was der Agent maximiert

Der Agent bekommt in jedem Schritt eine Belohnung rₜ. Er soll aber nicht nur die **nächste**
Belohnung maximieren, sondern die Summe aller zukünftigen:

```
Gₜ = rₜ + γ·rₜ₊₁ + γ²·rₜ₊₂ + γ³·rₜ₊₃ + ...        γ ∈ [0, 1), z. B. 0.99
```

γ (gamma, *discount factor*) macht weit entfernte Belohnungen weniger wichtig. Bei γ = 0.99
zählt eine Belohnung in 100 Schritten (2 s) nur noch etwa 37 %. Ohne γ wäre die Summe bei langen
Episoden unendlich groß, und der Agent hätte keinen Grund, sich zu beeilen.

### Value-Funktionen: wie gut ist ein Zustand?

| Funktion | Frage | Bedeutung |
|---|---|---|
| V(s) | Wie viel Return erwarte ich ab Zustand s? | "Wie gut ist es, hier zu sein?" |
| **Q(s, a)** | Wie viel Return erwarte ich, wenn ich in s die Aktion a mache (und danach meiner Policy folge)? | "Wie gut ist diese Aktion hier?" |

Kennt man Q, ist die beste Aktion einfach die mit dem größten Q-Wert. Das Problem: Q ist
unbekannt und muss gelernt werden.

### Die Bellman-Gleichung: Q aus sich selbst lernen

Der Return besteht aus der jetzigen Belohnung plus dem (abgezinsten) Return ab dem nächsten
Zustand. Für Q heißt das:

```
Q(s, a) = r + γ · Q(s', a')         a' = was die Policy in s' tun würde
```

Das ist der Kern fast aller RL-Algorithmen: Man **schätzt** Q mit einem neuronalen Netz und
trainiert es so, dass beide Seiten der Gleichung übereinstimmen. Die rechte Seite heißt
**Target**. Am Ende einer Episode (`terminated`) gibt es kein s' mehr, dann ist das Target nur r.
Genau deshalb ist der Unterschied zu `truncated` aus Phase 5 so wichtig.

### Policy: was der Agent tut

Die Policy π(a | s) ist ein zweites neuronales Netz. Sie bekommt die Beobachtung und gibt eine
Aktion aus. Das Training soll sie so verändern, dass sie Aktionen mit hohem Q wählt.

---

## 2. Actor-Critic: zwei Netze, zwei Aufgaben

```
                 Beobachtung s
                 ┌─────┴─────┐
                 ▼           ▼
           ┌──────────┐  ┌──────────┐
           │  Actor   │  │  Critic  │
           │  π(a|s)  │  │  Q(s,a)  │
           └──────────┘  └──────────┘
                 │             ▲
                 └── Aktion a ─┘
```

- **Critic** (Q-Netz): lernt mit der Bellman-Gleichung, wie gut Aktionen sind.
- **Actor** (Policy-Netz): lernt, Aktionen zu wählen, die der Critic gut findet.

Beide verbessern sich gegenseitig: Ein besserer Critic gibt dem Actor bessere Hinweise, ein
besserer Actor erzeugt bessere Erfahrungen für den Critic.

---

## 3. SAC (Soft Actor-Critic)

SAC (Haarnoja et al., 2018) ist der Standard für kontinuierliche Aktionen wie Gelenkbewegungen.
Er besteht aus vier Ideen.

### 3.1 Replay Buffer: aus alter Erfahrung lernen (off-policy)

Jeder Schritt (s, a, r, s', terminated) wird in einem großen Speicher abgelegt (Standard: 1 Mio.
Einträge). Trainiert wird mit **zufälligen Stichproben** daraus, nicht nur mit dem letzten Schritt.

- **Dateneffizient:** Jede Erfahrung wird viele Male wiederverwendet.
- **Stabil:** Aufeinanderfolgende Schritte sind sich sehr ähnlich. Zufällige Stichproben
  brechen diese Korrelation auf.

"Off-policy" heißt: Der Agent kann aus Daten lernen, die eine **ältere** Version seiner Policy
gesammelt hat. PPO (die Alternative) kann das nicht und braucht deshalb viel mehr Simulationsschritte.

### 3.2 Maximum Entropy: neugierig bleiben

SAC maximiert nicht nur den Return, sondern auch die **Entropie** der Policy, also wie
"zufällig" sie handelt:

```
Ziel = Σ [ rₜ + α · H(π(·|sₜ)) ]          H = Entropie, α = Temperatur
```

- Die Policy gibt keine feste Aktion aus, sondern eine **Verteilung** (Mittelwert und Streuung
  einer Normalverteilung, danach `tanh` → [-1, 1]). Gehandelt wird mit einer **Stichprobe** daraus.
- Ein Bonus für Zufälligkeit sorgt dafür, dass der Agent **weiter ausprobiert** und nicht bei der
  ersten halbwegs guten Lösung hängen bleibt.
- **α** regelt das Verhältnis: großes α = viel Ausprobieren, kleines α = mehr Ausnutzen.
  SAC passt α **automatisch** an, sodass die Entropie bei einem Zielwert bleibt.

Bei der Auswertung nimmt man den **Mittelwert** der Verteilung statt einer Stichprobe
(`deterministic=True`), dann handelt der Agent ohne Zufall.

### 3.3 Zwei Critics (Twin Q): nicht zu optimistisch sein

Q-Netze **überschätzen** systematisch: Der Actor sucht gezielt Aktionen mit hohem Q, und das
sind oft genau die, bei denen das Netz sich verschätzt hat. SAC trainiert deshalb **zwei**
unabhängige Q-Netze und nimmt für das Target immer das **kleinere**:

```
Target = r + γ · ( min(Q₁(s', a'), Q₂(s', a'))  −  α · log π(a'|s') )
                   └── vorsichtige Schätzung ──┘   └ Entropie-Bonus ┘
```

### 3.4 Target-Netze: ein ruhiges Ziel

Das Target enthält selbst Q. Würde man mit demselben Netz rechnen, das man gerade trainiert,
würde sich das Ziel bei jedem Schritt mitbewegen ("Hund jagt eigenen Schwanz"). SAC benutzt
deshalb **Kopien** der Q-Netze für das Target, die nur langsam nachgezogen werden:

```
θ_target ← τ · θ + (1 − τ) · θ_target          τ = 0.005 (jeden Schritt 0.5 %)
```

### Die drei Verlustfunktionen

| Netz | Loss | Bedeutung |
|---|---|---|
| Critics Q₁, Q₂ | `(Q(s,a) − Target)²` | Bellman-Gleichung erfüllen |
| Actor π | `α · log π(a|s) − min(Q₁, Q₂)(s, a)`, mit a ~ π | Aktionen mit hohem Q wählen, aber zufällig bleiben |
| Temperatur α | `−α · (log π(a|s) + H_ziel)` | Entropie beim Zielwert halten |

### Ein Trainingsschritt

```
1. Aktion aus der Policy ziehen, im Env ausführen, (s, a, r, s', done) in den Buffer
2. Stichprobe von 256 Übergängen aus dem Buffer ziehen
3. Critics updaten   (Target mit den Target-Netzen)
4. Actor updaten     (mit den Critics)
5. α updaten
6. Target-Netze ein Stück nachziehen
```

---

## 4. Die wichtigsten Hyperparameter

| Parameter (SB3) | Standard | Bedeutung |
|---|---|---|
| `learning_rate` | 3e-4 | Schrittweite der Netz-Updates |
| `buffer_size` | 1 000 000 | Größe des Replay Buffers |
| `learning_starts` | 100 | So viele Schritte erst nur sammeln (zufällig), dann trainieren |
| `batch_size` | 256 | Stichprobengröße pro Update |
| `gamma` | 0.99 | Discount-Faktor γ |
| `tau` | 0.005 | Wie schnell die Target-Netze nachziehen |
| `ent_coef` | `"auto"` | α automatisch anpassen |
| `policy_kwargs=dict(net_arch=[256, 256])` | [256, 256] | Netzgröße: 2 Schichten mit 256 Neuronen |

Fang mit den Standardwerten an. `learning_starts` auf ein paar Tausend zu setzen hilft oft,
damit der Buffer am Anfang vielfältige Daten hat.

---

## 5. Was man beim Training beobachtet

Stable-Baselines3 schreibt Logs für **TensorBoard**:

```powershell
tensorboard --logdir runs
```

Dann im Browser http://localhost:6006 öffnen.

| Kurve | Was sie zeigt | Erwartung |
|---|---|---|
| `eval/success_rate` | Anteil erreichter Ziele (Auswertung ohne Zufall) | steigt Richtung 1 |
| `eval/mean_reward` | Return pro Episode | steigt Richtung des IK-Werts (~4) |
| `eval/mean_ep_length` | Schritte pro Episode | sinkt (früherer Erfolg) |
| `rollout/ep_rew_mean` | Return beim Training (mit Zufall) | steigt, etwas unter `eval` |
| `train/ent_coef` | Temperatur α | sinkt, wenn der Agent sicherer wird |
| `train/critic_loss`, `train/actor_loss` | Verluste | **nicht** wie beim Supervised Learning interpretieren: Sie müssen nicht sinken, weil sich die Targets ständig ändern |

### Mehrere Seeds

RL ist **stark vom Zufall abhängig**: Derselbe Algorithmus kann mit einem anderen Seed deutlich
besser oder schlechter lernen. Eine einzige Trainingskurve sagt wenig. Trainiere mindestens
**3 Seeds** und zeige Mittelwert ± Streuung.

### Was dich erwartet (Referenzlauf, SAC mit Standardwerten, `learning_starts=5000`)

| Schritte | Erfolg | End-Abstand | Schritte/Episode |
|---:|---:|---:|---:|
| 20 000 | 2 % | 357 mm | 197 |
| 100 000 | 18 % | 41 mm | 172 |
| 160 000 | 44 % | 30 mm | 136 |
| 200 000 | 66 % | 15 mm | 91 |
| 240 000 | 88 % | 11 mm | 53 |
| 300 000 | **96 %** | 9 mm | **38** |

- **Erst lernt er grob, dann genau.** Nach ~100 000 Schritten kommt er bis auf ein paar cm heran,
  die letzten Millimeter bis unter 1 cm brauchen noch einmal so lange.
- **Die Kurve schwankt.** Zwischendurch fällt die Erfolgsquote auch wieder. Das ist normal, und
  der Grund, warum `EvalCallback` das **beste** Modell speichert, nicht nur das letzte.
- **Am Ende ist er schneller als die IK-Policy** (38 statt 41 Schritte), weil er alle Gelenke
  gleichzeitig mit voller Geschwindigkeit bewegt, statt sie gleichmäßig zum Ziel zu schieben.
- **Dauer:** ~100 Schritte/s auf der CPU, also 300 000 Schritte ≈ 50 min. Der Engpass sind die
  Netz-Updates (ein Update pro Schritt), nicht die Simulation (~10 000 Schritte/s). Drei Seeds
  laufen parallel in ~75 min (drei Terminals, `--threads 4` ist der Standard).

### Lehrreich: zusätzliche Belohnung kann schaden

Im selben Test lief eine Variante mit einer **zusätzlichen Belohnung** nahe am Ziel,
`+ exp(−distance / 1 cm)`, also bis zu +1 pro Schritt, wenn der Greifer fast am Ziel ist. Die Idee:
ein klareres Signal für die letzten Millimeter. Ergebnis nach 300 000 Schritten: nur **40 %**
Erfolg (statt 96 %), und Episoden von 142 Schritten.

Warum? Bei Erfolg **endet** die Episode (`terminated`). Mit dem Zusatzterm bekommt der Agent aber
für jeden Schritt **knapp neben** dem Ziel fast +1. Bei 1.5 cm Abstand kassiert er das 100 Schritte
lang, deutlich mehr als der einmalige Erfolgsbonus. Der Agent hat gelernt, **in der Nähe zu
schweben, statt zu treffen**. Ein klassisches Beispiel für Reward Hacking: Er optimiert genau
das, was belohnt wird, nicht das, was gemeint war.

(Eine dritte Variante mit normalisierten Beobachtungen, `VecNormalize`, kam auf 84 %, also auch
kein Gewinn gegenüber den Standardwerten.)

---

## 6. Übungen

### Übung 1: Theorie
Beantworte (schriftlich, als Kommentar oder Notiz):
1. Warum braucht SAC einen Replay Buffer, und warum darf er das (off-policy)?
2. Warum zwei Critics, und warum nimmt man das **Minimum**?
3. Was passiert mit dem Target bei `terminated = True`? Was ginge schief, wenn man bei
   `truncated` genauso rechnen würde?
4. Wozu dient α, und warum wird es mit der Zeit kleiner?

### Übung 2: Training ([`src/rl/train.py`](../src/rl/train.py))
TODOs ausfüllen, dann:
```powershell
python src/rl/train.py --seed 0      # 300 000 Schritte, ca. 50 min
tensorboard --logdir runs        # in einem zweiten Terminal
```

Zum Testen, ob alles läuft, zuerst kurz: `python src/rl/train.py --seed 0 --steps 20000` (~3 min).

### Übung 3: Auswertung ([`src/rl/evaluate.py`](../src/rl/evaluate.py))
TODOs ausfüllen, dann:
```powershell
python src/rl/evaluate.py runs/sac_seed0/best_model.zip
python src/rl/evaluate.py runs/sac_seed0/best_model.zip --viewer
```
Vergleiche mit der IK-Policy aus Phase 5 (Erfolg 100 %, 41 Schritte, Return 4.0).

### Übung 4: Mehrere Seeds
Trainiere Seed 1 und 2 und vergleiche die Kurven in TensorBoard. Wie stark streuen sie?
Am schnellsten in drei Terminals gleichzeitig:
```powershell
python src/rl/train.py --seed 0
python src/rl/train.py --seed 1
python src/rl/train.py --seed 2
```

### Bonus
- **B1, Ablationen:** Was passiert ohne `qvel` in der Beobachtung? Ohne `goal − ee`? Ohne
  Erfolgsbonus? Mit `gravity_compensation=False`? Ändere **eine** Sache und vergleiche.
  (Zur Belohnung siehe "Lehrreich: zusätzliche Belohnung kann schaden" in Abschnitt 5.)
- **B2, PPO:** Trainiere `PPO` statt `SAC` mit gleich vielen Schritten. Wie unterscheiden sich
  Dateneffizienz und Ergebnis?
- **B3, Selbst implementieren:** Schreibe SAC selbst (Vorlage: CleanRL `sac_continuous_action.py`,
  eine einzige Datei mit ca. 300 Zeilen). Der beste Weg, jede Gleichung oben wirklich zu verstehen.

---

## 7. Checkpoint

- [ ] Ein trainierter Agent erreicht > 90 % der Ziele
- [ ] Mindestens 3 Seeds trainiert, Streuung angeschaut
- [ ] Du kannst jeden Term im SAC-Loss erklären (Abschnitt 3)
- [ ] Der Agent ist im Viewer zu sehen, und du hast ihn mit der IK-Policy verglichen

**Lesestoff:** OpenAI *Spinning Up in Deep RL* (Teil 1 und die SAC-Seite); Sutton & Barto,
Kapitel 3, 6 und 13; Haarnoja et al., *Soft Actor-Critic* (2018).
