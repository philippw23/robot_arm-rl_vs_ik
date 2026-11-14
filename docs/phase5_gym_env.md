# Phase 5: Das Gymnasium-Environment

**Ziel:** Die Reaching-Aufgabe so verpacken, dass ein RL-Agent sie lernen kann. Bevor ein
Agent trainiert wird (Phase 6), musst du genau festlegen, **was er sieht**, **was er tun darf**
und **wofür er belohnt wird**. Diese Entscheidungen sind die wichtigste Design-Arbeit beim RL:
Ein guter Algorithmus kann ein schlecht gestelltes Problem nicht retten.

**Dateien:**
- [`assets/universal_robots_ur5e/scene_reach.xml`](../assets/universal_robots_ur5e/scene_reach.xml): Szene mit roter Zielkugel (fertig)
- [`src/envs/ur5e_reach_env.py`](../src/envs/ur5e_reach_env.py): Code-Gerüst mit TODOs (Übungen 2–4)
- [`tests/test_reach_env.py`](../tests/test_reach_env.py): fertige Tests
- [`src/scripts/env_baselines.py`](../src/scripts/env_baselines.py): Zufalls- und IK-Policy testen (Übung 5)

```powershell
python -m pytest tests/test_reach_env.py -v
```

---

## 1. Was ist Reinforcement Learning?

Bei IK und Trajektorien hast du die Lösung **ausgerechnet**: Du kanntest die Kinematik und hast
daraus die Gelenkwinkel bestimmt. Beim RL bekommt der Agent **keine** Formel. Er probiert aus,
bekommt eine Rückmeldung (Belohnung) und lernt daraus, welche Aktionen gut sind.

```
          ┌──────────── Aktion aₜ ─────────────┐
          │                                    ▼
     ┌─────────┐                         ┌─────────────┐
     │  Agent  │                         │ Environment │
     │ (Policy)│                         │  (MuJoCo)   │
     └─────────┘                         └─────────────┘
          ▲                                    │
          └──── Beobachtung sₜ₊₁, Belohnung rₜ ──┘
```

Formal ist das ein **MDP** (Markov Decision Process):

| Symbol | Name | Bei uns |
|---|---|---|
| s | Zustand / Beobachtung | Gelenkwinkel, Geschwindigkeiten, Endeffektor, Ziel |
| a | Aktion | Änderung der 6 Gelenk-Sollwerte |
| r | Belohnung | −Abstand zum Ziel (+ Bonus, − Strafe) |
| P(s' \| s, a) | Übergang | die Physik von MuJoCo |
| π(a \| s) | Policy | das neuronale Netz, das der Agent lernt (Phase 6) |

Eine **Episode** ist ein Versuch: Reset → viele Schritte → Ende (Erfolg oder Zeit abgelaufen).
Das Ziel des Agenten: die **Summe der Belohnungen** pro Episode (den *Return*) maximieren.

> **Markov-Eigenschaft:** Die Beobachtung muss alles enthalten, was man braucht, um die Zukunft
> vorherzusagen. Nur die Gelenkwinkel reichen nicht: Ob der Arm gerade schnell nach links
> schwingt, sieht man nur an den **Geschwindigkeiten**. Deshalb gehört `qvel` in die Beobachtung.

---

## 2. Die Gymnasium-Schnittstelle

[Gymnasium](https://gymnasium.farama.org) ist der Standard für RL-Environments. Jeder
RL-Algorithmus (z. B. Stable-Baselines3 in Phase 6) kann mit jedem Gymnasium-Env arbeiten,
solange es diese Schnittstelle hat:

```python
env = UR5eReachEnv()
obs, info = env.reset(seed=0)                       # neue Episode
while True:
    action = policy(obs)                            # Agent entscheidet
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

| Teil | Bedeutung |
|---|---|
| `action_space` | Welche Aktionen sind erlaubt? (Form, Grenzen, Datentyp) |
| `observation_space` | Wie sieht eine Beobachtung aus? |
| `reset(seed)` | Neue Episode starten → `(obs, info)` |
| `step(action)` | Einen Schritt ausführen → `(obs, reward, terminated, truncated, info)` |
| `render()` | Anzeigen (Viewer) oder Bild zurückgeben |

### `terminated` vs. `truncated`: wichtig!

| | Bedeutung | Bei uns |
|---|---|---|
| `terminated` | Die Aufgabe ist **wirklich** zu Ende (Ziel erreicht, Roboter umgefallen, ...) | Abstand < 1 cm |
| `truncated` | Abbruch **von außen**, die Aufgabe wäre eigentlich weitergegangen | Zeitlimit erreicht |

Warum der Unterschied? Der Agent schätzt, wie viel Belohnung **noch kommen wird**. Nach
`terminated` kommt nichts mehr (Wert = 0). Nach `truncated` wäre es weitergegangen. Wer das
verwechselt, bringt dem Agenten bei, dass "Zeit abgelaufen" ein Zustand ohne Zukunft ist.

### Zufall und `seed`

Benutze **immer** `self.np_random` (nicht `np.random`) für Zufall im Env. `super().reset(seed=seed)`
initialisiert ihn. Dann liefert derselbe Seed dieselbe Episode, und Experimente sind
reproduzierbar.

---

## 3. Die Design-Entscheidungen (und warum)

### Aufgabe: nur Position

Der Greifer soll eine **Position** erreichen, die Orientierung ist egal. Das ist einfacher zu
lernen (3 statt 6 Zielgrößen). Orientierung kann man später ergänzen.

### Aktion: Änderung der Gelenk-Sollwerte (delta joint targets)

```
ctrl_neu = ctrl_alt + max_delta · action,     action ∈ [-1, 1]⁶,  max_delta = 0.05 rad
```

| Option | Problem |
|---|---|
| Drehmomente direkt | Agent muss erst lernen, die Schwerkraft zu halten und nicht zu schwingen: sehr schwer |
| Absolute Sollwerte (ctrl = action · π) | Ein Sprung im Netzausgang = ein Sprung im Sollwert: ruckartig |
| **Änderung der Sollwerte** ⭐ | Kleine, glatte Schritte. Aktion 0 = "bleib, wo du bist" |

Zwei weitere Gründe:
- **Gleiche Schnittstelle wie die IK:** Auch in Phase 4 hast du Sollwerte an die
  Positions-Servos gegeben. So sind IK und RL fair vergleichbar (Phase 7).
- **Skalierung auf [-1, 1]:** Die Netze in Phase 6 geben ihre Aktionen über `tanh` aus, also in
  [-1, 1]. Das Env rechnet das selbst in rad um.

`max_delta = 0.05` rad pro Schritt bei 50 Hz heißt: höchstens **2.5 rad/s** pro Gelenk. Das
begrenzt auch, wie schnell der Agent überhaupt sein kann.

### Steuerfrequenz: `frame_skip`

MuJoCo rechnet mit 2 ms pro Schritt. Den Agenten jeden Physik-Schritt entscheiden zu lassen
wäre unnötig teuer, und die Episoden wären extrem lang. Stattdessen macht jedes `env.step()`
**10 Physik-Schritte** mit derselben Aktion:

```
10 × 2 ms = 20 ms pro Entscheidung  →  50 Hz Steuerfrequenz
200 Schritte Zeitlimit             →  4 s pro Episode
```

### Beobachtung (21 Werte)

```
obs = [ qpos (6) | qvel (6) | ee_pos (3) | goal_pos (3) | goal_pos − ee_pos (3) ]
```

- `qpos`, `qvel`: Zustand des Arms (Markov-Eigenschaft, siehe oben)
- `ee_pos`, `goal_pos`: wo bin ich, wo will ich hin
- `goal_pos − ee_pos`: **redundant**, der Agent könnte es selbst ausrechnen. Aber es direkt zu
  geben, macht das Lernen viel leichter: Das Netz muss die Subtraktion nicht erst lernen.

Normalisieren? Alle Werte liegen ungefähr in derselben Größenordnung (Meter, Radiant, rad/s),
deshalb vorerst nicht. Falls das Training später Probleme macht, ist das ein Kandidat.

### Belohnung

```
r = −distance  −  0.01 · Σ action²   (+ 10 bei Erfolg)
```

| Term | Zweck |
|---|---|
| `−distance` | **Dichte** Belohnung: Jeder Schritt sagt, ob man näher dran ist. Je näher, desto weniger Strafe |
| `−0.01 · Σ action²` | Kleine Strafe für große Aktionen → ruhigere Bewegungen |
| `+10` bei Erfolg | Lohnt sich, das Ziel **wirklich** zu erreichen statt nur in die Nähe |

> **Reward Hacking:** Ein Agent optimiert genau das, was du belohnst, nicht das, was du
> meinst. Beispiele: Ohne Erfolgsbonus könnte "1.5 cm daneben stehen bleiben" fast genauso gut
> sein wie "treffen". Wäre die Belohnung `+1` pro Schritt (Überleben), würde der Agent die Episode
> möglichst in die Länge ziehen. Frage 4 in `env_baselines.py` greift das auf.

### Reset

- **Start:** `HOME` + kleiner Zufall (±0.3 rad), damit der Agent nicht nur eine Startpose kennt.
- **Ziel:** `fk(HOME + Zufall ±0.8 rad)`. Weil das Ziel aus einer echten Gelenkstellung kommt, ist
  es **garantiert erreichbar**. Ziele unter 15 cm Höhe werden neu gewürfelt.
- Die rote Kugel wird auf das Ziel gesetzt: `data.mocap_pos[0] = goal_pos`.

Ein **Mocap-Body** (in `scene_reach.xml`) hat keine Physik: keine Masse, fällt nicht, wird nicht
geschoben, man setzt seine Position direkt. Mit `contype="0" conaffinity="0"` kann der Arm
durch ihn hindurchfahren. Er ist nur eine Markierung.

### Schwerkraftkompensation: standardmäßig an

Aus Phase 4 weißt du: Ohne Kompensation hängt der Arm am Ziel 3–20 mm durch. Mit einer
Erfolgsschwelle von 1 cm würde die IK-Policy dann oft scheitern, obwohl sie die richtigen
Gelenkwinkel kennt. Der echte UR-Controller kompensiert die Schwerkraft intern, also tun wir es
hier auch (`gravity_compensation=True`). Probier in Übung 5 aus, was ohne passiert.

---

## 4. Fairer Vergleich mit der IK (Phase 7)

Damit der Vergleich in Phase 7 aussagekräftig ist, müssen IK und RL dieselben Bedingungen haben:

| | Festgelegt |
|---|---|
| Aktuatoren | dieselben Positions-Servos, beide geben Sollwerte |
| Steuerfrequenz | 50 Hz (`frame_skip = 10`) |
| Geschwindigkeitsgrenze | `max_delta` gilt für beide |
| Schwerkraftkompensation | für beide an |
| Ziele | dieselben (z. B. die 19 Ziele aus Phase 4) |

Die IK-Policy in Übung 5 läuft deshalb **im selben Env** wie später der Agent.

---

## 5. Übungen

### Übung 1: Szene (fertig)
Schau dir [`scene_reach.xml`](../assets/universal_robots_ur5e/scene_reach.xml) an und öffne sie
im Viewer: `python -m mujoco.viewer --mjcf=assets/universal_robots_ur5e/scene_reach.xml`.
**Test:** `-k scene`

### Übung 2: Spaces, `_get_obs`, `_get_info`
**Test:** `-k "spaces or obs"`. (`obs` braucht `reset`, läuft also erst nach Übung 3 komplett.)

> **Tipp:** `np.concatenate([...]).astype(np.float32)`. Gymnasium prüft den Datentyp streng.

### Übung 3: `_sample_goal` und `reset`
Schritte stehen im Docstring. **Test:** `-k reset`

### Übung 4: `step`
Schritte stehen im Docstring. Für die Schwerkraftkompensation brauchst du eine eigene Schleife
über die `frame_skip` Physik-Schritte (warum reicht `mj_step(m, d, nstep=frame_skip)` dann
nicht?). **Test:** `-k "step or reward or success"`

### Übung 5: Check und Baselines
1. Alle Tests: `python -m pytest tests/test_reach_env.py -v`. Dabei läuft auch Gymnasiums
   offizieller `check_env`.
2. Schreibe `ik_policy` in [`src/scripts/env_baselines.py`](../src/scripts/env_baselines.py) und starte
   ```powershell
   python src/scripts/env_baselines.py
   python src/scripts/env_baselines.py --viewer
   ```
3. Beantworte die Fragen am Ende des Skripts.

---

## 6. Nachschlagen: MuJoCo-Felder und Stolpersteine

### Die MuJoCo-Felder im Env

Das `q` oder `x` im Namen verrät, in welchem Raum ein Wert liegt:

| Feld | Raum | Bedeutung | Beim UR5e |
|---|---|---|---|
| `data.qpos` | **Gelenkraum** (q) | Gelenkstellungen, also dein `q` | 6 Winkel [rad] |
| `data.qvel` | Gelenkraum | Gelenkgeschwindigkeiten q̇ | 6 Werte [rad/s] |
| `data.ctrl` | Gelenkraum | **Soll**-Winkel für die Servos (das, was der Agent verschiebt) | 6 Werte [rad] |
| `data.site_xpos[id]` | **Welt** (x) | Position einer Site, hier der Endeffektor | [x, y, z] in m, = `fk(q)[:3, 3]` |
| `data.mocap_pos[0]` | Welt | Position des Mocap-Bodies (rote Zielkugel), wird nur von dir gesetzt | [x, y, z] in m |
| `data.qfrc_bias` | Gelenkraum | Momente durch Schwerkraft + Coriolis, `C(q,q̇)·q̇ + g(q)` | 6 Werte [Nm] |
| `data.qfrc_applied` | Gelenkraum | Zusätzliche Momente von außen (normalerweise 0) | 6 Werte [Nm] |

"pos" in `qpos` heißt **Gelenkstellung**, nicht Ort im Raum. Bei Drehgelenken ist das ein Winkel.
Den Schritt von `qpos` zu `site_xpos` macht die FK, und MuJoCo rechnet sie in `mj_forward` /
`mj_step` aus. Deshalb muss nach `qpos[:] = ...` immer `mj_forward` kommen, bevor man
`site_xpos` liest.

**`qpos` vs. `ctrl`:** `qpos` ist, wo das Gelenk **ist**. `ctrl` ist, wo es **hin soll**. Der
Servo zieht `qpos` Richtung `ctrl`: `τ = kp·(ctrl − q) − kv·q̇`. In `reset` werden beide auf `q0`
gesetzt, sonst würde der Servo den Arm im ersten Schritt mit voller Kraft Richtung `ctrl = 0`
reißen.

### Schwerkraftkompensation im Detail

```python
for _ in range(self.frame_skip):
    if self.gravity_compensation:
        self.data.qfrc_applied[:] = self.data.qfrc_bias
    mujoco.mj_step(self.model, self.data)
```

- Ohne Kompensation kann der Servo die Schwerkraft nur mit einem bleibenden Fehler halten
  (`kp·(ctrl − q) = Gewichtsmoment`): Der Arm hängt 3–20 mm durch (Phase 4).
- Legt man genau `qfrc_bias` als Zusatzmoment an, heben sich Schwerkraft und Zusatzmoment auf.
  Der Servo regelt nur noch die Bewegung, der Arm verhält sich wie schwerelos.
- **Warum in der Schleife?** `qfrc_bias` hängt von der aktuellen Stellung ab (gestreckter Arm
  = großer Hebel). Bewegt sich der Arm, ändert sich der Wert, also muss er vor **jedem** der
  10 Physik-Schritte neu übernommen werden. Mit `mj_step(m, d, nstep=10)` könnte man
  dazwischen nicht eingreifen.

### `self.np_random` kommt durch Vererbung

`class UR5eReachEnv(gym.Env)` heißt: Die Klasse **erbt** alles von `gym.Env`. Dazu gehört
`self.np_random`, ein Zufallsgenerator (`numpy.random.Generator`, kein Array). Angelegt wird er
durch `super().reset(seed=seed)`, also die `reset`-Methode der Elternklasse. Deshalb muss das der
erste Schritt in `reset` sein. Zahlen erzeugt man mit seinen Methoden, z. B.
`self.np_random.uniform(low, high, size=6)` → Array der Form `(6,)`.

### Die Warnungen `-infinity` / `infinity`

```
WARN: A Box observation space minimum value is -infinity. This is probably too low.
```

Nur ein **Hinweis**, kein Fehler. Manche Algorithmen skalieren Beobachtungen anhand der Grenzen
des Raums, mit ±∞ geht das nicht. Bei uns ist das in Ordnung: Für `qvel` gibt es keine sinnvolle
feste Grenze, und Stable-Baselines3 benutzt die Grenzen nicht. Falls Normalisierung nötig wird,
gibt es dafür den Wrapper `VecNormalize`, der Mittelwert und Streuung aus den Daten lernt.

### Stolperstein: `terminated` / `truncated` müssen Bools sein

```python
truncated = [self.steps >= self.max_steps]   # FALSCH: Liste
truncated = self.steps >= self.max_steps     # richtig: True / False
```

Jede **nicht-leere Liste gilt als wahr**, auch `[False]` (`bool([False]) == True`). Mit der
Liste würde jede Episode nach dem ersten Schritt enden. Ein Vergleich liefert schon direkt
`True` oder `False`, dafür braucht man keine Klammern. Und `>=` statt `>`, sonst endet die
Episode erst nach `max_steps + 1` Schritten.

---

## 7. Checkpoint

- [ ] Alle Tests in `tests/test_reach_env.py` grün
- [ ] Die IK-Policy erreicht (fast) jedes Ziel, die Zufalls-Policy (fast) nie
- [ ] Du kannst jede Design-Entscheidung aus Abschnitt 3 begründen
- [ ] Du kannst erklären, warum `terminated` und `truncated` getrennt sind

Danach: **Phase 6**, einen SAC-Agenten auf diesem Env trainieren.
