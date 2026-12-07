"""
Phase 7: IK und RL im fairen Vergleich.

Lektion: docs/phase7_comparison.md
Tests:   python -m pytest tests/test_benchmark.py -v

Ausführen:
  python -m compare.benchmark runs/sac_seed0/best_model.zip
  python -m compare.benchmark runs/sac_seed0/best_model.zip runs/sac_seed1/best_model.zip --n 300
  python -m compare.benchmark runs/sac_seed0/best_model.zip --conditions nominal noise
  python -m compare.benchmark --conditions nominal          (ohne SAC: nur Orakel und IK)
  python -m compare.benchmark runs/sac_seed0/best_model.zip runs/residual_open_seed0/best_model.zip
      (run.json im Modell-Ordner sagt, ob Residual-Policy und wie lange Historie, Phase 8)

Alle Policies fahren auf DENSELBEN Zielen (Seeds SEED_OFFSET … SEED_OFFSET + n − 1), mit
demselben Aktuator-Interface (delta joint targets, 50 Hz) und denselben Startposen.
Ergebnisse: Tabelle im Terminal, CSV und Plots in src/compare/results/.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from envs.ur5e_reach_env import HOME, UR5eReachEnv
from kinematics.fk import fk
from kinematics.jacobian import jacobian_geometric

N_TARGETS = 200
SEED_OFFSET = 20_000          # weder Training (0 …) noch evaluate.py (10 000 …)
RESULTS = Path(__file__).resolve().parent / "results"
PUSH_FORCE = 400.0            # [N] auf wrist_3_link, 0.1 s lang: Median ~4 cm Auslenkung (IK open, 20 Ziele);
                              # ab ~350 N sättigen die Handgelenk-Motoren (28 Nm), Ausreißer bis ~27 cm
TRAIN_GOAL_RANGE = 0.8        # goal_range im Training: Ziel "im Trainingsbereich", wenn alle
                              # Gelenke des Ziels innerhalb HOME ± 0.8 rad liegen

# Bedingung → env:   Argumente für UR5eReachEnv
#             noise: Standardabweichung des Beobachtungsrauschens
#             hold:  True = Episode läuft nach Erfolg weiter bis max_steps (misst Genauigkeit
#                    und ob die Policy am Ziel stehen bleibt; Erfolg = am ENDE < 1 cm)
CONDITIONS = {
    "nominal":     {"env": {}, "noise": 0.0, "hold": False},                 # wie im Training
    "hold":        {"env": {}, "noise": 0.0, "hold": True},                  # Genauigkeit, Halten
    "noise":       {"env": {}, "noise": 0.005, "hold": False},               # Sensorrauschen 5 mm
    "no_gravcomp": {"env": {"gravity_compensation": False}, "noise": 0.0, "hold": False},
    "hold_no_gravcomp": {"env": {"gravity_compensation": False}, "noise": 0.0, "hold": True},
    "far":         {"env": {"goal_range": 1.2}, "noise": 0.0, "hold": False},  # außerh. Training
    # Phase 8: Kugel zwischen Start und Ziel (envs/ur5e_obstacle_env.py). Beobachtung 28 statt 21
    # Werte: Policies, die dafür nicht gemacht sind (SAC ohne Hindernis), werden übersprungen.
    "obstacle":    {"env": {}, "noise": 0.0, "hold": False, "obstacle": True},
    # Phase 8: Stoß auf das Handgelenk mitten in der Fahrt (siehe push_force). hold, damit
    # gemessen wird, ob die Policy danach wieder am Ziel ankommt und dort bleibt.
    "push":        {"env": {}, "noise": 0.0, "hold": True,
                    "push": {"step": 10, "steps": 5, "force": PUSH_FORCE}},
}


def make_env(cond):
    """Env für eine Bedingung (mit Hindernis, falls die Bedingung das verlangt)."""
    c = CONDITIONS[cond]
    if c.get("obstacle"):
        from envs.ur5e_obstacle_env import ObstacleReachEnv  # pylint: disable=import-outside-toplevel
        return ObstacleReachEnv(**c["env"])
    return UR5eReachEnv(**c["env"])


def compatible(policy, env):
    """Passt die Policy zur Beobachtung des Envs? obs_dim None = jede (Orakel, IK)."""
    dim = getattr(policy, "obs_dim", None)
    return dim is None or dim == env.observation_space.shape[0]


# ==========================================================================
# Übung 1: IK nur für die Position  (Lektion Abschnitt 2)
# ==========================================================================
def solve_ik_position(p_goal, q0, tol=1e-4, max_iter=200, lam=0.05, max_step=0.2):
    """Finde q mit fk(q)[:3, 3] ≈ p_goal. Die Orientierung ist egal.

    Wie solve_ik mit DLS, aber nur mit den oberen 3 Zeilen:
        e   = p_goal − p(q)                      (3,)
        J_v = jacobian_geometric(q)[:3]          (3×6)
        Δq  = J_vᵀ (J_v J_vᵀ + λ² I₃)⁻¹ e        (6,)
    Schrittbegrenzung mit max_step wie in solve_ik. q0 NICHT verändern.

    Returns:
        q:          gefundene Gelenkwinkel (6,)
        converged:  True, wenn |e| < tol erreicht wurde
        iterations: Anzahl ausgeführter Iterationen
    """
    # Schleife wie in solve_ik (kinematics/ik_numerical.py), aber:
    #   - Fehler nur für die Position (3 Werte)
    #   - nur die oberen 3 Zeilen der Jacobi-Matrix
    #   - λ² · Einheitsmatrix mit der passenden Größe (welche?)
    #   - bei Konvergenz SOFORT (q, True, Anzahl Iterationen bis hier) zurückgeben,
    #     also 0, wenn q0 schon passt
    # Tipp: statt np.linalg.inv(A) @ e ist np.linalg.solve(A, e) genauer und schneller.
    q = q0
    converged = False
    for iterations in range(0, max_iter):
        e = p_goal - fk(q)[:3, 3]
        if np.linalg.norm(e) < tol:
            converged = True
            break
        J_v = jacobian_geometric(q)[:3]
        delta_q = J_v.T @ np.linalg.solve(J_v @ J_v.T + lam**2 * np.eye(3), e)
        largest = np.max(np.abs(delta_q))
        if largest > max_step:
            delta_q = delta_q * (max_step / largest)
        q = q + delta_q
        
    return q, converged, iterations


# ==========================================================================
# Policies: reset(env, obs) einmal pro Episode, act(env, obs) → Aktion in jedem Schritt
# ==========================================================================
class OraclePolicy:
    """Obere Schranke: kennt die Ziel-Gelenkwinkel env.goal_q (die Phase-5-Schummel-Policy)."""
    name = "Orakel"

    def reset(self, env, obs):
        pass

    def act(self, env, obs):
        return np.clip((env.goal_q - env.data.ctrl) / env.max_delta, -1.0, 1.0)


class IKPolicy:
    """Der faire Gegner: sieht nur, was auch SAC sieht (die Beobachtung obs).

    obs = [qpos (0:6), qvel (6:12), ee_pos (12:15), goal_pos (15:18), goal − ee (18:21)]
    Erlaubt ist außerdem env.data.ctrl (der eigene Sollwert) und env.max_delta.
    NICHT erlaubt: env.goal_q, env.goal_pos, env.data.qpos (das wäre am Rauschen vorbei).
    """
    name = "IK open"

    def __init__(self):
        self.q_goal = None
        self.converged = None

    # --- Übung 2 ----------------------------------------------------------
    def reset(self, emv, obs):
        """Einmal pro Episode: Ziel-Gelenkwinkel mit solve_ik_position bestimmen.

        Ziel und Start-Gelenkwinkel aus obs nehmen. Ergebnis in self.q_goal und
        self.converged speichern.
        """
        # welche Einträge von obs sind das Ziel, welche die Gelenkwinkel? (siehe oben)
        self.q_goal, self.converged, _ = solve_ik_position(obs[15:18], obs[:6])
        

    def act(self, env, obs):
        """Sollwert Schritt für Schritt nach self.q_goal fahren (wie OraclePolicy)."""
        # wie OraclePolicy.act, nur mit dem eigenen Ziel statt env.goal_q
        return np.clip((self.q_goal - env.data.ctrl) / env.max_delta, -1.0, 1.0)


class ClosedLoopIKPolicy:
    """IK + Integralregler auf dem GEMESSENEN Endeffektor-Fehler.

    Sollwert = q_goal (IK wie bei IKPolicy, Vorsteuerung) + offset.
    offset sammelt in jedem Schritt einen kleinen DLS-Schritt auf e = goal − ee aus obs:
        offset += ki · J_vᵀ (J_v J_vᵀ + λ² I)⁻¹ e
    Hängt der Arm durch (Schwerkraft ohne Kompensation) oder stimmt q_goal nicht ganz
    (verrauschtes Ziel), bleibt e ≠ 0 und offset wächst, bis der Endeffektor trifft.
    Dafür braucht es nur die Kinematik, kein Dynamikmodell.

    Anti-Windup: integriert wird nur, wenn |e| < radius. Sonst würde offset während der
    Fahrt aufgepumpt (der Servo hinkt ~0.2 s hinterher), und der Arm schwingt über.
    Sieht dieselbe Beobachtung wie SAC, mit demselben Rauschen.
    """
    name = "IK closed"

    def __init__(self, ki=0.05, radius=0.03, lam=0.05):
        self.ki = ki            # Anteil des Fehlers, der pro Schritt aufintegriert wird
        self.radius = radius    # [m] erst so nah am Ziel integrieren
        self.lam = lam          # Dämpfung wie in solve_ik_position
        self.q_goal = None
        self.offset = None

    def reset(self, env, obs):
        self.q_goal, _, _ = solve_ik_position(obs[15:18], obs[:6])
        self.offset = np.zeros(6)

    def act(self, env, obs):
        e = obs[18:21].astype(float)                      # goal − ee (gemessen, ggf. verrauscht)
        if np.linalg.norm(e) < self.radius:
            J_v = jacobian_geometric(env.data.ctrl)[:3]   # am eigenen Sollwert, nicht verrauscht
            self.offset += self.ki * J_v.T @ np.linalg.solve(
                J_v @ J_v.T + self.lam**2 * np.eye(3), e)
        return np.clip((self.q_goal + self.offset - env.data.ctrl) / env.max_delta, -1.0, 1.0)


class SACPolicy:
    """Ein trainiertes SB3-Modell. Name = Ordner des Modells, z. B. "sac_seed0"."""

    def __init__(self, model_path, history=1):
        from stable_baselines3 import SAC  # pylint: disable=import-outside-toplevel
        from rl.history import HistoryBuffer  # pylint: disable=import-outside-toplevel
        self.model = SAC.load(model_path, device="cpu")
        self.name = Path(model_path).resolve().parent.name
        self.history = HistoryBuffer(history)
        self.obs_dim = self.model.observation_space.shape[0] // history

    def reset(self, env, obs):
        self.history.clear()

    def act(self, env, obs):
        # erster Schritt: Stapel mit der Reset-Beobachtung füllen (wie ObsHistory.reset)
        x = self.history.reset(obs) if self.history.empty else self.history.push(obs)
        action, _ = self.model.predict(x, deterministic=True)
        return action


class ResidualPolicy:
    """Residual RL (Phase 8): IK-Aktion + β · SAC-Korrektur, wie rl.residual.ResidualIKWrapper.

    Die IK-Basis bekommt dieselbe (ggf. verrauschte) Beobachtung wie alle anderen Policies,
    deshalb hier nachgebaut statt den Wrapper zu benutzen (der sähe die unverrauschte obs).
    """

    def __init__(self, model_path, config):
        from stable_baselines3 import SAC  # pylint: disable=import-outside-toplevel
        from rl.history import HistoryBuffer  # pylint: disable=import-outside-toplevel
        from rl.residual import make_base  # pylint: disable=import-outside-toplevel
        self.model = SAC.load(model_path, device="cpu")
        self.name = Path(model_path).resolve().parent.name
        self.base = make_base(config["residual"])
        self.beta = config["beta"]
        k = config.get("history", 1)
        self.history = HistoryBuffer(k)
        self.obs_dim = self.model.observation_space.shape[0] // k - 6   # ohne die angehängte a_IK

    def reset(self, env, obs):
        self.base.reset(env, obs)
        self.history.clear()

    def act(self, env, obs):
        from rl.residual import augment, combine  # pylint: disable=import-outside-toplevel
        a_ik = self.base.act(env, obs)
        x = augment(obs, a_ik)
        x = self.history.reset(x) if self.history.empty else self.history.push(x)
        a_rl, _ = self.model.predict(x, deterministic=True)
        return combine(a_ik, a_rl, self.beta)


def load_policy(model_path):
    """ResidualPolicy oder SACPolicy, je nach run.json neben dem Modell (fehlt sie: reines SAC)."""
    from rl.residual import load_config  # pylint: disable=import-outside-toplevel
    config = load_config(Path(model_path).resolve().parent)
    if config and config["residual"]:
        return ResidualPolicy(model_path, config)
    return SACPolicy(model_path, history=config["history"] if config else 1)


# ==========================================================================
# Übung 3: Sensorrauschen  (Lektion Abschnitt 3)
# ==========================================================================
def add_obs_noise(obs, rng, std):
    """obs + Gaußsches Rauschen (Mittelwert 0, Standardabweichung std) auf JEDEM Eintrag.

    rng ist ein np.random.Generator (rng.normal(...)). Bei std == 0: obs unverändert zurück.
    obs selbst NICHT verändern, dtype float32 behalten.
    """
    if std == 0: return obs
    return (obs + rng.normal(0, std, size=obs.shape)).astype(np.float32)


# ==========================================================================
# Eine Episode aufzeichnen (fertig)
# ==========================================================================
def push_force(start, goal, seed, force):
    """Kraftvektor des Stoßes: waagerecht und senkrecht zur Linie Start → Ziel, Richtung je nach
    Seed (gerade: links, ungerade: rechts). Hängt nur von Ziel und Seed ab, nicht von der Policy:
    alle Policies bekommen denselben Stoß."""
    d = np.cross(goal - start, [0.0, 0.0, 1.0])
    n = np.linalg.norm(d)
    d = d / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])   # Ziel senkrecht über/unter dem Start
    return force * d * (1.0 if seed % 2 == 0 else -1.0)


def run_episode(env, policy, seed, noise_std=0.0, hold=False, push=None, on_step=None):
    """Spielt eine Episode und zeichnet alles auf, was die Metriken brauchen.

    hold=False: Ende bei Erfolg oder Zeitlimit (wie im Training).
    hold=True:  terminated wird ignoriert, die Episode läuft immer max_steps Schritte.
    push:       None oder {"step", "steps", "force"}: von Schritt step an für steps Schritte
                eine Kraft auf wrist_3_link (env.data.xfrc_applied), Richtung aus push_force.
    on_step:    None oder Funktion on_step(env, k, distance), aufgerufen nach dem Reset (k = 0)
                und nach jedem Schritt (k = 1, 2, …). Für scripts/render_video.py: das Video
                zeigt so genau die Episode, die der Benchmark misst. Zählt nicht zur Rechenzeit.

    Returns: dict mit
        ee (T+1, 3), q (T+1, 6), qvel (T+1, 6)   Zustände, inklusive Startzustand
        dist (T+1,)                              Abstand zum Ziel [m]
        act_time (T,)                            Rechenzeit pro act()-Aufruf [s]
        reset_time                               Rechenzeit von policy.reset() [s]
        success, final_dist, threshold, steps, dt
    """
    rng = np.random.default_rng(seed)               # gleiches Rauschen für alle Policies
    obs, info = env.reset(seed=seed)
    goal_pos = env.goal_pos.copy()
    in_train = bool(np.all(np.abs(env.goal_q - HOME) <= TRAIN_GOAL_RANGE))  # nur fürs Auswerten
    obs = add_obs_noise(obs, rng, noise_std)
    ee, q, qvel = [env.ee_pos()], [env.data.qpos.copy()], [env.data.qvel.copy()]
    dist, act_time = [info["distance"]], []
    collided = bool(info.get("collision", False))                   # nur im Hindernis-Env
    clearance = [info.get("clearance", np.inf)]

    t0 = time.perf_counter()
    policy.reset(env, obs)
    reset_time = time.perf_counter() - t0

    if push is not None:
        push_body = env.model.body("wrist_3_link").id
        push_vec = push_force(ee[0], goal_pos, seed, push["force"])
    if on_step is not None:
        on_step(env, 0, dist[0])

    for k in range(env.max_steps):
        if push is not None:            # nur Physik: die Policy erfährt davon nichts
            active = push["step"] <= k < push["step"] + push["steps"]
            env.data.xfrc_applied[push_body, :3] = push_vec if active else 0.0
        t0 = time.perf_counter()
        action = policy.act(env, obs)
        act_time.append(time.perf_counter() - t0)
        obs, _, terminated, truncated, info = env.step(action)
        obs = add_obs_noise(obs, rng, noise_std)
        ee.append(env.ee_pos())
        q.append(env.data.qpos.copy())
        qvel.append(env.data.qvel.copy())
        dist.append(info["distance"])
        collided |= bool(info.get("collision", False))
        clearance.append(info.get("clearance", np.inf))
        if on_step is not None:
            on_step(env, k + 1, dist[-1])
        if (terminated and not hold) or truncated:
            break

    return {
        "ee": np.array(ee), "q": np.array(q), "qvel": np.array(qvel), "dist": np.array(dist),
        "act_time": np.array(act_time), "reset_time": reset_time,
        "success": bool(info["is_success"]), "final_dist": info["distance"],
        "threshold": env.success_threshold, "steps": len(act_time), "dt": env.dt,
        "goal_pos": goal_pos, "in_train": in_train,
        "collided": collided, "min_clearance": float(np.min(clearance)),
    }


# ==========================================================================
# Übung 4: Metriken  (Lektion Abschnitt 4)
# ==========================================================================
def compute_metrics(traj):
    """Kennzahlen einer Episode (traj aus run_episode). Returns dict:

    success        bool: am Ende < threshold                             (fertig)
    final_dist     End-Abstand [m]                                       (fertig)
    time_to_goal   Zeit [s], bis dist ZUM ERSTEN MAL < threshold war (Index in dist · dt),
                   np.nan, wenn das nie passiert. (Bei hold=False ist das einfach steps · dt.)
    ee_path        Weg des Endeffektors: Summe der Abstände aufeinanderfolgender ee [m]
    straightness   Luftlinie |ee[-1] − ee[0]| / ee_path   (1 = gerade Linie; 0 wenn ee_path == 0)
    joint_path     Summe |Δq| über alle Schritte UND alle Gelenke [rad]
    peak_qvel      größter Betrag einer Gelenkgeschwindigkeit [rad/s]
    jerk_rms       RMS des Rucks: jerk = 2. Ableitung von qvel nach der Zeit (np.diff(..., n=2) / dt²),
                   dann sqrt(mean(jerk²)) über alle Einträge [rad/s³]; np.nan bei < 3 qvel-Werten
    compute_ms     mittlere Rechenzeit pro Schritt, reset_time mitgezählt [ms]  (fertig)
    compute_max_ms längster einzelner Schritt, der erste inklusive reset_time [ms]  (fertig)
    """
    act = traj["act_time"].copy()
    if len(act):
        act[0] += traj["reset_time"]
    dt = traj["dt"]
    ee, q, qvel = traj["ee"], traj["q"], traj["qvel"]

    reached = traj["dist"] < traj["threshold"]
    time_to_goal = float(np.argmax(reached) * dt) if np.any(reached) else np.nan
    ee_path = float(np.sum(np.linalg.norm(np.diff(ee, axis=0), axis=1)))
    straightness = float(np.linalg.norm(ee[-1] - ee[0]) / ee_path) if ee_path else 0.0
    joint_path = float(np.sum(np.abs(np.diff(q, axis=0))))
    peak_qvel = float(np.max(np.abs(qvel)))
    jerk_rms = (float(np.sqrt(np.mean((np.diff(qvel, n=2, axis=0) / dt**2) ** 2)))
                if len(qvel) >= 3 else np.nan)

    return {
        "success": traj["success"],
        "final_dist": traj["final_dist"],
        "time_to_goal": time_to_goal,
        "ee_path": ee_path,
        "straightness": straightness,
        "joint_path": joint_path,
        "peak_qvel": peak_qvel,
        "jerk_rms": jerk_rms,
        "compute_ms": 1000 * float(np.mean(act)) if len(act) else np.nan,
        "compute_max_ms": 1000 * float(np.max(act)) if len(act) else np.nan,
        # Hindernis (Phase 8): Arm hat das Hindernis berührt / kleinster Abstand [m]
        "collided": traj.get("collided", False),
        "min_clearance": traj.get("min_clearance", np.inf),
        # fürs Auswerten/Visualisieren (scripts/show_workspace.py), keine Leistungskennzahl
        "in_train": traj.get("in_train", True),
        "goal_x": float(traj["goal_pos"][0]) if "goal_pos" in traj else np.nan,
        "goal_y": float(traj["goal_pos"][1]) if "goal_pos" in traj else np.nan,
        "goal_z": float(traj["goal_pos"][2]) if "goal_pos" in traj else np.nan,
    }


# ==========================================================================
# Benchmark, Tabelle, CSV, Plots (fertig)
# ==========================================================================
def run_benchmark(policies, conditions, n_targets):
    """Returns: results[condition][policy_name] = Liste von Metrik-Dicts (eins pro Ziel)
    und example[condition][policy_name] = Trajektorie des ersten Ziels (für den 3D-Plot)."""
    results, example = {}, {}
    for cond in conditions:
        c = CONDITIONS[cond]
        env = make_env(cond)
        results[cond], example[cond] = {}, {}
        for policy in policies:
            if not compatible(policy, env):
                print(f"  {cond:12s} {policy.name:12s} übersprungen (Beobachtung passt nicht)")
                continue
            t0 = time.perf_counter()
            rows = []
            for i in range(n_targets):
                traj = run_episode(env, policy, SEED_OFFSET + i, c["noise"], c["hold"],
                                   c.get("push"))
                if i == 0:
                    example[cond][policy.name] = traj
                rows.append(compute_metrics(traj))
            results[cond][policy.name] = rows
            print(f"  {cond:12s} {policy.name:12s} fertig ({time.perf_counter() - t0:.0f} s)")
        env.close()
    return results, example


def summarize(rows):
    """Mittelwerte (und Mediane) über alle Ziele einer Policy."""
    col = lambda k: np.array([r[k] for r in rows], dtype=float)  # noqa: E731
    return {
        "success": np.mean(col("success")),
        "dist_med": np.median(col("final_dist")),
        "dist_p90": np.percentile(col("final_dist"), 90),
        "time": np.nanmean(col("time_to_goal")) if np.any(col("success")) else np.nan,
        "ee_path": np.mean(col("ee_path")),
        "straight": np.mean(col("straightness")),
        "joint_path": np.mean(col("joint_path")),
        "peak_qvel": np.mean(col("peak_qvel")),
        "jerk": np.nanmean(col("jerk_rms")),
        "ms": np.mean(col("compute_ms")),
        "ms_max": np.max(col("compute_max_ms")),
        "collided": np.mean(col("collided")),
    }


def print_table(results):
    head = (f"{'Policy':12s} {'Erfolg':>6} {'Abst.med':>9} {'Abst.p90':>9} {'Zeit':>6} "
            f"{'EE-Weg':>7} {'Gerade':>6} {'Gel.weg':>7} {'max qd':>6} {'Ruck':>7} "
            f"{'ms/Schr':>7} {'ms max':>7} {'Koll.':>6}")
    for cond, per_policy in results.items():
        print(f"\n=== {cond} ===")
        print(head)
        for name, rows in per_policy.items():
            s = summarize(rows)
            print(f"{name:12s} {s['success']:6.0%} {1000 * s['dist_med']:6.2f} mm "
                  f"{1000 * s['dist_p90']:6.2f} mm {s['time']:5.2f}s {s['ee_path']:6.2f}m "
                  f"{s['straight']:6.2f} {s['joint_path']:7.2f} {s['peak_qvel']:6.2f} "
                  f"{s['jerk']:7.0f} {s['ms']:7.3f} {s['ms_max']:7.1f} {s['collided']:6.0%}")
        print_train_split(per_policy)
    print("\nZeit = Mittel nur über erfolgreiche Episoden. Gerade = 1 heißt gerade Linie. "
          "Ruck in rad/s³ (RMS). Koll. = Anteil Episoden mit Berührung des Hindernisses.")


def print_train_split(per_policy):
    """Erfolg getrennt nach Zielen inner- und außerhalb des Trainingsbereichs
    (alle Ziel-Gelenke in HOME ± TRAIN_GOAL_RANGE). Nur, wenn es Ziele außerhalb gibt."""
    rows = next(iter(per_policy.values()))
    inside = np.array([r["in_train"] for r in rows], dtype=bool)
    if inside.all():
        return
    print(f"  Erfolg nach Trainingsbereich (± {TRAIN_GOAL_RANGE} rad): "
          f"{inside.sum()} Ziele innerhalb, {(~inside).sum()} außerhalb")
    for name, rows in per_policy.items():
        ok = np.array([r["success"] for r in rows], dtype=bool)
        print(f"  {name:12s} innerhalb {ok[inside].mean():6.1%}   außerhalb {ok[~inside].mean():6.1%}")


def save_csv(results, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = None
        for cond, per_policy in results.items():
            for name, rows in per_policy.items():
                for i, r in enumerate(rows):
                    row = {"condition": cond, "policy": name, "target": i, **r}
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)


def plot(results, example, out_dir, show=True):
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    conds = list(results)
    fig, axes = plt.subplots(1, len(conds), figsize=(4.5 * len(conds), 4), squeeze=False)
    for ax, cond in zip(axes[0], conds):
        names = list(results[cond])
        data = [[1000 * max(r["final_dist"], 1e-5) for r in results[cond][n]] for n in names]
        ax.boxplot(data, tick_labels=names)
        ax.axhline(10, color="tab:red", ls="--", lw=1, label="Erfolgsschwelle 10 mm")
        ax.set_yscale("log")
        ax.set_title(cond)
        ax.set_ylabel("End-Abstand [mm]")
        ax.tick_params(axis="x", rotation=30)
    axes[0][0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "final_distance.png", dpi=120)

    cond = conds[0]
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    for name, traj in example[cond].items():
        ee = traj["ee"]
        ax.plot(ee[:, 0], ee[:, 1], ee[:, 2], label=name)
    ee0 = next(iter(example[cond].values()))["ee"]
    ax.scatter(*ee0[0], color="k", label="Start")
    goal = make_env(cond)
    goal.reset(seed=SEED_OFFSET)
    ax.scatter(*goal.goal_pos, color="tab:red", s=60, label="Ziel")
    goal.close()
    ax.set_title(f"Endeffektor-Bahn, Ziel 0 ({cond})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "example_path.png", dpi=120)
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="Pfade zu SAC-Modellen (.zip)")
    parser.add_argument("--n", type=int, default=N_TARGETS, help="Anzahl Ziele pro Bedingung")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS),
                        choices=list(CONDITIONS))
    parser.add_argument("--no-show", action="store_true", help="Plots nur speichern")
    parser.add_argument("--out", type=Path, default=RESULTS,
                        help="Ordner für CSV und Plots (Standard: src/compare/results)")
    args = parser.parse_args()

    import torch  # pylint: disable=import-outside-toplevel
    torch.set_num_threads(1)     # faire Rechenzeit: IK läuft auch auf einem Kern

    from compare.obstacle_ik import IKAvoidPolicy  # pylint: disable=import-outside-toplevel
    policies = ([OraclePolicy(), IKPolicy(), ClosedLoopIKPolicy(), IKAvoidPolicy()]
                + [load_policy(p) for p in args.models])
    print(f"{args.n} Ziele (Seeds {SEED_OFFSET}-{SEED_OFFSET + args.n - 1}), "
          f"Bedingungen: {', '.join(args.conditions)}")
    results, example = run_benchmark(policies, args.conditions, args.n)

    print_table(results)
    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(results, args.out / "benchmark.csv")
    plot(results, example, args.out, show=not args.no_show)
    print(f"\nGespeichert in {args.out}")


if __name__ == "__main__":
    main()
