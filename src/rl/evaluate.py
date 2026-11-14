"""
Phase 6, Übung 3: Einen trainierten Agenten auswerten und mit der IK-Policy vergleichen.

Ausführen:  python src/rl/evaluate.py runs/sac_seed0/best_model.zip
            python src/rl/evaluate.py runs/sac_seed0/best_model.zip --viewer

Ausgewertet wird auf 100 Episoden, deren Seeds (10 000 …) beim Training NICHT vorkamen.
Beide Policies bekommen exakt dieselben Start- und Zielpositionen.
"""

import sys

import numpy as np
from stable_baselines3 import SAC

from envs.ur5e_reach_env import UR5eReachEnv

N_EPISODES = 100
SEED_OFFSET = 10_000          # andere Seeds als beim Training


def ik_policy(env, obs):
    """Die Schummel-Policy aus Phase 5 als Vergleich."""
    return np.clip((env.goal_q - env.data.ctrl) / env.max_delta, -1.0, 1.0)


def make_agent_policy(model):
    """Verpackt das SB3-Modell als Funktion (env, obs) → Aktion, wie ik_policy."""
    def policy(env, obs):
        # model.predict(obs, deterministic=True) gibt (aktion, state) zurück.
        #       Warum deterministic=True? (Lektion, Abschnitt 3.2)
        action, _ = model.predict(obs, deterministic=True)
        return action
    return policy


def evaluate(env, policy, n_episodes):
    """Returns dict mit Erfolgsquote, End-Abstand [m], Episodenlänge, Return (jeweils Mittelwert)."""
    successes, dists, lengths, returns = [], [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=SEED_OFFSET + ep)
        total = 0.0
        for k in range(env.max_steps):
            obs, reward, terminated, truncated, info = env.step(policy(env, obs))
            total += reward
            if terminated or truncated:
                break
        successes.append(info["is_success"])
        dists.append(info["distance"])
        lengths.append(k + 1)
        returns.append(total)
    return {
        "success": np.mean(successes),
        "dist": np.mean(dists),
        "length": np.mean(lengths),
        "return": np.mean(returns),
    }


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    model_path = sys.argv[1]
    model = SAC.load(model_path)
    agent = make_agent_policy(model)

    if "--viewer" in sys.argv:
        env = UR5eReachEnv(render_mode="human")
        for ep in range(10):
            obs, _ = env.reset(seed=SEED_OFFSET + ep)
            for _ in range(env.max_steps):
                obs, _, terminated, truncated, info = env.step(agent(env, obs))
                if terminated or truncated:
                    break
            print(f"Episode {ep}: Erfolg={info['is_success']}  Abstand={1000 * info['distance']:.1f} mm")
        env.close()
        return

    env = UR5eReachEnv()
    print(f"{N_EPISODES} Episoden, Seeds {SEED_OFFSET}…{SEED_OFFSET + N_EPISODES - 1}\n")
    print(f"{'Policy':8s} {'Erfolg':>7} {'End-Abstand':>12} {'Länge':>7} {'Return':>8}")
    for name, policy in [("SAC", agent), ("IK", ik_policy)]:
        result = evaluate(env, policy, N_EPISODES)
        print(f"{name:8s} {result['success']:7.0%} {1000 * result['dist']:9.1f} mm "
              f"{result['length']:7.1f} {result['return']:8.1f}")
    env.close()


if __name__ == "__main__":
    main()

# --- Fragen (Antworten hier als Kommentar notieren) ---------------------------
# 1. Wie schneidet SAC im Vergleich zur IK-Policy ab: Erfolg, Schritte, Return?
#
# 2. Schau dir den Agenten im Viewer an. Wie bewegt er sich? Eher gerade, eher im Bogen,
#    zögerlich, zielstrebig? Wie bremst er am Ziel?
#
# 3. Wo scheitert er (falls er scheitert)? Gibt es ein Muster bei den Zielen?
#
# 4. Was würde passieren, wenn man ihn auf einem Ziel testet, das weiter weg ist als alle Ziele im
#    Training (goal_range größer)? Warum?
