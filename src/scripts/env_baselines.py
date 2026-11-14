"""
Phase 5, Übung 5: Zwei Baselines im Environment testen.

Ausführen:  python src/scripts/env_baselines.py              (20 Episoden pro Policy, nur Zahlen)
            python src/scripts/env_baselines.py --viewer     (IK-Policy live zusehen)

  1. Zufalls-Policy:  zufällige Aktionen → sollte (fast) nie das Ziel erreichen
  2. IK-Policy:       "schummelt", kennt die Ziel-Gelenkwinkel env.goal_q
                      → sollte (fast) immer das Ziel erreichen

Wenn die IK-Policy NICHT gut abschneidet, ist am Environment etwas falsch
(Belohnung, Aktionen, Erfolgskriterium, ...). Erst wenn das passt, lohnt sich RL.
"""

import sys

import numpy as np

from envs.ur5e_reach_env import UR5eReachEnv

N_EPISODES = 20


def random_policy(env, obs):
    return env.action_space.sample()


def ik_policy(env, obs):
    """Bewegt den Sollwert (env.data.ctrl) Schritt für Schritt nach env.goal_q.

    Die Aktion ist eine ÄNDERUNG: Aktion 1.0 verschiebt den Sollwert um env.max_delta.
    Wie viel "Aktion" braucht man, um die Lücke goal_q − ctrl in einem Schritt zu schließen?
    Und was, wenn die Lücke größer als max_delta ist?
    """
    return np.clip((env.goal_q - env.data.ctrl) / env.max_delta, -1.0, 1.0)


def evaluate(env, policy, n_episodes):
    """Returns: Erfolgsquote, mittlerer End-Abstand [m], mittlere Episodenlänge, mittlerer Return."""
    successes, final_dists, lengths, returns = [], [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        total = 0.0
        for k in range(env.max_steps):
            obs, reward, terminated, truncated, info = env.step(policy(env, obs))
            total += reward
            if terminated or truncated:
                break
        successes.append(info["is_success"])
        final_dists.append(info["distance"])
        lengths.append(k + 1)
        returns.append(total)
    return np.mean(successes), np.mean(final_dists), np.mean(lengths), np.mean(returns)


def main():
    if "--viewer" in sys.argv:
        env = UR5eReachEnv(render_mode="human")
        for ep in range(5):
            obs, _ = env.reset(seed=ep)
            for _ in range(env.max_steps):
                obs, _, terminated, truncated, _ = env.step(ik_policy(env, obs))
                if terminated or truncated:
                    break
        env.close()
        return

    env = UR5eReachEnv()
    env.action_space.seed(0)
    print(f"{'Policy':8s} {'Erfolg':>7} {'End-Abstand':>12} {'Länge':>7} {'Return':>8}")
    for name, policy in [("Zufall", random_policy), ("IK", ik_policy)]:
        succ, dist, length, ret = evaluate(env, policy, N_EPISODES)
        print(f"{name:8s} {succ:7.0%} {1000 * dist:9.1f} mm {length:7.1f} {ret:8.1f}")
    env.close()


if __name__ == "__main__":
    main()

# --- Fragen (Antworten hier als Kommentar notieren) ---------------------------
# 1. Welchen Return bekommt die Zufalls-Policy, welchen die IK-Policy? Passt das zur Intuition?
#
# 2. Wie viele Schritte (und Sekunden, env.dt) braucht die IK-Policy im Mittel? Warum nicht weniger?
#    (Tipp: max_delta)
#
# 3. Setze gravity_compensation=False: Was passiert mit der Erfolgsquote der IK-Policy? Warum?
#    Könnte eine RL-Policy das besser machen als die IK-Policy?
#
# 4. Wie könnte ein Agent die Belohnung "austricksen"? (z. B. was, wenn es keinen Erfolgsbonus
#    gäbe, oder wenn die Episode bei Erfolg NICHT enden würde?)
