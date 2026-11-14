"""
Phase 6, Übung 2: SAC auf dem Reaching-Env trainieren.

Lektion: docs/phase6_rl_agent.md

Ausführen:  python src/rl/train.py --seed 0
            python src/rl/train.py --seed 1 --steps 200000
Beobachten: tensorboard --logdir runs        (zweites Terminal, dann http://localhost:6006)

Dauer: 300 000 Schritte ≈ 50 min (allein) bzw. ≈ 75 min, wenn 3 Seeds gleichzeitig laufen
       (drei Terminals, je ein --seed). Erwartung: ~95 % Erfolg nach 300 000 Schritten.

Ergebnis in runs/sac_seed<N>/:
    best_model.zip     bestes Modell laut Auswertung (EvalCallback)
    final_model.zip    Modell am Ende des Trainings
    evaluations.npz    Ergebnisse aller Auswertungen
"""

import argparse
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from envs.ur5e_reach_env import UR5eReachEnv

RUNS = Path(__file__).resolve().parents[2] / "runs"


def make_env():
    """Ein Env, verpackt in einen Monitor.

    Der Monitor zeichnet Return und Länge jeder Episode auf (für rollout/ep_rew_mean in
    TensorBoard). Mit info_keywords=("is_success",) merkt er sich auch, ob das Ziel erreicht
    wurde: Daraus berechnet SB3 die Erfolgsquote.
    """
    return Monitor(UR5eReachEnv(), info_keywords=("is_success",))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=300_000, help="Anzahl Env-Schritte")
    parser.add_argument("--threads", type=int, default=4,
                        help="CPU-Threads für PyTorch (4 erlaubt 3 Seeds parallel auf 16 Kernen)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    run_name = f"sac_seed{args.seed}"
    run_dir = RUNS / run_name

    env = make_env()          # zum Trainieren (Policy mit Zufall)
    eval_env = make_env()     # zum Auswerten (Policy ohne Zufall), getrennt vom Training

    # 1: SAC-Modell anlegen. Siehe Lektion, Abschnitt 4.
    #   SAC("MlpPolicy", env, ...)
    #   Wichtige Argumente:
    #     learning_starts=5000      erst 5000 zufällige Schritte sammeln
    #     seed=args.seed            reproduzierbar
    #     tensorboard_log=str(RUNS) wohin die TensorBoard-Logs gehen
    #     verbose=1                 Fortschritt ausgeben
    model = SAC("MlpPolicy", env, learning_starts=5000, seed=args.seed, tensorboard_log=str(RUNS), verbose = 1)

    # 2: EvalCallback anlegen. Er wertet alle eval_freq Schritte die Policy aus
    #   (ohne Zufall), loggt eval/success_rate und speichert das beste Modell.
    eval_callback = EvalCallback(eval_env,
                   n_eval_episodes=20,
                   eval_freq=10_000,
                   deterministic=True,
                   best_model_save_path=str(run_dir),
                   log_path=str(run_dir))

    # 3: trainieren
    model.learn(total_timesteps=args.steps, callback=eval_callback,
                  tb_log_name=run_name, progress_bar=True)

    # 4: Endmodell speichern: model.save(run_dir / "final_model")
    model.save(run_dir / "final_model")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
