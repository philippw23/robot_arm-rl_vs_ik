"""
Phase 6, Übung 2: SAC auf dem Reaching-Env trainieren.

Lektion: docs/phase6_rl_agent.md

Ausführen:  python src/rl/train.py --seed 0
            python src/rl/train.py --seed 1 --steps 200000
            python src/rl/train.py --seed 0 --residual open            (Residual RL, Phase 8)
            python src/rl/train.py --seed 0 --residual closed --beta 0.3
            python src/rl/train.py --seed 0 --obstacles                 (SAC von Null, mit Hindernis)
            python src/rl/train.py --seed 0 --obstacles --residual open --beta 1.0
            python src/rl/train.py --seed 0 --residual open --randomize (mit Domain Randomization)
            python src/rl/train.py --seed 0 --residual open --randomize --history 4
Beobachten: tensorboard --logdir runs        (zweites Terminal, dann http://localhost:6006)

Dauer: 300 000 Schritte ≈ 50 min (allein) bzw. ≈ 75 min, wenn 3 Seeds gleichzeitig laufen
       (drei Terminals, je ein --seed). Erwartung: ~95 % Erfolg nach 300 000 Schritten.

Ergebnis in runs/<name>/, name = [obst_]sac[_dr]_seed<N>  bzw.  [obst_]residual_<basis>_b<β>[_dr]_seed<N>
(_dr = mit Domain Randomization, _h<k> = Historie der letzten k Beobachtungen)
plus run.json (Residual? β? Historie?), damit der Benchmark die Policy richtig nachbaut:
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

from envs.ur5e_obstacle_env import ObstacleReachEnv
from envs.ur5e_reach_env import UR5eReachEnv
from rl.history import ObsHistory
from rl.randomize import DomainRandomization
from rl.residual import (BASES, ResidualIKWrapper, make_burn_in_callback, save_config,
                         zero_init_residual)

RUNS = Path(__file__).resolve().parents[2] / "runs"


def make_env(residual=None, beta=0.5, obstacles=False, randomize=False, history=1):
    """Ein Env, verpackt in einen Monitor. Mit residual="open"/"closed" als Residual-Env (Phase 8).

    Der Monitor zeichnet Return und Länge jeder Episode auf (für rollout/ep_rew_mean in
    TensorBoard). Mit info_keywords=("is_success",) merkt er sich auch, ob das Ziel erreicht
    wurde: Daraus berechnet SB3 die Erfolgsquote.
    """
    env = ObstacleReachEnv() if obstacles else UR5eReachEnv()
    if randomize:              # UNTER dem Residual-Wrapper: die IK-Basis sieht die verrauschte obs
        env = DomainRandomization(env)
    if residual:
        env = ResidualIKWrapper(env, base=residual, beta=beta)
    if history > 1:            # ganz oben: gestapelt wird, was der Agent sieht (inkl. a_IK)
        env = ObsHistory(env, k=history)
    return Monitor(env, info_keywords=("is_success",))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=300_000, help="Anzahl Env-Schritte")
    parser.add_argument("--threads", type=int, default=4,
                        help="CPU-Threads für PyTorch (4 erlaubt 3 Seeds parallel auf 16 Kernen)")
    parser.add_argument("--residual", choices=BASES,
                        help="Residual RL: Korrektur auf open- oder closed-loop IK lernen")
    parser.add_argument("--beta", type=float, default=0.5,
                        help="Residual RL: maximale Größe der Korrektur (Aktion = a_IK + β·a_RL)")
    parser.add_argument("--burn-in", type=int, default=20_000,
                        help="Residual RL: so viele Schritte lernt nur der Critic (Korrektur bleibt 0)")
    parser.add_argument("--obstacles", action="store_true",
                        help="mit Hindernis zwischen Start und Ziel trainieren (Phase 8)")
    parser.add_argument("--randomize", action="store_true",
                        help="Domain Randomization: Rauschen und Schwerkraftkompensation pro Episode würfeln")
    parser.add_argument("--history", type=int, default=1,
                        help="Beobachtungs-Historie: der Agent sieht die letzten k Beobachtungen")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    dr = ("_dr" if args.randomize else "") + (f"_h{args.history}" if args.history > 1 else "")
    run_name = (f"residual_{args.residual}_b{args.beta:g}{dr}_seed{args.seed}" if args.residual
                else f"sac{dr}_seed{args.seed}")
    if args.obstacles:
        run_name = "obst_" + run_name
    run_dir = RUNS / run_name

    # Auswerten ebenfalls randomisiert: best_model wird nach ROBUSTER Leistung ausgewählt
    env_args = (args.residual, args.beta, args.obstacles, args.randomize, args.history)
    env = make_env(*env_args)          # Training
    eval_env = make_env(*env_args)     # Auswertung

    # 1: SAC-Modell anlegen. Siehe Lektion, Abschnitt 4.
    #   SAC("MlpPolicy", env, ...)
    #   Wichtige Argumente:
    #     learning_starts=5000      erst 5000 zufällige Schritte sammeln
    #     seed=args.seed            reproduzierbar
    #     tensorboard_log=str(RUNS) wohin die TensorBoard-Logs gehen
    #     verbose=1                 Fortschritt ausgeben
    model = SAC("MlpPolicy", env, learning_starts=5000, seed=args.seed, tensorboard_log=str(RUNS), verbose = 1)
    if args.residual:
        zero_init_residual(model)                   # startet als reine IK
    save_config(run_dir, args.residual, args.beta, args.history)

    # 2: EvalCallback anlegen. Er wertet alle eval_freq Schritte die Policy aus
    #   (ohne Zufall), loggt eval/success_rate und speichert das beste Modell.
    eval_callback = EvalCallback(eval_env,
                   n_eval_episodes=20,
                   eval_freq=10_000,
                   deterministic=True,
                   best_model_save_path=str(run_dir),
                   log_path=str(run_dir))

    # 3: trainieren
    callbacks = [eval_callback]
    if args.residual and args.burn_in > 0:
        callbacks.append(make_burn_in_callback(args.burn_in))
    model.learn(total_timesteps=args.steps, callback=callbacks,
                  tb_log_name=run_name, progress_bar=True)

    # 4: Endmodell speichern: model.save(run_dir / "final_model")
    model.save(run_dir / "final_model")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
