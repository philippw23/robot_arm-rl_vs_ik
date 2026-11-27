"""
Phase 8: Residual RL. SAC lernt eine KORREKTUR auf die Aktion der IK.

Plan: docs/phase8_showcase.md, Abschnitt 1.8
Tests: python -m pytest tests/test_residual.py -v

    a_IK = IK-Policy(obs)                       Basis (open- oder closed-loop IK aus Phase 7)
    a    = clip(a_IK + β · a_RL, −1, 1)         was der Roboter bekommt
    obs' = [obs (21), a_IK (6)]                 was der Agent sieht (27 Werte)

Warum sieht der Agent a_IK?
  1. Sonst müsste er die IK selbst nachlernen, um zu wissen, was er korrigiert.
  2. Bei der open-loop IK hängt a_IK vom q_goal ab, das beim Reset einmal berechnet wird
     (versteckter Zustand). Ohne a_IK wäre das Problem nicht Markovsch.

Reihenfolge pro Schritt: Die Beobachtung enthält immer das a_IK, das als NÄCHSTES angewendet
wird, also genau das, was der Agent gerade korrigiert.
"""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

BASES = ("open", "closed")


def make_base(base):
    """IK-Basis-Policy: "open" = IKPolicy (einmal lösen), "closed" = ClosedLoopIKPolicy."""
    from compare.benchmark import ClosedLoopIKPolicy, IKPolicy  # pylint: disable=import-outside-toplevel
    if base == "open":
        return IKPolicy()
    if base == "closed":
        return ClosedLoopIKPolicy()
    raise ValueError(f"base muss einer von {BASES} sein, nicht {base!r}")


def augment(obs, a_ik):
    """[obs, a_IK] als float32 (27 Werte)."""
    return np.concatenate([obs, a_ik]).astype(np.float32)


def combine(a_ik, a_rl, beta):
    """Endgültige Aktion: IK-Aktion plus skalierte Korrektur, auf [−1, 1] begrenzt."""
    return np.clip(a_ik + beta * np.asarray(a_rl, dtype=float), -1.0, 1.0)


class ResidualIKWrapper(gym.Wrapper):
    """Macht aus UR5eReachEnv ein Env, in dem die Aktion eine Korrektur auf die IK ist.

    Belohnung, Ende und info bleiben unverändert: gleiches MDP wie für SAC von Null, damit
    der Vergleich fair ist. Nur Aktion und Beobachtung ändern sich.
    """

    def __init__(self, env, base="open", beta=0.5):
        super().__init__(env)
        self.base_name = base
        self.base = make_base(base)
        self.beta = beta
        self.a_ik = np.zeros(6)
        n = env.observation_space.shape[0] + 6
        self.observation_space = spaces.Box(-np.inf, np.inf, (n,), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.base.reset(self.unwrapped, obs)
        self.a_ik = self.base.act(self.unwrapped, obs)
        info["a_ik"] = self.a_ik.copy()
        return augment(obs, self.a_ik), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(
            combine(self.a_ik, action, self.beta))
        self.a_ik = self.base.act(self.unwrapped, obs)
        info["a_ik"] = self.a_ik.copy()
        return augment(obs, self.a_ik), reward, terminated, truncated, info


def zero_init_residual(model):
    """Letzte Schicht des SAC-Actors (mu) auf 0 setzen.

    SB3-SAC: Aktion = tanh(mu(latent)). Mit mu = 0 ist die deterministische Korrektur am Anfang
    genau 0, die Policy startet also als reine IK, statt das IK-Verhalten erst zu zerstören und
    dann wieder zu lernen. Gradienten fließen trotzdem (sie hängen von latent ab, nicht von W).
    """
    import torch  # pylint: disable=import-outside-toplevel
    with torch.no_grad():
        model.actor.mu.weight.zero_()
        model.actor.mu.bias.zero_()


def make_burn_in_callback(steps):
    """Critic burn-in (Silver et al. 2018, Residual Policy Learning).

    Problem ohne: Am Anfang ist der Critic Unsinn. Der Actor folgt ihm trotzdem, die Korrektur
    wandert von 0 weg und zerstört die funktionierende IK (im Test: 0 % Erfolg nach 10k Schritten).
    Lösung: Die ersten `steps` Schritte lernt nur der Critic, die deterministische Korrektur bleibt
    0. Dazu wird mu vor jedem Sammeln von Daten wieder auf 0 gesetzt (SB3: erst Rollout, dann
    train(), also hat mu beim Handeln höchstens einen Gradientenschritt abbekommen).
    Erkundet wird trotzdem: über die Streuung (log_std), die weiter gelernt wird.
    """
    from stable_baselines3.common.callbacks import BaseCallback  # pylint: disable=import-outside-toplevel

    class CriticBurnIn(BaseCallback):
        def _on_rollout_start(self):
            if self.num_timesteps < steps:
                zero_init_residual(self.model)

        def _on_step(self):
            return True

    return CriticBurnIn()


def save_config(run_dir, base, beta, history=1):
    """run.json neben dem Modell: wie der Benchmark die Policy nachbauen muss.

    base = None für reines SAC (dann ist beta egal), history = Länge der Beobachtungs-Historie.
    """
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / "run.json").write_text(
        json.dumps({"residual": base, "beta": beta, "history": history}))


def load_config(run_dir):
    """{"residual": base | None, "beta": ..., "history": ...} oder None (altes reines SAC).

    Liest run.json, oder residual.json von Läufen vor der Historie (dann history = 1).
    """
    path = Path(run_dir) / "run.json"
    if path.exists():
        return json.loads(path.read_text())
    legacy = Path(run_dir) / "residual.json"
    if legacy.exists():
        old = json.loads(legacy.read_text())
        return {"residual": old["base"], "beta": old["beta"], "history": 1}
    return None
