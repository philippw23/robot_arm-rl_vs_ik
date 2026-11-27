"""
Phase 8: Domain randomization. Jede Episode bekommt zufällig andere Bedingungen.

Plan: docs/phase8_showcase.md, Abschnitt 1.8
Tests: python -m pytest tests/test_randomize.py -v

Warum: Der erste Residual-Agent (nur unter `nominal` trainiert) hat unter Sensorrauschen und
ohne Schwerkraftkompensation kaum geholfen (85 % / 88 %, wie die reine IK). Er lernt nur zu
korrigieren, was er im Training sieht. Also zeigen wir ihm im Training genau diese Störungen.

Pro Episode (gewürfelt mit env.np_random, also reproduzierbar über den Seed):
  Sensorrauschen:              mit p_noise:   σ ~ U(0, max_noise) auf jedem Beobachtungswert
                               sonst σ = 0
  Schwerkraftkompensation aus: mit p_no_gravcomp
Die Bereiche decken die Benchmark-Bedingungen ab (noise: σ = 5 mm, no_gravcomp), mit Reserve.

Reihenfolge der Wrapper:  Monitor(ResidualIKWrapper(DomainRandomization(Env)))
  → die IK-Basis im Residual-Wrapper sieht die VERRAUSCHTE Beobachtung, wie im Benchmark.

Hinweis: Der Agent sieht nicht, ob die Kompensation aus ist. Er muss es am Verhalten merken
(der Arm hängt durch, goal − ee schrumpft langsamer). Das ist Absicht: Auf einem echten Roboter
kennt man den Modellfehler auch nicht.
"""

import gymnasium as gym
import numpy as np


class DomainRandomization(gym.Wrapper):

    def __init__(self, env, p_noise=0.5, max_noise=0.008, p_no_gravcomp=0.5):
        super().__init__(env)
        self.p_noise = p_noise
        self.max_noise = max_noise
        self.p_no_gravcomp = p_no_gravcomp
        self.noise_std = 0.0

    def _noisy(self, obs):
        if self.noise_std == 0:
            return obs
        rng = self.unwrapped.np_random
        return (obs + rng.normal(0, self.noise_std, size=obs.shape)).astype(np.float32)

    def _info(self, info):
        info["noise_std"] = self.noise_std
        info["gravity_compensation"] = self.unwrapped.gravity_compensation
        return info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Würfeln NACH env.reset: Erst dann ist np_random mit dem Seed initialisiert. Die
        # Physik hat noch nicht begonnen, das Umschalten der Kompensation wirkt also ab Schritt 1.
        rng = self.unwrapped.np_random
        self.noise_std = float(rng.uniform(0, self.max_noise)) if rng.random() < self.p_noise else 0.0
        self.unwrapped.gravity_compensation = bool(rng.random() >= self.p_no_gravcomp)
        return self._noisy(obs), self._info(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._noisy(obs), reward, terminated, truncated, self._info(info)
