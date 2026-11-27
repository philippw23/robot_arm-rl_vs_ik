"""
Phase 8: Beobachtungs-Historie. Der Agent sieht die letzten k Beobachtungen statt nur der aktuellen.

Plan: docs/phase8_showcase.md, Abschnitt 1.8
Tests: python -m pytest tests/test_history.py -v

Warum: Mit Domain Randomization (60k Schritte) wurde der Residual-Agent unter Sensorrauschen
SCHLECHTER (85 % → 70 %), und der Ruck stieg. Aus einem einzelnen verrauschten Schritt kann er
Rauschen nicht von echter Bewegung unterscheiden und reagiert darauf. Mit k Schritten kann er
mitteln, und er kann sehen, ob der Arm durchhängt (Schwerkraftkompensation aus), was in einem
einzelnen Schritt nicht sichtbar ist.

Stapel = [neueste, vorletzte, …], k · d Werte. Nach dem Reset wird der Stapel mit der ersten
Beobachtung gefüllt (es gibt noch keine Vergangenheit).

Reihenfolge der Wrapper:  Monitor(ObsHistory(ResidualIKWrapper(DomainRandomization(Env))))
  → gestapelt wird die Beobachtung, die der Agent sieht (inklusive a_IK).
Im Benchmark baut ResidualPolicy / SACPolicy denselben Stapel mit HistoryBuffer nach.
"""

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class HistoryBuffer:
    """Die letzten k Beobachtungen, neueste zuerst, als ein Vektor."""

    def __init__(self, k):
        self.k = k
        self._frames = deque(maxlen=k)

    def reset(self, obs):
        self._frames.clear()
        for _ in range(self.k):
            self._frames.append(np.asarray(obs, dtype=np.float32))
        return self.stacked()

    def push(self, obs):
        self._frames.appendleft(np.asarray(obs, dtype=np.float32))
        return self.stacked()

    def clear(self):
        self._frames.clear()

    def stacked(self):
        return np.concatenate(self._frames).astype(np.float32)

    @property
    def empty(self):
        return not self._frames


class ObsHistory(gym.Wrapper):

    def __init__(self, env, k=4):
        super().__init__(env)
        self.buffer = HistoryBuffer(k)
        d = env.observation_space.shape[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, (k * d,), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.buffer.reset(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.buffer.push(obs), reward, terminated, truncated, info
