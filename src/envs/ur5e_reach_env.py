"""
Phase 5: Gymnasium-Environment für die Reaching-Aufgabe mit dem UR5e.

Lektion: docs/phase5_gym_env.md
Tests:   python -m pytest tests/test_reach_env.py -v

Aufgabe (MDP):
  Zustand:   Gelenkwinkel, -geschwindigkeiten, Endeffektor-Position, Zielposition
  Aktion:    6 Werte in [-1, 1] → ÄNDERUNG des Sollwerts jedes Gelenks (delta joint targets)
  Belohnung: −Abstand zum Ziel − kleine Strafe für große Aktionen + Bonus bei Erfolg
  Ende:      Erfolg (Abstand < 1 cm)  oder  Zeitlimit (max_steps)
"""

import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from kinematics.fk import fk

# Pfad relativ zu DIESER Datei, damit das Env von überall aus funktioniert
SCENE = str(Path(__file__).resolve().parents[2] / "assets/universal_robots_ur5e/scene_reach.xml")
HOME = np.array([-np.pi / 2, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])


class UR5eReachEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}
    scene = SCENE        # Unterklassen können eine andere Szene laden (z. B. mit Hindernis)

    def __init__(self, render_mode=None, frame_skip=10, max_steps=200, max_delta=0.05,
                 success_threshold=0.01, start_noise=0.3, goal_range=0.8,
                 gravity_compensation=True):
        """
        Args:
            render_mode:          None, "human" (Viewer) oder "rgb_array" (Bild als Array)
            frame_skip:           Physik-Schritte pro env.step(). 10 × 2 ms = 20 ms → 50 Hz
            max_steps:            Zeitlimit pro Episode (200 × 20 ms = 4 s)
            max_delta:            Aktion 1.0 verschiebt den Sollwert um so viel [rad] pro Schritt
            success_threshold:    Erfolg, wenn Abstand < diesem Wert [m]
            start_noise:          Start = HOME + Zufall in [−start_noise, start_noise] pro Gelenk
            goal_range:           Ziel = fk(HOME + Zufall in [−goal_range, goal_range])
            gravity_compensation: qfrc_applied = qfrc_bias in jedem Physik-Schritt (wie Phase 4)
        """
        self.model = mujoco.MjModel.from_xml_path(self.scene)
        self.data = mujoco.MjData(self.model)
        self.site_id = self.model.site("attachment_site").id

        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.max_delta = max_delta
        self.success_threshold = success_threshold
        self.start_noise = start_noise
        self.goal_range = goal_range
        self.gravity_compensation = gravity_compensation

        # Grenzen der Aktuator-Sollwerte (aus der XML, ctrlrange)
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        # action_space und observation_space festlegen
        #   action:      Box, 6 Werte in [-1, 1], dtype np.float32
        #   observation: Box, 21 Werte, Grenzen -np.inf … np.inf, dtype np.float32
        self.action_space = spaces.Box(-1,1,(6,),dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (21,), dtype=np.float32)

        self.goal_q = HOME.copy()               # Ziel als Gelenkwinkel (nur für die IK-Policy)
        self.goal_pos = fk(HOME)[:3, 3]         # Ziel als Position (das sieht der Agent)
        self.steps = 0                          # Schritte in der aktuellen Episode
        self._viewer = None
        self._renderer = None

    @property
    def dt(self):
        """Dauer eines env.step() in Sekunden."""
        return self.model.opt.timestep * self.frame_skip

    def ee_pos(self):
        """Aktuelle Endeffektor-Position (Kopie!)."""
        return self.data.site_xpos[self.site_id].copy()

    # --- Übung 2 ---------------------------------------------------------------
    def _get_obs(self):
        """[qpos (6), qvel (6), ee_pos (3), goal_pos (3), goal_pos − ee_pos (3)] als float32."""
        ee = self.ee_pos()
        return np.concatenate([
            self.data.qpos,           # 6  Gelenkwinkel
            self.data.qvel,           # 6  Gelenkgeschwindigkeiten
            ee,                       # 3  Endeffektor-Position
            self.goal_pos,            # 3  Zielposition
            self.goal_pos - ee,       # 3  Vektor vom Endeffektor zum Ziel
        ]).astype(np.float32)         # = 21 Werte

    def _get_info(self):
        """{"distance": Abstand EE ↔ Ziel (float), "is_success": distance < success_threshold}"""
        distance = float(np.linalg.norm(self.goal_pos - self.ee_pos()))
        return {"distance": distance, "is_success": distance < self.success_threshold}

    # --- Übung 3 ---------------------------------------------------------------
    def _sample_goal(self):
        """Zufälliges, erreichbares Ziel. Returns (goal_q, goal_pos).

        q = HOME + Zufall in [−goal_range, goal_range] pro Gelenk, goal_pos = fk(q)[:3, 3].
        So lange neu würfeln, bis goal_pos[2] > 0.15 (nicht zu nah am Boden).
        WICHTIG: self.np_random benutzen, nicht np.random! (sonst wirkt der seed nicht)
        """
        while(True):
            q = HOME + self.np_random.uniform(-self.goal_range, self.goal_range, 6)
            goal_pos = fk(q)[:3, 3]
            if(goal_pos[2] > 0.15):
                break
        
        return (q, goal_pos)

    def reset(self, *, seed=None, options=None):
        """Neue Episode. Returns (obs, info).

        1. super().reset(seed=seed)              ← initialisiert self.np_random
        2. mujoco.mj_resetData(...)              ← Zeit, Geschwindigkeiten, Kräfte auf 0
        3. Startpose q0 = HOME + Zufall (start_noise) in qpos UND ctrl schreiben
        4. Ziel würfeln, rote Kugel dorthin setzen: self.data.mocap_pos[0] = goal_pos
        5. mujoco.mj_forward(...)                ← site_xpos usw. aktualisieren
        6. self.steps = 0
        """
        super().reset(seed=seed)                          # 1. legt self.np_random an
        mujoco.mj_resetData(self.model, self.data)        # 2. Zeit, qvel, Kräfte = 0

        # 3. Startpose: HOME + kleiner Zufall (start_noise, NICHT goal_range)
        q0 = HOME + self.np_random.uniform(-self.start_noise, self.start_noise, 6)
        self.data.qpos[:] = q0                            #    Arm steht dort
        self.data.ctrl[:] = q0                            #    Servo will auch dort bleiben

        # 4. Ziel würfeln (goal_q UND goal_pos) und die rote Kugel dorthin setzen
        self.goal_q, self.goal_pos = self._sample_goal()
        self.data.mocap_pos[0] = self.goal_pos

        mujoco.mj_forward(self.model, self.data)          # 5. site_xpos usw. neu berechnen
        self.steps = 0                                    # 6.
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

    # --- Übung 4 ---------------------------------------------------------------
    def step(self, action):
        """Ein Policy-Schritt. Returns (obs, reward, terminated, truncated, info).

        1. action auf [-1, 1] begrenzen
        2. neuer Sollwert: ctrl + max_delta · action, begrenzt auf [ctrl_low, ctrl_high]
        3. frame_skip Physik-Schritte (mit Schwerkraftkompensation, falls aktiviert)
        4. reward = −distance − 0.01 · Σ action²,   bei Erfolg zusätzlich +10
        5. terminated = Erfolg,   truncated = steps >= max_steps
        """
        action = np.clip(action, -1, 1)
        self.data.ctrl[:] = np.clip(self.data.ctrl + self.max_delta * action, self.ctrl_low, self.ctrl_high)

        for _ in range(self.frame_skip):
            if self.gravity_compensation:
                self.data.qfrc_applied[:] = self.data.qfrc_bias

            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        info = self._get_info()
        reward = -info["distance"] - 0.01 * np.sum(action**2)

        if info["is_success"]:
            reward += 10

        terminated = info["is_success"]
        
        truncated = self.steps >= self.max_steps

        if self.render_mode == "human":
            self.render()

        return self._get_obs(), reward, terminated, truncated, info

    # --- Übung 5 (fertig) ------------------------------------------------------
    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                import mujoco.viewer  # pylint: disable=import-outside-toplevel
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            time.sleep(self.dt)   # Echtzeit: ein env.step() dauert self.dt Sekunden
            return None
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 480, 640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
