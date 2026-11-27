"""
Phase 8: Reaching mit Hindernis. Eine Kugel liegt zwischen Start und Ziel.

Plan:  docs/phase8_showcase.md, Abschnitt 1.8b
Tests: python -m pytest tests/test_obstacle.py -v

Unterschiede zu UR5eReachEnv:
  Szene:        scene_obstacle.xml, graue Kugel (mocap, MIT Kollision: der Arm wird aufgehalten)
  Beobachtung:  21 Werte wie bisher + Hindernis-Mitte (3) + Radius (1) + Mitte − ee (3) = 28
                (angehängt, damit obs[0:21] gleich bleibt und die IK-Policies unverändert laufen)
  Belohnung:    wie bisher − collision_penalty in jedem Schritt, in dem der Arm das Hindernis berührt
  Ende:         wie bisher. Kollision beendet die Episode NICHT. Sonst lohnt sich "früh
                anstoßen", weil dann keine negativen Abstands-Belohnungen mehr kommen.
  info:         + "collision" (bool), "clearance" (kleinster Abstand Arm ↔ Hindernis [m])

Platzierung (sonst liegt das Hindernis meist irgendwo, wo es nicht stört):
  Mitte = Punkt auf der Strecke Start-ee → Ziel (bei 35–65 %), plus seitlicher Versatz bis 3 cm.
  Verworfen wird, wenn die Kugel zu nah an Start oder Ziel liegt, den Arm in der Startpose oder
  in der Zielpose (goal_q) berührt, oder dem Boden zu nah ist. Passt nichts, neues Ziel würfeln.
  Folge: Ziele in diesem Env sind im Mittel weiter weg als in UR5eReachEnv.
"""

from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from envs.ur5e_reach_env import UR5eReachEnv

SCENE_OBSTACLE = str(Path(__file__).resolve().parents[2]
                     / "assets/universal_robots_ur5e/scene_obstacle.xml")
OBS_DIM = 28


class ObstacleReachEnv(UR5eReachEnv):
    scene = SCENE_OBSTACLE

    def __init__(self, radius_range=(0.05, 0.08), clearance_start_goal=0.05,
                 collision_penalty=1.0, **kwargs):
        super().__init__(**kwargs)
        self.radius_range = radius_range
        self.clearance_start_goal = clearance_start_goal
        self.collision_penalty = collision_penalty

        self.obstacle_geom = self.model.geom("obstacle").id
        self.obstacle_mocap = self.model.body_mocapid[self.model.body("obstacle").id]
        # Kollisionsgeometrie des Arms: alles mit Kollision, was nicht Welt/Boden oder Hindernis ist
        self.arm_geoms = [g for g in range(self.model.ngeom)
                          if self.model.geom_contype[g] and self.model.geom_bodyid[g] != 0
                          and g != self.obstacle_geom]
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), dtype=np.float32)
        self.obstacle_pos = np.array([0.0, 0.0, -5.0])
        self.obstacle_radius = 0.07

    # --- Beobachtung, Abstand -----------------------------------------------------
    def _get_obs(self):
        base = super()._get_obs()
        return np.concatenate([base, self.obstacle_pos, [self.obstacle_radius],
                               self.obstacle_pos - self.ee_pos()]).astype(np.float32)

    def clearance(self, data=None):
        """Kleinster Abstand zwischen Arm und Hindernis [m] (negativ = Durchdringung)."""
        data = self.data if data is None else data
        dmax = 1.0
        return min(mujoco.mj_geomDistance(self.model, data, g, self.obstacle_geom, dmax, None)
                   for g in self.arm_geoms)

    def _get_info(self):
        info = super()._get_info()
        clear = self.clearance()
        info["clearance"] = clear
        info["collision"] = bool(clear < 1e-3)
        return info

    # --- Platzierung ----------------------------------------------------------------
    def _set_obstacle(self, pos, radius):
        self.obstacle_pos = np.asarray(pos, dtype=float)
        self.obstacle_radius = float(radius)
        self.data.mocap_pos[self.obstacle_mocap] = self.obstacle_pos
        self.model.geom_size[self.obstacle_geom, 0] = self.obstacle_radius

    def _clear_of_arm(self, q, margin=0.02):
        """Berührt das Hindernis den Arm in der Pose q nicht? (Nur Kinematik, data wird repariert.)"""
        q_saved = self.data.qpos.copy()
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        ok = self.clearance() > margin
        self.data.qpos[:] = q_saved
        mujoco.mj_kinematics(self.model, self.data)
        return ok

    def _try_place(self, start, tries=20):
        goal = self.goal_pos
        d = goal - start
        length = np.linalg.norm(d)
        for _ in range(tries):
            r = self.np_random.uniform(*self.radius_range)
            if length < 2 * (r + self.clearance_start_goal):
                return False
            side = np.cross(d, self.np_random.normal(size=3))
            side /= np.linalg.norm(side) + 1e-12
            c = start + self.np_random.uniform(0.35, 0.65) * d + self.np_random.uniform(0, 0.03) * side
            if (np.linalg.norm(c - start) < r + self.clearance_start_goal
                    or np.linalg.norm(c - goal) < r + self.clearance_start_goal
                    or c[2] < r + 0.02):
                continue
            self._set_obstacle(c, r)
            if self._clear_of_arm(self.data.qpos.copy()) and self._clear_of_arm(self.goal_q):
                return True
        return False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        start = self.ee_pos()
        while not self._try_place(start):
            self.goal_q, self.goal_pos = self._sample_goal()
            self.data.mocap_pos[0] = self.goal_pos
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), self._get_info()

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if info["collision"]:
            reward -= self.collision_penalty
        return obs, reward, terminated, truncated, info
