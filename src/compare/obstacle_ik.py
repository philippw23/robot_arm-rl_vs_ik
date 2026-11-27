"""
Phase 8: Klassischer Gegner mit Hindernis: IK + Kollisionsvermeidung (velocity damping).

Plan: docs/phase8_showcase.md, Abschnitt 1.8b

Damit der Vergleich mit Residual RL fair ist, braucht die IK auch eine Hindernisvermeidung.
Sonst ist "RL weicht aus, IK nicht" ein Strohmann.

In jedem Schritt, auf dem eigenen SOLLWERT q = ctrl (nicht der gemessenen Pose: der Servo hinkt
hinterher, siehe ClosedLoopIKPolicy):
  1. Anziehung:   Δq = DLS(J_v(ee), e),  e = Ziel − ee(q), höchstens `step` Meter lang.
  2. Vermeidung:  Für jeden Punkt des Arms, der näher als d0 am Hindernis ist (nächster Punkt
                  jeder Kollisionsgeometrie, mj_geomDistance): Er darf sich dem Hindernis höchstens
                  mit  step · (d − ds)/(d0 − ds)  pro Schritt nähern. Bei d0 frei, bei ds gar nicht
                  mehr, darunter wird er weggeschoben. Was zu schnell ist, wird per DLS an genau
                  diesem Punkt herausgerechnet: Der Arm gleitet am Hindernis entlang.
                  (Velocity damping, Faverjon & Tournassoud 1987; Standard in der Praxis.)
  3. Ausweichen:  Steckt der Arm fest (blockiert, Ziel noch weit), wird der blockierte Punkt
                  tangential nach oben über das Hindernis geführt.
  4. Aktion = Δq / max_delta, als Ganzes skaliert (Richtung bleibt erhalten).

Warum nicht das klassische Potentialfeld (Khatib 1986, Abstoßung ~ 1/d − 1/d0)? Ausprobiert:
Weil das Ziel bis 5 cm an das Hindernis heranreicht, liegt es im Abstoßungsbereich, und Anziehung
und Abstoßung heben sich kurz vor dem Ziel auf (≈ 50 % Erfolg). Velocity damping bremst nur
die Bewegung ZUM Hindernis hin und hat dieses Gleichgewicht nicht.

Abstände (Tuning auf 60 Zielen, Seeds 20 000 …): ds = 2 cm reicht für den PLAN, aber der echte Arm
weicht durch die Servo-Verzögerung (jedes Gelenk hinkt anders hinterher) um 2–2.5 cm davon ab und
streift das Hindernis in ~90 % der Episoden. Mit ds = 5 cm: 88 % Erfolg, 2 % Kollisionen. Preis:
Ziele sehr nah am Hindernis sind mit dieser Sicherheitsmarge nicht mehr erreichbar.

Die Hindernisposition kommt aus obs (wie bei SAC, ggf. verrauscht). Der Radius steht auch in obs;
mj_geomDistance liest ihn aus env.model, wo das Env genau diesen Wert eingetragen hat.
"""

import mujoco
import numpy as np

from envs.ur5e_obstacle_env import OBS_DIM


def dls(J, v, lam):
    return J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(J.shape[0]), v)


class IKAvoidPolicy:
    name = "IK avoid"
    obs_dim = OBS_DIM

    def __init__(self, step=0.02, d0=0.12, ds=0.05, lam=0.05, passes=2):
        self.step = step        # [m] maximale ee-Bewegung des Sollwerts pro Schritt
        self.d0 = d0            # [m] ab hier wird die Annäherung gebremst
        self.ds = ds            # [m] Sicherheitsabstand: hier ist keine Annäherung mehr erlaubt
        self.lam = lam          # DLS-Dämpfung
        self.passes = passes    # Korrekturdurchläufe (eine Korrektur kann einen anderen Punkt nähern)
        self._model = None

    def reset(self, env, obs):
        if self._model is not env.model:
            self._model = env.model
            self._data = mujoco.MjData(env.model)       # eigene Kopie: ändert env.data nicht
            self._jacp = np.zeros((3, env.model.nv))

    def _jac(self, point, body):
        mujoco.mj_jac(self._model, self._data, self._jacp, None, point, body)
        return self._jacp[:, :6].copy()

    def _close_points(self, env, center):
        """[(Jacobi 3×6, Normale vom Hindernis weg, Abstand)] für alle Arm-Geometrien < d0."""
        m, d = self._model, self._data
        fromto = np.zeros(6)
        out = []
        for g in env.arm_geoms:
            dist = mujoco.mj_geomDistance(m, d, g, env.obstacle_geom, self.d0, fromto)
            if dist >= self.d0:
                continue
            p = fromto[:3].copy()                        # nächster Punkt auf dem Arm
            n = p - center
            n /= np.linalg.norm(n) + 1e-12
            out.append((self._jac(p, m.geom_bodyid[g]), n, dist))
        return out

    def act(self, env, obs):
        m, d = self._model, self._data
        d.qpos[:6] = env.data.ctrl
        d.mocap_pos[env.obstacle_mocap] = obs[21:24]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)                           # mj_jac braucht cdof / subtree_com
        center = obs[21:24].astype(float)

        # 1. Anziehung
        ee = d.site_xpos[env.site_id].copy()
        e = obs[15:18].astype(float) - ee
        dist_goal = np.linalg.norm(e)
        if dist_goal > self.step:
            e *= self.step / dist_goal
        J_ee = self._jac(ee, m.site_bodyid[env.site_id])
        dq = dls(J_ee, e, self.lam)

        # 2. Annäherung an das Hindernis begrenzen
        close = self._close_points(env, center)
        for _ in range(self.passes):
            for J, n, dist in close:
                allowed = self.step * (dist - self.ds) / (self.d0 - self.ds)   # < 0: wegschieben
                approach = -(n @ (J @ dq))
                if approach > allowed:
                    dq += dls(J, (approach - allowed) * n, self.lam)

        # 3. Ausweichen, wenn blockiert
        progress = (J_ee @ dq) @ e / (np.linalg.norm(e) + 1e-12)
        if close and dist_goal > 0.03 and progress < 0.2 * np.linalg.norm(e):
            J, n, _ = min(close, key=lambda c: c[2])
            up = np.array([0.0, 0.0, 1.0])
            t = up - (up @ n) * n                       # tangential, nach oben
            if np.linalg.norm(t) < 0.3:                 # Hindernis direkt unter/über dem Punkt
                t = np.cross(n, e)
            t /= np.linalg.norm(t) + 1e-12
            dq += dls(J, self.step * t, self.lam)

        a = dq / env.max_delta
        largest = np.max(np.abs(a))
        return a / largest if largest > 1 else a
