# UR5e Reaching: Inverse Kinematics vs. Reinforcement Learning

A learning project: build a MuJoCo environment around a Universal Robots UR5e, implement
forward kinematics (FK) and inverse kinematics (IK) from scratch, plan start → goal motions,
train an RL policy for the same task, and compare both approaches fairly.

> **Learning rule for this project:** write the code yourself. Use libraries (MuJoCo's own
> Jacobian, `mink`, Stable-Baselines3) only to *check* your own implementation, or after you
> understand what they do.

---

## Progress checklist

- [ ] Phase 0: Setup and MuJoCo basics
- [ ] Phase 1: Forward kinematics
- [ ] Phase 2: Jacobian and singularities
- [ ] Phase 3: IK solvers (analytical + numerical)
- [ ] Phase 4: Trajectory from start to goal
- [ ] Phase 5: Gymnasium environment
- [ ] Phase 6: RL agent
- [ ] Phase 7: Comparison and write-up
- [ ] Phase 8: Finish, video, LinkedIn post ([docs/phase8_showcase.md](docs/phase8_showcase.md))

---

## Why the UR5e

- **6 DOF:** exactly enough for a full 6D pose (position + orientation), so no redundancy
  to worry about at the start.
- **Closed-form IK exists:** UR arms have three parallel axes (joints 2, 3, 4) and a wrist
  with crossing axes, so you can derive an exact solution with up to **8 solutions**.
  This gives you an exact reference to check your numerical solver against.
- **Industrial standard:** lots of documentation, official DH parameters, real-world relevance.
- **Ready-made model:** available in [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  as `universal_robots_ur5e`.

Other options for later: Franka Panda (7 DOF, nullspace IK), KUKA iiwa 14, Kinova Gen3,
SO-ARM100 (cheap real hardware, 5 DOF).

---

## Project structure

```
robot_arm-rl_vs_ik/
├── ROADMAP.md
├── assets/
│   └── universal_robots_ur5e/   # copied from MuJoCo Menagerie (+ your own scene with target)
├── tests/                       # FK vs MuJoCo, Jacobian vs mj_jacSite, IK round-trips
├── notebooks/                   # experiments and plots
└── src/                         # all source code
    ├── kinematics/
    │   ├── fk.py                # your FK (DH or PoE)
    │   ├── jacobian.py          # your Jacobian
    │   ├── ik_analytical.py     # closed-form UR IK (8 solutions)
    │   └── ik_numerical.py      # transpose / pinv / damped least squares
    ├── planning/
    │   └── trajectory.py        # Cartesian + joint-space interpolation, minimum-jerk timing
    ├── envs/
    │   └── ur5e_reach_env.py    # Gymnasium env wrapping MuJoCo
    ├── rl/
    │   ├── train.py
    │   └── evaluate.py
    └── compare/
        └── benchmark.py         # same targets, both methods, same metrics
```

---

## Phase 0: Setup and MuJoCo basics

### Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install mujoco numpy matplotlib gymnasium stable-baselines3
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git C:\temp\menagerie
# then copy C:\temp\menagerie\universal_robots_ur5e into .\assets\
```

Quick test: `python -m mujoco.viewer --mjcf=assets/universal_robots_ur5e/scene.xml`

### Concepts to learn

| Concept | What to understand |
|---|---|
| `MjModel` vs `MjData` | `MjModel` holds the fixed description (geometry, masses, joint limits). `MjData` holds the changing state (`qpos`, `qvel`, `ctrl`) and computed results (`xpos`, `xmat`, `site_xpos`). |
| MJCF tree | `<worldbody>` → nested `<body>` → `<joint>`, `<geom>`, `<inertial>`, `<site>`. **The nesting of bodies is the kinematic chain.** |
| `<default>` classes | How the Menagerie file shares joint, geom and actuator settings. |
| Actuators | `motor` = torque command; `position` / `general` with gains = built-in PD controller. Find out which type the UR5e model uses and what `kp` it has. |
| Sites | Massless markers. Find the end-effector site in the UR5e model (look for a site on the last body, e.g. `attachment_site`). |
| `mj_step` / `mj_forward` / `mj_kinematics` | Full physics step vs. computing all derived quantities vs. positions only. `mj_kinematics` is exactly FK. |
| Keyframes | `<keyframe>` stores named configurations (e.g. a `home` pose). Reset with `mj_resetDataKeyframe`. |
| Viewer | `mujoco.viewer.launch_passive` lets you step the simulation yourself while watching. |

### Exercises

1. Read through `ur5e.xml` and draw the body tree on paper: body names, joint names, joint axes, and the `pos`/`quat` offset of each body relative to its parent.
2. Write your own `scene_reach.xml` that `<include>`s the UR5e and adds a **target**: a small sphere (a `mocap` body, so you can move it from Python), with `contype="0" conaffinity="0"` so it doesn't collide.
3. Write a script that sets `qpos` by hand, calls `mj_forward`, and prints the end-effector position and rotation matrix.
4. Write a script that drives the arm to a joint configuration through `data.ctrl` and watch it in the passive viewer.

✅ **Checkpoint:** you can explain why changing `qpos` changes nothing visible until you call
`mj_forward`, and what `ctrl` means for the actuator type the UR5e uses.

---

## Phase 1: Forward kinematics

### Math

Chain **homogeneous transforms** T ∈ SE(3):

```
T = [ R  p ]      T_0^6(q) = T_1(q1) · T_2(q2) · … · T_6(q6)
    [ 0  1 ]
```

Two ways to describe the chain:

**a) Denavit–Hartenberg (DH)**: 4 parameters per joint (θ, d, a, α):

```
T_i = Rot_z(θ_i) · Trans_z(d_i) · Trans_x(a_i) · Rot_x(α_i)
```

Official UR5e DH parameters (from Universal Robots):

| Joint | a [m] | d [m] | α [rad] |
|---|---|---|---|
| 1 | 0 | 0.1625 | π/2 |
| 2 | −0.425 | 0 | 0 |
| 3 | −0.3922 | 0 | 0 |
| 4 | 0 | 0.1333 | π/2 |
| 5 | 0 | 0.0997 | −π/2 |
| 6 | 0 | 0.0996 | 0 |

**b) Product of Exponentials (PoE)**, from Lynch & Park:

```
T(q) = e^[S1]q1 · e^[S2]q2 · … · e^[S6]q6 · M
```

M is the end-effector pose at q = 0; S_i = (ω_i, v_i) is the screw axis of joint i in the
base frame. This is closer to how MuJoCo stores the model (joint axis + body offsets).

⚠️ **Watch out:** the DH zero configuration and base frame usually **don't match** the MuJoCo model
(different joint zero offsets, different base orientation, different tool frame). Finding and
fixing these differences is part of the exercise, and it teaches you a lot about frames.

### Exercises

1. Implement `fk_dh(q)` with the table above.
2. Implement `fk_poe(q)` by reading the screw axes and M **from the MuJoCo model** (`model.body_pos`, `model.body_quat`, `model.jnt_axis`) at q = 0.
3. Test both against `data.site_xpos` / `data.site_xmat` for 1000 random configurations. Write it as a test in `tests/`.

✅ **Checkpoint:** largest position error < 1e-6 m and rotation error < 1e-6 rad (for DH:
after the base and tool offsets are fixed).

---

## Phase 2: Jacobian and singularities

### Math

The Jacobian maps joint velocities to end-effector velocity (the "twist"):

```
[ v ]  =  J(q) · q̇          J ∈ R^(6×6) for the UR5e
[ ω ]
```

Geometric Jacobian, column i for a revolute joint (z_i = joint axis, p_i = a point on the axis,
both in world frame):

```
J_i = [ z_i × (p_ee − p_i) ]
      [ z_i               ]
```

### UR singularities (learn to recognize all three)

1. **Wrist singularity:** q5 = 0 → the axes of joints 4 and 6 line up.
2. **Elbow singularity:** q3 = 0 → the arm is stretched out straight (edge of the workspace).
3. **Shoulder singularity:** the wrist center lies on the axis of joint 1.

Tools to analyze them: singular values from `np.linalg.svd(J)`, the condition number, and
**manipulability** w = √det(J·Jᵀ).

### Exercises

1. Compute J three ways: (a) analytically with the formula above, (b) by finite differences of your FK, (c) with MuJoCo's `mujoco.mj_jacSite`. All three should agree.
2. Plot manipulability while sweeping q5 from −π to π, then q3. Where does it drop to 0?
3. Visualize the velocity ellipsoid (from the SVD of the linear part J_v) at a few poses.

✅ **Checkpoint:** you can explain why `det(J) = 0` means "some end-effector directions can't be
reached by any joint velocity", and name the UR5e's three singularity types.

---

## Phase 3: IK solvers

Goal: given a target pose T_goal, find q with FK(q) = T_goal.

### 3a. Analytical IK (UR closed form)

Derivation outline (see Hawkins, *"Analytic Inverse Kinematics for the Universal Robots UR-5/UR-10
Arms"*, 2013, a short free PDF):

1. **q1:** from the position of the wrist center (back off along the tool z-axis by d6). Two solutions (shoulder left/right).
2. **q5:** from the geometry around the axis of joint 1. Two solutions (wrist up/down).
3. **q6:** from the orientation (undefined at the wrist singularity, sin q5 = 0).
4. **q3:** joints 2, 3, 4 form a **planar 3R arm**, so use the law of cosines. Two solutions (elbow up/down).
5. **q2, q4:** from the remaining planar geometry.

→ up to 2 × 2 × 2 = **8 solutions**. Check each with FK.

### 3b. Numerical IK (iterative)

Pose error, written as a 6-vector:

```
e_pos = p_goal − p_current
e_rot = log(R_goal · R_currentᵀ)   (axis-angle vector; or use quaternions, mju_subQuat)
e = [e_pos; e_rot]
```

Implement these in order. Each one fixes a weakness of the one before:

| Method | Update rule | Property |
|---|---|---|
| Jacobian transpose | Δq = α · Jᵀ e | Simple and stable, but slow |
| Pseudoinverse | Δq = J⁺ e | Fast, but blows up near singularities |
| **Damped least squares (DLS / Levenberg–Marquardt)** ⭐ | Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e | Robust; the standard choice in practice |
| Adaptive damping | λ grows as manipulability shrinks | Best of both |

Extras:
- **Joint limits:** clamping vs. limit-aware methods.
- **Weighting:** position vs. orientation error have different units (m vs. rad). Use a weight matrix W.
- **Stopping rules:** error tolerance, max iterations, step size limit.
- **Warm start:** start from the current q, which matters a lot for trajectories (Phase 4).

### Exercises

1. Implement the analytical IK and check: FK(IK(T)) == T for all 8 solutions, over 1000 random reachable poses (generate T = FK(q_random)).
2. Implement transpose, pinv and DLS. Plot error vs. iteration for each, starting (a) far from the goal and (b) near a wrist singularity.
3. Compare: which of the 8 analytical solutions does DLS converge to, depending on the start configuration?

✅ **Checkpoint:** you can explain the role of λ in DLS as a trade-off between accuracy and
step size near singularities. (Hint: write J as UΣVᵀ and look at σ / (σ² + λ²).)

**Reading:** Buss, *"Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and
Damped Least Squares Methods"*; Lynch & Park, *Modern Robotics*, Ch. 6.

---

## Phase 4: Trajectory from start to goal

IK alone only finds the goal configuration. To *move* from start to end you need a path and timing.

### Timing: minimum-jerk profile

```
τ = t / T,   s(τ) = 10τ³ − 15τ⁴ + 6τ⁵     (s goes 0 → 1, zero velocity and acceleration at both ends)
```

### Two strategies (implement both, then compare)

1. **Joint-space:** q_goal = IK(T_goal), then q(t) = q_start + s(t)·(q_goal − q_start).
   Smooth in the joints, but the end-effector moves along a *curved* path in Cartesian space.
2. **Cartesian space:** p(t) = p_start + s(t)·(p_goal − p_start), with orientation from **slerp**
   between the two quaternions. Solve IK at every waypoint, warm-starting from the previous solution.
   The end-effector moves in a straight line, but it can run into singularities partway.

### Control in MuJoCo

Send q(t) as position targets to `data.ctrl` (if the actuators are position-controlled), or
compute torques yourself (PD + gravity compensation via `data.qfrc_bias`). Observe the tracking error.

✅ **Checkpoint:** plot the end-effector paths of both strategies in 3D for the same start and goal.
Explain the difference.

---

## Phase 5: Gymnasium environment

Defining the MDP is the most important RL design work. Decide on each item and **write down why**.

| Design decision | Options to consider |
|---|---|
| **Task** | Start with position-only reaching (3D target), add orientation later |
| **Observation** | `qpos`, `qvel`, ee position, target position, (target − ee). Normalize? sin/cos of angles? |
| **Action** | Torques / absolute joint targets / **delta joint targets** (recommended start), scaled to [−1, 1] |
| **Reward** | Dense −‖e‖, plus an action/velocity penalty and a success bonus. Or sparse + HER. How could the agent game it? |
| **Reset** | Random start q near `home`, random **reachable** target (= FK of a random q) |
| **Termination** | Success (‖e‖ < 1 cm, maybe held for N steps), time limit (truncation) |
| **`frame_skip`** | Number of physics steps per policy step (control frequency) |

⚠️ **Fair comparison:** IK and RL must use **the same actuator interface, control frequency and
target set**. Plan for that now.

### Exercises

1. Implement `reset()`, `step()`, `render()` and the `observation_space`/`action_space`.
2. Run `gymnasium.utils.env_checker.check_env(env)`.
3. Run a random policy and a "cheating" policy that uses your IK. The IK policy should get a high reward; if it doesn't, the reward is wrong.

✅ **Checkpoint:** the IK policy reaches the target inside the env, and the random policy doesn't.

---

## Phase 6: RL agent

### Math to learn

- MDP, return G_t, value functions V(s) / Q(s,a), Bellman equation
- **Policy gradient theorem:** ∇J(θ) = E[ ∇ log π_θ(a|s) · A(s,a) ]
- **PPO:** clipped surrogate objective, GAE(λ). On-policy, stable, needs a lot of data.
- **SAC** ⭐: maximum-entropy objective, twin Q-networks, automatic temperature α. Off-policy, uses data efficiently; a good fit for continuous reaching.
- **HER:** relabels failed episodes with the goal that was actually reached (for sparse rewards).

### Approach

1. Train SAC with Stable-Baselines3 to confirm the env works. Track success rate and mean final distance in TensorBoard.
2. Run ≥ 3 seeds and plot the mean ± std.
3. Optional (best learning effect): write SAC or PPO yourself, using CleanRL's single-file implementations as reference.
4. Ablations: dense vs. sparse+HER, delta vs. absolute actions, with vs. without velocity in the observation.

✅ **Checkpoint:** the success rate converges over seeds, and you can explain every term in the SAC loss.

**Reading:** OpenAI *Spinning Up in Deep RL*; Sutton & Barto, Ch. 13; Haarnoja et al., *Soft Actor-Critic* (2018).

---

## Phase 7: Comparison

Run both methods on a **fixed set of targets** (e.g. 500, generated from one seed), with the same
start configurations:

| Metric | What it shows |
|---|---|
| Success rate, final position / orientation error | Accuracy |
| Time to reach the target | Speed |
| End-effector path length, joint path length | Efficiency |
| Jerk, peak joint velocity / torque | Smoothness and safety |
| Joint-limit and self-collision violations | Constraint handling |
| Compute time per control step | Real-time feasibility |
| Targets near singularities | Robustness |
| Sensor noise, changed link masses, pushes during motion | Robustness when the model is wrong |
| Targets outside the training region | Generalization |
| Setup cost: derivation time vs. training hours | The practical trade-off |

**Likely result (test it!):** IK is more precise and needs no training, but it depends on an exact
model. RL is less precise but can handle disturbances better and can be extended to goals that are
hard to write as IK, such as avoiding obstacles.

**Possible extensions:** residual RL (RL learns a correction on top of IK), obstacle avoidance,
domain randomization, moving targets, switching to the Panda (7 DOF, nullspace IK).

---

## Core resources

- MuJoCo docs: *Overview*, *XML Reference*, *Python bindings* (mujoco.readthedocs.io), official tutorial Colab
- MuJoCo Menagerie: `universal_robots_ur5e`
- Lynch & Park, *Modern Robotics* (free PDF + Coursera course), Ch. 3–6
- Hawkins (2013), *Analytic Inverse Kinematics for the Universal Robots UR-5/UR-10 Arms*
- Buss, *Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and DLS*
- OpenAI Spinning Up, CleanRL, Stable-Baselines3 docs

---

## Notes / log

_Use this section for your own notes, decisions and results as you go._
