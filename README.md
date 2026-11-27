# UR5e Reaching: Inverse Kinematics vs. Reinforcement Learning

A UR5e robot arm in [MuJoCo](https://mujoco.org) solves the same reaching task three ways:
classical inverse kinematics written from scratch, Soft Actor-Critic (SAC) trained from scratch,
and **residual RL**, where SAC learns a correction on top of the IK controller. All of them are
compared in one benchmark under sensor noise, model error, targets outside the training area,
and obstacles.

<!-- TODO: GIF of IK vs. SAC vs. residual side by side -->

**The short version: neither approach wins, the combination does.**

| 200 targets per condition | IK, closed-loop | SAC from scratch | **Residual RL on closed-loop IK** |
|---|---|---|---|
| Time to reach the target | 0.77 s | **0.47 s** | 0.64 s |
| Holds the target: success (median error) | **100 % (0.01 mm)** | 91 ± 8 % (4.8 mm) | **100 % (0.01 mm)** |
| Success with 5 mm sensor noise | **100 %** | 99.8 % | **100 %** |
| Success without gravity compensation | **100 %** | 99.5 % | **100 %** |
| Success on targets outside the training area | **99 %** | 85 ± 2 % | **99 %** |
| Jerk (RMS, lower is smoother) | **75** | 129 | 96 |
| Training steps | none | 1,000,000 | 300,000 |

RL results are the mean (± standard deviation where it isn't ~0) over 3 training seeds. Test
targets use fixed seeds that never appear in training.

- **IK** is precise, smooth and needs no training, but it's the slowest.
- **SAC from scratch** is 39 % faster, but it moves less smoothly (72 % more jerk), can't hold
  a target reliably, and drops to 85 % success outside the area it was trained on.
- **Residual RL** keeps the IK's robustness and precision on all 3 seeds and is 17 % faster than
  the IK alone (0.77 s → 0.64 s), using less than a third of SAC's training steps. The cost:
  more jerk than plain IK and more compute per step.

---

## What's in here

The project was built phase by phase, from the math up:

| Phase | What | Code |
|---|---|---|
| 0 | The MuJoCo model, scenes, actuators | [`src/scripts/`](src/scripts/) |
| 1 | Forward kinematics with NumPy only, tested against MuJoCo | [`src/kinematics/fk.py`](src/kinematics/fk.py) |
| 2 | Jacobian, computed two independent ways, and the UR5e's singularities | [`src/kinematics/jacobian.py`](src/kinematics/jacobian.py) |
| 3 | Numerical inverse kinematics (damped least squares) | [`src/kinematics/ik_numerical.py`](src/kinematics/ik_numerical.py) |
| 4 | Trajectories in joint space and Cartesian space | [`src/planning/`](src/planning/) |
| 5 | A Gymnasium environment for the reaching task (observation, action, reward design) | [`src/envs/ur5e_reach_env.py`](src/envs/ur5e_reach_env.py) |
| 6 | SAC agent with Stable-Baselines3 | [`src/rl/train.py`](src/rl/train.py) |
| 7 | A fair benchmark: same targets, same conditions, same metrics for every policy | [`src/compare/benchmark.py`](src/compare/benchmark.py) |
| 8 | Residual RL, domain randomization, observation history, obstacles | see below |

### Phase 8: the robot-learning extensions

- **Residual RL** ([`src/rl/residual.py`](src/rl/residual.py)): the action is
  `clip(a_IK + β · a_RL, −1, 1)`. The agent sees the IK's action in its observation. Its output
  layer starts at zero, so training starts from pure IK, and for the first 20k steps only the
  critic learns (*critic burn-in*, after Silver et al. 2018). Without the burn-in, the untrained
  critic pulled the policy away from the working IK and success fell to 0 %.
- **Domain randomization** ([`src/rl/randomize.py`](src/rl/randomize.py)): per episode, random
  sensor noise and gravity compensation switched off.
- **Observation history** ([`src/rl/history.py`](src/rl/history.py)): the agent sees its last 4
  observations. Randomization alone made the agent *worse* under noise (85 % → 68 %), because a
  single noisy step can't tell noise from real motion; with the history it reached 89 % (open-loop
  base) and 100 % (closed-loop base).
- **Obstacles** ([`src/envs/ur5e_obstacle_env.py`](src/envs/ur5e_obstacle_env.py),
  [`src/compare/obstacle_ik.py`](src/compare/obstacle_ik.py)): a sphere between start and goal,
  and an IK baseline with velocity-damping collision avoidance (90 % success, 2 % collisions,
  versus 97 % collisions without avoidance).

Plan, all results and the reasoning behind each decision:
[docs/phase8_showcase.md](docs/phase8_showcase.md).

### How the benchmark is kept fair

- Every policy gets the same 200 targets (fixed seeds 20000+, never used in training).
- Under `noise`, every policy, including the IK inside the residual agent, sees the same noisy
  observation.
- Conditions: `nominal`, `hold` (stay on the target after reaching it), `noise` (5 mm sensor
  noise), `no_gravcomp` (model error: gravity compensation off), `far` (targets outside the
  training area), `obstacle`.
- Metrics: success rate, final error, time to reach, path length and straightness, joint-space
  path, peak joint velocity, jerk, compute time per step, collisions.

---

## Quickstart

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

python -m pytest                                   # 125 tests

# Train (models and TensorBoard logs go to runs/)
python src/rl/train.py --seed 0 --steps 1000000                                       # SAC from scratch
python src/rl/train.py --residual closed --randomize --history 4 --steps 300000       # residual RL
tensorboard --logdir runs                                                             # watch training

# Benchmark any trained models against the IK baselines
python -m compare.benchmark runs/sac_seed0/best_model.zip runs/residual_closed_b0.5_dr_h4_seed0/best_model.zip
```

Other training options: `--residual open` (open-loop IK as the base), `--beta` (size of the
correction), `--obstacles`. Each run saves a `run.json` that tells the benchmark how to rebuild
the policy.

Stack: Python 3.12, MuJoCo 3, Gymnasium, Stable-Baselines3, NumPy, pytest.

---

## About this project

I built this to learn robot learning from the ground up: first the classical robotics math,
then RL, then the combination of the two. Phases 0–7 (kinematics, trajectories, environment,
SAC, benchmark) I implemented myself. The Phase 8 extensions (residual RL, domain randomization,
observation history, obstacles) were built together with Claude Code, with the design decisions
and results discussed in [docs/phase8_showcase.md](docs/phase8_showcase.md).

The phase-by-phase lesson notes in [`docs/`](docs/) are mostly in German.

The UR5e model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Apache-2.0, see `assets/universal_robots_ur5e/LICENSE`). Everything else is under the
[MIT License](LICENSE).

---

## Setup details (Windows, PowerShell)

Re-run `pip install -e .` whenever a new package folder under `src/` is added; until then,
imports like `import rl` fail outside pytest.

If PowerShell blocks `Activate.ps1` with an "execution policy" error, either run this once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

or skip activating and call the venv's Python directly: `.venv\Scripts\python ...`

### Autocomplete and "Go to Definition" for MuJoCo in VS Code (optional)

`mujoco` is a compiled C++ module without Python sources, so VS Code can't jump into its functions.
Generate type stubs (signatures + docstrings) once; Pylance picks up the `typings/` folder automatically:

```powershell
pip install pybind11-stubgen
pybind11-stubgen mujoco -o typings --ignore-all-errors
```

Then in VS Code: Ctrl+Shift+P → "Python: Select Interpreter" → `.venv`, and "Developer: Reload Window".
Re-run the stub command after upgrading `mujoco`.

---

## Viewing the robot

### Option 1: Viewer from the command line (quickest)

```powershell
python -m mujoco.viewer --mjcf=assets/universal_robots_ur5e/scene.xml
```

You can also run `python -m mujoco.viewer` with no file and drag any `.xml` file into the window.

### Option 2: From your own Python script

This is the version to use when your code should control the simulation:

```python
import time
import mujoco
import mujoco.viewer

m = mujoco.MjModel.from_xml_path("assets/universal_robots_ur5e/scene.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)   # start at the "home" pose

with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(m.opt.timestep)     # roughly real time
```

There's also `mujoco.viewer.launch(m, d)`. It's simpler, but the viewer runs the simulation
itself, so you can't change `ctrl` from your code while it runs.

### Viewer controls

| Action | How |
|---|---|
| Rotate / move / zoom the camera | Left-drag / right-drag / scroll |
| Select a body | Double-click it |
| Push the selected body | Ctrl + right-drag |
| Pause / resume | Space |
| Reset | Backspace |
| Move the joints by hand | Right panel → **Joint** sliders (best with the simulation paused) |
| Send targets to the actuators | Right panel → **Control** sliders (these set `d.ctrl`) |
| Show joint axes, body frames, sites | Left panel → **Rendering** → turn on *Joint*, *Frame → Body*, *Site* |
| Show the collision capsules | Left panel → **Group enable** → Geom group 3 |
| Load the `home` pose | Left panel → **Simulation** → Key → *Load key* |

---

## Project structure

```
robot_arm-rl_vs_ik/
├── README.md
├── ROADMAP.md               # full learning plan, phases and checkpoints
├── LICENSE
├── requirements.txt
├── docs/                    # one lesson file per phase (mostly German)
├── assets/
│   └── universal_robots_ur5e/   # UR5e model from MuJoCo Menagerie + scenes
├── tests/                   # pytest suite
└── src/
    ├── scripts/             # exploration and visualization scripts
    ├── kinematics/          # FK, Jacobian, IK (Phases 1–3)
    ├── planning/            # trajectories (Phase 4)
    ├── envs/                # Gymnasium environments: reach, obstacle (Phases 5, 8)
    ├── rl/                  # SAC training, residual RL, randomization, history (Phases 6, 8)
    └── compare/             # benchmark, obstacle-avoiding IK (Phases 7, 8)
```
