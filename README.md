# UR5e Reaching: Inverse Kinematics vs. Reinforcement Learning

A learning project: simulate a Universal Robots UR5e in [MuJoCo](https://mujoco.org), implement
forward and inverse kinematics from scratch, train an RL policy for the same reaching task, and
compare both approaches.

- Full plan: [ROADMAP.md](ROADMAP.md)
- Phase 0 lesson (the MuJoCo environment): [docs/phase0_mujoco_env.md](docs/phase0_mujoco_env.md)

The UR5e model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(Apache-2.0, see `assets/universal_robots_ur5e/LICENSE`).

---

## Setup (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .        # makes `import kinematics` work from anywhere (editable install)
```

Re-run `pip install -e .` whenever a new package folder under `src/` (e.g. `src/envs/`) is added.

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

**Try this first:** start the simulation and leave it running. The arm sags under gravity until
the PD servos catch it. Then move a Control slider and watch the arm follow.

---

## Project structure

```
robot_arm-rl_vs_ik/
├── README.md
├── ROADMAP.md               # full learning plan, phases and checkpoints
├── requirements.txt
├── docs/                    # one lesson file per phase
├── assets/
│   └── universal_robots_ur5e/   # UR5e model from MuJoCo Menagerie
├── tests/                   # pytest suite
└── src/                     # all source code
    ├── scripts/             # exploration scripts (Phase 0)
    ├── kinematics/          # FK, Jacobian, IK (Phases 1–3)
    ├── planning/            # trajectories (Phase 4)
    ├── envs/                # Gymnasium environment (Phase 5)
    ├── rl/                  # training and evaluation (Phase 6)
    └── compare/             # IK vs. RL benchmark (Phase 7)
```

Folders under `src/` are created as the project progresses. The packages are importable
(`import kinematics`, …) from anywhere after `pip install -e .`, which reads them from `src/`.
