# Phase 0: The MuJoCo Environment

Goal of this phase: understand how the UR5e model is built, how MuJoCo simulates it, and build
your own scene with a movable target. No kinematics math yet; that starts in Phase 1.

**Already set up:**
- `.venv/` with `mujoco`, `numpy`, `matplotlib` (activate: `.venv\Scripts\Activate.ps1`)
- `assets/universal_robots_ur5e/` copied from MuJoCo Menagerie (`ur5e.xml`, `scene.xml`, meshes, LICENSE)

Quick look: `python -m mujoco.viewer --mjcf=assets/universal_robots_ur5e/scene.xml`
(In the viewer: double-click a body to select it, Ctrl + right-drag to push it. The right panel
has sliders for `ctrl`, and the "Rendering" tab can show joints, frames and sites.)

---

## 1. The mental model: `MjModel` vs. `MjData`

```
   XML file ──compile──▶ MjModel (fixed)        MjData (changes every step)
                         ─────────────────      ─────────────────────────────
                         body tree, offsets     qpos  : joint angles  (nq = 6)
                         joint axes, limits     qvel  : joint speeds  (nv = 6)
                         masses, inertias       ctrl  : actuator commands (nu = 6)
                         actuator gains         time
                         timestep (0.002 s)     ── computed from the above: ──
                                                xpos, xmat     : body poses in world
                                                site_xpos/xmat : site poses in world
                                                qfrc_bias      : gravity + Coriolis torques
```

The simulation loop is basically:

```
set d.ctrl  →  mj_step(m, d)  →  qpos, qvel advance by one timestep  →  repeat
```

| Function | What it does |
|---|---|
| `mj_kinematics(m, d)` | Only computes poses (`xpos`, `xmat`, `site_xpos`, …) from `qpos`. **This is forward kinematics.** |
| `mj_forward(m, d)` | Computes *everything* derived from the current state (kinematics, forces, accelerations) without advancing time |
| `mj_step(m, d)` | `mj_forward` + integrate one timestep forward |
| `mj_resetDataKeyframe(m, d, k)` | Load the state stored in keyframe `k` |

> 🤔 **Question to answer yourself:** you write `d.qpos[:] = [...]` and then read
> `d.site('attachment_site').xpos`. Why do you get the *old* position? What do you have to call in between?

---

## 2. Reading `ur5e.xml`, section by section

Open [`assets/universal_robots_ur5e/ur5e.xml`](../assets/universal_robots_ur5e/ur5e.xml) next to this.

### 2.1 `<compiler>` and `<option>`

```xml
<compiler angle="radian" meshdir="assets" autolimits="true"/>
<option integrator="implicitfast"/>
```
- `angle="radian"`: all angles in the file are in radians.
- `autolimits="true"`: a joint with a `range` is automatically limited (no `limited="true"` needed).
- `implicitfast`: an integrator that stays stable with the high PD gains used here.
- Timestep is not set, so it's the default **0.002 s (500 Hz)**.

### 2.2 `<default>` classes: shared settings

Defaults work like CSS: a class sets attributes, and nested classes inherit and override them.

```
ur5e                      joint axis = "0 1 0" (!), range ±2π, armature 0.1
│                         general actuator: kp = 2000, kv = 400, torque limit ±150 Nm
├── size3                 (big joints: shoulder pan, shoulder lift, elbow)
│   └── size3_limited     joint range ±π   (only the elbow)
├── size1                 kp = 500, kv = 100, torque limit ±28 Nm  (the three wrist joints)
├── visual                mesh geoms, no collisions, group 2
└── collision             capsule geoms, group 3
```

Notice the default joint axis is **local y**. Only `shoulder_pan_joint` and `wrist_2_joint` override it to z.
You'll need this in Phase 1.

`armature="0.1"` adds rotor inertia to each joint (a real motor behind a gearbox feels much heavier than the link).

### 2.3 The actuators: they're PD controllers

```xml
<general gaintype="fixed" biastype="affine" gainprm="2000" biasprm="0 -2000 -400" .../>
```

MuJoCo's general actuator computes the force as

```
force = gain · ctrl + bias₀ + bias₁ · q + bias₂ · q̇
```

Plug in the numbers: `gain = 2000`, `bias = (0, −2000, −400)`:

```
τ = 2000·ctrl − 2000·q − 400·q̇  =  kp·(ctrl − q) − kv·q̇      with kp = 2000, kv = 400
```

So **`ctrl` is a target joint angle in radians**, and each actuator is a PD position servo.
Then `forcerange` clips τ to ±150 Nm (big joints) or ±28 Nm (wrist).

> 🤔 **Important consequence:** there is **no gravity compensation** term. When the arm holds still
> under gravity, q̇ = 0 and the servo has to produce τ = τ_gravity, so
> `ctrl − q = τ_gravity / kp`, which isn't 0. Predict: which joint will show the largest
> steady-state error, and roughly how big (in degrees)? You'll measure it in Exercise 4.

### 2.4 The body tree

Each `<body>` has `pos` + `quat` = its frame **relative to the parent body**. MuJoCo quaternions
are `w x y z` and get normalized, so `quat="1 0 1 0"` = 90° about y.

```
world
└── base                 quat 0 0 0 -1  (180° about z)
    └── shoulder_link    pos (0, 0, 0.163)       joint: shoulder_pan  (axis z)
        └── upper_arm    pos (0, 0.138, 0)  quat 90° about y   joint: shoulder_lift (axis y)
            └── forearm  pos (0, −0.131, 0.425)                joint: elbow (axis y)
                └── wrist_1  pos (0, 0, 0.392)  quat 90° about y  joint: wrist_1 (axis y)
                    └── wrist_2  pos (0, 0.127, 0)             joint: wrist_2 (axis z)
                        └── wrist_3  pos (0, 0, 0.1)           joint: wrist_3 (axis y)
                            └── site attachment_site  pos (0, 0.1, 0)   ← the end-effector / tool flange
```

> 🤔 Compare these numbers with the official DH table in [ROADMAP.md](../ROADMAP.md#phase-1-forward-kinematics)
> (d1 = 0.1625, a2 = −0.425, a3 = −0.3922, d4 = 0.1333, d5 = 0.0997, d6 = 0.0996).
> Where does each DH value "hide" in the MuJoCo offsets? Hint for d4: it's a *sum* of three offsets.

### 2.5 Inside each body: `<inertial>`, `<geom>`, `<site>`

- `<inertial>`: mass, center of mass, inertia. Only physics uses this; kinematics ignores it.
- **visual geoms**: detailed meshes, `contype="0" conaffinity="0"`, so they never collide.
- **collision geoms**: simple capsules or cylinders. Collision checks are much faster on simple shapes.
  You can show or hide groups in the viewer (group 2 = visual, group 3 = collision).
- `<site>`: a massless marker frame. `attachment_site` is where a gripper would be mounted,
  so it's your **end-effector frame**.

### 2.6 `<keyframe>`

`home` stores `qpos` and `ctrl` = (−π/2, −π/2, π/2, −π/2, −π/2, 0). For a check value: at `home`,
the end-effector should be at about **(−0.134, 0.492, 0.488) m**.

---

## 3. Python API cheat sheet

```python
import mujoco, mujoco.viewer

m = mujoco.MjModel.from_xml_path("assets/universal_robots_ur5e/scene.xml")
d = mujoco.MjData(m)

# named access (bodies, joints, sites, actuators)
m.joint("elbow_joint").range      # limits
m.actuator("elbow").gainprm[0]    # kp
d.site("attachment_site").xpos    # position (3,)
d.site("attachment_site").xmat    # rotation matrix, flattened (9,) → .reshape(3, 3)
d.joint("elbow_joint").qpos

# id lookup (for indexing arrays yourself)
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")

# viewer you control yourself
with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        mujoco.mj_step(m, d)
        viewer.sync()
        # sleep so it runs in roughly real time (m.opt.timestep per step)
```

---

## 4. Exercises

Put your scripts in `src/scripts/` (e.g. `src/scripts/explore_model.py`).

### Exercise 1: Draw the tree (paper)
For each body, write down: parent, `pos`, rotation (in words, e.g. "90° about y"), joint name and joint
axis **in its own body frame**. Then draw the arm at q = 0 (all zeros, *not* home) and guess where
the end-effector is. You'll check your guess in Exercise 2.

### Exercise 2: Explore the model in code
Write `src/scripts/explore_model.py` that:
1. Loads the scene and prints `nq`, `nv`, `nu`, `nbody`, the timestep.
2. Loops over all joints and prints name, axis, range. (Look at `m.njnt`, `m.joint(i)`.)
3. Loops over all actuators and prints name, kp (`gainprm[0]`), kv (`-biasprm[2]`), force range.
4. Resets to the `home` keyframe, calls the right function, and prints the end-effector position
   and rotation matrix. Check it against the value in 2.6.
5. Sets q = 0 and prints the end-effector position. Did your guess from Exercise 1 match?

### Exercise 3: qpos without physics
Set different `qpos` values by hand in the passive viewer, **without** calling `mj_step`
(only `mj_forward` + `viewer.sync()`). What happens? Then use `mj_step` with `ctrl = 0`:
why does the arm move now, and where does it go?

### Exercise 4: Move with `ctrl` and measure the gravity error
1. Start at `home`. Every 2 seconds, set `d.ctrl` to a new target configuration (choose 3–4 yourself).
2. Record `d.qpos`, `d.ctrl` and `d.time` every step, then plot q(t) and ctrl(t) for each joint with matplotlib.
3. Measure the steady-state error `ctrl − q` after the arm settles. Compare with your prediction from 2.3.
4. Bonus: add **gravity compensation** to the target. `d.qfrc_bias` holds gravity + Coriolis torques,
   so what offset do you add to `ctrl` to cancel the steady-state error? (Think: τ = kp·(ctrl − q) − kv·q̇.)

### Exercise 5: Your own scene with a target (`assets/scene_reach.xml`)
Write a new scene file that:
- `<include>`s the UR5e (watch the relative path and the `meshdir`).
- Copies or adapts the floor, lights and sky from `scene.xml`.
- Adds a **target**: a body with `mocap="true"`, containing a small sphere geom
  (radius ~0.02, a bright semi-transparent `rgba`, and `contype="0" conaffinity="0"` so it never collides).
- Optional: add a `<site>` to the target body, and a fixed `<camera>` that looks at the workspace.

Then, in Python, move the target with `d.mocap_pos[0] = [...]` and see it move in the viewer.

> 🤔 Why use a **mocap** body for the target instead of a normal body with a free joint?
> What would happen to a free-floating sphere when `mj_step` runs?

---

## ✅ Checkpoint: you're done with Phase 0 when you can

- [ ] explain `MjModel` vs. `MjData`, and `mj_kinematics` vs. `mj_forward` vs. `mj_step`
- [ ] derive from the XML that `ctrl` is a target angle and the actuators are PD servos with kp/kv
- [ ] explain where the steady-state error comes from, and how to remove it
- [ ] name the end-effector frame and the joint axes of all 6 joints
- [ ] load `scene_reach.xml`, move the target from Python, and drive the arm with `ctrl`

Show me your scripts and `scene_reach.xml` when you're done, or ask whenever you get stuck.
