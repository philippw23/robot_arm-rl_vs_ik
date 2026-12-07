# Phase 8: Finish, Video, LinkedIn Post

Status as of 2026-12-06 (plan for the remaining work: section 1.0). Three parts: (1) what still needs to be done, (2) a storyboard for
the comparison video, (3) a draft LinkedIn post. The tasks are written as exercises with
hints, in the same style as the other phases.

---

## 0. Where the project stands

| Phase | Status | Evidence |
|---|---|---|
| 0–2 MuJoCo, FK, Jacobian | ✅ done | `src/kinematics/fk.py`, `jacobian.py`, tests |
| 3 IK | 🟡 numerical only | `ik_numerical.py`. **Analytical UR IK (3a, 8 solutions) is missing** |
| 4 Trajectory | ✅ done | `planning/trajectory.py`, `docs/phase4_results.md` |
| 5 Gym env | ✅ done | `envs/ur5e_reach_env.py`, tests |
| 6 RL agent | ✅ 3 seeds | `runs/sac_seed0…2` (1M steps each). Learning-curve plot over seeds still missing |
| 7 Comparison | 🟡 measured, not written up | 3-seed numbers are in the README, but the committed `benchmark.csv` still holds only the seed-0 run (no residual, no obstacle). **Missing: `docs/phase7_results.md`, answers to Exercise 6** |
| 8 Extensions | 🟡 residual done, obstacles untrained | Residual RL (open + closed base, DR + history, 3 seeds) ✅. Obstacle env + `IK avoid` ✅, β sweep not trained |
| ROADMAP checklist | ❌ nothing ticked | |

### Results so far (seed 0, 200 targets per condition)

| Condition | Oracle | IK open-loop | IK closed-loop | SAC |
|---|---|---|---|---|
| nominal: success | 100 % | 100 % | 100 % | 99 % |
| nominal: time to goal | 0.84 s | 0.82 s | 0.77 s | **0.48 s** |
| nominal: jerk RMS | 79 | 72 | 75 | **131** |
| hold: median final error | < 0.1 mm | < 0.1 mm | < 0.1 mm | **4.8 mm** (p90 9.2 mm) |
| noise (σ = 5 mm) | 100 % | **78.5 %** | 100 % | 99.5 % |
| no_gravcomp (wrong model) | 84 % | **85.5 %** | 100 % | 99 % |
| far (outside training range) | 98 % | 99 % | 99 % | **85 %** (84 % on the 184 targets outside the hull) |
| compute per step: mean / max | – | 0.14 / 5.4 ms | 0.29 / 5.4 ms | 0.25 / 0.35 ms |

**The story behind the numbers:** the real divide is not "IK vs. RL" but **open-loop vs.
closed-loop**. Open-loop IK breaks under noise and model errors. SAC is robust because it
looks at `goal − ee` in every step. Closed-loop IK takes that advantage away and keeps its
precision. SAC's remaining advantages are speed (it pushes the servo set-point past the target)
and a constant compute time; its costs are jerk, precision, and leaving its training range.

---

## 1. To do (in priority order)

### 1.0 Plan for the remaining work (2026-12-06)

Fixed on 2026-12-06 (bugs left over from the move to `src/`):
- `show_workspace.py`: `ROOT` used `parents[1]` → looked for `src/src/compare/results/benchmark.csv`. Now `parents[2]`.
- `explore_model.py`, `run_trajectory.py`: scene path relative to the *current folder*, so they
  only worked when started from the repo root. Now anchored to the file like the envs.
- The editable install (`pip install -e .`) still mapped the packages to the old top-level
  folders, so every `python src/scripts/...` call failed with `No module named 'envs'` (pytest
  hid this via `pythonpath = ["src"]`). Reinstalled; it now points at `src/`. **After moving
  packages, always rerun `pip install -e .`.**

Work packages, in order. Compute-heavy steps run in the background while the others go on.

| # | Package | Output | Effort | Depends on |
|---|---|---|---|---|
| A | Housekeeping | clean `runs/`, ROADMAP boxes | 15 min | – |
| B | One benchmark as the single source of truth | `benchmark.csv` with all 9 models, `compare/aggregate.py` | ~1 h + run time | – |
| C | Learning curves over seeds | `learning_curves.png` | 1 h | – |
| D | Push condition (1.6) | condition `push` in the benchmark, measured | 2 h | – |
| E | Workspace images (1.4) | triptych, point cloud, far-hull image | 2 h | – |
| F | Video script (1.5) | `src/scripts/render_video.py`, 3–4 clips | 4 h | B, D |
| G | Write-up (1.7) | `docs/phase7_results.md`, README update | 2 h + your answers | B, C |
| H | Obstacle β sweep (1.8b) | 4 runs seed 0, then seeds for the best | background, ~1 day | – |
| I | Posts | post 1 (A–G), post 2 (residual), post 3 (H) | – | see column |

**A. Housekeeping** ✅ (2026-12-06)
- `runs/`: the `_1`/`_2` folders are SB3's TensorBoard logs, *not* all aborted runs. Delete only
  the aborted ones: `sac_seed0_1`, `_2`, `_3` (2–57 KB, a few minutes each) and
  `residual_closed_b0.5_dr_h4_seed0_1` (10 KB). Keep `sac_seed0_4` (4 MB, the real 1M-step log)
  and every other `_1`/`_2`. Move the two 60k test runs (`residual_open_*_seed99`) to
  `runs/_archive/` so globs like `runs/residual_*` only hit the final models.
- Tick ROADMAP boxes 0, 1, 2, 4, 5, 6. Leave 3 (analytical IK missing), 7 and 8 open until G.

**B. One benchmark as the single source of truth** 🟡 tool done, final run pending
Status: [`src/compare/aggregate.py`](../src/compare/aggregate.py) + [`tests/test_aggregate.py`](../tests/test_aggregate.py)
done (`python -m compare.aggregate`). The final run waits until the obstacle trainings (H) are
finished: `ms / step` is only fair on an idle machine.
- Today the README numbers come from runs whose CSV was overwritten. Rerun once, all
  conditions, 200 targets, all 9 models (`sac_seed*`, `residual_open_*_seed*`,
  `residual_closed_*_seed*`) and commit the CSV. Every number in the README, the results doc
  and the posts must be reproducible from that one file.
- New `src/compare/aggregate.py`: reads the CSV, groups policies by name without `_seedN`,
  prints mean ± std [min–max] over seeds as a Markdown table (success, time, median error,
  jerk, ms/step). It writes the README tables, so nobody copies numbers by hand.
- `obstacle` joins in H (only the obstacle models fit its 28-value observation).

**C. Learning curves** ✅ (2026-12-06): [`src/scripts/plot_learning_curves.py`](../src/scripts/plot_learning_curves.py) → `src/compare/results/learning_curves.png`
Result (mean over 3 seeds, first eval ≥ 95 %): residual closed base **10k** steps (100 % at every
eval), residual open base 90k, SAC 250k. All three end at 100 %.
- Reads `evaluations.npz` (`timesteps`, `successes`), one line per group (SAC, residual open,
  residual closed), mean ± std band over 3 seeds, log-scaled x-axis (10k → 1M), since the
  residual starts at ~100 % and SAC needs ~200k.
- Caveat to write next to it: residual evals are *randomized* (DR), SAC's are not, so the
  curves show sample efficiency, not equal difficulty.
- This plot is the core of post 2 ("100 % from the first evaluation vs. 220k steps").

**D. Push condition** ✅ built (2026-12-07), full benchmark pending
Done: condition `push` in [`benchmark.py`](../src/compare/benchmark.py) (`push_force`,
`PUSH_FORCE`), tests in [`tests/test_push.py`](../tests/test_push.py).
**Calibration** (IK open, 20 targets, largest gap to the same episode without push):

| force (0.1 s) | 100 N | 200 N | 250 N | 300 N | 350 N | **400 N** | 800 N |
|---|---|---|---|---|---|---|---|
| median deviation | 0.4 cm | 0.7 cm | 0.9 cm | 1.1 cm | 1.7 cm | **4.0 cm** | 40 cm |
| max deviation | 0.8 cm | 1.6 cm | 2.0 cm | 5.7 cm | 13.9 cm | **26.7 cm** | 150 cm |
| IK open success after push | 100 % | 100 % | 100 % | 100 % | 100 % | **100 %** | 100 % |

- The jump above ~350 N: the wrist motors saturate (28 Nm), the wrist gets knocked away.
- **The hypothesis holds:** open-loop IK recovers from every push, even at 800 N. The joint
  servos are feedback; a push doesn't change the joint targets. Open-loop IK only fails when
  the *model* is wrong (`no_gravcomp`, noisy goal), so `push` is not the hero scene. 400 N chosen
  (median ~4 cm, visible in the video).

Original plan:
- `CONDITIONS["push"] = {..., "push": {"step": 10, "steps": 5, "force": F}}`; `run_episode`
  sets `env.data.xfrc_applied[wrist_3_body, :3]` for steps 10–14 (0.1 s, mid-motion), then
  clears it. Direction: perpendicular to start → goal, random sign from the target seed, so
  every policy gets the same push.
- Calibrate F so the ee is pushed ~5 cm off its path (print the displacement for 20 targets).
- **Check the hypothesis before building the video on it.** The actions are joint *position*
  set-points, so the servos themselves are feedback: open-loop IK probably pulls back to its
  planned joint path after a short push, and all policies pass. If so, that is a result too
  ("joint-level feedback already handles pushes; open-loop IK fails on *model* errors"). Then
  the hero scene for the video is `no_gravcomp` (open-loop IK sags below the goal, closed-loop
  IK and SAC don't), not `push`.
- Tests: push is zero outside the window; same push for every policy.

**E. Workspace images** ✅ (2026-12-07): `workspace_views.png`, `workspace_cloud.png`,
`workspace_far.png` in `src/compare/results/` (commands in the docstring of `show_workspace.py`)
- **Finding:** the benchmark's `in_train` flag is defined in *joint* space (all goal joints in
  HOME ± 0.8 rad). By that rule 184 of 200 `far` targets are "outside", although many lie inside
  the yellow hull. `--outside-only` therefore filters by the hull itself. Spatially the result
  is much clearer: **SAC (seed 0) hits 99 % of the `far` targets inside the hull (110) and only
  68 % outside it (90)** (joint-space split: 84 % outside). Use the spatial split in the post.

Original plan (extend `show_workspace.py`, exercise ideas 1, 2, 3, 5 from 1.4):
- `--views`: three cameras (oblique, side `elevation 0`, top) in one `subplots` figure.
- `--cloud N`: N training goals as 3 mm dots colored by z, `Renderer(max_geom=...)` raised.
- `--far-hull`: second hull for `goal_range = 1.2` in blue; `--outside-only` shows only the
  `far` targets outside the training hull, green/red.
- The orbit clip (idea 4) comes in F, using the same scene code.

**F. Video script** ✅ built (2026-12-07): [`src/scripts/render_video.py`](../src/scripts/render_video.py), clips not rendered yet
- Renders through an `on_step` hook in `run_episode`, so the video is the measured episode
  (same seed, noise, push). Light floor, ee trail per policy, overlay (policy, t, distance,
  "reached at"), push arrow with 10× slow motion, `--orbit` for the workspace, MP4 or GIF.
  Render size is set at runtime, `scene_reach.xml` stays unchanged.
- `--pattern fail ok ok` picks the first target with that outcome per policy and prints how
  often it occurs. Example: `no_gravcomp`, IK open fails / IK closed ok / SAC ok → target 3,
  29 of 200 targets (14 %). **Open decision for the hero clip:** on target 3 IK open misses by
  only 13.9 mm (threshold 10 mm), which is hard to see. Options: `hold_no_gravcomp` (sag over
  4 s), or report "on 14 % of targets" and accept a subtle clip.
- To render once B's final CSV exists (it must contain the policies shown).

Original plan:
- Setup: `imageio[ffmpeg]` in `requirements.txt`, `<visual><global offwidth="1080"
  offheight="1080"/>` in `scene_reach.xml`.
- `record_episode(cond, policy, target_index)`: the benchmark's `make_env`, policy classes and
  seeds, `env.render()` after each step → exactly what was measured. Trail of ee spheres,
  Pillow overlay (policy, t, distance in mm), fixed camera, 50 fps.
- `side_by_side(...)`: N panels, same target, `np.hstack`, the shorter episode padded.
- **No cherry-picking:** choose `target_index` by a rule from the CSV (e.g. the first target
  where every policy shows its typical result for that condition) and write the rule in the
  video description.
- Clips: (1) nominal: IK closed vs SAC (speed vs smoothness), (2) hero: D's result, IK open vs
  IK closed vs SAC, (3) far: SAC misses, residual closed hits, (4) workspace orbit.

**G. Write-up**
- `docs/phase7_results.md`: tables from `aggregate.py`, plots from B, C, E, conclusion in 5 sentences.
- **Exercise 6 answers are yours to write** (learning part of Phase 7). I'll put in the
  questions with the matching numbers next to each, so you only need to write the reasoning.
- README: results section from `aggregate.py`, learning-curve plot, hero GIF, video link.
  Then tick boxes 7 and 8.

**H. Obstacle β sweep**: restarted 2026-12-07 (seed 0, *without* DR: SAC 500k, β 0.1 / 0.3 / 1.0 at 300k, `--threads 3` each; logs in `runs/train_obst_*.log`)
- Seed 0 for SAC from scratch (500k) and residual β = 0.1 / 0.3 / 1.0 (300k each). Commands
  are in 1.8b. Decide whether to add `--randomize --history 4`: it made the reach residual
  robust, but it confounds the β comparison. Recommendation: β sweep **without** DR first, then
  the best β with DR.
- Then 2 more seeds for the best β and for SAC, `--conditions obstacle` benchmark, the target
  being `IK avoid`'s 90 % success / 2 % collisions.

**I. Posts**: post 1 after G (IK vs RL, open- vs closed-loop, hero clip); post 2 residual
(data ready, needs C and clip 3); post 3 obstacles after H.

Still optional (1.9): analytical IK (Phase 3a: a learning exercise, so yours), the `hold`
reward ablation, singularity targets.

### 1.2 Train two more seeds (Phase 6 checkpoint)
```powershell
python src/rl/train.py --seed 1 --steps 400000     # one terminal each
python src/rl/train.py --seed 2 --steps 400000
```
- Seed 0 ran for 1M steps but reached 100 % at ~410k. 400k is enough and fair, *if* you note
  the step count. Better: also retrain seed 0 with 400k so all three have the same budget,
  or train all three to 1M. Decide, and **write down why**.
- Then plot the learning curve (`evaluations.npz` → success over timesteps) as mean ± std over
  3 seeds. That plot goes into the results doc and the post.
- Clean up `runs/sac_seed0_1 … _4` (aborted runs, logs only) so TensorBoard isn't confusing.

### 1.3 Benchmark with all seeds (Bonus B2)
```powershell
python -m compare.benchmark runs/sac_seed0/best_model.zip runs/sac_seed1/best_model.zip runs/sac_seed2/best_model.zip
```
Report SAC as mean ± std across seeds. A single seed is an anecdote (Henderson et al.).

### 1.4 Make the training workspace clearly visible
Right now the hull only exists as a still image from one angle, and in
`workspace_sac_far.png` it is covered by 200 benchmark markers. From above it looks like a flat
blob: you can't see its height, and you can't see that it's a thick 3D volume. Goal: **one
picture (and one clip) that shows only the training workspace**, so that anyone understands
"this is where the agent learned".

Exercise ideas, pick 2–3:
1. **Hull only, several views.** `--no-results` plus a side view (`--elevation 0`) and a top
   view (`--elevation -89`). Put the three next to each other (matplotlib `subplots`). The side
   view shows the height range and the `z > 0.15` cut-off.
2. **Dense point cloud instead of markers.** Show the actual training distribution: 3,000–5,000
   goals from `sample_training_goals` as tiny dots (radius 3–4 mm), colored by height (z) or
   density. That shows *where* targets were common (dense core) and where they were rare
   (edges), which a uniform hull hides. Watch out for `scene.maxgeom` (default 1000): create
   the `Renderer` with a larger `max_geom`.
3. **Make the hull read as 3D.** Increase alpha slightly (0.22 → 0.3–0.35), use a different
   floor (plain, light grey) so the yellow doesn't mix with the checkerboard, and keep shadows
   off. Optional: a second, slightly larger hull for `goal_range = 1.2` (the `far` region) in a
   different color. That makes the `far` result instantly obvious: "SAC was only trained in
   yellow, now it's tested in blue".
4. **Orbit clip** (also for the video): render N frames while `cam.azimuth` goes 0 → 360°.
   Motion makes a transparent volume much easier to read than any still image.
5. **Separate the two messages.** Image A: workspace only. Image B: `far` result, but show
   *only the targets outside the hull*, green/red. 200 markers at once is too much.

### 1.5 Video rendering script (new: `src/scripts/render_video.py`)
Nothing renders video yet. What you need:
- `imageio[ffmpeg]` in `requirements.txt` (writes MP4 without installing ffmpeg separately).
- Increase `offwidth`/`offheight` in `scene_reach.xml` (`<visual><global offwidth="1080"
  offheight="1080"/>`), otherwise `mujoco.Renderer` is limited to 640×480.
- One function `record_episode(env, policy, seed, condition) → list[frames]` that does the same
  thing as `run_episode` in the benchmark, but calls `env.render()` after each step. Reuse
  the policy classes from `benchmark.py` so the video shows exactly what was measured.
- **Side by side:** two envs, same seed → same start and goal, one frame from each, joined
  with `np.hstack`. Pad the shorter episode with its last frame.
- **Trail:** remember the last ee positions and draw them as small spheres via
  `renderer.scene` (like `add_spheres` in `show_workspace.py`). The difference in paths is
  otherwise invisible.
- **Text overlay:** policy name, time, distance in mm. Easiest: draw with Pillow
  (`ImageDraw.text`) on the numpy frame. Cleanest: one fixed camera for everything.
- Frame rate: the env runs at 50 Hz (`dt` = 20 ms), so write at 50 fps for real time, or
  25 fps with every 2nd frame. Slow motion for the "overshoot" moment: repeat frames.

### 1.6 Push condition (Bonus B5): the best scene for the video
A force on the end effector for 0.1 s halfway through the episode
(`data.xfrc_applied[body_id, :3]`). Open-loop IK can't react, SAC and closed-loop IK correct
themselves. This is the single scene that explains "open-loop vs. closed-loop" in 3 seconds.
Add it to the benchmark as condition `push`, so the video shows a measured result, not a
cherry-picked one.

### 1.7 Write-up
- `docs/phase7_results.md`: tables (with seed spread), plots, your answers to Exercise 6,
  conclusion in 5 sentences.
- Tick the boxes in `ROADMAP.md`, update `README.md` with a results section, the hero GIF and
  a link to the video.

### 1.8 Residual RL (Bonus B6): the core of post 2 🎯
Target role: **RL engineer / robot learning**. Residual RL is the technique that fits it best,
and it's what makes the "neither wins, the combination wins" story true.

Idea: the IK gives a base action, SAC only learns a **correction** on top of it.
```
a = clip(a_IK + β · a_RL, −1, 1)        β e.g. 0.3–0.5
```
**Decided (2026-11-27):**
- **Base = open-loop `IKPolicy`.** It has measurable weaknesses (noise 78.5 %, no_gravcomp
  85.5 %) for the residual to fix.
- **Ablation = closed-loop base.** Answers "did RL add anything beyond feedback?".
- **Observation = `[obs, a_IK]`, 27 values.** Otherwise the agent would have to learn the IK
  itself. With open-loop IK, `a_IK` also depends on hidden state (the `q_goal` from reset), so
  without it the problem isn't Markov.
- **Order in `step`:** compute `a_IK` → `clip(a_IK + β·a_RL)` → env step → compute the *next*
  `a_IK` and append it. In `reset`: `ik.reset(...)`, then append the first `a_IK`.

**✅ Implemented (2026-11-27):** [`src/rl/residual.py`](../src/rl/residual.py), options in
[`src/rl/train.py`](../src/rl/train.py), `ResidualPolicy` in the benchmark (picked up
automatically from the `run.json` that `train.py` writes next to every model: residual base,
β, history length; old `residual.json` folders still load), and
[`tests/test_residual.py`](../tests/test_residual.py).
- **Wrapper** around the env, so the benchmark reuses everything. In the benchmark the IK base
  gets the same *noisy* observation as every other policy.
- **Start like the IK:** the actor's last layer (`mu`) is set to 0, so the first actions equal
  the IK's. Test: a fresh model gives exactly the IK trajectory.
- **Critic burn-in (needed!):** without it, the first smoke test dropped to 0 % success at 10k
  steps. The critic is nonsense at first, and the actor followed it and broke the working IK.
  Now only the critic learns for the first 20k steps and the correction stays at 0 (as in
  Silver et al. 2018). With it: **100 % success from the first evaluation**, while SAC from
  scratch is at 0 % there and needs 220k steps to reach 95 %.

**First result** (1 seed, 60k steps, β = 0.5, 100 targets, trained on `nominal` only):

| | IK open | SAC (1M steps) | Residual (60k steps) |
|---|---|---|---|
| nominal success / time | 100 % / 0.81 s | 100 % / 0.47 s | 99 % / 0.66 s |
| far | 99 % | 87 % | **98 %** (the IK carries the base) |
| noise | 81 % | 100 % | 85 % |
| no_gravcomp | 88 % | 100 % | 88 % |
| jerk | 72 | 132 | 98 |

**What this shows:** the residual only learns to correct what it sees in training. It was
trained without noise and with gravity compensation, so it barely helps under `noise` and
`no_gravcomp`. SAC from scratch had to learn feedback anyway, so it got that robustness for
free.

**Domain randomization ✅ built (2026-11-27):** [`src/rl/randomize.py`](../src/rl/randomize.py),
`--randomize` in `train.py` (run names get `_dr`), [`tests/test_randomize.py`](../tests/test_randomize.py).
Per episode: sensor noise with p = 0.5 (σ ~ U(0, 8 mm)), gravity compensation off with p = 0.5.
The wrapper sits *below* the residual wrapper, so the IK base sees the noisy observation, as in
the benchmark. Evaluation during training is randomized too, so `best_model` is picked for
robustness. The agent isn't told whether compensation is off; it has to infer it from behaviour.

First test (1 seed, 60k steps, 100 targets):

| success | IK open | Residual | Residual + DR |
|---|---|---|---|
| nominal | 100 % | 99 % | 91 % |
| noise | 81 % | 85 % | **70 %** |
| no_gravcomp | 88 % | 88 % | **97 %** |
| far | 99 % | 98 % | 84 % |

Randomization fixed the gravity case but hurt the rest: undertrained (40k steps after burn-in),
and a policy that sees only one noisy step reacts to the noise (jerk 98 → 120).

**Observation history ✅ built (2026-11-27):** [`src/rl/history.py`](../src/rl/history.py),
`--history K` in `train.py` (run names get `_hK`), [`tests/test_history.py`](../tests/test_history.py).
The last K observations (incl. `a_IK`) are stacked, newest first; after reset the stack is
filled with copies of the first one. The benchmark rebuilds the same stack (parity test with an
untrained model: identical trajectory to 1e-6).

**Result: DR + history 4, 300k steps** (1 seed, 200 targets, seeds 20000+, `runs/residual_open_b0.5_dr_h4_seed0`):

| success / time | IK open | IK closed | Residual 60k | Res. + DR 60k | **Res. + DR + h4, 300k** | SAC 1M |
|---|---|---|---|---|---|---|
| nominal | 100 % / 0.82 s | 100 % / 0.77 s | 100 % / 0.67 s | 92 % / 0.71 s | **100 % / 0.65 s** | 99.5 % / 0.47 ± 0.00 s |
| hold | 100 % | 100 % | 74 % | 72 % | **92 %** | 93 % |
| noise | 78 % | 100 % | 80 % | 68 % | **89 %** | 100 % |
| no_gravcomp | 86 % | 100 % | 82 % | 94 % | **100 %** | 99.5 % |
| far | 99 % | 99 % | 98 % | 78 % | **92 %** | 85 % |
| jerk (nominal) | 72 | 75 | 98 | 120 | **89** | 131 |

Eval success during training: 80 % at 10k → 100 % from 130k on (randomized eval).

**What this shows:**
- History + longer training fixed the DR regression. Against its open-loop IK base it is better
  under `noise` (89 % vs 78 %) and `no_gravcomp` (100 % vs 86 %) and 21 % faster, but worse at
  `hold` (92 % vs 100 %) and `far` (92 % vs 99 %).
- vs SAC from scratch: **more robust far from the training area (92 % vs 85 %), 32 % less jerk,
  with 30 % of the steps**, but slower (0.65 s vs 0.48 s) and still worse under noise (89 % vs 100 %).
- **Closed-loop IK is still the most robust policy here** (100 % everywhere, but the slowest).
  The honest trade-off: IK closed = robustness, SAC = speed, residual = the middle ground, which
  learns in a fraction of the steps and generalizes to far targets because the IK carries the base.
- Still open: the closed-loop base ablation (could give "IK robustness + RL speed"), 3 seeds.

Post 2 story: *"Domain randomization alone made it worse; memory fixed it."*

**Ablation: closed-loop base, DR + history 4, 300k ✅ (2026-11-27)** (1 seed, 200 targets,
`runs/residual_closed_b0.5_dr_h4_seed0`). Eval success 100 % at *every* evaluation from 10k on.

| success / time | IK closed | Res. open + DR + h4 | **Res. closed + DR + h4** | SAC 1M |
|---|---|---|---|---|
| nominal | 100 % / 0.77 s | 100 % / 0.65 s | **100 % / 0.64 s** | 99.5 % / 0.47 ± 0.00 s |
| hold (median error) | 100 % (0.01 mm) | 92 % (5.5 mm) | **100 % (0.02 mm)** | 93 % (4.8 mm) |
| noise | 100 % | 89 % | **100 %** | 100 % |
| no_gravcomp | 100 % | 100 % | **100 %** | 99.5 % |
| far | 99 % | 92 % | **99 %** | 85 % |
| jerk (nominal) | 75 | 89 | **94** | 131 |
| ms / step | 0.29 | 0.48 | 0.61 | 0.32 |

**What this shows:** with feedback in the base, the residual keeps all of closed-loop IK's
robustness (100 % on every condition, holds to 0.02 mm, 99 % far) and adds RL's speed-up
(0.77 s → 0.64 s, −17 %). The open-loop base had to *learn* the feedback and only partly did.
Remaining trade-offs: still 33 % slower than SAC from scratch (0.64 s vs 0.48 s), 25 % more
jerk than the IK, and the most compute per step (IK + network).
→ **This is the headline for post 2:** "Don't make RL learn what control theory already
solves. Give it a feedback controller as the base and let it learn the rest."

**3 seeds ✅ (2026-11-27):** seeds 0–2 for both bases (DR + history 4, 300k), 200 targets each.
Mean ± std over seeds [min–max]:

| | IK closed | Res. open (3 seeds) | **Res. closed (3 seeds)** | SAC (3 seeds) |
|---|---|---|---|---|
| nominal success / time | 100 % / 0.77 s | 99.7 % / 0.65 ± 0.01 s | **100 % / 0.64 ± 0.00 s** | 99.5 % / 0.47 ± 0.00 s |
| hold success (median err.) | 100 % (0.01 mm) | 90.5 ± 5.1 % [85–95] (5.6 mm) | **100 % (0.01 mm)** | 90.7 ± 7.8 % [82–97] (4.8 mm) |
| noise | 100 % | 88.7 ± 1.5 % [87–90] | **100 %** | 99.8 % |
| no_gravcomp | 100 % | 100 % | **100 %** | 99.5 % |
| far | 99 % | 94.3 ± 1.6 % [92.5–95.5] | **99 %** | 84.8 ± 2.3 % [82.5–87] |
| jerk (nominal) | 75 | 91 ± 4 | 96 ± 2 | 129 ± 2 |

The closed-base result holds on every seed: 100 % on nominal, hold, noise and no_gravcomp, 99 %
far, identical speed (0.638–0.643 s). The open base is consistently weaker on hold, noise and far,
and its `hold` varies most between seeds (85–95 %). SAC's `hold` varies even more (82–97 %): without
a feedback base, holding still is learned behaviour and differs by seed. SAC's `far` (82.5–87 %)
confirms it generalizes worst outside the training area.

**Training commands:**
```powershell
# Residual on open-loop IK (main result) and closed-loop IK (ablation), 3 seeds each
python src/rl/train.py --residual open   --seed 0 --steps 200000
python src/rl/train.py --residual open   --seed 0 --steps 300000 --randomize --history 4   # done
python src/rl/train.py --residual closed --seed 0 --steps 300000 --randomize --history 4   # done
python src/rl/train.py --residual closed --seed 0 --steps 200000
# then benchmark, e.g.:
python -m compare.benchmark runs/sac_seed0/best_model.zip runs/residual_open_b0.5_seed0/best_model.zip runs/residual_closed_b0.5_seed0/best_model.zip
```
Still open: the `hold` reward variant (don't end the episode on success) as an ablation.

### 1.8b Obstacles ✅ implemented (2026-11-27)
Files: [`scene_obstacle.xml`](../assets/universal_robots_ur5e/scene_obstacle.xml),
[`src/envs/ur5e_obstacle_env.py`](../src/envs/ur5e_obstacle_env.py),
[`src/compare/obstacle_ik.py`](../src/compare/obstacle_ik.py), benchmark condition `obstacle`,
[`tests/test_obstacle.py`](../tests/test_obstacle.py).

Design decisions:
- **Obstacle:** a sphere (r = 5–8 cm), mocap body *with* collision, so the arm is physically
  blocked. Placed 35–65 % along the segment from the start ee to the goal, up to 3 cm to the side.
  Rejected if it's too close to start or goal, or touches the arm at the start pose or the goal
  pose. If nothing fits, a new goal is drawn, so goals here are on average farther away than
  in the plain env.
- **Observation 28 = 21 (unchanged) + obstacle centre, radius, centre − ee.** Appended, so all
  IK policies run unchanged. Models with a different observation size are skipped
  automatically by the benchmark.
- **Collision:** smallest distance arm ↔ obstacle via `mj_geomDistance` (< 1 mm = collision).
  This also gives a `clearance` metric. **Penalty −1 per step in contact, no termination.**
  If a collision ended the episode, crashing early would pay off, because the negative distance
  rewards stop.
- **Fair classical baseline `IK avoid`:** IK + *velocity damping* (every arm point may approach
  the obstacle only at a limited speed; it slides along the surface; escape over the top when
  blocked). A plain potential field (Khatib) was tried first: only ~50 % success, because the
  goal lies inside the repulsion zone and the forces cancel just before it.
  **Lesson worth a post on its own:** with a 2 cm safety distance the *plan* is collision-free,
  but the real arm lags behind each joint's servo differently and cuts corners by 2–2.5 cm → 90 %
  collisions. 5 cm safety distance → 90 % success, 2 % collisions.

**Baseline results (`obstacle`, 100 targets):**

| | Oracle | IK open | IK closed | IK avoid |
|---|---|---|---|---|
| success | 65 % | 61 % | 61 % | **90 %** |
| collisions | 98 % | 97 % | 97 % | **2 %** |
| time | 1.48 s | 1.52 s | 1.47 s | 1.45 s |

So the RL target is: beat **90 % success / 2 % collisions**, or match it while being faster.

**Training commands (β sweep + SAC from scratch, 3 seeds each):**
```powershell
python src/rl/train.py --obstacles --seed 0 --steps 500000                          # SAC from scratch
python src/rl/train.py --obstacles --residual open --beta 0.1 --seed 0 --steps 300000
python src/rl/train.py --obstacles --residual open --beta 0.3 --seed 0 --steps 300000
python src/rl/train.py --obstacles --residual open --beta 1.0 --seed 0 --steps 300000
python -m compare.benchmark runs/obst_*/best_model.zip --conditions obstacle
```
Budget: that's 12 runs. Start with seed 0 for all four, look at the β trend, then add seeds
for the interesting ones. Step counts are estimates; check the learning curves.

### 1.9 Optional
- **Analytical IK (Phase 3a):** the only open part of the original plan. Not needed for the
  posts.
- **Domain randomization** (masses, friction, actuator gains during training): the next step
  towards "sim-to-real". Good material for a later post.
- **Singularity targets (B4).**

### Suggested order
**Block A (post 1):** 1.1 bug (5 min) → start 1.2 training (runs on its own) → meanwhile 1.4
workspace images and 1.5 video script → 1.6 push condition → 1.3 benchmark with all seeds →
1.7 write-up → render video → post 1.

**Block B (post 2):** 1.8 residual RL + domain randomization: code done ✅ → longer DR training → 3 seeds
(open-loop base + closed-loop ablation) → benchmark → video 2 → post 2.

**Block C (obstacle post):** 1.8b obstacles: code done ✅ → β sweep training → benchmark →
video 3 → post "Where RL earns its place".

Then posts 3 and 4 from material you already have.

---

## 2. Video storyboard (60–75 s)

**Format:** 1080×1080 (square) or 1080×1350 (4:5, takes more space in the LinkedIn feed).
MP4, H.264. **Captions burned in**: LinkedIn plays muted by default. First frame must
already say what this is about (it doubles as the thumbnail).

| # | Time | Picture | On-screen text |
|---|---|---|---|
| 1 | 0–4 s | Split screen, IK left, SAC right, both reach the same target. SAC visibly earlier | **"Same robot. Same target. Math vs. learning."** |
| 2 | 4–10 s | Title card over a slowly orbiting UR5e | "UR5e in MuJoCo · Inverse kinematics (implemented from scratch) vs. Soft Actor-Critic (RL)" |
| 3 | 10–18 s | IK: arm moves, small overlay of the equation `Δq = Jᵀ(JJᵀ + λ²I)⁻¹e` | "IK: solve the geometry, then drive there. No training." |
| 4 | 18–28 s | Orbit around the yellow training workspace (1.4.4), then fast-forward SAC during training (early: chaotic, later: clean). Learning curve as a small inset | "RL: 400k trial-and-error steps inside this volume. ~1 h on a CPU." |
| 5 | 28–36 s | Split screen, trails on, nominal. Timer on both | "SAC is ~40 % faster…" then "…but moves ~1.8× more jerkily" |
| 6 | 36–42 s | `hold`: zoom on the end effector, IK still, SAC drifts by a few mm | "Precision: IK < 0.1 mm · SAC ~5 mm" |
| 7 | 42–52 s | **Push** (1.6): three panels, IK open-loop / IK closed-loop / SAC. Open-loop doesn't recover | "Push it. Open-loop IK can't react, RL can, and so can IK in a loop." |
| 8 | 52–60 s | `far`: workspace orbit with the second (blue) hull, SAC misses red targets outside yellow | "Outside its training data, RL breaks. IK doesn't care." |
| 9 | 60–70 s | Trade-off map as a card: rows = speed, precision, robustness, generalisation; columns = IK, RL | "No winner. Each wins where the other is weak. So what if they work together?" (teaser for post 2) |
| 10 | 70–75 s | Repo link / name | "Code + write-up: github.com/…" |

**Production tips:**
- Same camera, same lighting, same background in every scene; only the text changes.
- Render each scene as its own clip from your script, then put them together with the
  `ffmpeg` concat demuxer, or in a simple editor (Clipchamp is included in Windows 11) for
  titles and fades.
- Also export a **5–8 s GIF of scene 1 or 7** for the README and as a backup if the video
  performs badly.
- Choose targets for the video from the benchmark seeds and say so in the description
  ("representative target, full statistics in the repo"). Don't pick only the episodes where
  SAC looks best: the post is more credible if scene 6 and 8 show its weaknesses.

---


## 3. LinkedIn series (target: RL engineer / robot learning)

**Framing for every post: a trade-off map, no winner.** Every post shows (a) a skill a robot-
learning team hires for and (b) one honest number. Recruiters usually see only one post, so
**post 1 has to stand on its own** and each later post links back to it.

| # | Post | Skill it shows | Material | Ready after |
|---|---|---|---|---|
| 1 | **IK vs. RL: the trade-off map** (hero video) | Fair benchmarking, seeds, closed-loop thinking | Video section 2, benchmark table | Block A |
| 2 | **Residual RL: getting both** (sequel, answers the question at the end of post 1) | Robot-learning technique, MDP design, sample efficiency | Learning curves, 5-column table, video 2 | Block B |
| 2b | **Where RL earns its place: obstacles** (residual vs. IK + repulsion, β trade-off) | Robot learning beyond the base controller, fair baselines | β-sweep plot, video 3 | Block C |
| 3 | **What my environment design got wrong** (terminate-on-success → can't hold; delta actions; reward) | RL engineering: MDP/reward design, debugging agents | `hold` result, env code, Phase 5 decisions | Block B (uses the reward ablation from 1.8) |
| 4 | **MuJoCo from the inside: pros and cons** | Simulation, kinematics from scratch (FK matches MuJoCo to 1e-6) | Phases 0–2, workspace orbit (1.4) | now |
| 5 | **From FK to SAC: what I learned** (journey/roadmap) | Learning speed, structure | ROADMAP, docs | any time; good as a closing post |

Interval: about 1 post per 1–2 weeks. Post 4 can go out *before* post 1 as a warm-up if
block A takes longer. But post 1 should be the one you pin to your profile.

### Post 1 (draft)

Fill in the `[…]` after the 3-seed benchmark. Current numbers are from seed 0.

> **I raced a robot arm that learned by trial and error against one that solves the math. Neither won, and that's the interesting part.**
>
> I built a UR5e reaching task in MuJoCo from scratch: forward kinematics, Jacobian, a damped-least-squares IK solver, a Gymnasium environment, and a Soft Actor-Critic agent.
>
> Same 200 unseen targets, same actuator interface, same 50 Hz control rate, [3] training seeds, 7 conditions:
>
> ⚡ Speed: RL reaches the target ~40 % sooner, but with ~1.8× more jerk.
> 🎯 Precision: IK holds within 0.1 mm, RL drifts by ~5 mm.
> 🌫️ Noise + wrong dynamics model: one-shot IK drops to 79–86 %, RL stays at 99 %.
> 👊 Pushed mid-motion: [result].
> 🗺️ Outside its training region: RL drops to 84 %, IK doesn't care.
>
> The biggest lesson: much of RL's robustness came from **feedback**, not from learning. Re-solving the IK in every step closed most of the gap.
>
> So: IK for precision and guarantees, RL where the task is hard to write down. And the obvious next question: what if RL only learns a *correction* on top of the IK?
>
> That's next week's post. Code and full write-up: [link]
>
> #ReinforcementLearning #RobotLearning #Robotics #MuJoCo

### Post 2 (outline; write it once the residual results exist)

- Hook: "Last time neither won. So I made them work together."
- One sentence on residual RL: IK gives the base action, the agent learns the correction.
- 3 numbers: steps to 95 % success (residual vs. from scratch), hold precision, `far` success.
- One surprise or failure you hit along the way (initialisation, β too large, …). Recruiters
  for RL roles want to see that you can debug an agent, not only that it worked.
- Reference: Johannink et al. 2019 / Silver et al. 2018 (residual policy learning).

### General notes

- Native video upload, repo link in the post or first comment.
- Check every number against `phase7_results.md` before posting. If the seed spread is large,
  give a range.
- Credit the UR5e model from MuJoCo Menagerie (Apache-2.0).
- For an RL-engineer profile: pin post 1, and make the README of the repo read like a short
  project report (hero GIF, table, "what I'd do next").
