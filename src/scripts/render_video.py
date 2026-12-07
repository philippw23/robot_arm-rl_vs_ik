"""
Phase 8: Videos der Benchmark-Episoden, mehrere Policies nebeneinander, gleiches Ziel.

Jede Spalte ist genau die Episode, die compare.benchmark misst: gleiche Bedingung, gleicher Seed
(SEED_OFFSET + target), gleiches Rauschen, gleicher Stoß. Das Bild entsteht über den on_step-Hook
von run_episode, die Policy läuft also durch denselben Code wie im Benchmark.

  rote Kugel:     Ziel
  Spur:           Weg des Endeffektors (Farbe pro Spalte)
  Pfeil:          Stoß (Bedingung push), diese Schritte in Zeitlupe
  Text:           Policy, Zeit, Abstand zum Ziel, wann das Ziel erreicht wurde

Kein Rosinenpicken: --pattern wählt das ERSTE Ziel (in Benchmark-Reihenfolge), auf dem jede
Policy das angegebene Ergebnis hat (ok / fail / any), laut benchmark.csv, und gibt aus, auf
wie vielen Zielen dieses Muster vorkommt. Diese Zahl gehört in die Videobeschreibung.

Ausführen:
  python src/scripts/render_video.py --condition nominal \\
      --policies "IK closed" runs/sac_seed0/best_model.zip --target 0
  python src/scripts/render_video.py --condition no_gravcomp \\
      --policies "IK open" "IK closed" runs/sac_seed0/best_model.zip --pattern fail ok ok
  python src/scripts/render_video.py --orbit --out videos/workspace_orbit.mp4
Ausgabe: videos/<bedingung>_t<ziel>.mp4 (oder --out, .gif geht auch). --size muss durch 8
teilbar sein (Video-Codec).
"""

import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare.aggregate import LABELS, group_name
from compare.benchmark import (CONDITIONS, RESULTS, SEED_OFFSET, ClosedLoopIKPolicy, IKPolicy,
                               OraclePolicy, load_policy, make_env, push_force, run_episode)

ROOT = Path(__file__).resolve().parents[2]
VIDEOS = ROOT / "videos"
FPS = 50                                    # = 1 / env.dt: Echtzeit
TRAIL_COLORS = [(0.1, 0.45, 0.95, 0.9), (0.95, 0.5, 0.05, 0.9), (0.15, 0.7, 0.25, 0.9),
                (0.6, 0.25, 0.8, 0.9)]
CAMERA = {"lookat": (0.0, 0.25, 0.4), "distance": 1.9, "azimuth": 135.0, "elevation": -30.0}
FLOOR_RGBA = (0.88, 0.88, 0.88, 1.0)
SLOWMO = 10                                 # Stoß-Schritte so oft wiederholen (0.1 s → 1 s)
BUILTIN = {"Oracle": OraclePolicy, "Orakel": OraclePolicy, "IK open": IKPolicy,
           "IK closed": ClosedLoopIKPolicy}


def make_policy(spec):
    """'IK open' / 'IK closed' / 'Oracle' oder Pfad zu einem Modell (best_model.zip)."""
    if spec in BUILTIN:
        return BUILTIN[spec]()
    return load_policy(spec)


def label(policy):
    return LABELS.get(group_name(policy.name), policy.name)


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


# ==========================================================================
# Ziel auswählen
# ==========================================================================
def pick_target(condition, names, pattern, csv_path):
    """Erstes Ziel, auf dem policy i das Ergebnis pattern[i] hat. Returns (Index, Anzahl
    passender Ziele, Anzahl Ziele). names: Policy-Namen wie in der CSV."""
    success = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["condition"] == condition and row["policy"] in names:
                success.setdefault(row["policy"], {})[int(row["target"])] = row["success"] == "True"
    missing = [n for n in names if n not in success]
    if missing:
        raise SystemExit(f"{missing} unter {condition!r} nicht in {csv_path}: "
                         f"erst den Benchmark mit diesen Policies laufen lassen")
    targets = sorted(set.intersection(*(set(s) for s in success.values())))
    want = {"ok": True, "fail": False}
    matches = [t for t in targets
               if all(p == "any" or success[n][t] == want[p] for n, p in zip(names, pattern))]
    if not matches:
        raise SystemExit(f"Kein Ziel mit Muster {pattern} unter {condition!r}")
    return matches[0], len(matches), len(targets)


# ==========================================================================
# Eine Spalte aufnehmen
# ==========================================================================
def add_geom(scene, gtype, size, pos, rgba, mat=None):
    if scene.ngeom >= scene.maxgeom:
        return None
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, type=gtype, size=np.asarray(size, dtype=float),
                        pos=np.asarray(pos, dtype=float),
                        mat=np.eye(3).flatten() if mat is None else mat,
                        rgba=np.asarray(rgba, dtype=np.float32))
    scene.ngeom += 1
    return g


def add_arrow(scene, start, end, rgba=(0.95, 0.1, 0.1, 1.0), width=0.012):
    g = add_geom(scene, mujoco.mjtGeom.mjGEOM_ARROW, [0, 0, 0], start, rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width,
                             np.asarray(start, dtype=float), np.asarray(end, dtype=float))


def record(condition, policy, target, size, trail_rgba):
    """Spielt die Benchmark-Episode und rendert nach jedem Schritt ein Bild.
    Returns (Bilder, Erfolg). Stoß-Schritte werden SLOWMO-mal wiederholt."""
    c = CONDITIONS[condition]
    env = make_env(condition)
    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, size)
    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, size)
    floor = env.model.geom("floor").id          # heller, einfarbiger Boden: Text und Spur lesbar
    env.model.geom_matid[floor] = -1
    env.model.geom_rgba[floor] = FLOOR_RGBA
    renderer = mujoco.Renderer(env.model, size, size)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CAMERA["lookat"]
    cam.distance, cam.azimuth, cam.elevation = (CAMERA["distance"], CAMERA["azimuth"],
                                                CAMERA["elevation"])
    seed = SEED_OFFSET + target
    push = c.get("push")
    frames, trail, state = [], [], {"reached": None, "push_vec": None}
    big, small = font(size // 18), font(size // 26)

    def on_step(env, k, distance):
        t = k * env.dt
        ee = env.ee_pos()
        trail.append(ee)
        if k == 0 and push is not None:
            state["push_vec"] = push_force(ee, env.goal_pos, seed, push["force"])
        if state["reached"] is None and distance < env.success_threshold:
            state["reached"] = t
        # Stoß wirkt während der Schritte push["step"] … +steps (k zählt nach dem Schritt)
        pushing = push is not None and push["step"] < k <= push["step"] + push["steps"]

        renderer.update_scene(env.data, camera=cam)
        scene = renderer.scene
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        for p in trail[::2]:
            add_geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006, 0, 0], p, trail_rgba)
        if pushing:
            v = state["push_vec"] / np.linalg.norm(state["push_vec"])
            add_arrow(scene, ee - 0.25 * v, ee - 0.03 * v)

        img = Image.fromarray(renderer.render()).convert("RGBA")
        box = Image.new("RGBA", img.size, (0, 0, 0, 0))
        pad = size // 40
        ImageDraw.Draw(box).rectangle([0, 0, int(0.62 * size), pad + size // 14 + 2 * size // 22],
                                      fill=(255, 255, 255, 190))
        img = Image.alpha_composite(img, box).convert("RGB")
        draw = ImageDraw.Draw(img)
        draw.text((pad, pad), label(policy), font=big, fill=(20, 20, 20))
        y = pad + size // 14
        draw.text((pad, y), f"t = {t:4.2f} s    distance {1000 * distance:6.1f} mm",
                  font=small, fill=(40, 40, 40))
        if state["reached"] is not None:
            draw.text((pad, y + size // 22), f"reached at {state['reached']:.2f} s",
                      font=small, fill=(20, 140, 40))
        if pushing:
            draw.text((pad, size - pad - size // 18), f"PUSH  (slowed {SLOWMO}x)",
                      font=big, fill=(200, 20, 20))
        frame = np.asarray(img)
        frames.extend([frame] * (SLOWMO if pushing else 1))

    traj = run_episode(env, policy, seed, c["noise"], c["hold"], push, on_step=on_step)
    renderer.close()
    env.close()
    return frames, traj["success"]


def side_by_side(columns, header, size):
    """Spalten nebeneinander, kürzere mit ihrem letzten Bild aufgefüllt, Kopfzeile darüber."""
    n = max(len(f) for f in columns)
    columns = [f + [f[-1]] * (n - len(f)) for f in columns]
    bar_h = -(-size // 12 // 8) * 8                      # Vielfaches von 8 (Video-Codec)
    bar = Image.new("RGB", (size * len(columns), bar_h), (245, 245, 245))
    ImageDraw.Draw(bar).text((size // 40, bar_h // 4), header, font=font(size // 28),
                             fill=(30, 30, 30))
    bar = np.asarray(bar)
    sep = np.full((size, 8, 3), 255, dtype=np.uint8)    # 8 px: Breite bleibt durch 8 teilbar
    out = []
    for i in range(n):
        row = [columns[0][i]]
        for col in columns[1:]:
            row += [sep, col[i]]
        body = np.hstack(row)
        out.append(np.vstack([bar[:, :body.shape[1]] if bar.shape[1] >= body.shape[1]
                              else np.pad(bar, ((0, 0), (0, body.shape[1] - bar.shape[1]),
                                                (0, 0)), constant_values=245), body]))
    return out


# ==========================================================================
# Arbeitsraum, rundherum
# ==========================================================================
def orbit(size, n_frames=240):
    """Gelbe Trainings-Hülle, Kamera einmal rundherum (für Clip 4)."""
    from envs.ur5e_reach_env import HOME  # pylint: disable=import-outside-toplevel
    from scripts.show_workspace import (RGBA_HULL, Hull, build_model,  # pylint: disable=import-outside-toplevel
                                        no_clutter)
    model = build_model([("training_hull", Hull().mesh(), RGBA_HULL[:3] + [0.3])],
                        plain_floor=True)
    data = mujoco.MjData(model)
    data.qpos[:] = HOME
    data.mocap_pos[0] = [0, 0, -5]
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, size, size)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:], cam.distance, cam.elevation = (0.0, 0.25, 0.35), 2.4, -20
    frames = []
    for az in np.linspace(0, 360, n_frames, endpoint=False):
        cam.azimuth = az
        renderer.update_scene(data, camera=cam)
        no_clutter(renderer.scene)
        frames.append(renderer.render())
    renderer.close()
    return frames


def write(frames, path):
    """MP4 mit 50 fps (Echtzeit) oder GIF mit halber Bildrate (kleinere Datei)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gif":
        frames = frames[::2]
        imageio.mimsave(path, frames, duration=1000 * 2 / FPS, loop=0)    # duration in ms
        fps = FPS / 2
    else:
        imageio.mimsave(path, frames, fps=FPS, quality=8, macro_block_size=8)
        fps = FPS
    print(f"Gespeichert: {path} ({len(frames)} Bilder, {len(frames) / fps:.1f} s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condition", default="nominal", choices=list(CONDITIONS))
    parser.add_argument("--policies", nargs="+", default=["IK closed"],
                        help="'IK open', 'IK closed', 'Oracle' oder Pfade zu best_model.zip")
    parser.add_argument("--target", type=int, help="Ziel-Index im Benchmark (0 … n−1)")
    parser.add_argument("--pattern", nargs="+", choices=["ok", "fail", "any"],
                        help="Ziel wählen: erstes mit diesem Ergebnis pro Policy (laut CSV)")
    parser.add_argument("--csv", type=Path, default=RESULTS / "benchmark.csv")
    parser.add_argument("--size", type=int, default=720, help="Pixel pro Spalte (quadratisch)")
    parser.add_argument("--orbit", action="store_true", help="nur Arbeitsraum-Rundflug")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.size % 8:
        parser.error("--size muss durch 8 teilbar sein (Video-Codec)")

    if args.orbit:
        write(orbit(args.size), args.out or VIDEOS / "workspace_orbit.mp4")
        return

    policies = [make_policy(p) for p in args.policies]
    if args.pattern:
        if len(args.pattern) != len(policies):
            parser.error("--pattern braucht ein Ergebnis pro Policy")
        target, n_match, n_all = pick_target(args.condition, [p.name for p in policies],
                                             args.pattern, args.csv)
        print(f"Ziel {target}: Muster {args.pattern} trifft auf {n_match} von {n_all} Zielen "
              f"zu ({n_match / n_all:.0%})")
    elif args.target is not None:
        target = args.target
    else:
        parser.error("--target oder --pattern angeben")

    columns = []
    for i, policy in enumerate(policies):
        frames, success = record(args.condition, policy, target, args.size,
                                 TRAIL_COLORS[i % len(TRAIL_COLORS)])
        print(f"  {label(policy):28s} {'Erfolg' if success else 'verfehlt'}, "
              f"{len(frames)} Bilder")
        columns.append(frames)
    c = CONDITIONS[args.condition]
    same = "start, goal" + (", push" if c.get("push") else "") + (", noise" if c["noise"] else "")
    header = (f"condition: {args.condition}   ·   benchmark target #{target}   ·   "
              f"same {same} for every policy")
    write(side_by_side(columns, header, args.size),
          args.out or VIDEOS / f"{args.condition}_t{target}.mp4")


if __name__ == "__main__":
    main()
