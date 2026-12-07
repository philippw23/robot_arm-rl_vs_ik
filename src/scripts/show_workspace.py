"""
Trainingsbereich des RL-Agenten als transparente Hülle in MuJoCo, optional mit Benchmark-Ergebnissen.

  gelbe Hülle:   Arbeitsraum, aus dem im Training die Ziele kommen
                 (Ziel = fk(HOME + Zufall in ± 0.8 rad pro Gelenk), z > 0.15 m)
  grün / rot:    Benchmark-Ziele der gewählten Bedingung, getroffen / verfehlt von --policy
                 (aus src/compare/results/benchmark.csv, vorher compare.benchmark laufen lassen)

Wie die Hülle entsteht:
  1. viele Trainingsziele würfeln (nur fk, keine Physik)
  2. in ein 3D-Gitter einsortieren (Histogramm) und weichzeichnen → Dichte
  3. Schwelle so wählen, dass --coverage der Ziele innerhalb liegt
  4. Oberfläche dieser Schwelle als Dreiecksnetz (Surface Nets), als Mesh in die Szene

Ausführen:
  python src/scripts/show_workspace.py                              (interaktiver Viewer)
  python src/scripts/show_workspace.py --policy "IK open" --condition no_gravcomp
  python src/scripts/show_workspace.py --png src/compare/results/workspace.png
  python src/scripts/show_workspace.py --no-results                 (nur die Hülle)

Phase 8 (Bilder für Doku und Posts, alle mit --png):
  --views          drei Ansichten nebeneinander (schräg, Seite, oben)
  --cloud 4000     Trainingsziele als Punktwolke, nach Höhe eingefärbt (ersetzt die Hülle)
  --far-hull       zweite, blaue Hülle für die Ziele der Bedingung far (goal_range 1.2)
  --outside-only   nur Benchmark-Ziele außerhalb der gelben Hülle zeigen
  --plain-floor    hellgrauer Boden statt Schachbrett, --alpha Deckkraft der Hülle
  python src/scripts/show_workspace.py --no-results --views --plain-floor --alpha 0.3 \\
      --png src/compare/results/workspace_views.png
  python src/scripts/show_workspace.py --no-results --cloud 4000 --plain-floor \\
      --png src/compare/results/workspace_cloud.png
  python src/scripts/show_workspace.py --far-hull --outside-only --plain-floor --alpha 0.3 \\
      --distance 2.8 --png src/compare/results/workspace_far.png
"""

import argparse
import csv
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from envs.ur5e_reach_env import HOME, SCENE
from kinematics.fk import fk

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "src/compare/results/benchmark.csv"
TRAIN_RANGE = 0.8                   # goal_range im Training
FAR_RANGE = 1.2                     # goal_range der Benchmark-Bedingung far
MIN_GOAL_Z = 0.15                   # wie in UR5eReachEnv._sample_goal
CLOUD_SEED = 50_000                 # eigene Seeds, nicht Training/Evaluation/Benchmark

RGBA_HULL = [1.0, 0.75, 0.1, 0.22]
RGBA_FAR_HULL = [0.2, 0.45, 1.0, 0.12]
RGBA_FLOOR = [0.85, 0.85, 0.85, 1.0]
VIEWS = [("oblique", 135, -25), ("side", 90, 0), ("top", 90, -89)]   # (Name, Azimut, Elevation)
RGBA_HIT = [0.1, 0.8, 0.2, 0.8]
RGBA_MISS = [0.9, 0.1, 0.1, 1.0]


# ==========================================================================
# Hülle des Trainingsbereichs
# ==========================================================================
def sample_training_goals(n, seed=CLOUD_SEED, goal_range=TRAIN_RANGE):
    """n Zielpositionen wie in UR5eReachEnv._sample_goal (Standard: goal_range des Trainings)."""
    rng = np.random.default_rng(seed)
    goals = []
    while len(goals) < n:
        p = fk(HOME + rng.uniform(-goal_range, goal_range, 6))[:3, 3]
        if p[2] > MIN_GOAL_Z:
            goals.append(p)
    return np.array(goals)


def density_grid(points, cell, sigma_cells):
    """Weichgezeichnetes 3D-Histogramm. Returns (Dichte, Ursprung des Gitters)."""
    pad = int(np.ceil(4 * sigma_cells)) + 2            # Rand, damit die Hülle geschlossen ist
    lo = points.min(axis=0) - pad * cell
    shape = np.ceil((points.max(axis=0) + pad * cell - lo) / cell).astype(int) + 1
    idx = np.floor((points - lo) / cell).astype(int)
    hist = np.zeros(shape)
    np.add.at(hist, tuple(idx.T), 1.0)

    # Gauß-Weichzeichner über FFT (Faltung = Multiplikation im Frequenzraum)
    freqs = [np.fft.fftfreq(s) for s in shape]
    fx, fy, fz = np.meshgrid(*freqs, indexing="ij")
    kernel = np.exp(-2 * (np.pi * sigma_cells) ** 2 * (fx**2 + fy**2 + fz**2))
    dens = np.real(np.fft.ifftn(np.fft.fftn(hist) * kernel))
    return dens, lo


def surface_nets(dens, level, lo, cell):
    """Isofläche dens = level als Dreiecksnetz (Naive Surface Nets).

    Ein Vertex pro Gitterwürfel, den die Fläche schneidet (Mittel der Schnittpunkte auf
    seinen Kanten). Für jede Gitterkante, die die Fläche kreuzt, ein Viereck aus den vier
    Würfeln um diese Kante. Dreiecke gegen den Uhrzeigersinn von außen gesehen.
    """
    inside = dens > level
    nx, ny, nz = dens.shape
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
             if np.abs(corners[a] - corners[b]).sum() == 1]

    # Würfel, deren 8 Ecken teils innen, teils außen liegen
    win = np.lib.stride_tricks.sliding_window_view(inside, (2, 2, 2)).reshape(nx - 1, ny - 1, nz - 1, 8)
    vert_id = -np.ones((nx - 1, ny - 1, nz - 1), dtype=int)
    verts = []
    for c in np.argwhere(win.any(-1) & ~win.all(-1)):
        vals = np.array([dens[tuple(c + o)] for o in corners])
        pts = []
        for a, b in edges:
            if (vals[a] > level) != (vals[b] > level):
                t = (level - vals[a]) / (vals[b] - vals[a])
                pts.append(corners[a] + t * (corners[b] - corners[a]))
        vert_id[tuple(c)] = len(verts)
        verts.append(c + np.mean(pts, axis=0))

    faces = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3          # Drehung u → v ergibt +axis
        # Gitterkante p → p + e_axis, an der innen/außen wechselt
        crossing = inside != np.roll(inside, -1, axis=axis)
        crossing[tuple(slice(-1, None) if d == axis else slice(None) for d in range(3))] = False
        for p in np.argwhere(crossing):
            if p[u] == 0 or p[v] == 0:          # am Rand fehlen Nachbarwürfel (Rand ist außen)
                continue
            quad = []                           # die vier Würfel um die Kante, im Kreis
            for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
                q = p.copy()
                q[u] += du
                q[v] += dv
                quad.append(vert_id[tuple(q)])
            if not inside[tuple(p)]:            # innen liegt bei p + e_axis: Normale nach −axis
                quad = quad[::-1]
            faces += [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]

    return lo + (np.array(verts) + 0.5) * cell, np.array(faces)


class Hull:
    """Hülle, die coverage der Ziele einschließt: Dreiecksnetz (mesh) und Test, ob Punkte
    innerhalb liegen (contains), beides aus derselben Dichte und Schwelle."""

    def __init__(self, n=20_000, cell=0.02, sigma_cells=1.5, coverage=0.97,
                 goal_range=TRAIN_RANGE):
        goals = sample_training_goals(n, goal_range=goal_range)
        self.cell = cell
        self.dens, self.lo = density_grid(goals, cell, sigma_cells)
        self.level = np.quantile(self.dens[self._index(goals)], 1 - coverage)

    def _index(self, points):
        return tuple(np.floor((np.asarray(points) - self.lo) / self.cell).astype(int).T)

    def mesh(self):
        return surface_nets(self.dens, self.level, self.lo, self.cell)

    def contains(self, points):
        """Bool pro Punkt: liegt er in der Hülle? Punkte außerhalb des Gitters: False."""
        idx = np.floor((np.asarray(points) - self.lo) / self.cell).astype(int)
        valid = np.all((idx >= 0) & (idx < self.dens.shape), axis=1)
        out = np.zeros(len(idx), dtype=bool)
        out[valid] = self.dens[tuple(idx[valid].T)] > self.level
        return out


def training_hull(coverage=0.97, goal_range=TRAIN_RANGE):
    """Vertices und Dreiecke der Hülle, die coverage der Trainingsziele einschließt."""
    return Hull(coverage=coverage, goal_range=goal_range).mesh()


def build_model(hulls, plain_floor=False):
    """UR5e-Szene plus Hüllen als Meshes (nur Anzeige: keine Kollision, keine Masse).
    hulls: Liste von (name, (verts, faces), rgba)."""
    spec = mujoco.MjSpec.from_file(SCENE)
    for name, (verts, faces), rgba in hulls:
        spec.add_mesh(name=name, uservert=verts.flatten().tolist(),
                      userface=faces.flatten().tolist())
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                                rgba=rgba, contype=0, conaffinity=0)
    if plain_floor:                 # Schachbrett mischt sich sonst mit der transparenten Hülle
        floor = spec.geom("floor")
        floor.material = ""
        floor.rgba = RGBA_FLOOR
    spec.visual.global_.offwidth = spec.visual.global_.offheight = 1080
    return spec.compile()


# ==========================================================================
# Benchmark-Ergebnisse und Darstellung
# ==========================================================================
def load_results(condition, policy):
    """(Zielpositionen, Erfolg) einer Policy unter einer Bedingung aus der Benchmark-CSV."""
    if not CSV_PATH.exists():
        raise SystemExit(f"{CSV_PATH} fehlt: erst python -m compare.benchmark ... ausführen")
    pts, ok = [], []
    with open(CSV_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["condition"] == condition and row["policy"] == policy:
                pts.append([float(row[k]) for k in ("goal_x", "goal_y", "goal_z")])
                ok.append(row["success"] == "True")
    if not pts:
        raise SystemExit(f"Keine Zeilen für condition={condition!r}, policy={policy!r} in {CSV_PATH}")
    return np.array(pts), np.array(ok)


def add_spheres(scene, points, radius, rgba):
    """Kugeln an die Szene anhängen (nur Anzeige: keine Masse, keine Kollision).
    rgba: eine Farbe für alle oder ein Array mit einer Farbe pro Punkt."""
    rgba = np.asarray(rgba, dtype=np.float32)
    colors = rgba if rgba.ndim == 2 else np.broadcast_to(rgba, (len(points), 4))
    for p, c in zip(points, colors):
        if scene.ngeom >= scene.maxgeom:
            print("Warnung: maxgeom erreicht, nicht alle Punkte gezeichnet")
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], type=mujoco.mjtGeom.mjGEOM_SPHERE,
                            size=[radius, 0, 0], pos=np.asarray(p, dtype=float),
                            mat=np.eye(3).flatten(), rgba=np.array(c, dtype=np.float32))
        scene.ngeom += 1


def no_clutter(scene):
    """Ohne Schatten und Spiegelung, sonst wirft die Hülle ein Muster auf den Boden."""
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0


def make_camera(args, azimuth=None, elevation=None):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.25, 0.35]
    cam.distance = args.distance
    cam.azimuth = args.azimuth if azimuth is None else azimuth
    cam.elevation = args.elevation if elevation is None else elevation
    return cam


def cloud_markers(n):
    """n Trainingsziele als kleine Punkte, Farbe nach Höhe z (viridis): zeigt, wo Ziele
    häufig waren (dichter Kern) und wo selten (Rand), was eine Hülle versteckt."""
    import matplotlib  # pylint: disable=import-outside-toplevel
    goals = sample_training_goals(n, seed=CLOUD_SEED + 1)
    z = (goals[:, 2] - goals[:, 2].min()) / np.ptp(goals[:, 2])
    colors = matplotlib.colormaps["viridis"](z)
    colors[:, 3] = 0.9
    return [(goals, 0.0035, colors)]


def render(model, data, cam, markers, size=1080):
    """Ein Standbild (H, W, 3) mit den Markern. max_geom reicht auch für große Punktwolken."""
    n_markers = sum(len(pts) for pts, _, _ in markers)
    renderer = mujoco.Renderer(model, size, size, max_geom=10_000 + n_markers)
    renderer.update_scene(data, camera=cam)
    no_clutter(renderer.scene)
    for pts, r, rgba in markers:
        add_spheres(renderer.scene, pts, r, rgba)
    img = renderer.render()
    renderer.close()
    return img


def save_views(model, data, args, markers, path):
    """Drei Ansichten nebeneinander: schräg, Seite (Höhe, z > 0.15 m), oben (Grundfläche)."""
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    fig, axes = plt.subplots(1, len(VIEWS), figsize=(6 * len(VIEWS), 6.4))
    for ax, (name, az, el) in zip(axes, VIEWS):
        ax.imshow(render(model, data, make_camera(args, az, el), markers, size=900))
        ax.set_title(name, fontsize=16)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coverage", type=float, default=0.97,
                        help="Anteil der Trainingsziele innerhalb der Hülle")
    parser.add_argument("--condition", default="far")
    parser.add_argument("--policy", default="sac_seed0")
    parser.add_argument("--no-results", action="store_true", help="nur die Hülle zeigen")
    parser.add_argument("--png", help="Standbild speichern statt Viewer öffnen")
    parser.add_argument("--azimuth", type=float, default=135)
    parser.add_argument("--elevation", type=float, default=-25)
    parser.add_argument("--distance", type=float, default=2.2)
    parser.add_argument("--views", action="store_true", help="drei Ansichten (nur mit --png)")
    parser.add_argument("--cloud", type=int, default=0, help="N Trainingsziele als Punktwolke")
    parser.add_argument("--far-hull", action="store_true", help="blaue Hülle für die far-Ziele")
    parser.add_argument("--outside-only", action="store_true",
                        help="nur Benchmark-Ziele außerhalb der gelben Hülle")
    parser.add_argument("--plain-floor", action="store_true", help="hellgrauer Boden")
    parser.add_argument("--alpha", type=float, default=RGBA_HULL[3], help="Deckkraft der Hülle")
    args = parser.parse_args()
    if args.views and not args.png:
        parser.error("--views braucht --png")

    train_hull = Hull(coverage=args.coverage)
    hulls = []
    if not args.cloud:              # die Punktwolke ersetzt die gelbe Hülle
        hulls.append(("training_hull", train_hull.mesh(), RGBA_HULL[:3] + [args.alpha]))
    if args.far_hull:
        hulls.append(("far_hull", training_hull(coverage=args.coverage, goal_range=FAR_RANGE),
                      RGBA_FAR_HULL))
    model = build_model(hulls, plain_floor=args.plain_floor)
    data = mujoco.MjData(model)
    data.qpos[:] = HOME
    data.mocap_pos[0] = [0, 0, -5]          # rote Zielkugel aus dem Bild schieben
    mujoco.mj_forward(model, data)

    markers = cloud_markers(args.cloud) if args.cloud else []
    if not args.no_results:
        pts, ok = load_results(args.condition, args.policy)
        # "im Trainingsbereich" hier räumlich (in der gelben Hülle), nicht wie im Benchmark
        # über die Gelenkwinkel des Ziels: nur so passt der Filter zum Bild
        inside = train_hull.contains(pts)
        print(f"{args.policy} / {args.condition}: {ok.sum()} von {len(ok)} getroffen; "
              f"in der Hülle {ok[inside].mean():.0%} von {inside.sum()}, "
              f"außerhalb {ok[~inside].mean():.0%} von {(~inside).sum()}")
        if args.outside_only:
            pts, ok = pts[~inside], ok[~inside]
        markers += [(pts[ok], 0.010, RGBA_HIT), (pts[~ok], 0.016, RGBA_MISS)]

    if args.png:
        if args.views:
            save_views(model, data, args, markers, args.png)
        else:
            import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
            plt.imsave(args.png, render(model, data, make_camera(args), markers))
        print(f"Gespeichert: {args.png}")
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        cam = make_camera(args)
        viewer.cam.lookat[:], viewer.cam.distance = cam.lookat, cam.distance
        viewer.cam.azimuth, viewer.cam.elevation = cam.azimuth, cam.elevation
        no_clutter(viewer.user_scn)
        viewer.user_scn.ngeom = 0
        for pts, r, rgba in markers:
            add_spheres(viewer.user_scn, pts, r, rgba)
        while viewer.is_running():           # keine Physik: Arm steht in HOME
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
