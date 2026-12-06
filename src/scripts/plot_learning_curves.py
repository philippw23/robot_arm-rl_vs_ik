"""
Phase 8: Lernkurven über Trainings-Seeds (Erfolgsquote der Auswertung während des Trainings).

Liest runs/<gruppe>_seedN/evaluations.npz (vom EvalCallback in rl/train.py) und zeichnet pro
Gruppe den Mittelwert über die Seeds mit einem Band (min–max), x-Achse logarithmisch:
die Residual-Policies starten bei ~100 %, SAC braucht ~200k Schritte.

Achtung beim Lesen: Residual-Runs wurden mit Domain Randomization trainiert und ausgewertet
(Rauschen, Schwerkraftkompensation aus), SAC ohne. Die Kurven zeigen also, wie schnell jede
Methode lernt, nicht gleich schwere Aufgaben.

Ausführen:
  python src/scripts/plot_learning_curves.py
  python src/scripts/plot_learning_curves.py --out src/compare/results/learning_curves.png --no-show
"""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = ROOT / "src/compare/results/learning_curves.png"

# (Ordner-Präfix ohne _seedN, Beschriftung, Farbe)
GROUPS = [
    ("sac", "SAC from scratch", "#d62728"),
    ("residual_open_b0.5_dr_h4", "Residual RL, open-loop IK base (DR)", "#1f77b4"),
    ("residual_closed_b0.5_dr_h4", "Residual RL, closed-loop IK base (DR)", "#2ca02c"),
]


def load_group(prefix, runs=RUNS):
    """Returns: (timesteps, success (n_seeds, n_evals)) oder None, wenn kein Run da ist.
    Seeds mit unterschiedlich vielen Auswertungen werden auf die kürzeste gekürzt."""
    pattern = re.compile(re.escape(prefix) + r"_seed\d+$")
    curves = []
    for d in sorted(runs.iterdir()):
        f = d / "evaluations.npz"
        if pattern.fullmatch(d.name) and f.exists():
            data = np.load(f)
            curves.append((data["timesteps"], data["successes"].mean(axis=1)))
    if not curves:
        return None
    n = min(len(t) for t, _ in curves)
    return curves[0][0][:n], np.array([s[:n] for _, s in curves])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for prefix, label, color in GROUPS:
        group = load_group(prefix)
        if group is None:
            print(f"keine Runs für {prefix}, übersprungen")
            continue
        t, s = group
        ax.plot(t, 100 * s.mean(axis=0), color=color, lw=2,
                label=f"{label} ({len(s)} seeds)")
        ax.fill_between(t, 100 * s.min(axis=0), 100 * s.max(axis=0), color=color, alpha=0.2)
        first95 = t[np.argmax(s.mean(axis=0) >= 0.95)] if np.any(s.mean(axis=0) >= 0.95) else None
        print(f"{label:40s} {len(s)} seeds, ≥ 95 % ab {first95} Schritten, "
              f"Ende {100 * s[:, -1].mean():.1f} %")

    ax.set_xscale("log")
    ax.set_xlabel("environment steps")
    ax.set_ylabel("evaluation success rate [%]")
    ax.set_ylim(-2, 102)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="center left")
    ax.set_title("Learning curves: mean over seeds, band = min–max")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Gespeichert: {args.out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
