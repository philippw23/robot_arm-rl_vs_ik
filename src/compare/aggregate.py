"""
Phase 8: Benchmark-Ergebnisse über Trainings-Seeds zusammenfassen.

Liest die CSV von compare.benchmark, fasst Policies zusammen, die sich nur im Seed unterscheiden
(sac_seed0, sac_seed1, … → SAC), und gibt pro Bedingung eine Markdown-Tabelle aus:
Mittelwert ± Standardabweichung über die Seeds, [min–max] bei mehr als einem Seed.
Damit kommen alle Zahlen in README und Ergebnis-Doku aus genau einer Datei.

Ausführen:
  python -m compare.aggregate                                   (src/compare/results/benchmark.csv)
  python -m compare.aggregate pfad/zu/benchmark.csv --conditions nominal far
Tests: python -m pytest tests/test_aggregate.py -v
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

from compare.benchmark import RESULTS, summarize

# Anzeigenamen der Gruppen (Gruppe = Policy-Name ohne _seedN). Unbekannte bleiben, wie sie sind.
LABELS = {
    "Orakel": "Oracle",
    "IK open": "IK open-loop",
    "IK closed": "IK closed-loop",
    "IK avoid": "IK avoid",
    "sac": "SAC",
    "residual_open_b0.5_dr_h4": "Residual (open base)",
    "residual_closed_b0.5_dr_h4": "Residual (closed base)",
}
BOOL_COLS = {"success", "in_train", "collided"}
SEED_RE = re.compile(r"_seed\d+$")


def group_name(policy):
    """'sac_seed2' → 'sac'; Namen ohne Seed bleiben unverändert."""
    return SEED_RE.sub("", policy)


def load_csv(path):
    """Returns: rows[condition][policy] = Liste von Metrik-Dicts mit Zahlen statt Strings."""
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if k in ("condition", "policy"):
                    continue
                row[k] = (v == "True") if k in BOOL_COLS else float(v)
            row.setdefault("collided", False)       # CSVs von vor dem Hindernis-Env
            rows.setdefault(r["condition"], {}).setdefault(r["policy"], []).append(row)
    return rows


def aggregate(per_policy):
    """per_policy: {policy: rows} einer Bedingung.
    Returns: {gruppe: {kennzahl: np.array (ein Wert pro Seed)}}, Reihenfolge wie in der CSV."""
    groups = {}
    for policy, rows in per_policy.items():
        summary = summarize(rows)
        g = groups.setdefault(group_name(policy), {})
        for k, v in summary.items():
            g.setdefault(k, []).append(v)
    return {g: {k: np.array(v, dtype=float) for k, v in m.items()} for g, m in groups.items()}


def fmt(values, scale=1.0, digits=0, unit="", spread=True):
    """'mean ± std [min–max]' (nur bei mehreren Seeds), NaN → '–'."""
    v = values[~np.isnan(values)] * scale
    if v.size == 0:
        return "–"
    s = f"{v.mean():.{digits}f}{unit}"
    if v.size > 1 and spread and v.std() > 0.5 * 10 ** -digits:
        s += f" ± {v.std():.{digits}f} [{v.min():.{digits}f}–{v.max():.{digits}f}]"
    return s


def markdown_table(cond, groups):
    has_collisions = any(np.any(m["collided"] > 0) for m in groups.values())
    head = ["Policy", "seeds", "success", "median error", "time to goal", "jerk RMS", "ms / step"]
    if has_collisions:
        head.append("collisions")
    lines = [f"**{cond}**", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g, m in groups.items():
        cells = [LABELS.get(g, g), str(len(m["success"])),
                 fmt(m["success"], 100, 1, " %"),
                 fmt(m["dist_med"], 1000, 2, " mm"),
                 fmt(m["time"], 1, 2, " s"),
                 fmt(m["jerk"], 1, 0),
                 fmt(m["ms"], 1, 2, spread=False)]
        if has_collisions:
            cells.append(fmt(m["collided"], 100, 1, " %"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="?", type=Path, default=RESULTS / "benchmark.csv")
    parser.add_argument("--conditions", nargs="+", help="nur diese Bedingungen (Standard: alle)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")     # ± und – auch in der Windows-Konsole

    rows = load_csv(args.csv)
    for cond in args.conditions or rows:
        print(markdown_table(cond, aggregate(rows[cond])), end="\n\n")
    print("Mean ± std over training seeds [min–max]; each seed is evaluated on the same targets. "
          "Time to goal: successful episodes only. Error: final distance, median over targets; "
          "meaningful only for hold conditions, otherwise the episode ends below the 1 cm threshold.")


if __name__ == "__main__":
    main()
