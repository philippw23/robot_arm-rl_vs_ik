"""
Tests für compare/aggregate.py: Zusammenfassen über Trainings-Seeds (Phase 8).

Ausführen:  python -m pytest tests/test_aggregate.py -v
"""

import numpy as np

from compare.aggregate import aggregate, fmt, group_name, load_csv, markdown_table
from compare.benchmark import save_csv


def row(success, dist=0.001, collided=False):
    return {"success": success, "final_dist": dist, "time_to_goal": 0.5 if success else np.nan,
            "ee_path": 0.4, "straightness": 0.9, "joint_path": 1.0, "peak_qvel": 1.0,
            "jerk_rms": 100.0, "compute_ms": 0.2, "compute_max_ms": 0.4, "in_train": True,
            "collided": collided}


def test_group_name():
    assert group_name("sac_seed12") == "sac"
    assert group_name("residual_closed_b0.5_dr_h4_seed0") == "residual_closed_b0.5_dr_h4"
    assert group_name("IK open") == "IK open"


def test_aggregate_groups_seeds():
    per_policy = {"IK open": [row(True)] * 4,
                  "sac_seed0": [row(True)] * 4,
                  "sac_seed1": [row(True)] * 2 + [row(False)] * 2}
    groups = aggregate(per_policy)
    assert list(groups) == ["IK open", "sac"]
    np.testing.assert_allclose(groups["sac"]["success"], [1.0, 0.5])
    assert len(groups["IK open"]["success"]) == 1


def test_fmt():
    assert fmt(np.array([1.0, 0.5]), 100, 1, " %") == "75.0 % ± 25.0 [50.0–100.0]"
    assert fmt(np.array([1.0, 1.0]), 100, 1, " %") == "100.0 %"       # no spread if identical
    assert fmt(np.array([np.nan])) == "–"


def test_csv_round_trip(tmp_path):
    results = {"nominal": {"sac_seed0": [row(True), row(False)], "IK open": [row(True)] * 2}}
    save_csv(results, tmp_path / "b.csv")
    rows = load_csv(tmp_path / "b.csv")
    assert rows["nominal"]["sac_seed0"][1]["success"] is False
    assert rows["nominal"]["IK open"][0]["final_dist"] == 0.001


def test_collision_column_only_when_needed():
    groups = aggregate({"IK open": [row(True)]})
    assert "collisions" not in markdown_table("nominal", groups)
    groups = aggregate({"IK open": [row(True, collided=True)]})
    assert "collisions" in markdown_table("obstacle", groups)
