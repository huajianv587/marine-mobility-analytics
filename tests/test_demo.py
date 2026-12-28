"""Tests for the demo CLI helpers and the demo notebook."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from demo import print_demo_summary, run_synthetic_demo, score_sample

ROOT = Path(__file__).resolve().parent.parent


def test_synthetic_demo_runs_without_data(capsys):
    summary = run_synthetic_demo(seed=42)
    assert summary["mode"] == "synthetic"
    assert summary["n_tracks"] > 0
    assert summary["top_risk_tracks"]
    assert 0.0 <= summary["top_risk_tracks"][0]["risk_score"] <= 100.0
    print_demo_summary(summary)
    out = capsys.readouterr().out
    assert "Synthetic demo" in out
    assert "not real-world accuracy" in out


def _write_sample(path: Path, n_vessels: int = 8, n_pings: int = 120):
    fieldnames = ["timestamp", "type_of_mobile", "mmsi", "latitude",
                  "longitude", "navigational_status", "sog_kn", "cog_deg",
                  "heading_deg", "ship_type", "name"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for v in range(n_vessels):
            for i in range(n_pings):
                writer.writerow({
                    "timestamp": f"2024-06-15T{i // 60:02d}:{i % 60:02d}:00+00:00",
                    "type_of_mobile": "Class A",
                    "mmsi": 200000000 + v,
                    "latitude": 55.0 + v * 0.1 + i * 0.005,
                    "longitude": 10.0 + v * 0.1,
                    "navigational_status": "Under way using engine",
                    # One vessel teleports once so rules must fire.
                    "sog_kn": 10.0,
                    "cog_deg": 0.0,
                    "heading_deg": 0.0,
                    "ship_type": "Cargo" if v % 2 else "Fishing",
                    "name": f"DEMO {v}",
                })
                if v == 0 and i == 60:
                    writer.writerow({
                        "timestamp": "2024-06-15T01:01:00+00:00",
                        "type_of_mobile": "Class A", "mmsi": 200000000,
                        "latitude": 55.6, "longitude": 10.0,
                        "navigational_status": "Under way using engine",
                        "sog_kn": 10.0, "cog_deg": 0.0, "heading_deg": 0.0,
                        "ship_type": "Fishing", "name": "DEMO 0",
                    })


def test_score_sample_and_csv_out(tmp_path, capsys):
    sample = tmp_path / "sample.csv"
    _write_sample(sample)
    out_csv = tmp_path / "flagged.csv"
    summary = score_sample(str(sample), out_csv=str(out_csv))
    assert summary["vessels"] == 8
    assert summary["segments"] > 0
    assert summary["rule_flagged"] >= 1  # the teleport
    assert 0.0 <= summary["ml_flag_rate"] <= 1.0
    assert out_csv.exists()
    with open(out_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == summary["flagged_total"]
    assert {"mmsi", "t0_utc", "latitude", "longitude", "rule_flags",
            "isolation_forest_score"} <= set(rows[0])
    print_demo_summary(summary)
    assert "human-review workload" in capsys.readouterr().out


def test_score_sample_missing_file_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="download a sample"):
        score_sample(str(tmp_path / "nope.csv"))


def test_demo_notebook_is_valid_and_code_compiles():
    notebook = ROOT / "notebooks" / "demo.ipynb"
    assert notebook.exists(), "notebooks/demo.ipynb is part of the demo"
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    assert len(code_cells) >= 4 and len(md_cells) >= 3
    for cell in code_cells:
        source = "".join(cell["source"])
        compile(source, "<notebook-cell>", "exec")  # syntax check only
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    # Honest-limit language must travel with the demo.
    assert "no anomaly ground truth" in joined
