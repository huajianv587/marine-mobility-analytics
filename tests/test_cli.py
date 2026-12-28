"""CLI tests: parser, info, config validation, delegation (mocked)."""
import json

import pytest

import cli


def test_parser_commands():
    parser = cli.build_parser()
    args = parser.parse_args(["v2", "--quick", "--seed", "7"])
    assert args.command == "v2" and args.quick and args.seed == 7
    args = parser.parse_args(["download", "--date", "2024-06-15"])
    assert args.command == "download" and args.modulus == 25
    with pytest.raises(SystemExit):
        parser.parse_args(["bogus"])


def test_info_runs(capsys):
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "marine-mobility-analytics" in out


def test_v2_delegates_with_config(tmp_path, monkeypatch):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"seed": 3, "n_folds": 4}))
    calls = []
    monkeypatch.setattr(cli, "_run_script",
                        lambda script, extra: calls.append((script, extra)) or 0)
    assert cli.main(["v2", "--config", str(cfg_path), "--quick"]) == 0
    script, extra = calls[0]
    assert script == "run_v2_analysis.py"
    assert "--config" in extra and "--quick" in extra


def test_v2_rejects_bad_config(tmp_path, monkeypatch):
    cfg_path = tmp_path / "bad.json"
    cfg_path.write_text(json.dumps({"unknown_key": 1}))
    monkeypatch.setattr(cli, "_run_script", lambda s, e: 0)
    with pytest.raises(ValueError):
        cli.main(["v2", "--config", str(cfg_path)])


def test_advanced_delegation(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_run_script",
                        lambda script, extra: calls.append((script, extra)) or 0)
    assert cli.main(["advanced", "--seed", "1"]) == 0
    assert calls[0][0] == "run_advanced_analysis.py"
    assert calls[0][1][:2] == ["--seed", "1"]


def test_cross_day_delegation(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_run_script",
                        lambda script, extra: calls.append((script, extra)) or 0)
    assert cli.main(["cross-day", "--quick", "--seed", "3"]) == 0
    assert calls[0][0] == "run_cross_day_analysis.py"
    assert "--quick" in calls[0][1] and "--seed" in calls[0][1]
    args = cli.build_parser().parse_args(["cross-day"])
    assert args.command == "cross-day" and args.seed == 42


def test_v12_delegation(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "_run_script",
                        lambda script, extra: calls.append((script, extra)) or 0)
    assert cli.main(["v12", "--quick", "--window", "5"]) == 0
    assert calls[0][0] == "run_v12_analysis.py"
    assert "--quick" in calls[0][1] and "5" in calls[0][1]
    args = cli.build_parser().parse_args(["v12"])
    assert args.command == "v12" and args.window == 8


def test_demo_synthetic_cli(capsys):
    assert cli.main(["demo", "--synthetic"]) == 0
    out = capsys.readouterr().out
    assert "Synthetic demo" in out


def test_demo_missing_sample_returns_2(tmp_path):
    assert cli.main(["demo", "--sample",
                     str(tmp_path / "missing.csv")]) == 2
