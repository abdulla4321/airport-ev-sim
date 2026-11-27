import json

import numpy as np
import pandas as pd
import pytest
import yaml

from airport_ev_sim import Config, run_simulation, write_results
from airport_ev_sim.cli import main

from .conftest import EXAMPLES, make_config_dict


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(make_config_dict(outputs={"formats": ["csv", "parquet"]})))
    return path


def test_write_results_layout(tmp_path, config):
    result = run_simulation(config)
    write_results(result, tmp_path, plots=False)
    for name in ("summary.json", "config_resolved.yaml", "sessions.csv", "load_kw.csv", "occupancy.csv"):
        assert (tmp_path / name).is_file(), name
    assert not (tmp_path / "plots").exists()

    load = pd.read_csv(tmp_path / "load_kw.csv", index_col=0, parse_dates=True)
    assert load.shape == result.load_kw.shape
    np.testing.assert_allclose(load["total_kw"].to_numpy(), result.load_kw["total_kw"].to_numpy())

    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["seed"] == config.simulation.seed


def test_resolved_config_reproduces_run(tmp_path, config):
    result = run_simulation(config)
    write_results(result, tmp_path, plots=False)
    again = run_simulation(Config.from_yaml(tmp_path / "config_resolved.yaml"))
    pd.testing.assert_frame_equal(result.sessions, again.sessions)


def test_npz_contents(tmp_path, config):
    result = run_simulation(config)
    write_results(result, tmp_path, plots=False)
    with np.load(tmp_path / "connectivity" / "long_stay.npz") as z:
        n = int((result.sessions["class"] == "Long Stay").sum())
        assert z["connected"].shape == (n, config.simulation.n_steps)
        assert z["connected"].dtype == bool
        assert z["session_id"].shape == (n,)
        assert z["time_epoch_s"].shape == (config.simulation.n_steps,)
        assert float(z["dt_h"]) == 0.25
        np.testing.assert_array_equal(z["connected"].sum(axis=0), result.occupancy["Long Stay"].to_numpy())
        assert pd.Timestamp(int(z["time_epoch_s"][0]), unit="s") == config.simulation.start


def test_parquet_output(tmp_path, config_file):
    pytest.importorskip("pyarrow")
    out = tmp_path / "out"
    assert main(["run", str(config_file), "-o", str(out), "--no-plots"]) == 0
    sessions = pd.read_parquet(out / "sessions.parquet")
    assert len(sessions) == len(pd.read_csv(out / "sessions.csv"))


def test_plots_written(tmp_path, config):
    result = run_simulation(config.with_overrides(days=1))
    paths = write_results(result, tmp_path, plots=True)
    svgs = [p for p in paths if p.suffix == ".svg"]
    assert len(svgs) == 4 + len(config.classes)
    assert (tmp_path / "plots" / "classes" / "short_stay.svg").stat().st_size > 1000


def test_cli_validate(capsys, config_file):
    assert main(["validate", str(config_file)]) == 0
    out = capsys.readouterr().out
    assert "Short Stay" in out and "Configuration is valid" in out


def test_cli_run_with_overrides(tmp_path, config_file, capsys):
    out = tmp_path / "out"
    code = main(
        ["run", str(config_file), "-o", str(out), "--no-plots", "--days", "1", "--seed", "3", "--strategy", "delayed"]
    )
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert (summary["days"], summary["seed"], summary["charging_strategy"]) == (1, 3, "delayed")
    assert "Peak load" in capsys.readouterr().out


def test_cli_reports_config_errors(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(make_config_dict(demand={"mode": "nope"})))
    assert main(["validate", str(bad)]) == 2
    assert "demand.mode" in capsys.readouterr().err
    assert main(["validate", str(tmp_path / "missing.yaml")]) == 2


def test_cli_init(tmp_path, capsys):
    target = tmp_path / "new.yaml"
    assert main(["init", str(target)]) == 0
    Config.from_yaml(target)
    assert main(["init", str(target)]) == 1  # refuses to overwrite
    assert main(["init", str(target), "--force"]) == 0


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "airport-ev-sim" in capsys.readouterr().out


@pytest.mark.slow
@pytest.mark.parametrize("example", ["sfo", "generic_airport"])
def test_examples_run_end_to_end(tmp_path, example):
    out = tmp_path / example
    assert main(["run", str(EXAMPLES / example / "config.yaml"), "-o", str(out), "--days", "2", "--no-plots"]) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sessions"] > 0 and summary["peak_kw"] > 0
