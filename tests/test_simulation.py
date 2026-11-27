import numpy as np
import pandas as pd
import pytest

from airport_ev_sim import Config, run_simulation
from airport_ev_sim.connectivity import connectivity_matrix

from .conftest import make_config_dict


@pytest.fixture
def result(config):
    return run_simulation(config)


def test_result_shapes(result, config):
    sim = config.simulation
    assert len(result.load_kw) == sim.n_steps
    assert list(result.load_kw.columns) == ["total_kw", "Short Stay", "Long Stay"]
    assert list(result.occupancy.columns) == ["total", "Short Stay", "Long Stay"]
    assert result.sessions["session_id"].is_unique
    assert result.sessions["arrival_h"].is_monotonic_increasing


def test_reproducible_with_seed(config):
    a, b = run_simulation(config), run_simulation(config)
    pd.testing.assert_frame_equal(a.sessions, b.sessions)
    pd.testing.assert_frame_equal(a.load_kw, b.load_kw)


def test_different_seed_differs(config):
    a = run_simulation(config)
    b = run_simulation(config.with_overrides(seed=8))
    assert not a.sessions["arrival_h"].equals(b.sessions["arrival_h"])


def test_random_seed_is_reported():
    data = make_config_dict()
    data["simulation"]["seed"] = None
    res = run_simulation(Config.from_dict(data))
    assert isinstance(res.seed, int)
    again = run_simulation(Config.from_dict(data).with_overrides(seed=res.seed))
    pd.testing.assert_frame_equal(res.sessions, again.sessions)


def test_classes_have_independent_random_streams():
    """Adding a class must not change the sessions of existing classes."""
    base = run_simulation(Config.from_dict(make_config_dict()))
    data = make_config_dict()
    extra = dict(data["classes"][0], name="Extra", share=0.0)
    data["classes"].insert(0, extra)
    bigger = run_simulation(Config.from_dict(data))
    for name in ("Short Stay", "Long Stay"):
        a = base.sessions[base.sessions["class"] == name].reset_index(drop=True)
        b = bigger.sessions[bigger.sessions["class"] == name].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)


def test_energy_balance_without_truncation():
    """With sessions far from the horizon edges, profile energy == delivered energy."""
    data = make_config_dict()
    data["simulation"]["days"] = 3
    for c in data["classes"]:
        c["arrival"] = {"dist": "uniform", "low": 1, "high": 2}
        c["dwell"] = {"dist": "uniform", "low": 0.5, "high": 10}
    cfg = Config.from_dict(data)
    for strategy in ("uncontrolled", "delayed", "average_rate"):
        res = run_simulation(cfg.with_overrides(charging_strategy=strategy))
        profile_energy = res.load_kw["total_kw"].sum() * cfg.simulation.dt_h
        assert profile_energy == pytest.approx(res.sessions["energy_delivered_kwh"].sum(), rel=1e-9)


def test_capacity_respected_in_occupancy():
    data = make_config_dict()
    data["classes"][1]["chargers"] = 25
    res = run_simulation(Config.from_dict(data))
    assert res.occupancy["Long Stay"].max() <= 25
    assert res.rejected["Long Stay"] > 0
    summary = res.summary()["classes"]["Long Stay"]
    assert summary["sessions_rejected_in_horizon"] == res.rejected["Long Stay"]
    assert 0 < summary["rejection_rate"] < 1


def test_connectivity_matches_occupancy(result, config):
    for name in ("Short Stay", "Long Stay"):
        s = result.sessions[result.sessions["class"] == name]
        m = connectivity_matrix(s["arrival_h"].to_numpy(), s["departure_h"].to_numpy(), config.simulation)
        assert m.shape == (len(s), config.simulation.n_steps)
        np.testing.assert_array_equal(m.sum(axis=0), result.occupancy[name].to_numpy())


def test_summary_figures(result):
    s = result.summary()
    assert s["sessions"] == len(result.sessions)
    assert s["peak_kw"] == pytest.approx(result.load_kw["total_kw"].max(), abs=1e-3)
    assert set(s["classes"]) == {"Short Stay", "Long Stay"}
    total_energy = sum(c["energy_kwh"] for c in s["classes"].values())
    assert total_energy == pytest.approx(s["energy_kwh"], abs=0.01)
    assert 0 < s["load_factor"] <= 1


def test_zero_demand_class_is_handled():
    data = make_config_dict()
    data["classes"][0]["share"] = 0.0
    data["classes"][1]["share"] = 1.0
    res = run_simulation(Config.from_dict(data))
    assert (res.load_kw["Short Stay"] == 0).all()
    assert res.summary()["classes"]["Short Stay"]["sessions"] == 0


def test_all_classes_empty():
    data = make_config_dict()
    data["demand"]["ev_share"] = 0.0
    res = run_simulation(Config.from_dict(data))
    assert len(res.sessions) == 0
    assert (res.load_kw["total_kw"] == 0).all()
    assert res.summary()["load_factor"] == 0.0


def test_many_classes_scale():
    """Arbitrary numbers of classes are supported."""
    data = make_config_dict()
    template = data["classes"][1]
    data["classes"] = [dict(template, name=f"Class {i}", share=1 / 25) for i in range(25)]
    data["demand"]["normalize_shares"] = True
    res = run_simulation(Config.from_dict(data))
    assert res.load_kw.shape[1] == 26
