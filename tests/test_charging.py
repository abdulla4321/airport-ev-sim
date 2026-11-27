import numpy as np
import pandas as pd
import pytest

from airport_ev_sim.charging import charging_windows, interval_energy, load_profile, occupancy_profile
from airport_ev_sim.config import SimulationConfig


def test_interval_energy_single_partial_step():
    e = interval_energy(np.array([0.1]), np.array([0.2]), np.array([10.0]), dt_h=0.25, n_steps=4)
    np.testing.assert_allclose(e, [1.0, 0, 0, 0])


def test_interval_energy_spanning_steps():
    # 0.1 h -> 0.9 h at 10 kW over 0.25 h steps
    e = interval_energy(np.array([0.1]), np.array([0.9]), np.array([10.0]), dt_h=0.25, n_steps=4)
    np.testing.assert_allclose(e, [1.5, 2.5, 2.5, 1.5])


def test_interval_energy_clips_to_horizon():
    e = interval_energy(np.array([-1.0, 0.9]), np.array([0.25, 5.0]), np.array([4.0, 4.0]), dt_h=0.5, n_steps=2)
    np.testing.assert_allclose(e, [1.0 + 0.0, 0.4])


def test_interval_energy_ignores_empty_and_zero_power():
    e = interval_energy(np.array([1.0, 0.0]), np.array([1.0, 1.0]), np.array([5.0, 0.0]), dt_h=0.5, n_steps=4)
    np.testing.assert_allclose(e, 0.0)
    assert e.dtype == float


@pytest.mark.parametrize("dt_h", [0.25, 10 / 60, 1.0])
def test_interval_energy_conserves_energy(dt_h):
    rng = np.random.default_rng(3)
    n_steps = int(48 / dt_h)
    start = rng.uniform(0, 40, 5000)
    end = start + rng.uniform(0, 8, 5000)
    power = rng.uniform(1, 300, 5000)
    e = interval_energy(start, end, power, dt_h, n_steps)
    assert e.sum() == pytest.approx(np.sum(power * (end - start)), rel=1e-9)
    assert (e >= -1e-9).all()


def sessions_frame():
    return pd.DataFrame(
        {
            "class": ["A", "A", "B"],
            "arrival_h": [1.0, 2.0, 0.5],
            "departure_h": [5.0, 3.0, 4.5],
            "power_kw": [10.0, 10.0, 7.0],
            "energy_delivered_kwh": [20.0, 10.0, 14.0],
        }
    )


def test_strategy_windows():
    s = sessions_frame()
    start, end, p = charging_windows(s, "uncontrolled")
    np.testing.assert_allclose(start, [1.0, 2.0, 0.5])
    np.testing.assert_allclose(end, [3.0, 3.0, 2.5])
    np.testing.assert_allclose(p, [10, 10, 7])

    start, end, p = charging_windows(s, "delayed")
    np.testing.assert_allclose(start, [3.0, 2.0, 2.5])
    np.testing.assert_allclose(end, [5.0, 3.0, 4.5])

    start, end, p = charging_windows(s, "average_rate")
    np.testing.assert_allclose(end - start, [4.0, 1.0, 4.0])
    np.testing.assert_allclose(p, [5.0, 10.0, 3.5])

    with pytest.raises(ValueError, match="unknown charging strategy"):
        charging_windows(s, "smart")


@pytest.mark.parametrize("strategy", ["uncontrolled", "delayed", "average_rate"])
def test_load_profile_energy_and_columns(strategy):
    sim = SimulationConfig(days=1, resolution_min=30, charging_strategy=strategy)
    profile = load_profile(sessions_frame(), sim, ["A", "B", "C"])
    assert list(profile.columns) == ["total_kw", "A", "B", "C"]
    assert len(profile) == 48
    assert (profile["C"] == 0).all()
    assert (profile["total_kw"] * sim.dt_h).sum() == pytest.approx(44.0)
    assert (profile["A"] * sim.dt_h).sum() == pytest.approx(30.0)
    np.testing.assert_allclose(profile["total_kw"], profile[["A", "B", "C"]].sum(axis=1))


def test_uncontrolled_peaks_earlier_than_delayed():
    sim_u = SimulationConfig(days=1, resolution_min=30, charging_strategy="uncontrolled")
    sim_d = SimulationConfig(days=1, resolution_min=30, charging_strategy="delayed")
    u = load_profile(sessions_frame(), sim_u, ["A", "B"])["total_kw"]
    d = load_profile(sessions_frame(), sim_d, ["A", "B"])["total_kw"]
    assert u.idxmax() < d.idxmax()


def test_occupancy_half_open():
    sim = SimulationConfig(days=1, resolution_min=60)
    s = pd.DataFrame({"class": ["A", "A"], "arrival_h": [1.0, 1.5], "departure_h": [3.0, 2.0]})
    occ = occupancy_profile(s, sim, ["A"])["A"].to_numpy()
    # t=1 first car; t=2 second car arrived at 1.5 but left at exactly 2.0
    assert occ[:4].tolist() == [0, 1, 1, 0]
