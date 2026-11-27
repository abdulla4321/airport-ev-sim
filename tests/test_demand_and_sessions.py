import numpy as np
import pytest

from airport_ev_sim import Config
from airport_ev_sim.config import ConfigError
from airport_ev_sim.demand import class_demand, demand_table
from airport_ev_sim.sessions import enforce_capacity, generate_class_sessions, session_power_kw

from .conftest import make_config_dict


def stalls_config(**demand):
    data = make_config_dict()
    data["demand"] = {"mode": "stalls", "ev_fraction": 0.3, **demand}
    data["classes"][0]["stalls"] = 100
    data["classes"][1]["stalls"] = 1000
    data["classes"][1]["dwell"] = {"dist": "fixed", "value": 72}  # three-day stays
    return Config.from_dict(data)


def test_traffic_mode_demand(config):
    short, long_ = demand_table(config)
    # 2000 vehicles/day * 10% EVs * share
    assert short.ev_vehicles_per_day == pytest.approx(80)
    assert long_.ev_vehicles_per_day == pytest.approx(120)
    assert short.capacity is None


def test_traffic_mode_normalised_shares():
    data = make_config_dict()
    data["demand"]["normalize_shares"] = True
    data["classes"][0]["share"] = 2
    data["classes"][1]["share"] = 6
    with pytest.raises(Exception, match="share"):
        Config.from_dict(data)  # share must be <= 1
    data["classes"][0]["share"] = 0.2
    data["classes"][1]["share"] = 0.6
    short, long_ = demand_table(Config.from_dict(data))
    assert short.ev_vehicles_per_day == pytest.approx(50)
    assert long_.ev_vehicles_per_day == pytest.approx(150)


def test_daily_vehicles_and_sessions_per_vehicle_override():
    data = make_config_dict()
    data["classes"][0].pop("share")
    data["classes"][0]["daily_vehicles"] = 40
    data["classes"][0]["sessions_per_vehicle"] = 6
    data["classes"][1]["share"] = 1.0
    config = Config.from_dict(data)
    d = class_demand(config, config.classes[0])
    assert d.ev_vehicles_per_day == 40
    assert d.sessions_per_day == 240


def test_stalls_mode_scales_multi_day_classes():
    config = stalls_config()
    short, long_ = demand_table(config)
    assert short.ev_vehicles_per_day == pytest.approx(30)  # short dwell: one turnover per day
    assert long_.ev_vehicles_per_day == pytest.approx(300 / 3)  # 72 h dwell: a third of the stalls per day
    assert (short.capacity, long_.capacity) == (30, 300)


def test_utilization_sets_short_stay_turnover():
    data = make_config_dict()
    data["demand"] = {"mode": "stalls", "ev_fraction": 0.3}
    data["classes"][0]["stalls"] = 100
    data["classes"][0]["dwell"] = {"dist": "fixed", "value": 0.5}
    data["classes"][0]["utilization"] = 0.15
    data["classes"][1]["stalls"] = 1000
    config = Config.from_dict(data)
    short = class_demand(config, config.classes[0])
    # 30 chargers x 15 % x 24 h / 0.5 h = 216 cars/day (7.2 per charger instead of 1)
    assert short.ev_vehicles_per_day == pytest.approx(216)
    assert short.capacity == 30
    assert config.classes[0].to_dict()["utilization"] == 0.15
    assert Config.from_dict(config.to_dict()).classes[0].utilization == 0.15


@pytest.mark.parametrize("value", [0, 1.5, -0.1, "high"])
def test_utilization_must_be_a_fraction(value):
    data = make_config_dict()
    data["demand"] = {"mode": "stalls", "ev_fraction": 0.3}
    data["classes"][0]["stalls"] = 100
    data["classes"][1]["stalls"] = 100
    data["classes"][0]["utilization"] = value
    with pytest.raises(ConfigError, match="utilization"):
        Config.from_dict(data)


def test_utilization_only_in_stalls_mode_and_not_with_daily_vehicles():
    data = make_config_dict()
    data["classes"][0]["utilization"] = 0.2
    with pytest.raises(ConfigError, match="stalls mode"):
        Config.from_dict(data)
    data["demand"] = {"mode": "stalls", "ev_fraction": 0.3}
    data["classes"][0]["daily_vehicles"] = 10
    data["classes"][1]["stalls"] = 100
    with pytest.raises(ConfigError, match="not both"):
        Config.from_dict(data)


def test_stalls_mode_without_dwell_scaling():
    _, long_ = demand_table(stalls_config(scale_by_dwell=False))
    assert long_.ev_vehicles_per_day == pytest.approx(300)


def test_explicit_chargers_override_capacity():
    data = make_config_dict()
    data["classes"][0]["chargers"] = 5
    config = Config.from_dict(data)
    assert class_demand(config, config.classes[0]).capacity == 5


# --- capacity -----------------------------------------------------------------
def max_concurrent(arrival, departure):
    events = sorted([(a, 1) for a in arrival] + [(d, -1) for d in departure], key=lambda e: (e[0], e[1]))
    level = peak = 0
    for _, delta in events:
        level += delta
        peak = max(peak, level)
    return peak


def test_enforce_capacity_never_exceeds_limit():
    rng = np.random.default_rng(0)
    arrival = np.sort(rng.uniform(0, 48, 2000))
    departure = arrival + rng.exponential(3, 2000)
    for cap in (1, 5, 50):
        ok = enforce_capacity(arrival, departure, cap)
        assert max_concurrent(arrival[ok], departure[ok]) <= cap
        assert 0 < ok.sum() < arrival.size


def test_enforce_capacity_half_open_intervals():
    arrival = np.array([0.0, 1.0, 1.0])
    departure = np.array([1.0, 2.0, 2.0])
    # the charger freed at t=1 is reused immediately; the third car is turned away
    assert enforce_capacity(arrival, departure, 1).tolist() == [True, True, False]


def test_enforce_capacity_unlimited_and_zero():
    a = np.array([0.0, 0.0])
    assert enforce_capacity(a, a + 1, None).all()
    assert not enforce_capacity(a, a + 1, 0).any()


# --- session power ----------------------------------------------------------------
def test_session_power():
    ac = np.array([11.0, 7.2, 11.0])
    dc = np.array([250.0, 0.0, 50.0])
    np.testing.assert_allclose(session_power_kw("AC", 7.2, ac, dc), [7.2, 7.2, 7.2])
    # no DC capability -> falls back to the AC limit
    np.testing.assert_allclose(session_power_kw("DC", 150, ac, dc), [150, 7.2, 50])


# --- generated sessions -----------------------------------------------------------
def test_generated_sessions_are_consistent(config):
    rng = np.random.default_rng(1)
    cls = config.classes[1]
    out = generate_class_sessions(config, cls, class_demand(config, cls), rng)
    s = out.sessions
    assert len(s) > 0
    assert s["arrival_h"].is_monotonic_increasing
    np.testing.assert_allclose(s["departure_h"] - s["arrival_h"], s["dwell_h"])
    assert (s["arrival_soc"].between(config.simulation.arrival_soc_min, config.simulation.arrival_soc_max)).all()
    assert (s["energy_delivered_kwh"] <= s["energy_requested_kwh"] + 1e-9).all()
    assert (s["energy_delivered_kwh"] <= s["power_kw"] * s["dwell_h"] + 1e-9).all()
    assert (s["final_soc"] <= s["target_soc"] + 1e-9).all()
    assert (s["power_kw"] <= cls.charger.max_kw).all()
    assert s["session_id"].is_unique
    assert set(s["charger_type"]) == {"AC"}
    expected_arrival = config.simulation.start + __import__("pandas").to_timedelta(s["arrival_h"], unit="h")
    assert (s["arrival_time"] == expected_arrival).all()


def test_no_daily_variation_gives_exact_counts():
    data = make_config_dict()
    data["demand"]["daily_variation"] = "none"
    config = Config.from_dict(data)
    cls = config.classes[0]
    out = generate_class_sessions(config, cls, class_demand(config, cls), np.random.default_rng(0))
    assert out.attempted == 80 * config.simulation.days


def test_warmup_sessions_carry_into_horizon():
    data = make_config_dict()
    data["simulation"]["warmup_days"] = 2
    data["classes"][1]["dwell"] = {"dist": "fixed", "value": 40}
    config = Config.from_dict(data)
    cls = config.classes[1]
    s = generate_class_sessions(config, cls, class_demand(config, cls), np.random.default_rng(0)).sessions
    carried = s[s["arrival_h"] < 0]
    assert len(carried) > 0
    assert (carried["departure_h"] > 0).all()
    assert (carried["day"] <= 0).all()


def test_non_positive_dwell_raises():
    data = make_config_dict()
    data["classes"][0]["dwell"] = {
        "dist": "mixture",
        "components": [{"w": 1, "dist": "fixed", "value": 0}, {"w": 1, "dist": "fixed", "value": 2}],
    }
    config = Config.from_dict(data)
    cls = config.classes[0]
    with pytest.raises(ValueError, match="non-positive"):
        generate_class_sessions(config, cls, class_demand(config, cls), np.random.default_rng(0))
