import pandas as pd
import pytest
import yaml

from airport_ev_sim import Config, ConfigError

from .conftest import EXAMPLES, make_config_dict


def test_base_config_loads(config):
    assert config.simulation.n_steps == 2 * 96
    assert config.simulation.dt_h == 0.25
    assert [c.name for c in config.classes] == ["Short Stay", "Long Stay"]
    assert config.classes[0].vehicles == "us_2023"
    assert "us_2023" in config.vehicle_mixes
    assert config.classes[0].slug == "short_stay"


def test_defaults_applied():
    data = make_config_dict()
    del data["simulation"]
    del data["outputs"]
    config = Config.from_dict(data)
    assert config.simulation.days == 7
    assert config.simulation.charging_strategy == "uncontrolled"
    assert config.outputs.formats == ("csv",)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"simulation": {"days": 0}}, "days: must be >= 1"),
        ({"simulation": {"resolution_min": 7}}, "divide a day"),
        ({"simulation": {"charging_strategy": "smart"}}, "charging_strategy"),
        ({"simulation": {"target_soc": 1.5}}, "target_soc"),
        ({"simulation": {"start": "not a date"}}, "start"),
        ({"simulation": {"dayz": 3}}, "unknown key"),
        ({"demand": {"mode": "magic"}}, "demand.mode"),
        ({"demand": {"ev_share": 2}}, "ev_share"),
        ({"outputs": {"formats": ["xlsx"]}}, "outputs.formats"),
        ({"surprise": 1}, "unknown key"),
        ({"classes": []}, "at least one EV class"),
    ],
)
def test_invalid_values(change, message):
    with pytest.raises(ConfigError, match=message):
        Config.from_dict(make_config_dict(**change))


def test_x_prefixed_top_level_keys_are_ignored():
    data = make_config_dict()
    data["x-anchors"] = {"anything": 1}
    Config.from_dict(data)


def test_traffic_shares_must_sum_to_one():
    data = make_config_dict()
    data["classes"][0]["share"] = 0.5
    with pytest.raises(ConfigError, match="sum to 1.1"):
        Config.from_dict(data)
    data["demand"]["normalize_shares"] = True
    Config.from_dict(data)


def test_traffic_requires_share_or_daily_vehicles():
    data = make_config_dict()
    del data["classes"][0]["share"]
    with pytest.raises(ConfigError, match="need a 'share'"):
        Config.from_dict(data)
    data["classes"][0]["daily_vehicles"] = 30
    data["classes"][1]["share"] = 1.0
    Config.from_dict(data)


def test_traffic_requires_volume_and_ev_share():
    data = make_config_dict()
    data["demand"] = {"mode": "traffic"}
    with pytest.raises(ConfigError, match="vehicles_per_day and demand.ev_share"):
        Config.from_dict(data)


def test_stalls_mode_requirements():
    data = make_config_dict(demand={"mode": "stalls"})
    data["demand"] = {"mode": "stalls"}
    with pytest.raises(ConfigError, match="ev_fraction"):
        Config.from_dict(data)
    data["demand"]["ev_fraction"] = 0.3
    with pytest.raises(ConfigError, match="need 'stalls'"):
        Config.from_dict(data)
    for c in data["classes"]:
        c["stalls"] = 100
    Config.from_dict(data)


def test_class_errors_name_the_class():
    data = make_config_dict()
    data["classes"][1]["dwell"] = {"dist": "uniform", "low": 5}
    with pytest.raises(ConfigError, match=r"classes\[Long Stay\]\.dwell"):
        Config.from_dict(data)
    data = make_config_dict()
    data["classes"][1]["charger"] = {"type": "AC/DC", "max_kw": 7}
    with pytest.raises(ConfigError, match="must be AC or DC"):
        Config.from_dict(data)
    data = make_config_dict()
    data["classes"][1]["shares"] = 0.6
    with pytest.raises(ConfigError, match="unknown key"):
        Config.from_dict(data)


def test_duplicate_class_names_rejected():
    data = make_config_dict()
    data["classes"][1]["name"] = "Short Stay"
    with pytest.raises(ConfigError, match="duplicate"):
        Config.from_dict(data)
    data["classes"][1]["name"] = "short-stay"
    with pytest.raises(ConfigError, match="unique after converting"):
        Config.from_dict(data)


def test_unknown_vehicle_mix():
    data = make_config_dict()
    data["classes"][0]["vehicles"] = "eu_2030"
    with pytest.raises(ConfigError, match="unknown vehicle mix"):
        Config.from_dict(data)


def test_inline_representative_vehicle():
    data = make_config_dict()
    data["classes"][0]["vehicles"] = {"model": "Bus", "battery_kwh": 350, "ac_kw": 7.2, "dc_kw": 350}
    config = Config.from_dict(data)
    mix = config.vehicle_mixes[config.classes[0].vehicles]
    assert mix.models == ("Bus",)
    assert mix.battery_kwh[0] == 350


def test_vehicle_mix_from_relative_file(tmp_path):
    (tmp_path / "fleet.csv").write_text("model,share,battery_kwh,ac_kw,dc_kw\nA,1,60,11,100\nB,3,80,7.2,0\n")
    data = make_config_dict(vehicle_mixes={"local": {"file": "fleet.csv"}})
    for c in data["classes"]:
        c["vehicles"] = "local"
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(data))
    config = Config.from_yaml(path)
    mix = config.vehicle_mixes["local"]
    assert mix.models == ("A", "B")
    assert mix.weights.tolist() == [0.25, 0.75]


def test_vehicle_mix_inline_models():
    data = make_config_dict(
        vehicle_mixes={"inline": {"models": [{"model": "X", "share": 1, "battery_kwh": 70, "ac_kw": 11}]}}
    )
    data["classes"][0]["vehicles"] = "inline"
    config = Config.from_dict(data)
    assert config.vehicle_mixes["inline"].dc_kw.tolist() == [0.0]


def test_vehicle_mix_needs_exactly_one_source():
    data = make_config_dict(vehicle_mixes={"bad": {"builtin": "us_2023", "file": "x.csv"}})
    with pytest.raises(ConfigError, match="exactly one"):
        Config.from_dict(data)


def test_missing_and_invalid_yaml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        Config.from_yaml(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("classes: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        Config.from_yaml(bad)


def test_with_overrides(config):
    changed = config.with_overrides(days=3, seed=None, charging_strategy="delayed")
    assert changed.simulation.days == 3
    assert changed.simulation.seed == config.simulation.seed  # None means "keep"
    assert changed.simulation.charging_strategy == "delayed"
    assert config.simulation.days == 2  # original untouched


def test_resolved_config_round_trips(config):
    again = Config.from_dict(yaml.safe_load(yaml.safe_dump(config.to_dict())))
    assert again.classes == config.classes
    assert again.simulation == config.simulation
    assert again.demand == config.demand


def test_time_index(config):
    idx = config.simulation.time_index()
    assert idx[0] == pd.Timestamp("2025-01-06")
    assert idx[1] - idx[0] == pd.Timedelta(minutes=15)
    assert len(idx) == config.simulation.n_steps


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*/config.yaml")), ids=lambda p: p.parent.name)
def test_examples_are_valid(path):
    Config.from_yaml(path)


def test_template_matches_generic_example():
    template = (EXAMPLES.parent / "src" / "airport_ev_sim" / "templates" / "airport_template.yaml").read_text()
    assert (EXAMPLES / "generic_airport" / "config.yaml").read_text() == template
