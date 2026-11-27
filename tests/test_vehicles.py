import numpy as np
import pandas as pd
import pytest

from airport_ev_sim.vehicles import VehicleMix, VehicleMixError, load_builtin_mix


def test_builtin_mix():
    mix = load_builtin_mix("us_2023")
    assert len(mix) == 15
    assert mix.weights.sum() == pytest.approx(1.0)
    assert mix.models[0] == "Model Y"
    assert (mix.battery_kwh > 0).all()


def test_unknown_builtin():
    with pytest.raises(VehicleMixError, match="unknown builtin"):
        load_builtin_mix("mars_2050")


def test_sampling_follows_weights():
    mix = VehicleMix.from_records(
        "m",
        [
            {"model": "A", "share": 1, "battery_kwh": 50, "ac_kw": 7},
            {"model": "B", "share": 3, "battery_kwh": 80, "ac_kw": 11, "dc_kw": 150},
        ],
    )
    idx = mix.sample(np.random.default_rng(0), 40_000)
    assert np.mean(idx == 1) == pytest.approx(0.75, abs=0.01)
    assert mix.dc_kw.tolist() == [0.0, 150.0]


def test_single_vehicle_mix():
    mix = VehicleMix.single("bus", battery_kwh=350, ac_kw=7.2, dc_kw=350)
    assert mix.sample(np.random.default_rng(0), 5).tolist() == [0] * 5
    assert mix.models == ("bus",)


def test_arrays_are_read_only():
    mix = load_builtin_mix("us_2023")
    with pytest.raises(ValueError):
        mix.battery_kwh[0] = 1


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"model": "A", "share": 1, "battery_kwh": 50}], "missing column"),
        ([{"model": "A", "share": -1, "battery_kwh": 50, "ac_kw": 7}], "shares must be"),
        ([{"model": "A", "share": 1, "battery_kwh": 0, "ac_kw": 7}], "battery_kwh must be > 0"),
        ([{"model": "A", "share": 1, "battery_kwh": 50, "ac_kw": 0, "dc_kw": 0}], "ac_kw or dc_kw"),
        ([{"model": "A", "share": 1, "battery_kwh": "big", "ac_kw": 7}], "non-numeric"),
        ([], "missing column"),
    ],
)
def test_invalid_mixes(rows, message):
    with pytest.raises(VehicleMixError, match=message):
        VehicleMix.from_records("m", rows)


def test_csv_round_trip(tmp_path):
    mix = load_builtin_mix("us_2023")
    path = tmp_path / "mix.csv"
    mix.to_frame().to_csv(path, index=False)
    again = VehicleMix.from_csv("x", path)
    np.testing.assert_allclose(again.weights, mix.weights)
    assert again.models == mix.models
    assert list(pd.read_csv(path).columns) == ["model", "share", "battery_kwh", "ac_kw", "dc_kw"]


def test_missing_file(tmp_path):
    with pytest.raises(VehicleMixError, match="not found"):
        VehicleMix.from_csv("x", tmp_path / "nope.csv")
