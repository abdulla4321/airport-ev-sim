import numpy as np
import pytest

from airport_ev_sim.distributions import (
    Beta,
    DistributionError,
    Fixed,
    Mixture,
    TruncNormal,
    available_distributions,
    parse_distribution,
)

N = 50_000


@pytest.fixture
def rng():
    return np.random.default_rng(123)


@pytest.mark.parametrize(
    ("spec", "expected_mean", "bounds"),
    [
        ({"dist": "fixed", "value": 8.25}, 8.25, (8.25, 8.25)),
        ({"dist": "uniform", "low": 10, "high": 20}, 15.0, (10, 20)),
        ({"dist": "trunc_normal", "mean": 7.8, "sd": 0.6, "low": 5.5, "high": 10}, 7.8, (5.5, 10)),
        ({"dist": "triangular", "low": 24, "mode": 96, "high": 120}, 80.0, (24, 120)),
        ({"dist": "beta", "alpha": 2, "beta": 4}, 1 / 3, (0, 1)),
        ({"dist": "beta", "alpha": 1, "beta": 1, "low": 0.2, "high": 0.6}, 0.4, (0.2, 0.6)),
        ({"dist": "histogram", "edges": [0, 1, 2], "weights": [1, 3]}, 1.25, (0, 2)),
        ({"dist": "empirical", "values": [1, 2, 3], "weights": [0, 0, 1]}, 3.0, (3, 3)),
    ],
)
def test_sample_mean_and_bounds(rng, spec, expected_mean, bounds):
    dist = parse_distribution(spec)
    x = dist.sample(rng, N)
    assert x.shape == (N,)
    assert x.min() >= bounds[0] - 1e-12
    assert x.max() <= bounds[1] + 1e-12
    assert x.mean() == pytest.approx(expected_mean, abs=0.02 * max(1, abs(expected_mean)))
    assert dist.mean() == pytest.approx(expected_mean, abs=0.02 * max(1, abs(expected_mean)))


def test_lognormal_median_and_clipping(rng):
    dist = parse_distribution({"dist": "lognormal", "median": 0.35, "sigma": 0.45, "low": 0.1, "high": 1.5})
    x = dist.sample(rng, N)
    assert np.median(x) == pytest.approx(0.35, rel=0.03)
    assert x.min() >= 0.1 and x.max() <= 1.5


def test_exponential_clipped(rng):
    x = parse_distribution({"dist": "exponential", "mean": 0.2, "low": 0.05, "high": 2.0}).sample(rng, N)
    assert x.min() == pytest.approx(0.05)
    assert x.max() <= 2.0


def test_trunc_normal_is_truncated_not_clipped(rng):
    x = TruncNormal(mean_=0.0, sd=1.0, low=0.0, high=1.0).sample(rng, N)
    # clipping would pile mass exactly on the bound
    assert np.mean(x == 1.0) < 1e-3
    assert x.min() >= 0 and x.max() <= 1


def test_trunc_normal_with_no_mass_raises(rng):
    dist = TruncNormal(mean_=0.0, sd=0.01, low=50.0, high=51.0)
    with pytest.raises(DistributionError, match="no mass"):
        dist.sample(rng, 10)


def test_generic_mixture(rng):
    dist = parse_distribution(
        {
            "dist": "mixture",
            "components": [
                {"w": 1, "dist": "fixed", "value": 0},
                {"w": 3, "dist": "fixed", "value": 10},
            ],
        }
    )
    assert isinstance(dist, Mixture)
    assert dist.weights == pytest.approx((0.25, 0.75))
    x = dist.sample(rng, N)
    assert set(np.unique(x)) == {0.0, 10.0}
    assert np.mean(x == 10) == pytest.approx(0.75, abs=0.01)
    assert dist.mean() == pytest.approx(7.5)


def test_legacy_mixture_trunc_normal_inherits_bounds(rng):
    dist = parse_distribution(
        {
            "dist": "mixture_trunc_normal",
            "components": [{"w": 0.55, "mean": 8.0, "sd": 2.5}, {"w": 0.45, "mean": 18.5, "sd": 2.5}],
            "low": 0,
            "high": 24,
            "note": "free text is ignored",
        }
    )
    assert all(isinstance(c, TruncNormal) and c.low == 0 and c.high == 24 for c in dist.components)
    x = dist.sample(rng, N)
    assert x.min() >= 0 and x.max() <= 24


def test_legacy_mixture_beta_with_support():
    dist = parse_distribution(
        {
            "dist": "mixture_beta",
            "components": [{"w": 0.5, "alpha": 2, "beta": 4}, {"w": 0.5, "alpha": 6, "beta": 2}],
            "support": [0, 1],
        }
    )
    assert all(isinstance(c, Beta) for c in dist.components)


def test_legacy_aliases_from_original_spreadsheet():
    dist = parse_distribution({"dist": "lognormal", "median_h": 12.0, "sigma": 0.7, "min_h": 1.0, "max_h": 72.0})
    assert (dist.median, dist.low, dist.high) == (12.0, 1.0, 72.0)
    assert parse_distribution({"dist": "fixed", "value_h": 8.25}).value == 8.25


def test_number_is_shorthand_for_fixed():
    assert parse_distribution(3) == Fixed(3.0)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"dist": "gamma", "k": 1}, "unknown distribution"),
        ({"mean": 1}, "missing 'dist'"),
        ({"dist": "uniform", "low": 1}, "requires parameter"),
        ({"dist": "uniform", "low": 1, "high": 2, "hgh": 3}, "unknown parameter"),
        ({"dist": "uniform", "low": 3, "high": 2}, "low <= high"),
        ({"dist": "beta", "alpha": 0, "beta": 1}, "alpha, beta > 0"),
        ({"dist": "trunc_normal", "mean": 1, "sd": 0}, "sd > 0"),
        ({"dist": "lognormal", "median": -1, "sigma": 1}, "median > 0"),
        ({"dist": "triangular", "low": 1, "mode": 5, "high": 3}, "low <= mode <= high"),
        ({"dist": "histogram", "edges": [0, 1], "weights": [1, 2]}, "len\\(weights\\)"),
        ({"dist": "mixture", "components": []}, "non-empty"),
        ({"dist": "mixture", "components": [{"dist": "fixed", "value": 1}]}, "weight 'w'"),
        ({"dist": "uniform", "low": "a", "high": 2}, "must be a number"),
        ({"dist": "uniform", "low": 1, "min": 0, "high": 2}, "more than once"),
        ("uniform", "expected a mapping"),
    ],
)
def test_invalid_specs(spec, message):
    with pytest.raises(DistributionError, match=message):
        parse_distribution(spec, context="classes[x].dwell")


def test_error_message_includes_context():
    with pytest.raises(DistributionError, match=r"^classes\[Office\]\.dwell: "):
        parse_distribution({"dist": "nope"}, context="classes[Office].dwell")


def test_round_trip_to_dict():
    specs = [
        {"dist": "trunc_normal", "mean": 8, "sd": 2, "low": 0, "high": 24},
        {"dist": "exponential", "mean": 0.2, "low": 0.05},
        {"dist": "mixture", "components": [{"w": 1, "dist": "beta", "alpha": 2, "beta": 3}]},
        {"dist": "histogram", "edges": [0, 12, 24], "weights": [1, 2]},
    ]
    for spec in specs:
        dist = parse_distribution(spec)
        assert parse_distribution(dist.to_dict()) == dist


def test_same_seed_same_samples():
    dist = parse_distribution({"dist": "lognormal", "median": 1, "sigma": 0.5})
    a = dist.sample(np.random.default_rng(1), 100)
    b = dist.sample(np.random.default_rng(1), 100)
    np.testing.assert_array_equal(a, b)


def test_available_distributions_lists_everything():
    names = available_distributions()
    for expected in ("beta", "mixture", "histogram", "mixture_trunc_normal"):
        assert expected in names
