from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from airport_ev_sim import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"

BASE_CONFIG: dict[str, Any] = {
    "name": "test airport",
    "simulation": {"start": "2025-01-06", "days": 2, "resolution_min": 15, "seed": 7},
    "demand": {"mode": "traffic", "vehicles_per_day": 2000, "ev_share": 0.1},
    "classes": [
        {
            "name": "Short Stay",
            "share": 0.4,
            "charger": {"type": "DC", "max_kw": 150},
            "arrival": {"dist": "trunc_normal", "mean": 10, "sd": 3, "low": 0, "high": 24},
            "dwell": {"dist": "lognormal", "median": 0.5, "sigma": 0.4, "low": 0.1, "high": 2},
            "arrival_soc": {"dist": "beta", "alpha": 2, "beta": 4},
        },
        {
            "name": "Long Stay",
            "share": 0.6,
            "charger": {"type": "AC", "max_kw": 7.2},
            "arrival": {"dist": "uniform", "low": 0, "high": 24},
            "dwell": {"dist": "uniform", "low": 8, "high": 30},
            "arrival_soc": {"dist": "beta", "alpha": 4, "beta": 4},
        },
    ],
    "outputs": {"formats": ["csv"], "connectivity": True, "plots": False},
}


def make_config_dict(**sections: Any) -> dict[str, Any]:
    """Deep copy of BASE_CONFIG with top-level sections merged/replaced."""
    data = copy.deepcopy(BASE_CONFIG)
    for key, value in sections.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key].update(value)
        else:
            data[key] = value
    return data


@pytest.fixture
def config_dict() -> dict[str, Any]:
    return make_config_dict()


@pytest.fixture
def config(config_dict: dict[str, Any]) -> Config:
    return Config.from_dict(config_dict)
