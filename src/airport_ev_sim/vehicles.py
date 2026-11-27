"""EV models and the market-share mixes that sessions draw vehicles from."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["BUILTIN_MIXES", "VehicleMix", "VehicleMixError", "load_builtin_mix"]

REQUIRED_COLUMNS = ("model", "share", "battery_kwh", "ac_kw")
OPTIONAL_COLUMNS = ("dc_kw",)

# name -> CSV file shipped in airport_ev_sim/data
BUILTIN_MIXES = {"us_2023": "vehicles_us_2023.csv"}


class VehicleMixError(ValueError):
    """Raised when a vehicle mix is malformed."""


@dataclass(frozen=True)
class VehicleMix:
    """A set of EV models with sampling weights.

    ``ac_kw`` / ``dc_kw`` are the vehicle-side charging limits; ``dc_kw = 0``
    means the model cannot fast-charge.
    """

    name: str
    models: tuple[str, ...]
    weights: np.ndarray
    battery_kwh: np.ndarray
    ac_kw: np.ndarray
    dc_kw: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.models)
        if n == 0:
            raise VehicleMixError(f"vehicle mix '{self.name}' is empty")
        arrays = {k: np.asarray(getattr(self, k), dtype=float) for k in ("weights", "battery_kwh", "ac_kw", "dc_kw")}
        for key, arr in arrays.items():
            if arr.shape != (n,):
                raise VehicleMixError(f"vehicle mix '{self.name}': '{key}' must have one value per model")
            if not np.all(np.isfinite(arr)):
                raise VehicleMixError(f"vehicle mix '{self.name}': '{key}' contains missing or non-numeric values")
            arr.setflags(write=False)
            object.__setattr__(self, key, arr)
        if np.any(arrays["weights"] < 0) or arrays["weights"].sum() <= 0:
            raise VehicleMixError(f"vehicle mix '{self.name}': shares must be >= 0 with a positive sum")
        if np.any(arrays["battery_kwh"] <= 0):
            raise VehicleMixError(f"vehicle mix '{self.name}': battery_kwh must be > 0")
        if np.any(arrays["ac_kw"] < 0) or np.any(arrays["dc_kw"] < 0):
            raise VehicleMixError(f"vehicle mix '{self.name}': charging limits must be >= 0")
        if np.any(arrays["ac_kw"] + arrays["dc_kw"] <= 0):
            raise VehicleMixError(f"vehicle mix '{self.name}': every model needs ac_kw or dc_kw > 0")
        normalised = arrays["weights"] / arrays["weights"].sum()
        normalised.setflags(write=False)
        object.__setattr__(self, "weights", normalised)

    def __len__(self) -> int:
        return len(self.models)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Return ``size`` model indices drawn according to the weights."""
        if len(self) == 1:
            return np.zeros(size, dtype=np.intp)
        return rng.choice(len(self), size=size, p=self.weights)

    @classmethod
    def from_records(cls, name: str, records: Iterable[Mapping[str, Any]]) -> VehicleMix:
        """Build from dicts with keys ``model, share, battery_kwh, ac_kw[, dc_kw]``."""
        return cls.from_frame(name, pd.DataFrame(list(records)))

    @classmethod
    def from_frame(cls, name: str, df: pd.DataFrame) -> VehicleMix:
        df = df.rename(columns=lambda c: str(c).strip().lower())
        df = df.dropna(how="all")
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise VehicleMixError(
                f"vehicle mix '{name}' is missing column(s) {missing}; "
                f"required: {list(REQUIRED_COLUMNS)}, optional: {list(OPTIONAL_COLUMNS)}"
            )
        # a missing/blank dc_kw means the model cannot fast-charge
        df = df.assign(dc_kw=df["dc_kw"].fillna(0.0) if "dc_kw" in df.columns else 0.0)

        def numeric(col: str) -> np.ndarray:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.isna().any():
                bad = df.loc[values.isna(), "model"].tolist()
                raise VehicleMixError(f"vehicle mix '{name}': non-numeric '{col}' for model(s) {bad}")
            return values.to_numpy(dtype=float)

        return cls(
            name=name,
            models=tuple(str(m) for m in df["model"]),
            weights=numeric("share"),
            battery_kwh=numeric("battery_kwh"),
            ac_kw=numeric("ac_kw"),
            dc_kw=numeric("dc_kw"),
        )

    @classmethod
    def from_csv(cls, name: str, path: str | Path) -> VehicleMix:
        path = Path(path)
        if not path.is_file():
            raise VehicleMixError(f"vehicle mix '{name}': file not found: {path}")
        return cls.from_frame(name, pd.read_csv(path))

    @classmethod
    def single(
        cls, name: str, battery_kwh: float, ac_kw: float, dc_kw: float = 0.0, model: str | None = None
    ) -> VehicleMix:
        """A mix containing one representative vehicle (e.g. a fleet bus)."""
        return cls(
            name=name,
            models=(model or name,),
            weights=np.array([1.0]),
            battery_kwh=np.array([battery_kwh], dtype=float),
            ac_kw=np.array([ac_kw], dtype=float),
            dc_kw=np.array([dc_kw], dtype=float),
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "model": list(self.models),
                "share": self.weights,
                "battery_kwh": self.battery_kwh,
                "ac_kw": self.ac_kw,
                "dc_kw": self.dc_kw,
            }
        )


def load_builtin_mix(key: str) -> VehicleMix:
    """Load one of the mixes shipped with the package (see ``BUILTIN_MIXES``)."""
    if key not in BUILTIN_MIXES:
        raise VehicleMixError(f"unknown builtin vehicle mix '{key}'; available: {sorted(BUILTIN_MIXES)}")
    data_file = resources.files("airport_ev_sim") / "data" / BUILTIN_MIXES[key]
    with resources.as_file(data_file) as path:
        return VehicleMix.from_csv(key, path)
