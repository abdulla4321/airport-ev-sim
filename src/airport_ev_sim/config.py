"""Scenario configuration: loading, defaults and validation.

A scenario is normally written as YAML (see ``examples/`` and
``docs/configuration.md``) and loaded with :meth:`Config.from_yaml`.
Validation is strict: unknown keys are rejected so typos surface early.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .distributions import Distribution, DistributionError, parse_distribution
from .vehicles import BUILTIN_MIXES, VehicleMix, VehicleMixError, load_builtin_mix

__all__ = [
    "CHARGING_STRATEGIES",
    "DEMAND_MODES",
    "OUTPUT_FORMATS",
    "ChargerSpec",
    "ClassConfig",
    "Config",
    "ConfigError",
    "DemandConfig",
    "OutputConfig",
    "SimulationConfig",
]

DEMAND_MODES = ("traffic", "stalls")
CHARGING_STRATEGIES = ("uncontrolled", "average_rate", "delayed")
OUTPUT_FORMATS = ("csv", "parquet")
DAILY_VARIATIONS = ("poisson", "none")
DEFAULT_VEHICLE_MIX = "us_2023"
SHARE_TOLERANCE = 1e-6


class ConfigError(ValueError):
    """Raised when a scenario configuration is invalid."""


# ---------------------------------------------------------------------------
# small validation helpers
# ---------------------------------------------------------------------------
def _check_keys(data: Mapping[str, Any], allowed: Sequence[str], context: str) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ConfigError(f"{context}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def _mapping(data: Any, context: str) -> Mapping[str, Any]:
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{context}: expected a mapping, got {type(data).__name__}")
    return data


def _number(
    value: Any, context: str, *, minimum: float | None = None, maximum: float | None = None, strict_min: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{context}: expected a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ConfigError(f"{context}: must be finite, got {value}")
    if minimum is not None and (value <= minimum if strict_min else value < minimum):
        raise ConfigError(f"{context}: must be {'>' if strict_min else '>='} {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{context}: must be <= {maximum}, got {value}")
    return value


def _optional_number(value: Any, context: str, **kwargs: Any) -> float | None:
    return None if value is None else _number(value, context, **kwargs)


def _integer(value: Any, context: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{context}: expected an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{context}: must be >= {minimum}, got {value}")
    return value


def _choice(value: Any, options: Sequence[str], context: str) -> str:
    text = str(value).strip().lower()
    if text not in options:
        raise ConfigError(f"{context}: must be one of {list(options)}, got {value!r}")
    return text


def _distribution(value: Any, context: str) -> Distribution:
    if value is None:
        raise ConfigError(f"{context}: is required")
    try:
        return parse_distribution(value, context)
    except DistributionError as exc:
        raise ConfigError(str(exc)) from None


def slugify(name: str) -> str:
    """File-system friendly identifier for a class name."""
    slug = re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()
    return slug or "class"


# ---------------------------------------------------------------------------
# config sections
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SimulationConfig:
    start: pd.Timestamp = pd.Timestamp("2025-01-06")
    days: int = 7
    warmup_days: int = 0
    resolution_min: int = 15
    seed: int | None = 42
    charging_strategy: str = "uncontrolled"
    target_soc: float = 1.0
    arrival_soc_min: float = 0.05
    arrival_soc_max: float = 0.98

    KEYS = (
        "start",
        "days",
        "warmup_days",
        "resolution_min",
        "seed",
        "charging_strategy",
        "target_soc",
        "arrival_soc_min",
        "arrival_soc_max",
    )

    @property
    def dt_h(self) -> float:
        return self.resolution_min / 60.0

    @property
    def n_steps(self) -> int:
        return self.days * 24 * 60 // self.resolution_min

    @property
    def horizon_h(self) -> float:
        return 24.0 * self.days

    def time_index(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start, periods=self.n_steps, freq=f"{self.resolution_min}min", name="timestamp")

    @classmethod
    def from_dict(cls, data: Any) -> SimulationConfig:
        ctx = "simulation"
        data = _mapping(data, ctx)
        _check_keys(data, cls.KEYS, ctx)
        default = cls()
        try:
            start = pd.Timestamp(data.get("start", default.start))
        except (ValueError, TypeError):
            raise ConfigError(f"{ctx}.start: not a valid date/time: {data.get('start')!r}") from None
        resolution = _integer(data.get("resolution_min", default.resolution_min), f"{ctx}.resolution_min", minimum=1)
        if 1440 % resolution:
            raise ConfigError(f"{ctx}.resolution_min: must divide a day (1440 min) evenly, got {resolution}")
        seed = data.get("seed", default.seed)
        if seed is not None:
            seed = _integer(seed, f"{ctx}.seed", minimum=0)
        soc_min = _number(
            data.get("arrival_soc_min", default.arrival_soc_min), f"{ctx}.arrival_soc_min", minimum=0, maximum=1
        )
        soc_max = _number(
            data.get("arrival_soc_max", default.arrival_soc_max), f"{ctx}.arrival_soc_max", minimum=0, maximum=1
        )
        if soc_min > soc_max:
            raise ConfigError(f"{ctx}: arrival_soc_min ({soc_min}) must be <= arrival_soc_max ({soc_max})")
        return cls(
            start=start,
            days=_integer(data.get("days", default.days), f"{ctx}.days", minimum=1),
            warmup_days=_integer(data.get("warmup_days", default.warmup_days), f"{ctx}.warmup_days", minimum=0),
            resolution_min=resolution,
            seed=seed,
            charging_strategy=_choice(
                data.get("charging_strategy", default.charging_strategy),
                CHARGING_STRATEGIES,
                f"{ctx}.charging_strategy",
            ),
            target_soc=_number(
                data.get("target_soc", default.target_soc), f"{ctx}.target_soc", minimum=0, maximum=1, strict_min=True
            ),
            arrival_soc_min=soc_min,
            arrival_soc_max=soc_max,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start.isoformat(),
            "days": self.days,
            "warmup_days": self.warmup_days,
            "resolution_min": self.resolution_min,
            "seed": self.seed,
            "charging_strategy": self.charging_strategy,
            "target_soc": self.target_soc,
            "arrival_soc_min": self.arrival_soc_min,
            "arrival_soc_max": self.arrival_soc_max,
        }


@dataclass(frozen=True)
class DemandConfig:
    """How many EVs arrive per day.

    * ``traffic``: ``vehicles_per_day * ev_share * class share``.
    * ``stalls``: ``class stalls * ev_fraction``, scaled by ``min(1, 24 h / mean dwell)``
      when ``scale_by_dwell`` is on, so classes whose vehicles stay several days
      do not receive a full stall's worth of new arrivals every day.
    """

    mode: str = "traffic"
    vehicles_per_day: float | None = None
    ev_share: float | None = None
    ev_fraction: float | None = None
    scale_by_dwell: bool = True
    normalize_shares: bool = False
    daily_variation: str = "poisson"

    KEYS = (
        "mode",
        "vehicles_per_day",
        "ev_share",
        "ev_fraction",
        "scale_by_dwell",
        "normalize_shares",
        "daily_variation",
    )

    @classmethod
    def from_dict(cls, data: Any) -> DemandConfig:
        ctx = "demand"
        data = _mapping(data, ctx)
        _check_keys(data, cls.KEYS, ctx)
        if "mode" not in data:
            raise ConfigError(f"{ctx}.mode: is required (one of {list(DEMAND_MODES)})")
        for flag in ("scale_by_dwell", "normalize_shares"):
            if flag in data and not isinstance(data[flag], bool):
                raise ConfigError(f"{ctx}.{flag}: expected true/false, got {data[flag]!r}")
        return cls(
            mode=_choice(data["mode"], DEMAND_MODES, f"{ctx}.mode"),
            vehicles_per_day=_optional_number(data.get("vehicles_per_day"), f"{ctx}.vehicles_per_day", minimum=0),
            ev_share=_optional_number(data.get("ev_share"), f"{ctx}.ev_share", minimum=0, maximum=1),
            ev_fraction=_optional_number(data.get("ev_fraction"), f"{ctx}.ev_fraction", minimum=0, maximum=1),
            scale_by_dwell=data.get("scale_by_dwell", True),
            normalize_shares=data.get("normalize_shares", False),
            daily_variation=_choice(data.get("daily_variation", "poisson"), DAILY_VARIATIONS, f"{ctx}.daily_variation"),
        )

    def to_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.KEYS}
        return {k: v for k, v in out.items() if v is not None}


@dataclass(frozen=True)
class ChargerSpec:
    """Charger available to a class. Session power = min(vehicle limit, ``max_kw``)."""

    type: str
    max_kw: float

    @classmethod
    def from_dict(cls, data: Any, context: str) -> ChargerSpec:
        data = _mapping(data, context)
        _check_keys(data, ("type", "max_kw"), context)
        if "type" not in data or "max_kw" not in data:
            raise ConfigError(f"{context}: needs 'type' (AC or DC) and 'max_kw'")
        kind = str(data["type"]).strip().upper()
        if kind not in ("AC", "DC"):
            raise ConfigError(f"{context}.type: must be AC or DC, got {data['type']!r}")
        return cls(type=kind, max_kw=_number(data["max_kw"], f"{context}.max_kw", minimum=0, strict_min=True))


@dataclass(frozen=True)
class ClassConfig:
    """One EV user class (e.g. 'Office Employees')."""

    name: str
    arrival: Distribution
    dwell: Distribution
    arrival_soc: Distribution
    charger: ChargerSpec
    vehicles: str = DEFAULT_VEHICLE_MIX
    share: float | None = None
    stalls: int | None = None
    chargers: int | None = None
    daily_vehicles: float | None = None
    sessions_per_vehicle: float = 1.0
    utilization: float | None = None
    target_soc: float | None = None
    description: str = ""

    KEYS = (
        "name",
        "arrival",
        "dwell",
        "arrival_soc",
        "charger",
        "vehicles",
        "share",
        "stalls",
        "chargers",
        "daily_vehicles",
        "sessions_per_vehicle",
        "utilization",
        "target_soc",
        "description",
    )

    @property
    def slug(self) -> str:
        return slugify(self.name)

    @classmethod
    def from_dict(cls, data: Any, index: int, mixes: dict[str, VehicleMix]) -> ClassConfig:
        data = _mapping(data, f"classes[{index}]")
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"classes[{index}].name: a non-empty name is required")
        name = name.strip()
        ctx = f"classes[{name}]"
        _check_keys(data, cls.KEYS, ctx)

        vehicles = data.get("vehicles", DEFAULT_VEHICLE_MIX)
        if isinstance(vehicles, Mapping):
            # a single representative vehicle defined inline
            _check_keys(vehicles, ("model", "battery_kwh", "ac_kw", "dc_kw"), f"{ctx}.vehicles")
            mix_name = f"{name} (representative)"
            try:
                mixes[mix_name] = VehicleMix.single(
                    mix_name,
                    battery_kwh=_number(vehicles.get("battery_kwh"), f"{ctx}.vehicles.battery_kwh"),
                    ac_kw=_number(vehicles.get("ac_kw", 0.0), f"{ctx}.vehicles.ac_kw"),
                    dc_kw=_number(vehicles.get("dc_kw", 0.0), f"{ctx}.vehicles.dc_kw"),
                    model=vehicles.get("model"),
                )
            except VehicleMixError as exc:
                raise ConfigError(f"{ctx}.vehicles: {exc}") from None
            vehicles = mix_name
        elif isinstance(vehicles, str):
            if vehicles not in mixes:
                if vehicles in BUILTIN_MIXES:
                    mixes[vehicles] = load_builtin_mix(vehicles)
                else:
                    raise ConfigError(
                        f"{ctx}.vehicles: unknown vehicle mix '{vehicles}'; define it under 'vehicle_mixes' "
                        f"or use a builtin ({sorted(BUILTIN_MIXES)})"
                    )
        else:
            raise ConfigError(f"{ctx}.vehicles: expected a mix name or a vehicle mapping")

        def opt_int(key: str) -> int | None:
            return None if data.get(key) is None else _integer(data[key], f"{ctx}.{key}", minimum=0)

        target = data.get("target_soc")
        return cls(
            name=name,
            arrival=_distribution(data.get("arrival"), f"{ctx}.arrival"),
            dwell=_distribution(data.get("dwell"), f"{ctx}.dwell"),
            arrival_soc=_distribution(data.get("arrival_soc"), f"{ctx}.arrival_soc"),
            charger=ChargerSpec.from_dict(data.get("charger"), f"{ctx}.charger"),
            vehicles=vehicles,
            share=_optional_number(data.get("share"), f"{ctx}.share", minimum=0, maximum=1),
            stalls=opt_int("stalls"),
            chargers=opt_int("chargers"),
            daily_vehicles=_optional_number(data.get("daily_vehicles"), f"{ctx}.daily_vehicles", minimum=0),
            sessions_per_vehicle=_number(
                data.get("sessions_per_vehicle", 1.0), f"{ctx}.sessions_per_vehicle", minimum=0, strict_min=True
            ),
            utilization=_optional_number(
                data.get("utilization"), f"{ctx}.utilization", minimum=0, maximum=1, strict_min=True
            ),
            target_soc=None
            if target is None
            else _number(target, f"{ctx}.target_soc", minimum=0, maximum=1, strict_min=True),
            description=str(data.get("description", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "description": self.description or None,
            "share": self.share,
            "daily_vehicles": self.daily_vehicles,
            "stalls": self.stalls,
            "chargers": self.chargers,
            "sessions_per_vehicle": self.sessions_per_vehicle,
            "utilization": self.utilization,
            "target_soc": self.target_soc,
            "vehicles": self.vehicles,
            "charger": {"type": self.charger.type, "max_kw": self.charger.max_kw},
            "arrival": self.arrival.to_dict(),
            "dwell": self.dwell.to_dict(),
            "arrival_soc": self.arrival_soc.to_dict(),
        }
        return {k: v for k, v in out.items() if v is not None}


@dataclass(frozen=True)
class OutputConfig:
    formats: tuple[str, ...] = ("csv",)
    connectivity: bool = True
    plots: bool = True
    plot_format: str = "svg"

    KEYS = ("formats", "connectivity", "plots", "plot_format")

    @classmethod
    def from_dict(cls, data: Any) -> OutputConfig:
        ctx = "outputs"
        data = _mapping(data, ctx)
        _check_keys(data, cls.KEYS, ctx)
        formats = data.get("formats", ["csv"])
        if isinstance(formats, str):
            formats = [formats]
        if not isinstance(formats, Sequence):
            raise ConfigError(f"{ctx}.formats: expected a list such as [csv, parquet]")
        formats = tuple(dict.fromkeys(_choice(f, OUTPUT_FORMATS, f"{ctx}.formats") for f in formats))
        for flag in ("connectivity", "plots"):
            if flag in data and not isinstance(data[flag], bool):
                raise ConfigError(f"{ctx}.{flag}: expected true/false, got {data[flag]!r}")
        return cls(
            formats=formats,
            connectivity=data.get("connectivity", True),
            plots=data.get("plots", True),
            plot_format=_choice(data.get("plot_format", "svg"), ("svg", "png", "pdf"), f"{ctx}.plot_format"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "formats": list(self.formats),
            "connectivity": self.connectivity,
            "plots": self.plots,
            "plot_format": self.plot_format,
        }


# ---------------------------------------------------------------------------
# top-level config
# ---------------------------------------------------------------------------
def _load_mixes(data: Any, base_dir: Path) -> dict[str, VehicleMix]:
    data = _mapping(data, "vehicle_mixes")
    mixes: dict[str, VehicleMix] = {}
    for name, spec in data.items():
        ctx = f"vehicle_mixes.{name}"
        spec = _mapping(spec, ctx)
        _check_keys(spec, ("builtin", "file", "models"), ctx)
        if len(spec) != 1:
            raise ConfigError(f"{ctx}: give exactly one of 'builtin', 'file' or 'models'")
        try:
            if "builtin" in spec:
                mix = load_builtin_mix(str(spec["builtin"]))
                mixes[name] = replace(mix, name=name)
            elif "file" in spec:
                path = Path(spec["file"])
                mixes[name] = VehicleMix.from_csv(name, path if path.is_absolute() else base_dir / path)
            else:
                models = spec["models"]
                if not isinstance(models, Sequence) or isinstance(models, str):
                    raise ConfigError(f"{ctx}.models: expected a list of vehicle records")
                mixes[name] = VehicleMix.from_records(name, models)
        except VehicleMixError as exc:
            raise ConfigError(f"{ctx}: {exc}") from None
    return mixes


@dataclass(frozen=True)
class Config:
    """A complete, validated scenario."""

    name: str
    simulation: SimulationConfig
    demand: DemandConfig
    classes: tuple[ClassConfig, ...]
    vehicle_mixes: Mapping[str, VehicleMix]
    outputs: OutputConfig = field(default_factory=OutputConfig)
    description: str = ""
    source: Path | None = None

    TOP_KEYS = ("name", "description", "simulation", "demand", "vehicle_mixes", "classes", "outputs")

    # -- construction --------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"config file not found: {path}")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"{path}: invalid YAML: {exc}") from None
        return cls.from_dict(data, base_dir=path.parent, source=path)

    @classmethod
    def from_dict(cls, data: Any, base_dir: str | Path = ".", source: Path | None = None) -> Config:
        data = _mapping(data, "config")
        # top-level keys starting with "x-" are free-form (e.g. holders of YAML anchors)
        data = {k: v for k, v in data.items() if not str(k).startswith("x-")}
        _check_keys(data, cls.TOP_KEYS, "config")
        mixes = _load_mixes(data.get("vehicle_mixes"), Path(base_dir))

        raw_classes = data.get("classes")
        if not isinstance(raw_classes, Sequence) or isinstance(raw_classes, str) or not raw_classes:
            raise ConfigError("classes: at least one EV class is required")
        classes = tuple(ClassConfig.from_dict(c, i, mixes) for i, c in enumerate(raw_classes))

        names = [c.name for c in classes]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ConfigError(f"classes: duplicate class name(s) {duplicates}")
        slugs = [c.slug for c in classes]
        if len(set(slugs)) != len(slugs):
            raise ConfigError(f"classes: class names must stay unique after converting to file names (got {slugs})")

        config = cls(
            name=str(data.get("name", "airport")),
            description=str(data.get("description", "")),
            simulation=SimulationConfig.from_dict(data.get("simulation")),
            demand=DemandConfig.from_dict(data.get("demand")),
            classes=classes,
            vehicle_mixes=mixes,
            outputs=OutputConfig.from_dict(data.get("outputs")),
            source=source,
        )
        config._validate_demand()
        return config

    def _validate_demand(self) -> None:
        d = self.demand
        for c in self.classes:
            if c.utilization is None:
                continue
            if d.mode != "stalls":
                raise ConfigError(f"classes[{c.name}].utilization: only available in stalls mode")
            if c.daily_vehicles is not None:
                raise ConfigError(f"classes[{c.name}]: set either 'utilization' or 'daily_vehicles', not both")
        if d.mode == "traffic":
            share_classes = [c for c in self.classes if c.daily_vehicles is None]
            missing = [c.name for c in share_classes if c.share is None]
            if missing:
                raise ConfigError(f"traffic mode: class(es) {missing} need a 'share' (or 'daily_vehicles')")
            if share_classes:
                if d.vehicles_per_day is None or d.ev_share is None:
                    raise ConfigError("traffic mode: demand.vehicles_per_day and demand.ev_share are required")
                total = sum(c.share for c in share_classes)  # type: ignore[misc]
                if total <= 0:
                    raise ConfigError("traffic mode: class shares sum to zero")
                if abs(total - 1.0) > SHARE_TOLERANCE and not d.normalize_shares:
                    raise ConfigError(
                        f"traffic mode: class shares sum to {total:.6g}, expected 1 "
                        "(fix the shares or set demand.normalize_shares: true)"
                    )
        else:
            if d.ev_fraction is None:
                raise ConfigError("stalls mode: demand.ev_fraction is required")
            missing = [c.name for c in self.classes if c.stalls is None and c.daily_vehicles is None]
            if missing:
                raise ConfigError(f"stalls mode: class(es) {missing} need 'stalls' (or 'daily_vehicles')")

    # -- helpers ---------------------------------------------------------------
    def class_by_name(self, name: str) -> ClassConfig:
        for c in self.classes:
            if c.name == name:
                return c
        raise KeyError(name)

    def with_overrides(self, **simulation: Any) -> Config:
        """Return a copy with selected ``simulation`` fields replaced (e.g. ``days=1``)."""
        merged = {**self.simulation.to_dict(), **{k: v for k, v in simulation.items() if v is not None}}
        return replace(self, simulation=SimulationConfig.from_dict(merged))

    def to_dict(self) -> dict[str, Any]:
        """Fully resolved configuration (written next to results for reproducibility)."""
        return {
            "name": self.name,
            "description": self.description,
            "simulation": self.simulation.to_dict(),
            "demand": self.demand.to_dict(),
            "vehicle_mixes": {
                name: {"models": mix.to_frame().to_dict(orient="records")} for name, mix in self.vehicle_mixes.items()
            },
            "classes": [c.to_dict() for c in self.classes],
            "outputs": self.outputs.to_dict(),
        }
