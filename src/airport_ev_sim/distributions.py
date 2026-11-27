"""Probability distributions used to sample session attributes.

Each distribution is written in a config file as a plain mapping, e.g.::

    {"dist": "lognormal", "median": 0.35, "sigma": 0.45, "low": 0.1, "high": 1.5}

:func:`parse_distribution` validates such a mapping and returns a
:class:`Distribution` with a vectorised ``sample(rng, size)`` method.
"""

from __future__ import annotations

import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

__all__ = [
    "Beta",
    "Distribution",
    "DistributionError",
    "Empirical",
    "Exponential",
    "Fixed",
    "Histogram",
    "LogNormal",
    "Mixture",
    "Triangular",
    "TruncNormal",
    "Uniform",
    "available_distributions",
    "parse_distribution",
]


class DistributionError(ValueError):
    """Raised when a distribution specification is invalid."""


# Alternative parameter names accepted for compatibility with older inputs
# (the original SFO spreadsheet used ``min_h``/``max_h``/``median_h`` ...).
_ALIASES = {
    "min": "low",
    "min_h": "low",
    "max": "high",
    "max_h": "high",
    "median_h": "median",
    "mean_h": "mean",
    "value_h": "value",
    "mode_h": "mode",
    "weight": "w",
}

# Free-text keys that are allowed and ignored.
_IGNORED_KEYS = {"note", "notes", "description", "comment", "source"}

_MAX_REJECTION_ROUNDS = 1000


def _clip(x: np.ndarray, low: float | None, high: float | None) -> np.ndarray:
    if low is None and high is None:
        return x
    return np.clip(x, -np.inf if low is None else low, np.inf if high is None else high)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DistributionError(message)


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise DistributionError(f"parameter '{name}' must be a number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise DistributionError(f"parameter '{name}' must be a number, got {value!r}") from None
    _require(math.isfinite(out), f"parameter '{name}' must be finite, got {value!r}")
    return out


def _as_optional_float(value: Any, name: str) -> float | None:
    return None if value is None else _as_float(value, name)


class Distribution(ABC):
    """Base class for all distributions."""

    name: ClassVar[str]

    @abstractmethod
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw ``size`` independent samples as a float array."""

    def mean(self, n: int = 50_000, seed: int = 0) -> float:
        """Mean of the distribution (Monte Carlo unless overridden).

        Uses its own generator so it never disturbs a simulation's random stream.
        """
        return float(np.mean(self.sample(np.random.default_rng(seed), n)))

    def to_dict(self) -> dict[str, Any]:
        """Serialise back to a config mapping."""
        out: dict[str, Any] = {"dist": self.name}
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            value = getattr(self, f.name)
            if value is not None:
                out[f.name] = list(value) if isinstance(value, tuple) else value
        return out


@dataclass(frozen=True)
class Fixed(Distribution):
    """Always returns ``value``."""

    name: ClassVar[str] = "fixed"
    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _as_float(self.value, "value"))

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return np.full(size, self.value, dtype=float)

    def mean(self, n: int = 0, seed: int = 0) -> float:
        return self.value


@dataclass(frozen=True)
class Uniform(Distribution):
    """Continuous uniform on ``[low, high]``."""

    name: ClassVar[str] = "uniform"
    low: float
    high: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "low", _as_float(self.low, "low"))
        object.__setattr__(self, "high", _as_float(self.high, "high"))
        _require(self.low <= self.high, f"uniform requires low <= high, got {self.low} > {self.high}")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.uniform(self.low, self.high, size)

    def mean(self, n: int = 0, seed: int = 0) -> float:
        return 0.5 * (self.low + self.high)


@dataclass(frozen=True)
class TruncNormal(Distribution):
    """Normal distribution truncated (not clipped) to ``[low, high]``."""

    name: ClassVar[str] = "trunc_normal"
    mean_: float = field(metadata={"key": "mean"})
    sd: float
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean_", _as_float(self.mean_, "mean"))
        object.__setattr__(self, "sd", _as_float(self.sd, "sd"))
        object.__setattr__(self, "low", _as_optional_float(self.low, "low"))
        object.__setattr__(self, "high", _as_optional_float(self.high, "high"))
        _require(self.sd > 0, f"trunc_normal requires sd > 0, got {self.sd}")
        if self.low is not None and self.high is not None:
            _require(self.low < self.high, f"trunc_normal requires low < high, got {self.low} >= {self.high}")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        low = -np.inf if self.low is None else self.low
        high = np.inf if self.high is None else self.high
        out = np.empty(size, dtype=float)
        filled = 0
        for _ in range(_MAX_REJECTION_ROUNDS):
            if filled >= size:
                return out
            draw = rng.normal(self.mean_, self.sd, max(2 * (size - filled), 16))
            draw = draw[(draw >= low) & (draw <= high)][: size - filled]
            out[filled : filled + draw.size] = draw
            filled += draw.size
        if filled >= size:
            return out
        raise DistributionError(
            f"trunc_normal(mean={self.mean_}, sd={self.sd}) has almost no mass in "
            f"[{self.low}, {self.high}]; check the parameters"
        )

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["mean"] = out.pop("mean_")
        return out


@dataclass(frozen=True)
class LogNormal(Distribution):
    """Log-normal given by its ``median`` and log-space ``sigma``.

    Samples outside ``[low, high]`` are clipped to the bounds.
    """

    name: ClassVar[str] = "lognormal"
    median: float
    sigma: float
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "median", _as_float(self.median, "median"))
        object.__setattr__(self, "sigma", _as_float(self.sigma, "sigma"))
        object.__setattr__(self, "low", _as_optional_float(self.low, "low"))
        object.__setattr__(self, "high", _as_optional_float(self.high, "high"))
        _require(self.median > 0, f"lognormal requires median > 0, got {self.median}")
        _require(self.sigma >= 0, f"lognormal requires sigma >= 0, got {self.sigma}")
        if self.low is not None and self.high is not None:
            _require(self.low <= self.high, f"lognormal requires low <= high, got {self.low} > {self.high}")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return _clip(rng.lognormal(np.log(self.median), self.sigma, size), self.low, self.high)


@dataclass(frozen=True)
class Exponential(Distribution):
    """Exponential with the given ``mean``; samples are clipped to ``[low, high]``."""

    name: ClassVar[str] = "exponential"
    mean_: float = field(metadata={"key": "mean"})
    low: float | None = None
    high: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mean_", _as_float(self.mean_, "mean"))
        object.__setattr__(self, "low", _as_optional_float(self.low, "low"))
        object.__setattr__(self, "high", _as_optional_float(self.high, "high"))
        _require(self.mean_ > 0, f"exponential requires mean > 0, got {self.mean_}")
        if self.low is not None and self.high is not None:
            _require(self.low <= self.high, f"exponential requires low <= high, got {self.low} > {self.high}")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return _clip(rng.exponential(self.mean_, size), self.low, self.high)

    def to_dict(self) -> dict[str, Any]:
        out = super().to_dict()
        out["mean"] = out.pop("mean_")
        return out


@dataclass(frozen=True)
class Triangular(Distribution):
    """Triangular distribution on ``[low, high]`` with peak at ``mode``."""

    name: ClassVar[str] = "triangular"
    low: float
    mode: float
    high: float

    def __post_init__(self) -> None:
        for key in ("low", "mode", "high"):
            object.__setattr__(self, key, _as_float(getattr(self, key), key))
        _require(
            self.low <= self.mode <= self.high and self.low < self.high,
            f"triangular requires low <= mode <= high and low < high, got ({self.low}, {self.mode}, {self.high})",
        )

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.triangular(self.low, self.mode, self.high, size)

    def mean(self, n: int = 0, seed: int = 0) -> float:
        return (self.low + self.mode + self.high) / 3.0


@dataclass(frozen=True)
class Beta(Distribution):
    """Beta(alpha, beta) rescaled to ``[low, high]`` (default ``[0, 1]``)."""

    name: ClassVar[str] = "beta"
    alpha: float
    beta: float
    low: float = 0.0
    high: float = 1.0

    def __post_init__(self) -> None:
        for key in ("alpha", "beta", "low", "high"):
            object.__setattr__(self, key, _as_float(getattr(self, key), key))
        _require(self.alpha > 0 and self.beta > 0, f"beta requires alpha, beta > 0, got ({self.alpha}, {self.beta})")
        _require(self.low < self.high, f"beta requires low < high, got {self.low} >= {self.high}")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return self.low + (self.high - self.low) * rng.beta(self.alpha, self.beta, size)

    def mean(self, n: int = 0, seed: int = 0) -> float:
        return self.low + (self.high - self.low) * self.alpha / (self.alpha + self.beta)


@dataclass(frozen=True)
class Histogram(Distribution):
    """Piecewise-uniform distribution from bin ``edges`` and bin ``weights``.

    Handy for arrival curves taken from real counts, e.g. 24 hourly bins.
    """

    name: ClassVar[str] = "histogram"
    edges: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        _require(
            isinstance(self.edges, Sequence) and not isinstance(self.edges, str), "histogram 'edges' must be a list"
        )
        _require(
            isinstance(self.weights, Sequence) and not isinstance(self.weights, str),
            "histogram 'weights' must be a list",
        )
        edges = tuple(_as_float(e, "edges") for e in self.edges)
        weights = tuple(_as_float(w, "weights") for w in self.weights)
        _require(len(edges) >= 2, "histogram needs at least two edges")
        _require(len(weights) == len(edges) - 1, "histogram needs len(weights) == len(edges) - 1")
        _require(all(b > a for a, b in zip(edges, edges[1:])), "histogram edges must be strictly increasing")
        _require(
            all(w >= 0 for w in weights) and sum(weights) > 0, "histogram weights must be >= 0 with a positive sum"
        )
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "weights", weights)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        edges = np.asarray(self.edges)
        p = np.asarray(self.weights) / np.sum(self.weights)
        idx = rng.choice(p.size, size=size, p=p)
        return rng.uniform(edges[idx], edges[idx + 1])


@dataclass(frozen=True)
class Empirical(Distribution):
    """Resamples from observed ``values`` (optionally weighted)."""

    name: ClassVar[str] = "empirical"
    values: tuple[float, ...]
    weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        _require(
            isinstance(self.values, Sequence) and not isinstance(self.values, str) and len(self.values) > 0,
            "empirical 'values' must be a non-empty list",
        )
        object.__setattr__(self, "values", tuple(_as_float(v, "values") for v in self.values))
        if self.weights is not None:
            weights = tuple(_as_float(w, "weights") for w in self.weights)
            _require(len(weights) == len(self.values), "empirical needs len(weights) == len(values)")
            _require(
                all(w >= 0 for w in weights) and sum(weights) > 0, "empirical weights must be >= 0 with a positive sum"
            )
            object.__setattr__(self, "weights", weights)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        p = None if self.weights is None else np.asarray(self.weights) / np.sum(self.weights)
        return rng.choice(np.asarray(self.values), size=size, p=p)


@dataclass(frozen=True)
class Mixture(Distribution):
    """Weighted mixture of other distributions."""

    name: ClassVar[str] = "mixture"
    components: tuple[Distribution, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        _require(len(self.components) > 0, "mixture needs at least one component")
        _require(len(self.components) == len(self.weights), "mixture needs one weight per component")
        weights = tuple(_as_float(w, "w") for w in self.weights)
        _require(all(w >= 0 for w in weights) and sum(weights) > 0, "mixture weights must be >= 0 with a positive sum")
        total = sum(weights)
        object.__setattr__(self, "weights", tuple(w / total for w in weights))

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        idx = rng.choice(len(self.components), size=size, p=np.asarray(self.weights))
        out = np.empty(size, dtype=float)
        for j, comp in enumerate(self.components):
            mask = idx == j
            n = int(mask.sum())
            if n:
                out[mask] = comp.sample(rng, n)
        return out

    def mean(self, n: int = 50_000, seed: int = 0) -> float:
        return float(sum(w * c.mean(n, seed) for w, c in zip(self.weights, self.components)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dist": "mixture",
            "components": [{"w": w, **c.to_dict()} for w, c in zip(self.weights, self.components)],
        }


_REGISTRY: dict[str, type[Distribution]] = {
    cls.name: cls
    for cls in (Fixed, Uniform, TruncNormal, LogNormal, Exponential, Triangular, Beta, Histogram, Empirical)
}

# Parameter names as written in configs (``mean`` maps to the ``mean_`` field).
_PARAMS: dict[str, dict[str, str]] = {
    name: {f.metadata.get("key", f.name): f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    for name, cls in _REGISTRY.items()
}

# Legacy mixture forms whose components share a type and inherit bounds.
_LEGACY_MIXTURES = {"mixture_trunc_normal": "trunc_normal", "mixture_beta": "beta"}


def available_distributions() -> list[str]:
    """Names accepted in the ``dist`` key."""
    return sorted([*_REGISTRY, "mixture", *_LEGACY_MIXTURES])


def _normalise_keys(spec: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in spec.items():
        if key in _IGNORED_KEYS:
            continue
        canonical = _ALIASES.get(key, key)
        if canonical in out:
            raise DistributionError(f"parameter '{canonical}' given more than once (via alias '{key}')")
        out[canonical] = value
    if "support" in out:
        support = out.pop("support")
        if not (isinstance(support, Sequence) and len(support) == 2):
            raise DistributionError("'support' must be a [low, high] pair")
        out.setdefault("low", support[0])
        out.setdefault("high", support[1])
    return out


def _build(name: str, params: dict[str, Any]) -> Distribution:
    allowed = _PARAMS[name]
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise DistributionError(f"unknown parameter(s) {unknown} for '{name}'; allowed: {sorted(allowed)}")
    kwargs = {allowed[k]: v for k, v in params.items()}
    try:
        return _REGISTRY[name](**kwargs)
    except TypeError:
        required = [
            key
            for key, attr in allowed.items()
            if next(f for f in dataclasses.fields(_REGISTRY[name]) if f.name == attr).default is dataclasses.MISSING  # type: ignore[arg-type]
        ]
        raise DistributionError(f"'{name}' requires parameter(s) {required}, got {sorted(params)}") from None


def _parse_mixture(name: str, spec: dict[str, Any]) -> Mixture:
    components = spec.pop("components", None)
    if not isinstance(components, Sequence) or isinstance(components, str) or not components:
        raise DistributionError(f"'{name}' needs a non-empty 'components' list")
    inherited = spec  # remaining top-level keys (e.g. low/high) apply to every component
    if name == "mixture" and inherited:
        raise DistributionError(f"unknown parameter(s) {sorted(inherited)} for 'mixture'")

    parsed: list[Distribution] = []
    weights: list[float] = []
    for i, raw in enumerate(components):
        if not isinstance(raw, Mapping):
            raise DistributionError(f"mixture component {i} must be a mapping")
        comp = _normalise_keys(raw)
        if "w" not in comp:
            raise DistributionError(f"mixture component {i} needs a weight 'w'")
        weights.append(comp.pop("w"))
        try:
            if name in _LEGACY_MIXTURES:
                comp.pop("dist", None)
                parsed.append(_build(_LEGACY_MIXTURES[name], {**inherited, **comp}))
            else:
                parsed.append(parse_distribution(comp))
        except DistributionError as exc:
            raise DistributionError(f"component {i}: {exc}") from None
    return Mixture(components=tuple(parsed), weights=tuple(weights))


def parse_distribution(spec: Any, context: str = "distribution") -> Distribution:
    """Build a :class:`Distribution` from a config value.

    A bare number is shorthand for ``{"dist": "fixed", "value": number}``.
    ``context`` is prefixed to error messages to point at the offending field.
    """
    if isinstance(spec, Distribution):
        return spec
    try:
        if isinstance(spec, (int, float)) and not isinstance(spec, bool):
            return Fixed(spec)
        if not isinstance(spec, Mapping):
            raise DistributionError(f"expected a mapping with a 'dist' key or a number, got {spec!r}")
        params = _normalise_keys(spec)
        if "dist" not in params:
            raise DistributionError("missing 'dist' key")
        name = str(params.pop("dist")).strip().lower()
        if name == "mixture" or name in _LEGACY_MIXTURES:
            return _parse_mixture(name, params)
        if name not in _REGISTRY:
            raise DistributionError(f"unknown distribution '{name}'; available: {available_distributions()}")
        return _build(name, params)
    except DistributionError as exc:
        raise DistributionError(f"{context}: {exc}") from None
