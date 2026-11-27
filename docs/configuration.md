# Configuration reference

A scenario is a YAML file with the sections below. Unknown keys are rejected,
so typos produce an error instead of being silently ignored. Top-level keys
starting with `x-` are ignored, which is useful for holding YAML anchors
(see `examples/sfo/config.yaml`).

Run `airport-ev-sim validate scenario.yaml` at any time to check a file and
print the expected daily demand per class.

## `name`, `description`

Free text used in plots and `summary.json`.

## `simulation`

| Key | Default | Meaning |
|---|---|---|
| `start` | `2025-01-06` | First reported day (date or date-time). |
| `days` | `7` | Number of reported days. |
| `warmup_days` | `0` | Extra days simulated **before** `start` and then discarded. Use roughly the longest dwell time (in days) so multi-day parkers are already present on day 1 instead of the facility starting empty. |
| `resolution_min` | `15` | Time step of load, occupancy and connectivity outputs. Must divide 1440. |
| `seed` | `42` | Random seed. `null` draws a random seed, which is reported in `summary.json`. |
| `charging_strategy` | `uncontrolled` | `uncontrolled`, `average_rate` or `delayed` (see methodology). |
| `target_soc` | `1.0` | SOC each vehicle charges to (can be overridden per class). |
| `arrival_soc_min`, `arrival_soc_max` | `0.05`, `0.98` | Sampled arrival SOC is clipped to this range. |

## `demand`

`mode` is required.

### `mode: traffic`

Daily EVs of a class = `vehicles_per_day × ev_share × share`.

| Key | Meaning |
|---|---|
| `vehicles_per_day` | All vehicles (EV and non-EV) entering the airport per day. |
| `ev_share` | Fraction of those vehicles that are EVs wanting to charge (0–1). |
| `normalize_shares` | If `true`, class shares are rescaled to sum to 1; otherwise they must already sum to 1. Default `false`. |

### `mode: stalls`

Daily EVs of a class = `stalls × ev_fraction × min(1, 24 h / mean dwell)`.

| Key | Meaning |
|---|---|
| `ev_fraction` | Fraction of each class's stalls used by EVs (0–1). |
| `scale_by_dwell` | Default `true`. Applies the `min(1, 24 h / mean dwell)` factor: a stall whose vehicles stay 4 days can only take a new vehicle about every 4 days. With `false`, every EV stall receives one new vehicle per day, which saturates long-stay classes. |

In stalls mode a class's charger capacity defaults to `floor(stalls × ev_fraction)`.

### Common keys

| Key | Default | Meaning |
|---|---|---|
| `daily_variation` | `poisson` | `poisson` draws each day's count from a Poisson distribution around the mean; `none` uses exactly the (rounded) mean every day. |

## `vehicle_mixes`

Named sets of EV models that classes draw from. Each entry gives exactly one of:

```yaml
vehicle_mixes:
  passenger: {builtin: us_2023}          # shipped with the package
  europe:    {file: data/eu_fleet.csv}   # relative to the YAML file
  campus:
    models:
      - {model: Compact EV, share: 0.7, battery_kwh: 60, ac_kw: 11, dc_kw: 120}
      - {model: Van,        share: 0.3, battery_kwh: 90, ac_kw: 11, dc_kw: 0}
```

CSV/record columns: `model`, `share` (any positive weights), `battery_kwh`,
`ac_kw` (on-board AC limit) and optionally `dc_kw` (DC fast-charge limit; blank
or missing = cannot DC charge). Extra columns are ignored.

Built-in mixes:

| Name | Contents |
|---|---|
| `us_2023` | Top-15 US EV models by 2023 registrations (≈ 951k vehicles), with usable battery capacity and AC/DC limits. |

If a class does not set `vehicles`, it uses `us_2023`.

## `classes`

A list with one entry per EV user class. You can have any number of classes.

| Key | Required | Meaning |
|---|---|---|
| `name` | yes | Unique name, used in outputs (file names use a slug of it). |
| `description` | no | Free text. |
| `share` | traffic mode | Fraction of daily EVs belonging to this class. |
| `stalls` | stalls mode | Parking stalls of this class. |
| `daily_vehicles` | no | Absolute EVs per day, overriding `share`/`stalls`. Good for fleets (eGSE, buses) that do not scale with passenger traffic. |
| `sessions_per_vehicle` | no (1) | Plug-ins per vehicle per day (e.g. eGSE charging between flights). |
| `utilization` | no | Stalls mode only. Fraction of the day each EV charger is occupied, for short-stay classes (fast chargers, taxi ranks). Replaces the one-car-per-charger-per-day cap: EVs/day = EV chargers × `utilization` × 24 h ÷ mean stay. US public DC fast chargers average about 0.15–0.18. |
| `chargers` | no | Maximum simultaneously connected vehicles. Arrivals beyond this are rejected and counted in `summary.json`. |
| `vehicles` | no | Name of a vehicle mix, or an inline single vehicle: `{model: Bus, battery_kwh: 350, ac_kw: 7.2, dc_kw: 350}`. |
| `charger` | yes | `{type: AC or DC, max_kw: ...}`. Session power = min(vehicle limit, `max_kw`). At a DC charger, vehicles without DC capability use their AC limit. |
| `arrival` | yes | Distribution of arrival **hour of day** (0–24). |
| `dwell` | yes | Distribution of time connected, **hours**. Must be positive. |
| `arrival_soc` | yes | Distribution of arrival state of charge (0–1). |
| `target_soc` | no | Overrides `simulation.target_soc`. |

## Distributions

Every distribution is a mapping with a `dist` key. A bare number is shorthand
for `fixed`. Keys `note`, `description`, `comment` and `source` are allowed and
ignored.

| `dist` | Parameters | Notes |
|---|---|---|
| `fixed` | `value` | |
| `uniform` | `low`, `high` | |
| `trunc_normal` | `mean`, `sd`, `low`, `high` | Truncated (resampled), not clipped. Bounds optional. |
| `lognormal` | `median`, `sigma`, `low`, `high` | `sigma` in log space; samples clipped to the bounds. |
| `exponential` | `mean`, `low`, `high` | Samples clipped to the bounds. |
| `triangular` | `low`, `mode`, `high` | |
| `beta` | `alpha`, `beta`, `low`=0, `high`=1 | Rescaled to `[low, high]`. |
| `histogram` | `edges`, `weights` | Picks a bin by weight, then uniform within the bin. Use for hourly arrival counts: `edges: [0,1,...,24]`, 24 weights. |
| `empirical` | `values`, `weights` (optional) | Resamples observed values. |
| `mixture` | `components` | List of distributions, each with a weight `w`. |

For compatibility with the original SFO spreadsheet, these aliases are accepted:
`min`/`min_h` → `low`, `max`/`max_h` → `high`, `median_h`, `mean_h`, `value_h`,
`mode_h`, `support: [low, high]`, and the legacy forms
`mixture_trunc_normal` / `mixture_beta` (components share one type and inherit
the parent's `low`/`high`/`support`).

### Example: arrivals from real hourly counts

```yaml
arrival:
  dist: histogram
  edges: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
  weights: [2, 1, 1, 1, 3, 9, 20, 31, 35, 30, 26, 24, 22, 22, 24, 27, 30, 32, 29, 22, 15, 10, 6, 3]
```

## `outputs`

| Key | Default | Meaning |
|---|---|---|
| `formats` | `[csv]` | Any of `csv`, `parquet` (parquet needs `pip install "airport-ev-sim[parquet]"`). |
| `connectivity` | `true` | Write `connectivity/<class>.npz`. |
| `plots` | `true` | Write figures (`--no-plots` on the CLI overrides). |
| `plot_format` | `svg` | `svg`, `png` or `pdf`. |
