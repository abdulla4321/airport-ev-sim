# Outputs

`airport-ev-sim run scenario.yaml -o OUT` writes:

```text
OUT/
├── summary.json
├── config_resolved.yaml
├── sessions.csv        (and/or .parquet)
├── load_kw.csv         (and/or .parquet)
├── occupancy.csv       (and/or .parquet)
├── connectivity/<class_slug>.npz
└── plots/
    ├── total_load.svg
    ├── stacked_average_day.svg
    ├── peak_contribution.svg
    ├── energy_share.svg
    └── classes/<class_slug>.svg
```

## `summary.json`

Run metadata (seed, version, horizon, strategy) and overall figures: `peak_kw`,
`peak_time`, `average_kw`, `load_factor`, `energy_kwh`. Under `classes`, each
class has its expected demand, capacity, number of sessions, sessions
attempted/rejected inside the horizon, energy, own peak, load at the system
peak, peak connected vehicles and unmet energy.

## `config_resolved.yaml`

The complete scenario with every default filled in, the vehicle mixes written
out and the actual seed recorded. Running it reproduces the results exactly:

```bash
airport-ev-sim run OUT/config_resolved.yaml -o OUT_again
```

## `sessions`

One row per admitted session that is connected at some point in the horizon.

| Column | Unit | Meaning |
|---|---|---|
| `session_id` | | `<class_slug>-<n>`, unique |
| `class` | | Class name |
| `day` | | 1 = first reported day; ≤ 0 = arrived during warm-up |
| `vehicle_model` | | From the vehicle mix |
| `charger_type` | | `AC` / `DC` |
| `arrival_time`, `departure_time` | timestamp | |
| `arrival_h`, `departure_h` | h | Relative to `simulation.start` (negative = before) |
| `dwell_h` | h | |
| `arrival_soc`, `target_soc`, `final_soc` | 0–1 | |
| `battery_kwh` | kWh | |
| `power_kw` | kW | Session power limit |
| `energy_requested_kwh`, `energy_delivered_kwh` | kWh | |

## `load_kw` and `occupancy`

Indexed by `timestamp` (step start). `load_kw` has `total_kw` plus one column
per class, holding the **average kW over the step**. `occupancy` has `total`
plus one column per class, holding the number of vehicles connected at the step
start.

```python
import pandas as pd
load = pd.read_csv("OUT/load_kw.csv", index_col="timestamp", parse_dates=True)
load["total_kw"].resample("1h").mean()      # hourly profile
```

## `connectivity/<class>.npz`

For optimisation models (e.g. smart charging, V2G scheduling). Row *i* of every
array refers to the same session.

| Array | Shape / type | Meaning |
|---|---|---|
| `connected` | bool (n_sessions, n_steps) | True if connected at step start (`arrival ≤ t < departure`) |
| `session_id` | str (n_sessions,) | Matches `sessions.session_id` |
| `arrival_h`, `departure_h`, `dwell_h` | float | Hours relative to start |
| `arrival_soc`, `target_soc` | float | 0–1 |
| `battery_kwh`, `power_kw` | float | |
| `energy_requested_kwh`, `energy_delivered_kwh` | float | |
| `arrival_ts_ns`, `departure_ts_ns` | int64 | Nanoseconds since the Unix epoch |
| `time_epoch_s` | int64 (n_steps,) | Step start times, seconds since the epoch |
| `dt_h` | float | Step length in hours |

```python
import numpy as np
with np.load("OUT/connectivity/public_long_term.npz") as z:
    A = z["connected"]             # (sessions, steps)
    e_req = z["energy_requested_kwh"]
    p_max = z["power_kw"]
    dt = float(z["dt_h"])
# e.g. constraint: sum_t x[i, t] * dt == e_req[i],  0 <= x[i, t] <= p_max[i] * A[i, t]
```

## Plots

IEEE-style figures (serif font, 8 pt). The font is Times New Roman if
installed, otherwise the first available of Liberation Serif, Nimbus Roman and
DejaVu Serif. Colours are assigned per class and stay the same across figures.
