# airport-ev-sim

[![CI](https://github.com/abdulla4321/airport-ev-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulla4321/airport-ev-sim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)

**Stochastic simulation of electric-vehicle charging demand at airports.**

`airport-ev-sim` turns a short YAML description of an airport into:

- individual **charging sessions** (arrival, departure, vehicle, state of charge, energy),
- **load profiles** (kW per time step, per user class and in total),
- **occupancy profiles** (connected vehicles per time step),
- per-class **plug-in (connectivity) matrices** ready for smart-charging optimisation models,
- **publication-style figures** and a JSON summary.

It works for any airport: you choose the daily traffic volume, the EV share, and
as many user classes (public parking, employees, rental cars, ground-support
equipment, buses...) as you need, each with its own arrival, dwell-time and
state-of-charge distributions. A fully worked **San Francisco International
Airport (SFO)** case study is included.

New here? [docs/overview.md](docs/overview.md) explains the project, the SFO
results and how to set it up for another airport in two pages.

---

## Installation

```bash
git clone https://github.com/abdulla4321/airport-ev-sim.git
cd airport-ev-sim
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[parquet]"     # drop [parquet] if you only need CSV output
```

Python 3.10 or newer is required.

## Quick start

```bash
# 1. Start from a commented template
airport-ev-sim init my_airport.yaml

# 2. Check it and see the expected daily demand per class
airport-ev-sim validate my_airport.yaml

# 3. Run it
airport-ev-sim run my_airport.yaml -o results/my_airport
```

Reproduce the SFO case study:

```bash
airport-ev-sim run examples/sfo/config.yaml -o results/sfo
```

```text
Sessions       : 85,167
Peak load      : 27,214.0 kW at 2025-01-09T09:15:00
Average load   : 14,449.7 kW (load factor 0.53)
Energy         : 2,427,552 kWh over 7 day(s)
```

Useful overrides that don't need a config edit: `--days 1`, `--seed 7`,
`--strategy delayed`, `--no-plots`.

### From Python

```python
from airport_ev_sim import Config, run_simulation, write_results

config = Config.from_yaml("examples/sfo/config.yaml")
config = config.with_overrides(charging_strategy="average_rate")

result = run_simulation(config)
result.load_kw["total_kw"].max()      # peak load in kW
result.sessions.head()                # one row per charging session
write_results(result, "results/sfo_average_rate")
```

## Describing an airport

A scenario has four parts. See [docs/configuration.md](docs/configuration.md)
for every option.

```yaml
simulation:
  days: 7
  warmup_days: 5              # lets multi-day parkers build up before day 1
  resolution_min: 15
  seed: 42
  charging_strategy: uncontrolled   # uncontrolled | average_rate | delayed

demand:                       # choose how many EVs arrive per day
  mode: traffic               # traffic: vehicles/day x EV share x class share
  vehicles_per_day: 40000     # ALL vehicles entering the airport per day
  ev_share: 0.08              # 8 % of them are EVs that charge
  # mode: stalls              # stalls: class stall count x ev_fraction (SFO example)
  # ev_fraction: 0.30

vehicle_mixes:
  passenger: {builtin: us_2023}     # or {file: my_fleet.csv}

classes:                      # as many as you like
  - name: Medium-Term Public L2
    share: 0.35               # 35 % of daily EVs
    vehicles: passenger
    charger: {type: AC, max_kw: 7.2}
    chargers: 800             # optional cap on simultaneously connected EVs
    arrival:                  # hour of day
      dist: mixture
      components:
        - {w: 0.55, dist: trunc_normal, mean: 8.0, sd: 2.5, low: 0, high: 24}
        - {w: 0.45, dist: trunc_normal, mean: 18.5, sd: 2.5, low: 0, high: 24}
    dwell: {dist: uniform, low: 10, high: 20}      # hours
    arrival_soc: {dist: beta, alpha: 4, beta: 4}   # 0-1

  - name: eGSE                # fleets: absolute numbers instead of a share
    daily_vehicles: 40
    sessions_per_vehicle: 6
    vehicles: {battery_kwh: 50, ac_kw: 15}
    charger: {type: AC, max_kw: 12.2}
    arrival: {dist: uniform, low: 5, high: 23}
    dwell: {dist: exponential, mean: 0.3, low: 0.05, high: 2}
    arrival_soc: {dist: beta, alpha: 8, beta: 2}
```

Available distributions: `fixed`, `uniform`, `trunc_normal`, `lognormal`,
`exponential`, `triangular`, `beta`, `histogram` (e.g. hourly arrival counts),
`empirical` (resample observed values) and `mixture` (any weighted combination).

## Outputs

| File | Contents |
|---|---|
| `summary.json` | peak / average load, energy, sessions and rejections per class |
| `sessions.csv` / `.parquet` | one row per session: times, vehicle, SOC, power, energy |
| `load_kw.csv` / `.parquet` | average kW per time step, per class and `total_kw` |
| `occupancy.csv` / `.parquet` | connected vehicles per time step |
| `connectivity/<class>.npz` | plug-in matrix + session arrays for optimisation |
| `plots/` | total load, stacked average day, peak contribution, energy share, one figure per class |
| `config_resolved.yaml` | the fully expanded scenario including the seed; re-running it reproduces the results exactly |

Details and loading examples are in [docs/outputs.md](docs/outputs.md).

## How it works

For each class and day the number of sessions is drawn from a Poisson
distribution around the expected demand. Each session gets an arrival time,
dwell time, arrival SOC and vehicle model; its power is the lower of the
vehicle and charger limits, and it requests the energy needed to reach the
target SOC. If a class has limited chargers, vehicles are admitted first come,
first served. Energy is then spread over time according to the charging
strategy and integrated exactly onto the time grid. See
[docs/methodology.md](docs/methodology.md) for the full model and its
assumptions.

## Development

```bash
pip install -e ".[dev]"
pytest                    # full test suite
pytest -m "not slow"      # skip the end-to-end example runs
ruff check . && ruff format --check .
```

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If you use this software in academic work, please cite it using the metadata in
[CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE)
