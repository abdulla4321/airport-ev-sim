# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-27

First public release, refactored from the original SFO analysis notebook.

### Added
- YAML scenario files with strict validation and a `validate` command.
- Two demand modes: `traffic` (vehicles/day × EV share × class share) and
  `stalls` (stall counts × EV fraction, with dwell-based turnover scaling).
- Any number of user classes; absolute `daily_vehicles` and
  `sessions_per_vehicle` for operational fleets; optional charger capacity.
- Distributions: fixed, uniform, trunc_normal, lognormal, exponential,
  triangular, beta, histogram, empirical and mixture, with backward-compatible
  aliases for the original spreadsheet.
- Charging strategies: `uncontrolled`, `average_rate`, `delayed`.
- Warm-up days so multi-day parkers are present from day 1.
- Outputs: sessions, load and occupancy as CSV/Parquet, per-class
  connectivity `.npz` matrices, IEEE-style plots, `summary.json`, and a
  re-runnable `config_resolved.yaml`.
- `utilization` class option (stalls mode): short-stay classes serve
  EV chargers × utilization × 24 h ÷ mean stay cars per day instead of at most
  one car per charger per day. The SFO example uses `utilization: 0.15` (US
  public DC fast-charger average) for Retail DCFC, Public Short-Term DCFC and
  Rental Car QTA + Taxi / Ride App.
- SFO case study and a generic airport template (`airport-ev-sim init`).

### Fixed (relative to the original notebook)
- Capacity check could exceed the stall limit because sessions were not
  processed in arrival order. Admission is now first-come-first-served on
  sorted arrivals.
- Long-term parking had 64.5 % of sessions rejected because each EV stall
  received a new vehicle every day despite 3–5-day stays. Stalls mode now
  scales daily arrivals by `min(1, 24 h / mean dwell)`.
- Load profiles rounded charging up to whole time slots, which over-counted
  energy. Energy is now integrated exactly over partial steps.
- The connectivity matrix used `arrival ≤ t ≤ departure`, while the load
  profile used `t < departure`. Both now use `[arrival, departure)`.
- Vehicle sampling and other per-session loops were vectorised, so a full SFO
  week takes seconds instead of minutes.
