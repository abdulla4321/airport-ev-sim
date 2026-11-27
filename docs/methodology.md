# Methodology

This page describes exactly what the simulator computes, so results can be
interpreted and reported correctly.

## 1. Daily demand

For each class *c* the expected number of distinct EVs per day, λ<sub>c</sub>, is

| Mode | λ<sub>c</sub> |
|---|---|
| `daily_vehicles` given | `daily_vehicles` |
| `traffic` | `vehicles_per_day · ev_share · share_c` |
| `stalls` | `stalls_c · ev_fraction · min(1, 24 / E[dwell_c])` (the last factor only if `scale_by_dwell`) |
| `stalls` with `utilization` u<sub>c</sub> | `stalls_c · ev_fraction · u_c · 24 / E[dwell_c]` |

Expected sessions per day = λ<sub>c</sub> · `sessions_per_vehicle`.

The `min(1, 24 / E[dwell])` factor keeps the steady-state occupancy of a
stall-based class near its EV stall count (Little's law: occupancy =
arrival rate × mean stay). Without it, a class whose vehicles stay 4 days would
receive four times more vehicles than it has stalls.

For short stays the same factor is 1, so each charger serves one car per day:
a 20-minute fast charger would be busy only about 1.4 % of the time. Classes
with quick turnover should set `utilization` instead. By Little's law, mean
occupancy is then `u_c` × EV chargers, so u<sub>c</sub> is the average share of
time a charger is in use (US public DC fast chargers: about 15–18 %).

## 2. Session sampling

For every simulated day *d* (including `warmup_days` before the start), the
session count is drawn as N<sub>c,d</sub> ~ Poisson(sessions per day), or set
to the rounded mean when `daily_variation: none`. Each session gets:

- arrival = *d* · 24 h + a sample of the class `arrival` distribution (hour of day),
- dwell from `dwell` (hours); departure = arrival + dwell,
- arrival SOC from `arrival_soc`, clipped to `[arrival_soc_min, arrival_soc_max]`,
- a vehicle drawn from the class's vehicle mix according to the market shares.

Each class uses its own random stream, derived from the scenario seed and the
class name. Adding, removing or reordering classes therefore does not change the
sessions of other classes.

## 3. Charger capacity

If a class has a capacity (`chargers`, or `floor(stalls · ev_fraction)` in
stalls mode), sessions are processed in arrival order and admitted while fewer
than *capacity* vehicles are connected. A charger freed at time *t* is
available to a vehicle arriving at *t*. Rejected sessions are dropped and counted
(`sessions_rejected_in_horizon` in `summary.json`). There is no queueing:
a rejected driver is assumed to park without charging.

## 4. Power and energy

- Session power *P* = min(vehicle limit, charger `max_kw`). The vehicle limit is
  `ac_kw` at AC chargers and `dc_kw` at DC chargers, or `ac_kw` if the model
  cannot DC charge.
- Requested energy E<sub>req</sub> = max(0, (target SOC − arrival SOC) · battery kWh).
- Delivered energy E = min(E<sub>req</sub>, *P* · dwell). The shortfall is
  reported as `unmet_energy_kwh`.

Constant-power charging is assumed (no CC/CV taper), with no charging losses:
grid power equals battery power.

## 5. Charging strategies

Each session charges at a constant power over one interval:

| Strategy | Interval | Power |
|---|---|---|
| `uncontrolled` | [arrival, arrival + E/P] | P |
| `delayed` | [departure − E/P, departure] | P |
| `average_rate` | [arrival, departure] | E / dwell |

`uncontrolled` is the usual "plug in and charge" baseline. `average_rate` gives
the flattest profile achievable without coordination between vehicles.
`delayed` charges as late as possible. For true optimisation, such as peak
shaving or tariff response, use the connectivity matrices.

## 6. Time-grid aggregation

The horizon [start, start + days) is divided into steps of `resolution_min`.
Each session's energy is assigned to steps in proportion to the exact overlap of
its charging interval with each step, partial steps included. The reported value
is the step's **average power** (kWh in step ÷ step length). Consequently

  Σ<sub>t</sub> load<sub>t</sub> · Δt = Σ<sub>sessions</sub> E

for all energy delivered inside the horizon. Charging that falls before the
start (warm-up) or after the end is excluded.

## 7. Occupancy and connectivity

A vehicle counts as connected at step time *t* when arrival ≤ *t* < departure.
The same half-open convention is used for `occupancy` and for the per-class
connectivity matrices, so the column sums of a class's matrix equal its
occupancy profile. Very short sessions that fall entirely between two step
boundaries have no connected step, but their energy is still in the load
profile.

## Assumptions and limitations

- Arrival-time distributions are the same for every day of the week; model
  weekday/weekend differences with separate scenarios.
- Arrival SOC, dwell and arrival time are sampled independently within a class.
- No charging losses or CC/CV taper; one charger type per class.
- Rejected sessions do not queue or retry.
- The vehicle mix is sampled independently for each session; fleet identity
  (the same vehicle returning) is not tracked.
