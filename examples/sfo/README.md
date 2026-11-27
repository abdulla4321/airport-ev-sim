# SFO case study

`config.yaml` models EV charging at San Francisco International Airport with
11 user classes and 30 % EV penetration of each class's stalls.

```bash
airport-ev-sim run examples/sfo/config.yaml -o results/sfo
```

## Inputs and provenance

| Input | Source |
|---|---|
| Stall / vehicle counts per class (33,696 total) | SFO EV charging report, table of stall counts |
| Arrival, dwell and arrival-SOC distributions | Estimates made for this study from the report's qualitative descriptions (flight-bank peaks, shift waves, typical stay lengths, QTA turn times). The `description` field of each class gives the reasoning. |
| Passenger EV mix | Built-in `us_2023`: top-15 US EV models by 2023 registrations |
| eGSE, shuttle bus, truck | Representative vehicles (50 / 350 / 600 kWh) |

The distributions are modelling assumptions, not measurements. Replace them
with local data where it is available.

## Notes

- `warmup_days: 5` lets long-term parkers (3–5-day stays) reach steady state
  before the first reported day.
- `scale_by_dwell: true` limits daily arrivals of multi-day classes to what
  their stalls can turn over (see `docs/methodology.md`).
- The Office Employees class uses 2,354 stalls, the count in the report's
  class table. An earlier notebook version used 2,403 as the stall limit.
- Rejections reported for SFO Shuttle Bus (about 18 %: 3 EV chargers at 30 %
  of 12 stalls, about 22 sessions/day), Retail DCFC (about 3 %: 4 fast
  chargers at 15 % utilization), Public Long-Term (about 2 %: random day-to-day
  arrivals into a nearly full lot) and Office Employees (about 2 %: capacity
  equals the mean daily arrivals) follow from the capacity assumptions and are
  expected.
