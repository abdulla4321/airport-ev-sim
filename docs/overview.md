# Project overview

## Background

Airports are electrifying fast: passenger parking, employee lots, rental-car
fleets, taxis, shuttle buses and ground-support equipment (eGSE) all need
chargers. Planning the grid connection for them requires charging-demand
profiles, but airport charging session data is not publicly available.

This project started as an analysis of EV charging demand at **San Francisco
International Airport (SFO)**, based on the stall counts and user groups of the
*2023 SFO Electric Vehicle Charging Load Analysis*. The original notebook was
rebuilt as `airport-ev-sim`, a tested open-source package that generates the
same kind of data for **any airport** from a short YAML file.

## What the generator does

For every simulated day and every user class (e.g. *Office Employees*, *Public
Long-Term*, *eGSE*):

1. **How many EVs arrive.** The expected number is set by you (see
   [Using it for another airport](#using-it-for-another-airport)); the actual
   daily count is drawn from a Poisson distribution around it, so days differ
   as they would in reality.
2. **Who they are.** Each session gets an arrival time, a dwell time, a state
   of charge (SOC) on arrival and a vehicle model, each drawn from the class's
   distribution (e.g. morning and evening flight-bank peaks for travellers,
   fixed 8.25-h stays for employees).
3. **Chargers.** If a class has a limited number of chargers, vehicles are
   admitted first come, first served; drivers who find all chargers busy are
   counted as rejected.
4. **Charging.** Power is the lower of the vehicle and charger limits; the
   vehicle requests the energy needed to reach the target SOC, limited by its
   stay. Three strategies are available: charge on arrival (`uncontrolled`),
   finish at departure (`delayed`), or spread evenly over the stay
   (`average_rate`).
5. **Profiles.** Energy is placed exactly on the time grid (e.g. 15 min), giving
   load per class and in total, the number of connected vehicles, and plug-in
   matrices for smart-charging studies.

The same scenario file and seed always give identical results; every run saves
a `config_resolved.yaml` that reproduces it. Full details:
[methodology.md](methodology.md).

## SFO case study

`examples/sfo/config.yaml` models 11 user classes with 33,696 stalls, 30 % of
them used by EVs with chargers. Passenger classes draw from the 15 most
registered US EV models of 2023. Arrival, dwell and SOC distributions are
estimates from the report's descriptions, not measurements.

One week, seed 42:

| Charging strategy | Peak load | Peak time | Load factor | Energy per day |
|---|---|---|---|---|
| Uncontrolled | 27.2 MW | 09:15 | 0.53 | 347 MWh |
| Average rate | 21.6 MW | 08:45 | 0.67 | 347 MWh |
| Delayed | 22.3 MW | 12:15 | 0.65 | 347 MWh |

Employees and public parking cause most of the morning peak. Spreading each
car's charging over its stay cuts the peak by about a fifth with the same
energy delivered.

```bash
airport-ev-sim run examples/sfo/config.yaml -o results/sfo --strategy average_rate
```

## Using it for another airport

Start from the template and change the numbers:

```bash
airport-ev-sim init my_airport.yaml        # commented template
airport-ev-sim validate my_airport.yaml    # prints the expected EVs per day per class
airport-ev-sim run my_airport.yaml -o results/my_airport
```

The key input is **how many vehicles you expect**. Use whichever numbers you
have; they can be mixed per class.

| What you know | How to enter it | Setting |
|---|---|---|
| EVs per day for a class (e.g. 40 eGSE units, 300 employee EVs) | Absolute count | `daily_vehicles: 300` on the class |
| Total vehicles entering the airport per day | Total × EV share × class share | `demand: {mode: traffic, vehicles_per_day: 40000, ev_share: 0.08}` and `share:` per class |
| Parking stalls per class | Stalls × EV fraction, with turnover for multi-day stays | `demand: {mode: stalls, ev_fraction: 0.3}` and `stalls:` per class |
| Only annual passengers | Scale SFO's stalls (below), then use stall mode | `stalls:` per class |

Vehicles that plug in several times a day (eGSE, buses) also take
`sessions_per_vehicle`. Short-stay chargers that serve many cars a day (fast
chargers, taxi ranks) take `utilization:`, the share of the day each charger is
busy (for example 0.15). Add `chargers:` to a class to cap simultaneous
connections.

**Scaling from passenger numbers.** SFO handled about 50 million passengers in
2023. Multiplying the stall counts per million annual passengers below by your
airport's passengers (in millions) gives a first estimate:

| Class | Stalls per million passengers | | Class | Stalls per million passengers |
|---|---|---|---|---|
| Public Medium-Term | 206 | | Rental Car Maintenance | 45 |
| Public Long-Term | 189 | | eGSE | 23 |
| Shift Employees | 156 | | Rental QTA / Taxi | 4.1 |
| Office Employees | 47 | | DCFC, shuttle bus, trucks | 0.2–0.3 each |

Small airports may not have every class; drop those that round to zero. Expect
the peak per passenger to be somewhat higher at small airports, because fewer
vehicles average out less.

**What else to adapt**, in order of impact on the result:

1. EV share or EV fraction, and how many employees charge each day.
2. Arrival SOC and target SOC (how much energy each car needs).
3. Charger power (AC kW for parking, DC kW for fast chargers).
4. Battery sizes: use your own vehicle mix CSV (`model, share, battery_kwh,
   ac_kw, dc_kw`) if your fleet differs from the US 2023 mix.
5. Arrival times: shift them to your airport's flight banks and shift changes;
   a `histogram` distribution can take hourly counts directly.

Dwell times mainly affect how many multi-day parkers are present and how often
chargers are full, not the peak.

## Assumptions and limitations

- Inputs are assumptions; replace them with local data where it exists.
- Arrival time, dwell and SOC are independent within a class.
- Constant-power charging with no losses or taper; one charger type per class.
- Rejected drivers do not queue or return.
- Every day has the same profile shape; model weekdays and weekends as
  separate scenarios.

See [configuration.md](configuration.md) for every option and
[outputs.md](outputs.md) for the files produced.
