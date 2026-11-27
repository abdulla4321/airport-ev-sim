"""Command-line interface: ``airport-ev-sim {run,validate,init}``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

from . import __version__
from .config import CHARGING_STRATEGIES, Config, ConfigError
from .demand import demand_table

log = logging.getLogger("airport_ev_sim")


def _load(path: str, args: argparse.Namespace) -> Config:
    config = Config.from_yaml(path)
    overrides = {
        "seed": getattr(args, "seed", None),
        "days": getattr(args, "days", None),
        "charging_strategy": getattr(args, "strategy", None),
    }
    if any(v is not None for v in overrides.values()):
        config = config.with_overrides(**overrides)
    return config


def _print_demand(config: Config) -> None:
    sim, d = config.simulation, config.demand
    print(f"Scenario      : {config.name}")
    print(f"Demand mode   : {d.mode}")
    if d.mode == "traffic" and d.vehicles_per_day is not None:
        print(f"Vehicles/day  : {d.vehicles_per_day:,.0f} x EV share {d.ev_share:.1%}")
    if d.mode == "stalls":
        print(f"EV fraction   : {d.ev_fraction:.1%} of stalls (scale_by_dwell={d.scale_by_dwell})")
    print(
        f"Horizon       : {sim.days} day(s) from {sim.start:%Y-%m-%d %H:%M}, "
        f"{sim.resolution_min}-min steps, warm-up {sim.warmup_days} day(s)"
    )
    print(f"Strategy      : {sim.charging_strategy}")
    print()
    print(f"{'class':<45}{'EVs/day':>11}{'sessions/day':>14}{'capacity':>10}{'mean dwell h':>14}")
    total = 0.0
    for row in demand_table(config):
        total += row.sessions_per_day
        cap = "-" if row.capacity is None else f"{row.capacity:,}"
        print(
            f"{row.name[:44]:<45}{row.ev_vehicles_per_day:>11,.1f}{row.sessions_per_day:>14,.1f}{cap:>10}"
            f"{row.mean_dwell_h:>14.2f}"
        )
    print(f"{'TOTAL':<45}{'':>11}{total:>14,.1f}")


def cmd_validate(args: argparse.Namespace) -> int:
    config = _load(args.config, args)
    _print_demand(config)
    print("\nConfiguration is valid.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .outputs import write_results
    from .simulation import run_simulation

    config = _load(args.config, args)
    out_dir = Path(args.output) if args.output else Path("results") / Path(args.config).stem
    result = run_simulation(config)
    paths = write_results(result, out_dir, plots=False if args.no_plots else None)
    s = result.summary()
    print(f"Sessions       : {s['sessions']:,}")
    print(f"Peak load      : {s['peak_kw']:,.1f} kW at {s['peak_time']}")
    print(f"Average load   : {s['average_kw']:,.1f} kW (load factor {s['load_factor']:.2f})")
    print(f"Energy         : {s['energy_kwh']:,.0f} kWh over {s['days']} day(s)")
    for name, c in s["classes"].items():
        if c["sessions_rejected_in_horizon"]:
            print(f"  ! {name}: {c['rejection_rate']:.1%} of sessions rejected (capacity {c['capacity']})")
    print(f"Wrote {len(paths)} files to {out_dir}")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if target.exists() and not args.force:
        print(f"error: {target} already exists (use --force to overwrite)", file=sys.stderr)
        return 1
    template = resources.files("airport_ev_sim") / "templates" / "airport_template.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Wrote template config to {target}. Edit it, then run: airport-ev-sim run {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airport-ev-sim",
        description="Simulate EV charging sessions and load profiles for an airport.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="count", default=0, help="more log output (-vv for debug)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_overrides(p: argparse.ArgumentParser) -> None:
        p.add_argument("config", help="scenario YAML file")
        p.add_argument("--seed", type=int, help="override simulation.seed")
        p.add_argument("--days", type=int, help="override simulation.days")
        p.add_argument("--strategy", choices=CHARGING_STRATEGIES, help="override simulation.charging_strategy")

    p_run = sub.add_parser("run", help="run a scenario and write results")
    add_overrides(p_run)
    p_run.add_argument("-o", "--output", help="output directory (default: results/<config name>)")
    p_run.add_argument("--no-plots", action="store_true", help="skip figure generation")
    p_run.set_defaults(func=cmd_run)

    p_val = sub.add_parser("validate", help="check a scenario and print the expected daily demand")
    add_overrides(p_val)
    p_val.set_defaults(func=cmd_validate)

    p_init = sub.add_parser("init", help="write a commented template scenario to start from")
    p_init.add_argument("path", nargs="?", default="airport.yaml", help="where to write (default: airport.yaml)")
    p_init.add_argument("--force", action="store_true", help="overwrite an existing file")
    p_init.set_defaults(func=cmd_init)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    level = logging.WARNING if args.verbose == 0 else logging.INFO if args.verbose == 1 else logging.DEBUG
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
