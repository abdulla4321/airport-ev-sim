"""airport-ev-sim: stochastic EV charging demand for airports.

Typical use::

    from airport_ev_sim import Config, run_simulation, write_results

    config = Config.from_yaml("examples/sfo/config.yaml")
    result = run_simulation(config)
    write_results(result, "results/sfo")
"""

__version__ = "0.1.0"

from .config import Config, ConfigError
from .distributions import parse_distribution
from .outputs import write_results
from .simulation import SimulationResult, run_simulation
from .vehicles import VehicleMix

__all__ = [
    "Config",
    "ConfigError",
    "SimulationResult",
    "VehicleMix",
    "__version__",
    "parse_distribution",
    "run_simulation",
    "write_results",
]
