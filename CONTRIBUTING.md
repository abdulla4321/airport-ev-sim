# Contributing

Thanks for helping improve `airport-ev-sim`! Bug reports, new airport case
studies, distributions, vehicle mixes and documentation fixes are all welcome.

## Development setup

```bash
git clone https://github.com/abdulla4321/airport-ev-sim.git
cd airport-ev-sim
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Before opening a pull request

1. Add or update tests for your change (`pytest --cov`; coverage should stay ≥ 95 %).
2. Run `ruff format .` and `ruff check .`.
3. Update the docs in `docs/` if you change configuration options or outputs.
4. Add a line to `CHANGELOG.md` under *Unreleased*.

## Contributing an airport case study

Add a folder `examples/<airport_code>/` with a `config.yaml` and a short
`README.md` that states where every number comes from (report, survey, open
data, or assumption). Keep input data small and openly licensed.

## Reporting bugs

Please include the scenario YAML (or a minimal version of it), the command you
ran, the full error message, and the output of `airport-ev-sim --version`.
