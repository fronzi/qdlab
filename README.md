# qdlab

**Develop and test quantum-dot measurement software without a lab bench.**

qdlab separates the experiment from the instruments. Run a gate-voltage sweep against a simulated DAC and ammeter, fit the resulting Coulomb peaks, or deliberately drop the instrument connection to see how an interrupted run preserves its data.

![Simulated current versus gate voltage, with fitted Coulomb peak centres marked](docs/coulomb_sweep.png)

*Simulated single-dot sweep. The fit estimates charging energy and electron temperature using a supplied gate lever arm. These are not experimental data.*

## Run the first measurement

You need **Python 3.11 or newer**. From a checkout of this repository:

```bash
python --version
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plot]"
python examples/coulomb_sweep.py --plot
```

The demo reports the fitted and reference values for charging energy and temperature (2 meV and 500 mK in the simulator). It writes a plot to `docs/coulomb_sweep.png`. Omit the `plot` extra and `--plot` if you only want the numerical output. The activation command is for macOS and Linux.

## What happens when a measurement fails?

```bash
python examples/recover_partial_sweep.py --output partial_sweep.npz --plot recovery.svg
```

This demo injects a simulated link failure after 12 of 31 points. It saves the acquired voltages, currents and metadata, reloads the file, and verifies that the run is marked incomplete. It does not invent data for the points that were never measured.

![Interrupted sweep: 12 measured points in teal and 19 unmeasured setpoints in the shaded region](docs/partial_sweep.svg)

Both examples are simulation-only. The second one is a recovery example, not a recommendation to resume an interrupted hardware experiment without checking the instrument state.

## How the layers fit together

| Layer | What it does |
| --- | --- |
| Transport | Exchanges commands and replies. Use the in-process simulator, or test the PyVISA path with pyvisa-sim. |
| Drivers | Expose instrument operations like setting a gate voltage or reading current. The DAC checks channel limits and ramps setpoints. |
| Measurement | Validates the sweep before it starts, acquires current, records metadata and returns a `SweepResult`. A `SweepAborted` exception carries partial results. |
| Analysis | Fits Coulomb peaks and uses their spacing and width to estimate charging energy and electron temperature. |

The simulator is a single weakly coupled dot in linear response, with thermally broadened peaks and a known ground truth. See [the model and its limits](docs/measurement_model.md).

## Test the package

```bash
python -m pip install -e ".[dev]"
python -m pytest --cov=qdlab --cov-report=term-missing
ruff check .
ruff format --check .
mypy
```

The tests cover driver and measurement behaviour, parameter recovery against the simulator, and the PyVISA path through pyvisa-sim. GitHub Actions runs the suite on Python 3.11–3.13.

## Hardware status

The PyVISA path has been tested with **pyvisa-sim only**. The simulator implements a small SCPI subset; it is not a validated command map for a physical DAC or ammeter. Real instruments require model-specific drivers, independent safety limits and bench validation. The current physics model does not cover finite-bias Coulomb diamonds, double dots or charge sensing.

[MIT licence](LICENSE)
