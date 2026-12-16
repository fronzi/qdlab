"""Demonstrate saving already measured points after a simulated link failure."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qdlab import Ammeter, GateDAC, SimulatedLab, SweepAborted, SweepResult, sweep_1d


def run(output: Path, plot: Path | None = None) -> SweepResult:
    """Inject a readout failure, save partial data, and load it back."""
    planned = np.linspace(-0.035, 0.035, 31)
    lab = SimulatedLab()
    with (
        GateDAC(lab.dac_transport(), limits={1: (-0.05, 0.05), 2: (-1e-4, 1e-4)}) as dac,
        Ammeter(lab.ammeter_transport(fail_after=13)) as meter,
    ):
        dac.set_voltage(2, 1e-5)
        try:
            sweep_1d(dac, 1, planned, meter, extra_metadata={"mode": "simulated link failure"})
        except SweepAborted as error:
            output.parent.mkdir(parents=True, exist_ok=True)
            saved = error.partial.save(output)
        else:
            raise RuntimeError("Expected the simulated connection to drop")
        finally:
            dac.ramp_all_to_zero()

    result = SweepResult.load(saved)
    print(f"Saved and reloaded {len(result)} of {len(planned)} points")
    print(f"Completed: {result.completed}")
    print(f"Data: {saved}")
    if plot is not None:
        import matplotlib.pyplot as plt

        plot.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
        ax.set_facecolor("#f5f8f7")
        ax.axvspan(
            1e3 * (planned[len(result) - 1] + planned[len(result)]) / 2,
            1e3 * planned[-1],
            color="#e7e9ef",
            label="Not measured",
        )
        ax.plot(
            1e3 * result.setpoints,
            1e12 * result.currents,
            "-o",
            color="#087f75",
            markersize=4,
            label="Saved measurements",
        )
        ax.set(
            xlim=(1e3 * planned[0], 1e3 * planned[-1]),
            xlabel="Gate voltage (mV)",
            ylabel="Current (pA)",
            title=f"Simulated connection loss: {len(result)} of {len(planned)} points saved",
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.savefig(plot)
        plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("partial_sweep.npz"))
    parser.add_argument("--plot", type=Path, help="Optional path for a PNG or SVG plot")
    args = parser.parse_args()
    run(args.output, args.plot)
