"""Measure Coulomb peaks on the simulated lab and extract the dot parameters.

    python examples/coulomb_sweep.py            # prints the fitted parameters
    python examples/coulomb_sweep.py --plot     # also writes docs/coulomb_sweep.png

The script is written exactly as it would be for hardware: only the two
``*_transport()`` lines would change to ``PyVisaTransport("GPIB0::...")``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qdlab import Ammeter, CoulombBlockadeDot, GateDAC, SimulatedLab, sweep_1d
from qdlab.analysis import charging_energy, electron_temperature, fit_coulomb_peaks, peak_spacing

GATE, BIAS = 1, 2
LEVER_ARM = 0.1  # from an independent calibration (e.g. Coulomb diamonds)


def main(plot: bool) -> None:
    truth = CoulombBlockadeDot(
        charging_energy=2.0e-3, lever_arm=LEVER_ARM, temperature=0.5, v0=0.0031, noise_rms=3e-13, seed=7
    )
    lab = SimulatedLab(dot=truth, gate_channel=GATE, bias_channel=BIAS)

    with (
        GateDAC(lab.dac_transport(), limits={GATE: (-0.2, 0.2), BIAS: (-1e-4, 1e-4)}) as dac,
        Ammeter(lab.ammeter_transport()) as meter,
    ):
        meter.nplc = 2
        dac.set_voltage(BIAS, 1e-5)
        result = sweep_1d(dac, GATE, np.linspace(-0.05, 0.05, 2001), meter, extra_metadata={"bias_V": 1e-5})
        dac.ramp_all_to_zero()

    fits = fit_coulomb_peaks(result.setpoints, result.currents)
    spacing, spacing_err = peak_spacing(fits)
    temps = np.array([electron_temperature(f, LEVER_ARM) for f in fits])

    print(f"peaks found          : {len(fits)}")
    print(f"peak spacing         : {spacing * 1e3:.4f} mV +/- {spacing_err * 1e6:.2f} uV")
    print(
        f"charging energy      : {charging_energy(spacing, LEVER_ARM) * 1e3:.3f} meV "
        f"(true {truth.charging_energy * 1e3:.3f})"
    )
    t_mean, t_std = temps.mean() * 1e3, temps.std(ddof=1) * 1e3
    print(f"electron temperature : {t_mean:.1f} +/- {t_std:.1f} mK (true {truth.temperature * 1e3:.1f})")

    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(result.setpoints * 1e3, result.currents * 1e12, lw=0.8)
        for f in fits:
            ax.axvline(f.centre * 1e3, color="0.6", lw=0.6, ls="--")
        ax.set_xlabel("plunger gate voltage (mV)")
        ax.set_ylabel("current (pA)")
        ax.set_title("Coulomb peaks, $V_{sd}$ = 10 µV, T = 0.5 K (simulated)")
        fig.tight_layout()
        out = Path(__file__).resolve().parents[1] / "docs" / "coulomb_sweep.png"
        out.parent.mkdir(exist_ok=True)
        fig.savefig(out, dpi=150)
        print(f"figure written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", action="store_true")
    main(parser.parse_args().plot)
