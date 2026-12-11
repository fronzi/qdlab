"""End-to-end checks: recover known dot parameters from simulated sweeps."""

from __future__ import annotations

import numpy as np
import pytest

from qdlab import Ammeter, CoulombBlockadeDot, GateDAC, SimulatedLab, sweep_1d
from qdlab.analysis import (
    charging_energy,
    electron_temperature,
    fit_coulomb_peaks,
    peak_spacing,
)

from .conftest import BIAS, GATE


def _measure(dot: CoulombBlockadeDot, v: np.ndarray, bias: float = 1e-5, nplc: float = 1.0):
    lab = SimulatedLab(dot=dot)
    dac = GateDAC(lab.dac_transport(), limits={GATE: (-0.5, 0.5), BIAS: (-1e-3, 1e-3)}, max_step=0.05)
    meter = Ammeter(lab.ammeter_transport())
    meter.nplc = nplc
    dac.set_voltage(BIAS, bias)
    return sweep_1d(dac, GATE, v, meter)


def test_recovers_parameters_from_noise_free_sweep() -> None:
    dot = CoulombBlockadeDot(charging_energy=2e-3, lever_arm=0.1, temperature=0.5, v0=0.0037)
    res = _measure(dot, np.linspace(-0.05, 0.05, 2001))
    fits = fit_coulomb_peaks(res.setpoints, res.currents)
    assert len(fits) == 5
    np.testing.assert_allclose([f.centre for f in fits], dot.peak_positions(-0.05, 0.05), atol=1e-6)
    spacing, _ = peak_spacing(fits)
    assert charging_energy(spacing, dot.lever_arm) == pytest.approx(2e-3, rel=1e-4)
    for f in fits:
        assert electron_temperature(f, dot.lever_arm) == pytest.approx(0.5, rel=1e-3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recovers_parameters_with_noise(seed: int) -> None:
    dot = CoulombBlockadeDot(
        charging_energy=1.5e-3,
        lever_arm=0.08,
        temperature=0.3,
        v0=-0.002,
        noise_rms=2e-13,  # ~1% of the ~19 pA peak current
        seed=seed,
    )
    res = _measure(dot, np.linspace(-0.06, 0.06, 3001), nplc=1.0)
    fits = fit_coulomb_peaks(res.setpoints, res.currents)
    assert len(fits) == len(dot.peak_positions(-0.06, 0.06))
    spacing, err = peak_spacing(fits)
    assert abs(spacing - dot.peak_spacing) < max(5 * err, 1e-5)
    temps = [electron_temperature(f, dot.lever_arm) for f in fits]
    assert np.mean(temps) == pytest.approx(0.3, rel=0.05)


def test_classical_regime_needs_matching_width_factor() -> None:
    """Analysing a w = 2.5 peak with the w = 2 formula overestimates T by 25%."""
    dot = CoulombBlockadeDot(width_factor=2.5, temperature=0.4, v0=0.0)
    res = _measure(dot, np.linspace(-0.015, 0.015, 1201))
    (fit,) = fit_coulomb_peaks(res.setpoints, res.currents)
    assert electron_temperature(fit, dot.lever_arm, width_factor=2.5) == pytest.approx(0.4, rel=1e-3)
    assert electron_temperature(fit, dot.lever_arm, width_factor=2.0) == pytest.approx(0.5, rel=1e-3)


def test_flat_trace_has_no_peaks() -> None:
    v = np.linspace(0, 1, 100)
    assert fit_coulomb_peaks(v, np.zeros_like(v)) == []


def test_unsorted_gate_axis_rejected() -> None:
    with pytest.raises(ValueError, match="increasing"):
        fit_coulomb_peaks(np.array([0.0, 2.0, 1.0]), np.zeros(3))


def test_spacing_needs_two_peaks() -> None:
    with pytest.raises(ValueError):
        peak_spacing([])
