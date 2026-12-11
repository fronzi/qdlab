from __future__ import annotations

import numpy as np
import pytest

from qdlab import CoulombBlockadeDot
from qdlab.device import K_B_EV


def test_peak_spacing_is_ec_over_alpha(dot: CoulombBlockadeDot) -> None:
    assert dot.peak_spacing == pytest.approx(2e-3 / 0.1)


def test_conductance_peaks_at_g_max_on_resonance(dot: CoulombBlockadeDot) -> None:
    centres = dot.peak_positions(-0.1, 0.1)
    assert centres.size == 10
    np.testing.assert_allclose(dot.conductance(centres), dot.g_max, rtol=1e-6)


def test_conductance_is_periodic_in_gate(dot: CoulombBlockadeDot) -> None:
    vg = np.linspace(-0.03, 0.03, 301)
    np.testing.assert_allclose(dot.conductance(vg), dot.conductance(vg + dot.peak_spacing), rtol=1e-9)


def test_blockade_suppresses_conductance_between_peaks(dot: CoulombBlockadeDot) -> None:
    valley = dot.v0 + 0.5 * dot.peak_spacing
    assert dot.conductance(valley) < 1e-5 * dot.g_max


@pytest.mark.parametrize("w", [2.0, 2.5])
def test_half_width_matches_closed_form(w: float) -> None:
    d = CoulombBlockadeDot(width_factor=w, v0=0.0)
    # The analytic FWHM must land exactly on half maximum.
    assert d.conductance(0.5 * d.peak_fwhm) == pytest.approx(0.5 * d.g_max, rel=1e-6)
    expected = 2 * w * np.arccosh(np.sqrt(2)) * K_B_EV * d.temperature / d.lever_arm
    assert d.peak_fwhm == pytest.approx(expected)


def test_width_scales_linearly_with_temperature() -> None:
    cold, hot = CoulombBlockadeDot(temperature=0.1), CoulombBlockadeDot(temperature=0.4)
    assert hot.peak_fwhm / cold.peak_fwhm == pytest.approx(4.0)


def test_current_is_odd_in_bias(dot: CoulombBlockadeDot) -> None:
    assert dot.current(dot.v0, 1e-5) == pytest.approx(-dot.current(dot.v0, -1e-5))


def test_noise_is_reproducible_with_seed_and_scales_with_nplc() -> None:
    a = CoulombBlockadeDot(noise_rms=1e-12, seed=42)
    b = CoulombBlockadeDot(noise_rms=1e-12, seed=42)
    xa = [a.current(0.0, 0.0) for _ in range(5)]
    assert xa == [b.current(0.0, 0.0) for _ in range(5)]

    c = CoulombBlockadeDot(noise_rms=1e-12, seed=1)
    fast = np.std([c.current(0.0, 0.0, nplc=1) for _ in range(4000)])
    slow = np.std([c.current(0.0, 0.0, nplc=100) for _ in range(4000)])
    assert fast / slow == pytest.approx(10.0, rel=0.1)


@pytest.mark.parametrize("field", ["charging_energy", "lever_arm", "temperature", "g_max"])
def test_rejects_non_physical_parameters(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        CoulombBlockadeDot(**{field: 0.0})
