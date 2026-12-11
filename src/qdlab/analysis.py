r"""Extract dot parameters from a Coulomb-peak gate sweep.

Each peak is fitted with :math:`A \cosh^{-2}((V - V_c)/s) + b`, the line shape
of :mod:`qdlab.device`. From the fits:

* peak spacing :math:`\Delta V` (slope of :math:`V_c` against peak index),
* charging energy :math:`E_C = \alpha e \Delta V`, given the lever arm,
* electron temperature :math:`k_B T = \alpha e\, s / w`, given the lever arm
  and the regime factor :math:`w`.

The lever arm cannot be obtained from a single gate sweep; it comes from
Coulomb diamonds or from an independent calibration.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import find_peaks, peak_widths

from .device import K_B_EV

_ACOSH_SQRT2 = float(np.arccosh(np.sqrt(2.0)))


def cosh2_peak(v: np.ndarray, centre: float, scale: float, amplitude: float, offset: float) -> np.ndarray:
    x = (v - centre) / scale
    e = np.exp(-2.0 * np.abs(x))
    return amplitude * 4.0 * e / (1.0 + e) ** 2 + offset


@dataclass(frozen=True)
class PeakFit:
    centre: float  # V
    scale: float  # s, V
    amplitude: float  # A
    offset: float  # A
    centre_err: float  # 1-sigma, V

    @property
    def fwhm(self) -> float:
        return 2.0 * _ACOSH_SQRT2 * self.scale


def fit_coulomb_peaks(
    v: np.ndarray, i: np.ndarray, min_prominence: float = 0.2, min_points: int = 7
) -> list[PeakFit]:
    """Locate and fit every Coulomb peak in a 1-D sweep.

    ``min_prominence`` is a fraction of the peak-to-peak current range. Peaks
    with fewer than ``min_points`` samples in their fit window are skipped,
    because the width would be under-determined.
    """
    v = np.asarray(v, dtype=float)
    i = np.asarray(i, dtype=float)
    if v.shape != i.shape or v.ndim != 1:
        raise ValueError("v and i must be 1-D arrays of equal length")
    if np.any(np.diff(v) <= 0):
        raise ValueError("v must be strictly increasing")
    span = float(np.ptp(i))
    if span == 0:
        return []
    idx, _ = find_peaks(i, prominence=min_prominence * span)
    if idx.size == 0:
        return []
    dv = float(np.mean(np.diff(v)))
    widths = peak_widths(i, idx, rel_height=0.5)[0] * dv  # FWHM estimates, V

    fits: list[PeakFit] = []
    for k, (p, w0) in enumerate(zip(idx, widths, strict=True)):
        left = v[idx[k - 1]] if k > 0 else -np.inf
        right = v[idx[k + 1]] if k < idx.size - 1 else np.inf
        half = min(3.0 * w0, 0.5 * (v[p] - left), 0.5 * (right - v[p]))
        mask = np.abs(v - v[p]) <= half
        if mask.sum() < min_points:
            continue
        s0 = max(w0 / (2.0 * _ACOSH_SQRT2), dv)
        b0 = float(np.min(i[mask]))
        try:
            with warnings.catch_warnings():
                # Exact (noise-free) data leave zero residual, so the covariance
                # is undefined; that is reported as a NaN uncertainty below.
                warnings.simplefilter("ignore", OptimizeWarning)
                popt, pcov = curve_fit(
                    cosh2_peak, v[mask], i[mask], p0=(v[p], s0, i[p] - b0, b0), maxfev=10_000
                )
        except RuntimeError:
            continue
        centre_var = pcov[0, 0]
        centre_err = float(np.sqrt(centre_var)) if np.isfinite(centre_var) else float("nan")
        centre, scale, amp, off = popt
        fits.append(PeakFit(float(centre), abs(float(scale)), float(amp), float(off), centre_err))
    return fits


def peak_spacing(fits: list[PeakFit]) -> tuple[float, float]:
    """Mean gate spacing and its standard error from a linear fit of centre vs index.

    Assumes consecutive fitted peaks are consecutive charge transitions.
    """
    if len(fits) < 2:
        raise ValueError("need at least two peaks")
    centres = np.array([f.centre for f in fits])
    n = np.arange(centres.size)
    if centres.size == 2:
        return float(centres[1] - centres[0]), float("nan")
    (slope, _), cov = np.polyfit(n, centres, 1, cov=True)
    return float(slope), float(np.sqrt(cov[0, 0]))


def charging_energy(spacing: float, lever_arm: float) -> float:
    """E_C = alpha e Delta V, returned in eV."""
    return lever_arm * spacing


def electron_temperature(fit: PeakFit, lever_arm: float, width_factor: float = 2.0) -> float:
    """Electron temperature in K from one peak's fitted scale ``s = w k_B T / (alpha e)``."""
    return lever_arm * fit.scale / (width_factor * K_B_EV)
