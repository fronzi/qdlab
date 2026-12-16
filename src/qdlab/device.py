r"""Physical model of a single quantum dot in the Coulomb-blockade regime.

Linear-response conductance of a weakly coupled dot (tunnel broadening
:math:`h\Gamma \ll k_B T \ll E_C`), following C. W. J. Beenakker,
Phys. Rev. B 44, 1646 (1991):

.. math::

    G(V_g) = G_\mathrm{max} \sum_N \cosh^{-2}
             \left( \frac{\alpha e (V_g - V_N)}{w\, k_B T} \right),
    \qquad V_N = V_0 + N \frac{E_C}{\alpha e},

with lever arm :math:`\alpha`, charging energy :math:`E_C` and
:math:`w = 2` when a single level dominates (:math:`k_B T \ll \Delta E`) or
:math:`w = 2.5` in the classical (metallic) limit (:math:`\Delta E \ll k_B T`).
The current is :math:`I = G V_\mathrm{sd}`, which is only valid in linear
response, :math:`e|V_\mathrm{sd}| \ll k_B T`.

The model is deliberately simple: it exists so that drivers, sweeps and
analysis code can be tested against data whose ground truth is known exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np

K_B_EV = 8.617333262e-5  # Boltzmann constant, eV/K (CODATA 2018)
G_QUANTUM = 7.748091729e-5  # conductance quantum 2e^2/h, S (CODATA 2018)


@dataclass
class CoulombBlockadeDot:
    """Single dot with equally spaced Coulomb peaks.

    All voltages in V, energies in eV, temperature in K, conductance in S.
    """

    charging_energy: float = 2.0e-3  # E_C, eV
    lever_arm: float = 0.1  # alpha, dimensionless
    temperature: float = 0.5  # electron temperature T, K
    g_max: float = 0.05 * G_QUANTUM  # peak conductance, S
    v0: float = 0.0  # gate voltage of the N = 0 transition, V
    width_factor: float = 2.0  # w: 2 (single level) or 2.5 (classical)
    noise_rms: float = 0.0  # current noise per reading at NPLC = 1, A
    seed: int | None = 0
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("charging_energy", "lever_arm", "temperature", "g_max", "width_factor"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.noise_rms < 0:
            raise ValueError("noise_rms must be non-negative")
        self._rng = np.random.default_rng(self.seed)

    @property
    def peak_spacing(self) -> float:
        """Gate-voltage spacing between neighbouring peaks, E_C / (alpha e), in V."""
        return self.charging_energy / self.lever_arm

    @property
    def peak_fwhm(self) -> float:
        """Full width at half maximum of one peak in gate voltage, V.

        cosh^-2(x) = 1/2 at x = arccosh(sqrt 2), hence
        FWHM = 2 w arccosh(sqrt 2) k_B T / (alpha e).
        """
        kt = K_B_EV * self.temperature
        return float(2.0 * self.width_factor * np.arccosh(np.sqrt(2.0)) * kt / self.lever_arm)

    def peak_positions(self, v_min: float, v_max: float) -> np.ndarray:
        """Gate voltages V_N of all transitions inside [v_min, v_max]."""
        n_lo = int(np.ceil((v_min - self.v0) / self.peak_spacing))
        n_hi = int(np.floor((v_max - self.v0) / self.peak_spacing))
        return self.v0 + self.peak_spacing * np.arange(n_lo, n_hi + 1)

    def conductance(self, v_gate: float | np.ndarray) -> np.ndarray | np.float64:
        """Noise-free linear-response conductance G(V_g), S."""
        vg = np.asarray(v_gate, dtype=float)
        kt = K_B_EV * self.temperature
        # Only peaks within ~40 widths contribute measurably; cosh^-2 decays as e^{-2x}.
        reach = 40.0 * self.width_factor * kt / self.lever_arm
        centres = self.peak_positions(float(vg.min()) - reach, float(vg.max()) + reach)
        x = self.lever_arm * (vg[..., None] - centres) / (self.width_factor * kt)
        # cosh^-2(x) = 4 e^{-2|x|} / (1 + e^{-2|x|})^2, stable for large |x|.
        e = np.exp(-2.0 * np.abs(x))
        result = self.g_max * np.sum(4.0 * e / (1.0 + e) ** 2, axis=-1)
        return cast("np.ndarray | np.float64", result)

    def current(self, v_gate: float, v_bias: float, nplc: float = 1.0) -> float:
        """Measured current I = G V_sd plus Gaussian noise, A.

        Noise scales as 1/sqrt(NPLC), as for an integrating meter.
        """
        i = float(self.conductance(v_gate)) * v_bias
        if self.noise_rms > 0:
            i += self._rng.normal(0.0, self.noise_rms / np.sqrt(nplc))
        return i
