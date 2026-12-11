from __future__ import annotations

import pytest

from qdlab import Ammeter, CoulombBlockadeDot, GateDAC, SimulatedLab

GATE, BIAS = 1, 2


@pytest.fixture
def dot() -> CoulombBlockadeDot:
    """Noise-free dot: 20 mV peak spacing, ~1.5 mV FWHM at 0.5 K."""
    return CoulombBlockadeDot(charging_energy=2e-3, lever_arm=0.1, temperature=0.5, v0=0.005)


@pytest.fixture
def lab(dot: CoulombBlockadeDot) -> SimulatedLab:
    return SimulatedLab(dot=dot, gate_channel=GATE, bias_channel=BIAS)


@pytest.fixture
def dac(lab: SimulatedLab) -> GateDAC:
    return GateDAC(
        lab.dac_transport(),
        limits={GATE: (-0.5, 0.5), BIAS: (-1e-3, 1e-3)},
        max_step=0.01,
    )


@pytest.fixture
def meter(lab: SimulatedLab) -> Ammeter:
    return Ammeter(lab.ammeter_transport())
