"""Run the GateDAC driver through the real PyVISA stack, backed by pyvisa-sim."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pyvisa")
pytest.importorskip("pyvisa_sim")

from qdlab import GateDAC, LimitError, PyVisaTransport

SIM = f"{Path(__file__).parent / 'data' / 'sim_dac.yaml'}@sim"


@pytest.fixture
def dac():
    t = PyVisaTransport("ASRL1::INSTR", backend=SIM)
    d = GateDAC(t, channels=(1,), limits={1: (-1.0, 1.0)}, max_step=0.05)
    yield d
    d.close()


def test_identify_over_visa(dac: GateDAC) -> None:
    assert dac.identify()["serial"] == "VISA0001"


@pytest.mark.parametrize("target", [0.12, -0.0333, 0.0])
def test_set_get_over_visa(dac: GateDAC, target: float) -> None:
    dac.set_voltage(1, target)
    assert dac.get_voltage(1) == pytest.approx(target, abs=1e-9)


def test_software_limit_enforced_over_visa(dac: GateDAC) -> None:
    with pytest.raises(LimitError):
        dac.set_voltage(1, 5.0)
    assert dac.get_voltage(1) == 0.0
