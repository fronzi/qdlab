from __future__ import annotations

import pytest

from qdlab import CommunicationError, SimulatedLab, SimulatedTransport, Transport
from qdlab.simulator import SimDAC


def test_simulated_transport_satisfies_protocol(lab: SimulatedLab) -> None:
    assert isinstance(lab.dac_transport(), Transport)


def test_query_returns_reply_and_logs_command(lab: SimulatedLab) -> None:
    t = lab.dac_transport()
    assert t.query("*IDN?").startswith("QDLAB,SIM-DAC")
    assert t.log == ["*IDN?"]


def test_read_without_pending_reply_times_out(lab: SimulatedLab) -> None:
    t = lab.dac_transport()
    t.write("SOUR1:VOLT 0.1")  # a set command produces no reply
    with pytest.raises(CommunicationError, match="timeout"):
        t.read()


def test_closed_transport_refuses_io(lab: SimulatedLab) -> None:
    t = lab.dac_transport()
    t.close()
    assert t.closed
    with pytest.raises(CommunicationError, match="closed"):
        t.write("*IDN?")


def test_injected_link_failure(lab: SimulatedLab) -> None:
    t = lab.dac_transport(fail_after=2)
    t.write("*CLS")
    t.write("*CLS")
    with pytest.raises(CommunicationError, match="link failure"):
        t.write("*CLS")


@pytest.mark.parametrize(
    "command",
    ["SOUR1:VOLT 0.25", "sour1:volt 0.25", "SOURCE1:VOLTAGE 0.25", "SOUR1:VOLT 2.5E-1"],
)
def test_scpi_long_short_and_case_forms(command: str) -> None:
    dac = SimDAC()
    t = SimulatedTransport(dac)
    t.write(command)
    assert float(t.query("SOUR1:VOLT?")) == pytest.approx(0.25)
    assert t.query("SYST:ERR?") == '0,"No error"'


@pytest.mark.parametrize(
    ("command", "code"),
    [
        ("FOO:BAR", -113),  # undefined header
        ("SOUR9:VOLT 0.1", -224),  # no such channel
        ("SOUR1:VOLT 11", -222),  # beyond hardware range
        ("SOUR1:VOLT abc", -120),  # not a number
    ],
)
def test_simulator_reports_scpi_error_codes(command: str, code: int) -> None:
    t = SimulatedTransport(SimDAC())
    t.write(command)
    assert t.query("SYST:ERR?").startswith(f"{code},")
    assert t.query("SYST:ERR?") == '0,"No error"'


def test_rst_restores_defaults() -> None:
    dac = SimDAC()
    t = SimulatedTransport(dac)
    t.write("SOUR3:VOLT 1.5")
    t.write("*RST")
    assert float(t.query("SOUR3:VOLT?")) == 0.0
