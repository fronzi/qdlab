from __future__ import annotations

import numpy as np
import pytest

from qdlab import (
    Ammeter,
    CommunicationError,
    GateDAC,
    Instrument,
    InstrumentError,
    LimitError,
    SimulatedLab,
    SimulatedTransport,
)
from qdlab.simulator import SimDAC

from .conftest import BIAS, GATE


def test_identify_parses_idn(dac: GateDAC) -> None:
    assert dac.identify() == {
        "vendor": "QDLAB",
        "model": "SIM-DAC",
        "serial": "0001",
        "firmware": "1.0",
    }


def test_set_and_get_voltage(dac: GateDAC) -> None:
    dac.set_voltage(GATE, 0.123)
    assert dac.get_voltage(GATE) == pytest.approx(0.123)


def test_ramp_never_exceeds_max_step(dac: GateDAC) -> None:
    log = dac.transport.log  # type: ignore[attr-defined]
    dac.set_voltage(GATE, 0.3)
    sent = [float(c.split()[1]) for c in log if c.startswith(f"SOUR{GATE}:VOLT ")]
    steps = np.diff([0.0, *sent])
    assert len(sent) == 30
    assert np.max(np.abs(steps)) <= dac.max_step + 1e-12
    assert sent[-1] == pytest.approx(0.3)


def test_ramp_points_hit_target_exactly_for_awkward_spans(dac: GateDAC) -> None:
    pts = dac.ramp_points(0.0, 0.0337)
    assert pts[-1] == 0.0337
    assert np.all(np.abs(np.diff([0.0, *pts])) <= dac.max_step + 1e-12)


def test_no_ramp_sends_single_command(dac: GateDAC) -> None:
    dac.set_voltage(GATE, 0.2, ramp=False)
    writes = [c for c in dac.transport.log if c.startswith("SOUR1:VOLT ")]  # type: ignore[attr-defined]
    assert len(writes) == 1


@pytest.mark.parametrize("value", [0.51, -0.6, float("nan"), float("inf")])
def test_limit_violation_sends_nothing(dac: GateDAC, value: float) -> None:
    before = list(dac.transport.log)  # type: ignore[attr-defined]
    with pytest.raises(LimitError):
        dac.set_voltage(GATE, value)
    assert dac.transport.log == before  # type: ignore[attr-defined]


def test_unknown_channel_rejected(dac: GateDAC) -> None:
    with pytest.raises(ValueError, match="no channel 7"):
        dac.set_voltage(7, 0.0)


def test_step_delay_applied_between_steps_only(lab: SimulatedLab) -> None:
    calls: list[float] = []
    dac = GateDAC(lab.dac_transport(), max_step=0.1, step_delay=0.05, sleep=calls.append)
    dac.set_voltage(GATE, 0.4)
    assert calls == [0.05] * 3  # 4 steps, no wait after the last one


def test_hardware_error_surfaces_as_instrument_error() -> None:
    # No software limits, so the instrument itself must catch the bad value.
    dac = GateDAC(SimulatedTransport(SimDAC()), max_step=100.0)
    with pytest.raises(InstrumentError) as info:
        dac.set_voltage(1, 12.0, ramp=False)
    assert info.value.errors == [(-222, "Data out of range")]


def test_check_errors_drains_whole_queue() -> None:
    t = SimulatedTransport(SimDAC())
    inst = Instrument(t)
    t.write("BAD:ONE")
    t.write("BAD:TWO")
    assert [c for c, _ in inst.read_errors()] == [-113, -113]
    inst.check_errors()  # queue now empty: must not raise


def test_non_numeric_reply_raises_communication_error() -> None:
    class Garbage:
        def handle(self, command: str) -> str:
            return "not-a-number"

    with pytest.raises(CommunicationError, match="expected a number"):
        Instrument(SimulatedTransport(Garbage())).query_float("X?")


def test_invalid_limits_rejected(lab: SimulatedLab) -> None:
    with pytest.raises(ValueError, match="exceeds"):
        GateDAC(lab.dac_transport(), limits={GATE: (0.5, -0.5)})


def test_ramp_all_to_zero(dac: GateDAC) -> None:
    dac.set_voltage(GATE, 0.05)
    dac.set_voltage(BIAS, 1e-4)
    dac.ramp_all_to_zero()
    assert [dac.get_voltage(c) for c in dac.channels] == [0.0] * 4


def test_context_manager_closes_transport(lab: SimulatedLab) -> None:
    t = lab.dac_transport()
    with GateDAC(t) as d:
        d.identify()
    assert t.closed


def test_ammeter_reads_device_current(dac: GateDAC, meter: Ammeter, lab: SimulatedLab) -> None:
    dac.set_voltage(BIAS, 1e-5)
    dac.set_voltage(GATE, lab.dot.v0)  # on resonance
    assert meter.read_current() == pytest.approx(lab.dot.g_max * 1e-5, rel=1e-6)


def test_ammeter_nplc_round_trip_and_validation(meter: Ammeter) -> None:
    meter.nplc = 10
    assert meter.nplc == 10
    with pytest.raises(ValueError):
        meter.nplc = 1000


def test_ammeter_averaging_reduces_noise(lab: SimulatedLab, dac: GateDAC) -> None:
    lab.dot.noise_rms = 1e-12
    meter = Ammeter(lab.ammeter_transport())
    single = np.std([meter.read_current(1) for _ in range(2000)])
    averaged = np.std([meter.read_current(16) for _ in range(500)])
    assert single / averaged == pytest.approx(4.0, rel=0.15)
