from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qdlab import (
    Ammeter,
    GateDAC,
    LimitError,
    SimulatedLab,
    SweepAborted,
    SweepResult,
    sweep_1d,
)

from .conftest import BIAS, GATE


def test_sweep_records_every_point_with_metadata(dac: GateDAC, meter: Ammeter) -> None:
    dac.set_voltage(BIAS, 1e-5)
    v = np.linspace(-0.05, 0.05, 51)
    res = sweep_1d(dac, GATE, v, meter, extra_metadata={"sample": "sim-dot-A"})
    assert res.completed and len(res) == 51
    np.testing.assert_array_equal(res.setpoints, v)
    assert res.metadata["dac"]["model"] == "SIM-DAC"
    assert res.metadata["meter"]["model"] == "SIM-AMM"
    assert res.metadata["sample"] == "sim-dot-A"
    assert "finished_utc" in res.metadata


def test_sweep_matches_device_model(dac: GateDAC, meter: Ammeter, lab: SimulatedLab) -> None:
    dac.set_voltage(BIAS, 1e-5)
    v = np.linspace(-0.04, 0.04, 81)
    res = sweep_1d(dac, GATE, v, meter)
    np.testing.assert_allclose(res.currents, lab.dot.conductance(v) * 1e-5, rtol=1e-6)


def test_out_of_range_setpoint_rejected_before_anything_moves(dac: GateDAC, meter: Ammeter) -> None:
    before = list(dac.transport.log)  # type: ignore[attr-defined]
    with pytest.raises(LimitError):
        sweep_1d(dac, GATE, [0.0, 0.2, 0.9], meter)
    assert dac.transport.log == before  # type: ignore[attr-defined]


def test_link_failure_mid_sweep_keeps_partial_data(lab: SimulatedLab, dac: GateDAC) -> None:
    meter = Ammeter(lab.ammeter_transport(fail_after=11))  # *IDN? + 10 readings
    with pytest.raises(SweepAborted) as info:
        sweep_1d(dac, GATE, np.linspace(0, 0.05, 30), meter)
    partial = info.value.partial
    assert isinstance(partial, SweepResult)
    assert not partial.completed
    assert len(partial) == 10


def test_settle_time_is_honoured(dac: GateDAC, meter: Ammeter) -> None:
    waits: list[float] = []
    sweep_1d(dac, GATE, [0.0, 0.01, 0.02], meter, settle_time=0.2, sleep=waits.append)
    assert waits == [0.2, 0.2, 0.2]


def test_save_load_round_trip(dac: GateDAC, meter: Ammeter, tmp_path: Path) -> None:
    res = sweep_1d(dac, GATE, np.linspace(0, 0.02, 5), meter)
    loaded = SweepResult.load(res.save(tmp_path / "run1"))
    np.testing.assert_array_equal(loaded.setpoints, res.setpoints)
    np.testing.assert_array_equal(loaded.currents, res.currents)
    assert loaded.metadata == res.metadata
    assert loaded.completed


@pytest.mark.parametrize("bad", [[], [[0.0, 0.1]]])
def test_rejects_malformed_setpoints(dac: GateDAC, meter: Ammeter, bad: list) -> None:
    with pytest.raises(ValueError):
        sweep_1d(dac, GATE, bad, meter)


def test_result_shape_mismatch_rejected() -> None:
    with pytest.raises(ValueError):
        SweepResult(np.zeros(3), np.zeros(4))
