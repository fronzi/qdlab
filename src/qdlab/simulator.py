"""Simulated SCPI instruments wired to a :class:`~qdlab.device.CoulombBlockadeDot`.

A :class:`SimulatedLab` owns one dot, one four-channel DAC and one ammeter. DAC
channels are wired to the device (gate and source-drain bias by default), so
the ammeter reading follows the DAC setpoints just as it would on a bench.

The command set is a small, SCPI-style subset. Long and short mnemonics are
both accepted (``SOURce1:VOLTage`` / ``SOUR1:VOLT``), matching is
case-insensitive, and errors go to a SCPI error queue read by ``SYST:ERR?``.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field

from .device import CoulombBlockadeDot
from .transport import SimulatedTransport

# SCPI standard error codes (IEEE 488.2 / SCPI-99).
NO_ERROR = (0, "No error")
UNDEFINED_HEADER = (-113, "Undefined header")
ILLEGAL_PARAMETER = (-224, "Illegal parameter value")
DATA_OUT_OF_RANGE = (-222, "Data out of range")
INVALID_NUMBER = (-120, "Numeric data error")


class UnknownCommand(Exception):
    """Raised by ``dispatch`` for a header the instrument does not implement."""


class _ScpiInstrument:
    """Shared plumbing: *IDN?, *RST, *CLS and the error queue."""

    model = "GENERIC"

    def __init__(self, serial: str = "0001") -> None:
        self.serial = serial
        self._errors: deque[tuple[int, str]] = deque(maxlen=16)

    def idn(self) -> str:
        return f"QDLAB,{self.model},{self.serial},1.0"

    def push_error(self, err: tuple[int, str]) -> None:
        self._errors.append(err)

    def handle(self, command: str) -> str | None:
        cmd = command.strip()
        upper = cmd.upper()
        if upper == "*IDN?":
            return self.idn()
        if upper == "*RST":
            self.reset()
            return None
        if upper == "*CLS":
            self._errors.clear()
            return None
        if re.fullmatch(r"SYST(EM)?:ERR(OR)?(:NEXT)?\?", upper):
            code, msg = self._errors.popleft() if self._errors else NO_ERROR
            return f'{code},"{msg}"'
        try:
            return self.dispatch(upper)
        except UnknownCommand:
            self.push_error(UNDEFINED_HEADER)
            return None

    def reset(self) -> None:
        self._errors.clear()

    def dispatch(self, cmd: str) -> str | None:  # pragma: no cover - overridden
        raise UnknownCommand(cmd)

    @staticmethod
    def parse_float(text: str) -> float | None:
        try:
            return float(text)
        except ValueError:
            return None


class SimDAC(_ScpiInstrument):
    """Four-channel voltage source with a hardware range of +/-10 V."""

    model = "SIM-DAC"
    n_channels = 4
    hardware_limit = 10.0
    _re = re.compile(r"SOUR(?:CE)?(\d+):VOLT(?:AGE)?(?:\s*(\?)|\s+(\S+))$")

    def __init__(self, serial: str = "0001") -> None:
        super().__init__(serial)
        self.voltages = [0.0] * self.n_channels

    def reset(self) -> None:
        super().reset()
        self.voltages = [0.0] * self.n_channels

    def dispatch(self, cmd: str) -> str | None:
        m = self._re.match(cmd)
        if not m:
            raise UnknownCommand(cmd)
        ch = int(m.group(1))
        if not 1 <= ch <= self.n_channels:
            self.push_error(ILLEGAL_PARAMETER)
            return None
        if m.group(2):
            return f"{self.voltages[ch - 1]:.9E}"
        value = self.parse_float(m.group(3))
        if value is None:
            self.push_error(INVALID_NUMBER)
        elif abs(value) > self.hardware_limit:
            self.push_error(DATA_OUT_OF_RANGE)
        else:
            self.voltages[ch - 1] = value
        return None


class SimAmmeter(_ScpiInstrument):
    """Current meter reading the device current set by the DAC."""

    model = "SIM-AMM"
    nplc_range = (0.01, 100.0)

    def __init__(self, lab: SimulatedLab, serial: str = "0001") -> None:
        super().__init__(serial)
        self._lab = lab
        self.nplc = 1.0

    def reset(self) -> None:
        super().reset()
        self.nplc = 1.0

    def dispatch(self, cmd: str) -> str | None:
        if re.fullmatch(r"MEAS(URE)?:CURR(ENT)?(:DC)?\?", cmd):
            return f"{self._lab.device_current(self.nplc):.9E}"
        if re.fullmatch(r"SENS(E)?:CURR(ENT)?:NPLC\?", cmd):
            return f"{self.nplc:g}"
        m = re.fullmatch(r"SENS(?:E)?:CURR(?:ENT)?:NPLC\s+(\S+)", cmd)
        if m:
            value = self.parse_float(m.group(1))
            lo, hi = self.nplc_range
            if value is None:
                self.push_error(INVALID_NUMBER)
            elif not lo <= value <= hi:
                self.push_error(DATA_OUT_OF_RANGE)
            else:
                self.nplc = value
            return None
        raise UnknownCommand(cmd)


@dataclass
class SimulatedLab:
    """A dot, a DAC and an ammeter, wired together.

    ``gate_channel`` and ``bias_channel`` are the DAC outputs connected to the
    plunger gate and to the source contact.
    """

    dot: CoulombBlockadeDot = field(default_factory=CoulombBlockadeDot)
    gate_channel: int = 1
    bias_channel: int = 2
    dac: SimDAC = field(init=False)
    ammeter: SimAmmeter = field(init=False)

    def __post_init__(self) -> None:
        self.dac = SimDAC()
        self.ammeter = SimAmmeter(self)

    def device_current(self, nplc: float) -> float:
        vg = self.dac.voltages[self.gate_channel - 1]
        vb = self.dac.voltages[self.bias_channel - 1]
        return self.dot.current(vg, vb, nplc=nplc)

    def dac_transport(self, **kwargs: int | None) -> SimulatedTransport:
        return SimulatedTransport(self.dac, **kwargs)

    def ammeter_transport(self, **kwargs: int | None) -> SimulatedTransport:
        return SimulatedTransport(self.ammeter, **kwargs)
