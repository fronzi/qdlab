"""Driver for a multi-channel gate DAC with software limits and ramping."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping

import numpy as np

from ..errors import LimitError
from ..transport import Transport
from .base import Instrument


class GateDAC(Instrument):
    """Voltage source for quantum-dot gates.

    Two protections that matter on real devices are built in:

    * **Software limits** per channel, checked before anything is sent. They are
      normally much tighter than the instrument's hardware range, because a
      gate driven too far can damage the device.
    * **Ramping**: large changes are split into steps no bigger than
      ``max_step``, with ``step_delay`` seconds between them, so the gate is
      never jumped abruptly.
    """

    def __init__(
        self,
        transport: Transport,
        channels: Iterable[int] = (1, 2, 3, 4),
        limits: Mapping[int, tuple[float, float]] | None = None,
        max_step: float = 0.01,
        step_delay: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        name: str | None = None,
    ) -> None:
        super().__init__(transport, name)
        self.channels = tuple(channels)
        if max_step <= 0:
            raise ValueError("max_step must be positive")
        if step_delay < 0:
            raise ValueError("step_delay must be non-negative")
        self.max_step = max_step
        self.step_delay = step_delay
        self._sleep = sleep
        self.limits: dict[int, tuple[float, float]] = {}
        for ch, (lo, hi) in (limits or {}).items():
            self._check_channel(ch)
            if lo > hi:
                raise ValueError(f"channel {ch}: lower limit {lo} exceeds upper limit {hi}")
            self.limits[ch] = (float(lo), float(hi))

    def _check_channel(self, channel: int) -> None:
        if channel not in self.channels:
            raise ValueError(f"{self.name}: no channel {channel}; available {self.channels}")

    def _check_limits(self, channel: int, value: float) -> None:
        if not math.isfinite(value):
            raise LimitError(f"{self.name} ch{channel}: non-finite setpoint {value!r}")
        lo, hi = self.limits.get(channel, (-math.inf, math.inf))
        if not lo <= value <= hi:
            raise LimitError(
                f"{self.name} ch{channel}: {value:+.6g} V outside limits [{lo:+.6g}, {hi:+.6g}] V"
            )

    def get_voltage(self, channel: int) -> float:
        self._check_channel(channel)
        return self.query_float(f"SOUR{channel}:VOLT?")

    def ramp_points(self, start: float, stop: float) -> np.ndarray:
        """Intermediate setpoints from ``start`` (excluded) to ``stop`` (included)."""
        n = max(1, math.ceil(abs(stop - start) / self.max_step - 1e-12))
        return np.linspace(start, stop, n + 1)[1:]

    def set_voltage(self, channel: int, value: float, ramp: bool = True) -> None:
        """Set ``channel`` to ``value`` volts, ramping by default.

        Limits are validated first; if the target is out of range nothing is
        written. The SCPI error queue is checked once the target is reached.
        """
        self._check_channel(channel)
        value = float(value)
        self._check_limits(channel, value)
        steps = self.ramp_points(self.get_voltage(channel), value) if ramp else np.array([value])
        for i, v in enumerate(steps):
            self.write(f"SOUR{channel}:VOLT {v:.9f}")
            if self.step_delay and i < len(steps) - 1:
                self._sleep(self.step_delay)
        self.check_errors()

    def ramp_all_to_zero(self) -> None:
        """Ramp every channel to 0 V (call explicitly at the end of a session)."""
        for ch in self.channels:
            self.set_voltage(ch, 0.0)
