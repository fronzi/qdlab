"""Driver for an integrating DC current meter."""

from __future__ import annotations

from ..transport import Transport
from .base import Instrument


class Ammeter(Instrument):
    """DC current meter with configurable integration time (NPLC)."""

    nplc_range = (0.01, 100.0)

    def __init__(self, transport: Transport, name: str | None = None) -> None:
        super().__init__(transport, name)

    @property
    def nplc(self) -> float:
        return self.query_float("SENS:CURR:NPLC?")

    @nplc.setter
    def nplc(self, value: float) -> None:
        lo, hi = self.nplc_range
        if not lo <= value <= hi:
            raise ValueError(f"{self.name}: NPLC {value} outside [{lo}, {hi}]")
        self.write(f"SENS:CURR:NPLC {value:g}")
        self.check_errors()

    def read_current(self, n_average: int = 1) -> float:
        """Return the mean of ``n_average`` readings, in A."""
        if n_average < 1:
            raise ValueError("n_average must be >= 1")
        total = 0.0
        for _ in range(n_average):
            total += self.query_float("MEAS:CURR?")
        return total / n_average
