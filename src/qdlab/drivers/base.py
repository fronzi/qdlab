"""Base class shared by all instrument drivers."""

from __future__ import annotations

import re
from types import TracebackType

from ..errors import CommunicationError, InstrumentError
from ..transport import Transport

_ERR_RE = re.compile(r'^\s*([+-]?\d+)\s*,\s*"(.*)"\s*$')


class Instrument:
    """Message-based SCPI instrument.

    Subclasses add typed methods (``set_voltage``, ``read_current``...) on top of
    :meth:`write`, :meth:`query` and :meth:`check_errors`. The class is a
    context manager that closes its transport on exit.
    """

    #: Upper bound on error-queue entries drained in one :meth:`check_errors` call,
    #: so a misbehaving instrument cannot hang the driver.
    max_error_reads = 32

    def __init__(self, transport: Transport, name: str | None = None) -> None:
        self.transport = transport
        self.name = name or type(self).__name__

    # -- raw I/O -----------------------------------------------------------
    def write(self, command: str) -> None:
        self.transport.write(command)

    def query(self, command: str) -> str:
        return self.transport.query(command)

    def query_float(self, command: str) -> float:
        reply = self.query(command)
        try:
            return float(reply)
        except ValueError as exc:
            raise CommunicationError(
                f"{self.name}: expected a number for {command!r}, got {reply!r}"
            ) from exc

    # -- common SCPI -------------------------------------------------------
    def identify(self) -> dict[str, str]:
        """Parse ``*IDN?`` into vendor, model, serial and firmware."""
        parts = [p.strip() for p in self.query("*IDN?").split(",")]
        if len(parts) != 4:
            raise CommunicationError(f"{self.name}: malformed *IDN? reply {parts!r}")
        return dict(zip(("vendor", "model", "serial", "firmware"), parts, strict=True))

    def reset(self) -> None:
        self.write("*RST")
        self.check_errors()

    def read_errors(self) -> list[tuple[int, str]]:
        """Drain the SCPI error queue and return the non-zero entries."""
        errors: list[tuple[int, str]] = []
        for _ in range(self.max_error_reads):
            reply = self.query("SYST:ERR?")
            m = _ERR_RE.match(reply)
            if not m:
                raise CommunicationError(f"{self.name}: malformed SYST:ERR? reply {reply!r}")
            code, msg = int(m.group(1)), m.group(2)
            if code == 0:
                return errors
            errors.append((code, msg))
        raise CommunicationError(f"{self.name}: error queue did not empty")

    def check_errors(self) -> None:
        """Raise :class:`InstrumentError` if the error queue is not empty."""
        errors = self.read_errors()
        if errors:
            raise InstrumentError(self.name, errors)

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> Instrument:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
