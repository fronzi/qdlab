"""Transports: the byte-level link between a driver and an instrument.

Drivers depend only on the :class:`Transport` protocol, so the same driver code
runs against a simulated instrument in tests and against real hardware through
PyVISA. Swapping the backend never requires touching the driver.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Protocol, runtime_checkable

from .errors import CommunicationError


@runtime_checkable
class Transport(Protocol):
    """Minimal message-based instrument link."""

    def write(self, command: str) -> None: ...

    def read(self) -> str: ...

    def query(self, command: str) -> str: ...

    def close(self) -> None: ...


@runtime_checkable
class MessageHandler(Protocol):
    """Anything that answers SCPI commands (e.g. a simulated instrument)."""

    def handle(self, command: str) -> str | None: ...


class SimulatedTransport:
    """In-process transport that forwards commands to a :class:`MessageHandler`.

    Behaves like a message-based VISA session: a query leaves a reply in the
    output buffer, and reading an empty buffer raises a timeout. Every command
    is appended to :attr:`log`, which makes driver behaviour easy to assert on.

    ``fail_after`` makes the link fail after that many commands, to exercise
    error handling in calling code.
    """

    def __init__(self, handler: MessageHandler, fail_after: int | None = None) -> None:
        self._handler = handler
        self._buffer: deque[str] = deque()
        self._closed = False
        self._fail_after = fail_after
        self.log: list[str] = []

    def write(self, command: str) -> None:
        if self._closed:
            raise CommunicationError("transport is closed")
        if self._fail_after is not None and len(self.log) >= self._fail_after:
            raise CommunicationError("simulated link failure")
        self.log.append(command)
        reply = self._handler.handle(command)
        if reply is not None:
            self._buffer.append(reply)

    def read(self) -> str:
        if self._closed:
            raise CommunicationError("transport is closed")
        if not self._buffer:
            raise CommunicationError("timeout: no response in output buffer")
        return self._buffer.popleft()

    def query(self, command: str) -> str:
        self.write(command)
        return self.read()

    def close(self) -> None:
        self._closed = True
        self._buffer.clear()

    @property
    def closed(self) -> bool:
        return self._closed


class PyVisaTransport:
    """Transport backed by a PyVISA message-based resource.

    Requires the optional ``pyvisa`` dependency (``pip install qdlab[visa]``).
    The tests exercise it through ``pyvisa-sim``; it has not been validated
    against physical instruments.
    """

    def __init__(
        self,
        resource_name: str,
        backend: str = "",
        timeout_ms: int = 2000,
        read_termination: str = "\n",
        write_termination: str = "\n",
    ) -> None:
        try:
            import pyvisa
        except ImportError as exc:  # pragma: no cover - exercised only without pyvisa
            raise ImportError("PyVisaTransport needs pyvisa: pip install qdlab[visa]") from exc
        self._pyvisa = pyvisa
        self._rm = pyvisa.ResourceManager(backend)
        res: Any = self._rm.open_resource(resource_name)
        self._res = res
        self._res.timeout = timeout_ms
        self._res.read_termination = read_termination
        self._res.write_termination = write_termination

    def _wrap(self, fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except self._pyvisa.errors.VisaIOError as exc:
            raise CommunicationError(str(exc)) from exc

    def write(self, command: str) -> None:
        self._wrap(self._res.write, command)

    def read(self) -> str:
        return str(self._wrap(self._res.read)).strip()

    def query(self, command: str) -> str:
        return str(self._wrap(self._res.query, command)).strip()

    def close(self) -> None:
        self._res.close()
        self._rm.close()
