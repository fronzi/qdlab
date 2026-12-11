"""Exception hierarchy for qdlab.

Every error raised by a driver derives from :class:`QdlabError`, so calling code
can catch one base class at the top of a measurement script.
"""

from __future__ import annotations


class QdlabError(Exception):
    """Base class for all qdlab errors."""


class CommunicationError(QdlabError):
    """The transport failed: timeout, closed connection or malformed reply."""


class InstrumentError(QdlabError):
    """The instrument reported one or more entries in its SCPI error queue."""

    def __init__(self, instrument: str, errors: list[tuple[int, str]]) -> None:
        self.instrument = instrument
        self.errors = errors
        detail = "; ".join(f"{code}: {msg}" for code, msg in errors)
        super().__init__(f"{instrument} reported error(s): {detail}")


class LimitError(QdlabError, ValueError):
    """A requested setpoint lies outside the configured software limits.

    Raised *before* any command is sent, so the instrument state is unchanged.
    """


class SweepAborted(QdlabError):
    """A sweep stopped early. ``partial`` holds the points acquired so far."""

    def __init__(self, message: str, partial: object) -> None:
        super().__init__(message)
        self.partial = partial
