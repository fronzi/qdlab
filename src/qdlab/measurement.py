"""Measurement routines and the container that holds their results."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .drivers import Ammeter, GateDAC
from .errors import QdlabError, SweepAborted


@dataclass
class SweepResult:
    """One-dimensional sweep: setpoints, measured currents and metadata."""

    setpoints: np.ndarray
    currents: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    completed: bool = True

    def __post_init__(self) -> None:
        self.setpoints = np.asarray(self.setpoints, dtype=float)
        self.currents = np.asarray(self.currents, dtype=float)
        if self.setpoints.shape != self.currents.shape:
            raise ValueError("setpoints and currents must have the same shape")

    def __len__(self) -> int:
        return int(self.setpoints.size)

    def save(self, path: str | Path) -> Path:
        """Write to ``.npz``; metadata is stored as JSON so it stays human-readable."""
        path = Path(path).with_suffix(".npz")
        np.savez(
            path,
            setpoints=self.setpoints,
            currents=self.currents,
            metadata=np.array(json.dumps(self.metadata)),
            completed=np.array(self.completed),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> SweepResult:
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                setpoints=data["setpoints"],
                currents=data["currents"],
                metadata=json.loads(str(data["metadata"])),
                completed=bool(data["completed"]),
            )


def sweep_1d(
    dac: GateDAC,
    channel: int,
    setpoints: Sequence[float] | np.ndarray,
    meter: Ammeter,
    settle_time: float = 0.0,
    n_average: int = 1,
    sleep: Callable[[float], None] = time.sleep,
    extra_metadata: dict[str, Any] | None = None,
) -> SweepResult:
    """Step ``channel`` through ``setpoints`` and record the current at each point.

    All setpoints are validated against the DAC limits *before* the sweep
    starts, so an out-of-range point cannot be discovered half-way through.
    If acquisition fails or is interrupted, :class:`SweepAborted` is raised and
    its ``partial`` attribute holds the points already measured.
    """
    values = np.asarray(setpoints, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("setpoints must be a non-empty 1-D sequence")
    for v in values:
        dac._check_limits(channel, float(v))

    metadata: dict[str, Any] = {
        "qdlab_version": __version__,
        "started_utc": datetime.now(UTC).isoformat(),
        "channel": channel,
        "settle_time_s": settle_time,
        "n_average": n_average,
        "dac": dac.identify(),
        "meter": meter.identify(),
        **(extra_metadata or {}),
    }
    measured: list[float] = []

    def partial() -> SweepResult:
        n = len(measured)
        return SweepResult(values[:n], np.array(measured), dict(metadata), completed=False)

    try:
        for v in values:
            dac.set_voltage(channel, float(v))
            if settle_time:
                sleep(settle_time)
            measured.append(meter.read_current(n_average))
    except (QdlabError, KeyboardInterrupt) as exc:
        raise SweepAborted(f"sweep stopped after {len(measured)} points: {exc!r}", partial()) from exc

    metadata["finished_utc"] = datetime.now(UTC).isoformat()
    return SweepResult(values, np.array(measured), metadata, completed=True)
