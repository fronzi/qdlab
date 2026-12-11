# qdlab

Instrument drivers for quantum-dot characterisation, with a simulated lab so
that drivers, measurement routines and analysis can be tested without
hardware.

![Simulated Coulomb-peak sweep](docs/coulomb_sweep.png)

## Why

Measurement code usually only runs where the hardware is, so its bugs show up
during cooldowns. `qdlab` separates the three layers that are normally
tangled together:

| Layer | Module | Hardware-specific? |
|---|---|---|
| Transport (bytes in, bytes out) | `qdlab.transport` | yes: `SimulatedTransport` or `PyVisaTransport` |
| Drivers (typed, safe instrument API) | `qdlab.drivers` | no |
| Measurement and analysis | `qdlab.measurement`, `qdlab.analysis` | no |

Drivers depend only on a four-method `Transport` protocol. The same
`GateDAC` code runs against the in-process simulator in unit tests, against
PyVISA + `pyvisa-sim` in integration tests, and against a real instrument by
changing one constructor.

## What is in it

- **`GateDAC`**: multi-channel voltage source with per-channel software
  limits that are checked *before* anything is sent, ramping in steps no
  larger than `max_step`, an injectable `sleep` for deterministic tests, and
  SCPI error-queue checking after every set.
- **`Ammeter`**: integrating current meter with validated NPLC and averaging.
- **`Instrument`** base class: `*IDN?` parsing, a bounded drain of `SYST:ERR?`,
  typed numeric queries, context-manager cleanup.
- **`sweep_1d`**: validates every setpoint up front, records instrument
  identities and timing in metadata, and on failure raises `SweepAborted`
  carrying the partial data instead of losing it. Results round-trip
  through `.npz` with JSON metadata.
- **Simulator**: SCPI-style DAC and ammeter (long and short mnemonics,
  standard error codes -113, -120, -222, -224) wired to a Coulomb-blockade
  dot model.
- **Analysis**: fits each Coulomb peak and extracts peak spacing, charging
  energy and electron temperature.

## Physics of the simulated device

Linear-response conductance of a weakly coupled dot,
`hΓ ≪ k_BT ≪ E_C` (Beenakker, *Phys. Rev. B* **44**, 1646 (1991)):

```
G(V_g) = G_max Σ_N cosh⁻²( α e (V_g − V_N) / (w k_B T) ),   V_N = V_0 + N E_C / (α e)
```

with lever arm `α`, `w = 2` when one level dominates (`k_BT ≪ ΔE`) and
`w = 2.5` in the classical limit (`ΔE ≪ k_BT`). The current is `I = G V_sd`,
valid only for `e|V_sd| ≪ k_BT`; noise is Gaussian and scales as `1/√NPLC`.
The model is deliberately minimal: its role is to provide data whose ground
truth is known exactly, so the analysis tests can check that parameters are
*recovered*, not merely that code runs.

## Quick start

```bash
pip install -e ".[dev]"
pytest                               # 69 tests
python examples/coulomb_sweep.py     # sweep the simulated dot and fit it
```

```python
import numpy as np
from qdlab import Ammeter, GateDAC, SimulatedLab, sweep_1d

lab = SimulatedLab()
dac = GateDAC(lab.dac_transport(), limits={1: (-0.2, 0.2), 2: (-1e-4, 1e-4)})
meter = Ammeter(lab.ammeter_transport())

dac.set_voltage(2, 1e-5)                                  # source-drain bias
result = sweep_1d(dac, 1, np.linspace(-0.05, 0.05, 1001), meter)
```

On hardware, replace `lab.dac_transport()` with, for example,
`PyVisaTransport("GPIB0::12::INSTR")`.

## Testing strategy

- **Unit tests** for each layer, including the failure paths: limit
  violations send nothing, link failures mid-sweep keep partial data,
  malformed replies raise `CommunicationError`, the error queue is drained.
- **Physics tests** compare the device model with closed-form results
  (peak spacing, FWHM, periodicity, `1/√NPLC` noise scaling).
- **End-to-end recovery tests** sweep the simulated dot and check that the
  analysis returns the charging energy and temperature that were put in,
  with and without noise, across several random seeds.
- **Integration tests** run `GateDAC` through the real PyVISA stack using
  `pyvisa-sim` (`tests/data/sim_dac.yaml`).
- CI runs `ruff`, `mypy --strict` and `pytest` with coverage on Python
  3.11 to 3.13. Line coverage is about 95%.

## Limitations

- Only a single dot in linear response. There are no Coulomb diamonds (finite
  bias), double dots or charge sensing yet; these would be the next models to
  add.
- `PyVisaTransport` is tested through `pyvisa-sim` only. It has not been run
  against physical instruments.
- The command set is a small SCPI subset invented for the simulator. A real
  instrument needs its own driver subclass built on the same `Instrument`
  base.

## License

MIT
