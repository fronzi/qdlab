# Measurement model and scope

qdlab's simulated dot uses thermally broadened Coulomb peaks in linear response. It is a source of known ground truth for testing measurement and analysis, rather than a device solver.

- **Gate lever arm (α):** supplied independently. It converts a change in gate voltage to an energy shift. The examples set α = 0.1.
- **Charging energy:** inferred from the peak spacing and the supplied lever arm. In eV, it is α × peak spacing in volts.
- **Electron temperature:** inferred from each peak's fitted width, using the single-level thermal line shape in the demo.
- **Current:** conductance multiplied by a small source–drain bias. The model assumes weak coupling and a bias energy much smaller than the thermal energy.

The demo uses 500 mK and 10 µV. Its input charging energy is 2 meV, giving 20 mV peak spacing for the chosen lever arm. Gaussian readout noise decreases with the square root of integration time in power-line cycles (NPLC).

For scope and theory see [Beenakker, Phys. Rev. B 44, 1646 (1991)](https://doi.org/10.1103/PhysRevB.44.1646). This repository does not establish that these fits recover physical parameters on real hardware; an independent lever-arm calibration and the applicability of the line shape would need to be checked.
