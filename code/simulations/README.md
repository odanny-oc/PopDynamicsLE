# Simulations

These notebooks and the standalone script run examples of lattice-field
dynamics. Most notebooks display results interactively; where applicable,
figures are saved to [`report/images/`](../../report/images/README.md).

## Files

- [`energy_scattering.ipynb`](energy_scattering.ipynb) - compares a Gaussian
  field evolving in a uniform-energy control lattice and in a lattice with a
  Gaussian onsite-energy defect. It animates the trajectories and examines
  field snapshots and site-averaged magnitude.
- [`fokker_planck_2d.ipynb`](fokker_planck_2d.ipynb) - implements a
  two-dimensional Fokker-Planck solver using Chang-Cooper spatial discretisation
  and implicit Euler time stepping, then animates a drifting, diffusing
  density.
- [`lattice_animation.ipynb`](lattice_animation.ipynb) - explores lattice
  population-field animations for different energy landscapes and evolution
  methods, including the field magnitude and total magnitude over time.
- [`lattice_perturbation.ipynb`](lattice_perturbation.ipynb) - evolves matched
  control and perturbed lattices that differ only at one onsite-energy
  defect; visualises both fields and their signed difference and tracks the
  response norm.
- [`van_loan_method.ipynb`](van_loan_method.ipynb) - demonstrates the exact
  linear Langevin propagator with Van Loan noise handling, using random and
  Gaussian initial fields and comparing field evolution with energy profiles
  and peak-location diagnostics.
- [`langevin_lattice.py`](langevin_lattice.py) - creates a random lattice
  configuration and defines an animation helper; when run, saves the
  animation as `hopping.mp4` using FFmpeg.

Run notebooks with their directory as the working directory. From the
repository root, use `make notebook DIR=code/simulations`; this preserves the
notebooks' relative output paths.

## Example outputs

The energy-regime sweep compares mean field magnitudes for multiple hopping
strengths and energy offsets:

<img src="../../report/images/parameter_sweep.svg" alt="Energy-regime sweep across hopping and energy offset" width="600">

The defect simulation compares the average field magnitude with and without
the onsite-energy defect:

<img src="../../report/images/defect_average_sites.svg" alt="Average field magnitude in the control and defect simulations" width="600">
