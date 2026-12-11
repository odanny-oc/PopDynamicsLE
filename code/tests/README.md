# Numerical tests and experiments

The files here are exploratory numerical checks and parameter studies rather
than a single automated test suite. Most notebooks build on the
`kftpopdynamics` lattice class and display plots or animations.

## Files

- [`frequency_eigenvalue_tests.ipynb`](frequency_eigenvalue_tests.ipynb) —
  experiments with tracking the field maximum, measuring per-site spectra,
  and relating Gaussian initial-condition width to the lattice's excited
  eigenmodes and frequencies.
- [`hopping_matrix.py`](hopping_matrix.py) — sets up a lattice with uniform
  energy and nonzero hopping, then writes an MP4 animation of its evolution.
- [`offset_matrix.py`](offset_matrix.py) — sets up a lattice with alternating
  onsite-energy offsets and zero hopping, then writes an MP4 animation.
- [`parameter_animation_test.ipynb`](parameter_animation_test.ipynb) —
  explores hopping-dominated and energy-dominated regimes, including an
  ordered energy pattern and a sweep over hopping and energy contrast.
- [`time_step.ipynb`](time_step.ipynb) — compares lattice evolution and
  maximum-location statistics at several integration time steps.
- [`track_max.ipynb`](track_max.ipynb) — demonstrates tracking which lattice
  site holds the largest field magnitude and maps the fraction of time spent
  at each maximum site.
- [`van_loan_test.py`](van_loan_test.py) — samples repeated one-step noisy
  evolutions and compares the empirical state covariance with the exact Van
  Loan covariance; it saves the comparison figure to
  `report/images/van_loan_covariance.svg`.

Run notebooks from this directory so relative paths resolve as intended:
`make notebook DIR=code/tests` from the repository root. The two animation
scripts require FFmpeg to export MP4 files.

## Example outputs

The parameter sweep visualises the mean magnitude in different combinations
of hopping and structured onsite energy:

<img src="../../report/images/parameter_sweep.svg" alt="Mean lattice-field magnitude for a hopping and energy parameter sweep" width="600">

The covariance validation compares sampled and exact noise covariance:

<img src="../../report/images/van_loan_covariance.svg" alt="Sampled versus exact Van Loan covariance" width="600">
