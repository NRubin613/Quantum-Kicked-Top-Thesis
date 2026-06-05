# PT-symmetric kicked top scripts

This folder contains the cleaned Python scripts used to generate the main computational figures in the thesis.

## Files

- `pt_kicked_top.py`  
  Reusable core functions: Floquet matrix construction, Schur decomposition, SU(2) coherent states, Husimi sums, adjoint classical norm landscapes, hard support sets, Gaussian-smoothed classical densities, JSD/correlation diagnostics.

- `make_density_comparison.py`  
  Main script for exploring new parameter values. It outputs a single figure containing:
  1. the adjoint classical norm landscape,
  2. gain/stable/loss Schur-Husimi sums,
  3. gain/stable/loss classical densities.

- `generate_thesis_figures.py`  
  Regenerates the two main Chapter 4 comparison figures using the parameters chosen in the thesis.

- `plot_quasienergies.py`  
  Regenerates the complex quasienergy plot.

- `spectral_pairing_sweep.py`  
  Checks PT reciprocal eigenvalue pairing as `L` is varied.

- `chapter3_figures.py`, `husimi_HO_figure.py`, `husimi_sphere_figure.py`  
  Scripts for the earlier background/coherent-state figures.

## Basic usage

From the project root, run for example:

```bash
python3 scripts/make_density_comparison.py \
  --p 2 \
  --gamma 0.3 \
  --k 0.5 \
  --L 40 \
  --tf 11 \
  --ngrid 144 \
  --output outputs/mixed_density_comparison.png
```

This creates a figure with the classical density plots placed next to the corresponding Schur-Husimi sums and the adjoint classical norm landscape.

For the chaotic example used in the thesis:

```bash
python scripts/make_density_comparison.py \
  --p 2 \
  --gamma 0.5 \
  --k 7 \
  --L 40 \
  --tf 2 \
  --ngrid 144 \
  --output outputs/chaotic_density_comparison.png
```

## Changing parameters

The main parameters are:

- `--p`: free rotation strength
- `--gamma`: non-Hermitian gain/loss parameter
- `--k`: kicking strength
- `--L`: spin length, giving Hilbert-space dimension `2L + 1`
- `--tf`: final classical iteration time used for the norm landscape
- `--ngrid`: number of grid points in each direction for the equal-area `(phi, s_z)` grid
- `--sigma-factor`: Gaussian smoothing width factor used after hard support selection

The classical density construction uses the adjoint classical map: `p -> -p`, `k -> -k`, and `gamma` unchanged. The final density is the Gaussian-smoothed indicator of the hard support set selected by Schur-state counting.

## Regenerating thesis figures

```bash
python scripts/generate_thesis_figures.py
python scripts/plot_quasienergies.py
```

These write directly into the `figures/` directory.


## Testing the scripts

A quick smoke test for the thesis figure generator is:

```bash
python scripts/generate_thesis_figures.py --quick-test
```

This uses tiny `L` and grid values and writes temporary test figures into `figures/`.
For the actual thesis figures, run the same command without `--quick-test`.
