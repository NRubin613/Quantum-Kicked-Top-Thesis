#!/usr/bin/env python3
"""Create Schur-Husimi/classical-density comparison plots.

Example
-------
python scripts/make_density_comparison.py --p 2 --gamma 0.3 --k 0.5 --L 40 --tf 11 --output outputs/mixed.png

The script plots:
1. the adjoint classical norm landscape;
2. gain/stable/loss Schur-Husimi sums;
3. gain/stable/loss classical densities from hard support sets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pt_kicked_top import (
    KickedTopParams,
    adjoint_norm_landscape,
    build_floquet,
    classical_density,
    corr,
    coherent_state_matrix,
    equal_area_grid,
    jsd,
    schur_husimis,
    sector_fractions,
)
from plotting import add_phase_plot


def make_comparison(params: KickedTopParams, output: Path):
    """Generate the comparison figure and return a metrics dictionary."""
    phi_v, sz_v = equal_area_grid(params.ngrid)

    F = build_floquet(params.L, params.p, params.gamma, params.k, tau=params.tau)
    CS = coherent_state_matrix(params.L, phi_v, sz_v)
    H, sectors, _, _, _ = schur_husimis(F, CS, tau=params.tau, tol=params.tol)
    fractions = sector_fractions(sectors, F.shape[0])
    LM = adjoint_norm_landscape(
        params.p, params.gamma, params.k, params.L, phi_v, sz_v, params.tf, tau=params.tau
    )

    densities = {
        name: classical_density(
            LM, name, fractions, params.L, phi_v, sz_v, sigma_factor=params.sigma_factor
        )
        for name in ["gain", "stable", "loss"]
    }

    metrics = {
        name: {
            "n_states": int(len(sectors[name])),
            "jsd": jsd(H[name], densities[name]),
            "corr": corr(H[name], densities[name]),
        }
        for name in ["gain", "stable", "loss"]
    }

    fig = plt.figure(figsize=(11.5, 8.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1.0, 1.0])

    ax_norm = fig.add_subplot(gs[0, 1])
    add_phase_plot(
        ax_norm,
        LM,
        phi_v,
        sz_v,
        rf"Adjoint classical norm landscape, $t_f={params.tf}$",
        cmap="inferno",
        density=False,
    )

    for j, name in enumerate(["gain", "stable", "loss"]):
        ax = fig.add_subplot(gs[1, j])
        add_phase_plot(ax, H[name], phi_v, sz_v, f"Schur-Husimi {name}\n{metrics[name]['n_states']} states")

        ax = fig.add_subplot(gs[2, j])
        add_phase_plot(
            ax,
            densities[name],
            phi_v,
            sz_v,
            f"Classical density {name}\nJSD={metrics[name]['jsd']:.3f}, corr={metrics[name]['corr']:.2f}",
        )

    fig.suptitle(
        rf"$p={params.p}$, $\gamma={params.gamma}$, $k={params.k}$, $L={params.L}$, grid={params.ngrid}$\times${params.ngrid}",
        fontsize=13,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.3)
    parser.add_argument("--k", type=float, default=0.5)
    parser.add_argument("--L", type=int, default=40)
    parser.add_argument("--tf", type=int, default=11)
    parser.add_argument("--ngrid", type=int, default=144)
    parser.add_argument("--sigma-factor", type=float, default=0.35)
    parser.add_argument("--output", type=Path, default=Path("outputs/comparison.png"))
    return parser.parse_args()


def main():
    args = parse_args()
    params = KickedTopParams(
        p=args.p,
        gamma=args.gamma,
        k=args.k,
        L=args.L,
        tf=args.tf,
        ngrid=args.ngrid,
        sigma_factor=args.sigma_factor,
    )
    metrics = make_comparison(params, args.output)
    print(f"Saved {args.output}")
    for name, row in metrics.items():
        print(f"{name:>6}: n={row['n_states']:3d}, JSD={row['jsd']:.4f}, corr={row['corr']:.4f}")


if __name__ == "__main__":
    main()
