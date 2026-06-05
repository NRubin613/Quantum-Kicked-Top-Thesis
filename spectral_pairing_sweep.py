#!/usr/bin/env python3
"""Check PT reciprocal-pairing of Floquet eigenvalues over an L sweep."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pt_kicked_top import build_floquet


def reciprocal_errors(evals):
    target = 1.0 / np.conj(evals)
    cost = np.abs(evals[None, :] - target[:, None]) / (1.0 + np.abs(target[:, None]))
    rows, cols = linear_sum_assignment(cost)
    return cost[rows, cols]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--k", type=float, default=7.0)
    parser.add_argument("--L-values", type=int, nargs="+", default=[20, 40, 60, 80])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/spectral_sweep"))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for L in args.L_values:
        F = build_floquet(L, args.p, args.gamma, args.k)
        evals = np.linalg.eigvals(F)
        beta = np.log(np.abs(evals) + 1e-300)
        errs = reciprocal_errors(evals)
        rows.append(
            {
                "L": L,
                "dimension": 2 * L + 1,
                "gain": int((beta > 1e-5).sum()),
                "stable": int((np.abs(beta) <= 1e-5).sum()),
                "loss": int((beta < -1e-5).sum()),
                "gain_loss_imbalance": int((beta > 1e-5).sum() - (beta < -1e-5).sum()),
                "pair_error_p95": float(np.percentile(errs, 95)),
                "pair_error_max": float(errs.max()),
                "condition_number": float(np.linalg.cond(F)),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = args.output_dir / "spectral_pairing_sweep.csv"
    df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(df["L"], df["pair_error_p95"], marker="o", label="95th percentile")
    ax.plot(df["L"], df["pair_error_max"], marker="o", label="maximum")
    ax.set_yscale("log")
    ax.set_xlabel("L")
    ax.set_ylabel("Reciprocal-pairing error")
    ax.set_title("PT reciprocal-pairing sanity check")
    ax.legend()
    fig.tight_layout()
    fig_path = args.output_dir / "spectral_pairing_sweep.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    print(df.to_string(index=False))
    print(f"Saved {csv_path}")
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
