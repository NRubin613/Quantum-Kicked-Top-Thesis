#!/usr/bin/env python3
"""Plot complex quasienergies for the two thesis regimes."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pt_kicked_top import build_floquet


FIGDIR = Path(__file__).resolve().parents[1] / "figures"
TOL = 1e-5


def quasienergies(evals, tau=1.0):
    return 1j * np.log(evals) / tau


def main():
    regimes = [
        ("Mixed", 2.0, 0.3, 0.5, 40),
        ("Chaotic", 2.0, 0.5, 7.0, 40),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"wspace": 0.28})
    for ax, (name, p, gamma, k, L) in zip(axes, regimes):
        F = build_floquet(L, p, gamma, k)
        eps = quasienergies(np.linalg.eigvals(F))
        beta = eps.imag

        masks = {
            "gain": beta > TOL,
            "stable": np.abs(beta) <= TOL,
            "loss": beta < -TOL,
        }

        for label in ["gain", "stable", "loss"]:
            m = masks[label]
            ax.scatter(eps[m].real, eps[m].imag, s=24, alpha=0.88, label=f"{label} ({m.sum()})")

        ax.axhline(0, linewidth=0.8, alpha=0.65)
        ax.set_xlabel(r"$\operatorname{Re}\varepsilon_n$")
        ax.set_ylabel(r"$\operatorname{Im}\varepsilon_n$")
        ax.set_title(name)
        ax.legend(fontsize=8)

    fig.suptitle(r"Complex quasienergies $\varepsilon_n=i\log(\lambda_n)$", fontsize=13)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    out = FIGDIR / "fig_quasienergy_plane.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
