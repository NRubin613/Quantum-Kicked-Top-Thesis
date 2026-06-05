"""Plotting helpers for kicked-top scripts."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def add_phase_plot(ax, A, phi_v, sz_v, title, cmap="viridis", density=True, show_colorbar=True):
    """Add a phase-space image in (phi, sz) coordinates."""
    if density:
        vmin = 0.0
        vmax = np.nanpercentile(A, 99.5)
    else:
        vmin, vmax = np.nanpercentile(A, [1, 99.5])

    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1e-12

    im = ax.imshow(
        A,
        origin="lower",
        aspect="auto",
        extent=[phi_v[0], phi_v[-1] + (phi_v[1] - phi_v[0]), sz_v[0], sz_v[-1]],
        cmap=cmap,
        norm=mcolors.Normalize(vmin=vmin, vmax=vmax),
    )
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel(r"$s_z$")
    ax.set_xticks([-np.pi, 0, np.pi])
    ax.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])

    if show_colorbar:
        plt.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
    return im
