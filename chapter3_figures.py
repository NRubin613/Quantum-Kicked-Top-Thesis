"""
Chapter 3 figures for the PT-symmetric kicked top dissertation.

Generates:
  figures/ch3_classical_map.png      -- classical stroboscopic map (gamma=0), k=0.5 vs k=7
  figures/ch3_husimi_overlay.png     -- Floquet eigenstate Husimi overlaid on classical map
  figures/ch3_strange_attractor.png  -- strange attractor (gamma=0.5, k=7)

Run from the M4R directory:
    python3 chapter3_figures.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.special import gammaln

FIGDIR = "Thesis_LaTeX_Template/figures"

# ── helpers ───────────────────────────────────────────────────────────────────

def _norm(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


# ── Hermitian classical map (gamma=0, eps=0) ──────────────────────────────────

def hermitian_step(s, p, k, T=1.0):
    sx, sy, sz = _norm(s)
    a = p * T / 2.0
    c, si = np.cos(a), np.sin(a)
    sx1, sy1, sz1 = sx, c*sy - si*sz, si*sy + c*sz
    phi_k = 2.0 * k * sz1
    ck, sk = np.cos(phi_k), np.sin(phi_k)
    sx2, sy2, sz2 = ck*sx1 - sk*sy1, sk*sx1 + ck*sy1, sz1
    return np.array([sx2, c*sy2 - si*sz2, si*sy2 + c*sz2])


# ── Non-Hermitian classical map (eps=0) ───────────────────────────────────────

def nh_free_half(s, p, gamma, T=1.0):
    sx, sy, sz = s
    omega2 = p*p - gamma*gamma
    omega  = np.sqrt(max(omega2, 1e-16))
    c  = np.cos(omega * T / 2.0)
    si = np.sin(omega * T / 2.0)
    p2w2 = p*p       / (omega*omega)
    g2w2 = gamma*gamma / (omega*omega)
    pw   = p         / omega
    gw   = gamma     / omega
    pgw2 = p*gamma   / (omega*omega)
    Gamma = p2w2 - g2w2*c + pgw2*(1.0 - c)*sy + gw*si*sz
    sx_t = sx / Gamma
    sy_t = ((p2w2*c - g2w2)*sy - pw*si*sz + pgw2*(c - 1.0)) / Gamma
    sz_t = (pw*si*sy + c*sz + gw*si) / Gamma
    return _norm([sx_t, sy_t, sz_t])


def nh_step(s, p, gamma, k, T=1.0):
    s1 = nh_free_half(s, p, gamma, T)
    phi = 2.0 * k * s1[2]
    c, si = np.cos(phi), np.sin(phi)
    s2 = _norm([c*s1[0] - si*s1[1], si*s1[0] + c*s1[1], s1[2]])
    return nh_free_half(s2, p, gamma, T)


# ── Grid of initial conditions on S^2 ────────────────────────────────────────

def grid_s0(n_phi=20, n_sz=12, sz_max=0.97):
    phis = np.linspace(-np.pi, np.pi, n_phi, endpoint=False)
    szs  = np.linspace(-sz_max, sz_max, n_sz)
    s0s  = []
    for sz in szs:
        r = np.sqrt(max(1.0 - sz*sz, 0.0))
        for ph in phis:
            s0s.append(_norm([r*np.cos(ph), r*np.sin(ph), sz]))
    return s0s


def collect_scatter(s0s, step_fn, n_burn, n_keep):
    phis, szs = [], []
    for s0 in s0s:
        s = np.asarray(s0, float)
        for _ in range(n_burn):
            s = step_fn(s)
        for _ in range(n_keep):
            s = step_fn(s)
            phis.append(np.arctan2(s[1], s[0]))
            szs.append(s[2])
    return np.array(phis), np.array(szs)


# ── SU(2) and Floquet operator ────────────────────────────────────────────────

def su2_matrices(j):
    d  = int(2*j + 1)
    ms = np.arange(-j, j+1, dtype=float)
    Jz = np.diag(ms.astype(complex))
    Jp = np.zeros((d, d), dtype=complex)
    for i in range(d - 1):
        m = ms[i]
        Jp[i+1, i] = np.sqrt((j - m)*(j + m + 1))
    Jx = (Jp + Jp.conj().T) / 2.0
    return Jx, Jz


def floquet_op(j, p, k, T, Jx, Jz, gamma=0.0, eps=0.0):
    H0 = p*Jx + (eps + 1j*gamma)*Jz
    K  = (k / j) * (Jz @ Jz)
    Uh = expm(-1j * H0 * T / 2.0)
    Uk = expm(-1j * K)
    return Uh @ Uk @ Uh


# ── Vectorised Husimi Q-function (uniform s_z grid) ───────────────────────────

def _husimi_basis(j, Nsz, Nph):
    """Pre-compute the coherent-state basis tensor (d, Nsz, Nph)."""
    ms    = np.arange(-j, j+1, dtype=float)
    d     = len(ms)
    LB    = 0.5*(gammaln(2*j+1) - gammaln(j+ms+1) - gammaln(j-ms+1))
    BINOM = np.exp(LB)
    sz_arr = np.linspace(1.0, -1.0, Nsz)
    theta  = np.arccos(np.clip(sz_arr, -1, 1))
    phi    = np.linspace(-np.pi, np.pi, Nph)
    THETA, PHI = np.meshgrid(theta, phi, indexing='ij')
    cos_h = np.cos(THETA / 2.0)
    sin_h = np.sin(THETA / 2.0)
    basis = np.zeros((d, Nsz, Nph), dtype=complex)
    for i, m in enumerate(ms):
        jpm = int(j + m);  jmm = int(j - m)
        cp  = cos_h**jpm if jpm > 0 else np.ones_like(cos_h)
        sp  = sin_h**jmm if jmm > 0 else np.ones_like(sin_h)
        basis[i] = BINOM[i] * cp * sp * np.exp(1j * m * PHI)
    return phi, sz_arr, basis


def husimi_one(psi, basis, j):
    """Husimi Q for a single state psi given pre-computed basis."""
    Nsz, Nph = basis.shape[1], basis.shape[2]
    overlap = np.tensordot(psi, basis, axes=([0], [0]))   # (Nsz, Nph)
    return (2*j + 1) / (4*np.pi) * np.abs(overlap)**2


def find_ergodic_eigenstate(evecs, basis, j):
    """
    Return the index of the eigenstate with the flattest Husimi Q-function
    (minimum coefficient of variation), indicating quantum ergodicity.
    Uses a coarse basis to scan all eigenstates efficiently.
    """
    d = evecs.shape[0]
    basis_flat = basis.reshape(d, -1)            # (d, Nsz*Nph)
    overlaps   = evecs.T.conj() @ basis_flat     # (d, Nsz*Nph)
    Q_all      = (2*j + 1) / (4*np.pi) * np.abs(overlaps)**2
    mean_Q     = Q_all.mean(axis=1, keepdims=True)
    cv         = Q_all.std(axis=1) / (mean_Q.ravel() + 1e-15)
    return int(np.argmin(cv))


# ── Axis formatting ───────────────────────────────────────────────────────────

def fmt_phi_axis(ax):
    ax.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax.set_xticklabels([r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'])
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(-1, 1)
    ax.set_xlabel(r'$\phi$', fontsize=11)
    ax.set_ylabel(r'$s_z$', fontsize=11)


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 1 — classical stroboscopic map (gamma=0)
# ═══════════════════════════════════════════════════════════════════════════════

def make_fig1(p=2.0, T=1.0):
    print("Figure 1: classical stroboscopic map ...")
    s0s = grid_s0(n_phi=20, n_sz=12)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)

    params = [
        # k,   title,                 n_burn, n_keep,  s,     alpha
        (0.5, r'$k = 0.5$  (mixed regime)',  200,  600,  0.5, 0.5),
        (7.0, r'$k = 7$  (chaotic sea)',     500, 1500,  1.0, 0.25),
    ]

    for ax, (k, title, n_burn, n_keep, ms_, al) in zip(axes, params):
        fn = lambda s, _k=k: hermitian_step(s, p, _k, T)
        phis, szs = collect_scatter(s0s, fn, n_burn, n_keep)
        ax.scatter(phis, szs, s=ms_, c='#1f77b4', alpha=al,
                   rasterized=True, linewidths=0)
        fmt_phi_axis(ax)
        ax.set_title(title, fontsize=11)

    axes[1].set_ylabel('')
    fig.suptitle(
        r'Classical kicked top ($\gamma=0$, $p=2$, $\varepsilon=0$, $\tau=1$)',
        fontsize=11, y=1.01)
    plt.tight_layout()
    path = f"{FIGDIR}/ch3_classical_map.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 2 — ergodic Husimi eigenstate overlaid on classical map
# ═══════════════════════════════════════════════════════════════════════════════

def make_fig2(p=2.0, k=7.0, T=1.0, j=80):
    print(f"Figure 2: Husimi overlay (j={j}) ...")

    # --- quantum Floquet eigenstates ---
    Jx, Jz = su2_matrices(j)
    F = floquet_op(j, p, k, T, Jx, Jz, gamma=0.0)
    _, evecs = np.linalg.eig(F)
    evecs /= np.linalg.norm(evecs, axis=0)

    # --- scan all eigenstates on a coarse grid to find the most ergodic ---
    print("    scanning eigenstates for uniformity ...")
    _, _, basis_coarse = _husimi_basis(j, Nsz=30, Nph=60)
    idx = find_ergodic_eigenstate(evecs, basis_coarse, j)
    psi = evecs[:, idx]
    psi /= np.linalg.norm(psi)
    print(f"    selected eigenstate index {idx}")

    # --- fine Husimi for the selected state ---
    phi_arr, sz_arr, basis_fine = _husimi_basis(j, Nsz=150, Nph=300)
    Q = husimi_one(psi, basis_fine, j)

    # --- classical background scatter ---
    s0s = grid_s0(n_phi=20, n_sz=12)
    fn  = lambda s: hermitian_step(s, p, k, T)
    cl_phis, cl_szs = collect_scatter(s0s, fn, 500, 1500)

    fig, ax = plt.subplots(figsize=(7, 3.8))

    # 1. classical scatter (background, very light)
    ax.scatter(cl_phis, cl_szs, s=0.05, c='#888888', alpha=0.15,
               rasterized=True, linewidths=0)

    # 2. Husimi imshow (foreground, semi-transparent)
    ax.imshow(Q,
              extent=[-np.pi, np.pi, -1, 1],
              origin='upper', aspect='auto',
              cmap='inferno', alpha=0.85,
              interpolation='bilinear',
              vmin=0, vmax=np.percentile(Q, 99))

    fmt_phi_axis(ax)
    ax.set_title(
        rf'Ergodic Floquet eigenstate ($\gamma=0$, $k={k:.0f}$, $L={j}$): '
        r'Husimi $Q$-function on classical map',
        fontsize=10)

    path = f"{FIGDIR}/ch3_husimi_overlay.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Figure 3 — strange attractor (density-mapped)
# ═══════════════════════════════════════════════════════════════════════════════

def make_fig3(p=2.0, gamma=0.5, k=7.0, T=1.0):
    print(f"Figure 3: strange attractor (gamma={gamma}, k={k}) ...")
    rng = np.random.default_rng(0)

    n_ic, n_burn, n_keep = 8, 3000, 30000
    phis_all, szs_all = [], []
    for _ in range(n_ic):
        s = _norm(rng.standard_normal(3))
        for _ in range(n_burn):
            s = nh_step(s, p, gamma, k, T)
        for _ in range(n_keep):
            s = nh_step(s, p, gamma, k, T)
            phis_all.append(np.arctan2(s[1], s[0]))
            szs_all.append(s[2])

    phis_all = np.array(phis_all)
    szs_all  = np.array(szs_all)

    fig, ax = plt.subplots(figsize=(7, 3.8))

    # density-mapped: use 2D histogram rendered as imshow
    H, xedges, yedges = np.histogram2d(
        phis_all, szs_all,
        bins=[300, 150],
        range=[[-np.pi, np.pi], [-1, 1]]
    )
    # log-scale to bring out low-density filaments. Use a black background so
    # empty bins do not show through as white inside the plotting region.
    H = np.log1p(H).T   # transpose so rows = s_z, cols = phi

    cmap = matplotlib.colormaps['inferno'].copy()
    cmap.set_under('black')
    ax.set_facecolor('black')
    ax.imshow(H,
              extent=[-np.pi, np.pi, -1, 1],
              origin='lower', aspect='auto',
              cmap=cmap, vmin=0.01,
              interpolation='bilinear')

    fmt_phi_axis(ax)
    ax.set_title(
        rf'Strange attractor: PT-symmetric kicked top '
        rf'($\gamma={gamma}$, $k={k:.0f}$, $p={p}$)',
        fontsize=10)

    path = f"{FIGDIR}/ch3_strange_attractor.png"
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved {path}")


# ── run all ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Done.")
