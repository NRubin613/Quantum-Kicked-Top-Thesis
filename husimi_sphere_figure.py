"""
Husimi Q-functions on S^2 for various spin-j states.
For each state: sphere plot (left) + flat (phi vs s_z) projection (right).

States shown (j=10):
  1. Spin coherent state at (theta=pi/2, phi=pi/4)
  2. |j, m=j/2> — ring at intermediate latitude
  3. |j, m=0>   — equatorial ring
  4. J_x eigenstate with m_x=8  — ring around the x-axis
  5. J_y eigenstate with m_y=8  — ring around the y-axis

Saves: Thesis_LaTeX_Template/figures/husimi_sphere_states.png
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401

# ── parameters ────────────────────────────────────────────────────────────────
j   = 10
ms  = np.arange(-j, j + 1, dtype=float)
N   = len(ms)   # 2j+1 = 21

# log sqrt-binomial: log sqrt(C(2j, j+m))
LB    = 0.5 * (gammaln(2*j + 1) - gammaln(j + ms + 1) - gammaln(j - ms + 1))
BINOM = np.exp(LB)

# ── state constructors ────────────────────────────────────────────────────────

def coherent_coeffs(theta0, phi0):
    """c_m = <j,m | theta0,phi0>  in the J_z eigenbasis."""
    cos_h = np.cos(theta0 / 2)
    sin_h = np.sin(theta0 / 2)
    jpm = (j + ms).astype(int)
    jmm = (j - ms).astype(int)
    log_amp = LB.copy()
    for i in range(N):
        if jpm[i] > 0:
            log_amp[i] += jpm[i] * np.log(max(cos_h, 1e-300))
        if jmm[i] > 0:
            log_amp[i] += jmm[i] * np.log(max(sin_h, 1e-300))
    c = np.zeros(N, dtype=complex)
    finite = np.isfinite(log_amp)
    c[finite] = np.exp(log_amp[finite]) * np.exp(-1j * ms[finite] * phi0)
    return c

def jz_eigenstate(m_target):
    """Delta function at m = m_target."""
    c = np.zeros(N, dtype=complex)
    c[int(m_target + j)] = 1.0
    return c

def _jx_matrix():
    Jx = np.zeros((N, N))
    for i in range(N - 1):
        v = 0.5 * np.sqrt((j - ms[i]) * (j + ms[i] + 1))
        Jx[i + 1, i] = v
        Jx[i, i + 1] = v
    return Jx

def _jy_matrix():
    Jy = np.zeros((N, N), dtype=complex)
    for i in range(N - 1):
        v = 0.5 * np.sqrt((j - ms[i]) * (j + ms[i] + 1))
        Jy[i + 1, i] = -1j * v
        Jy[i, i + 1] =  1j * v
    return Jy

def jx_eigenstate(target_eval_rank):
    """Eigenstate of J_x sorted by eigenvalue; rank 0 = smallest."""
    _, evecs = np.linalg.eigh(_jx_matrix())
    return evecs[:, target_eval_rank]

def jy_eigenstate(target_eval_rank):
    _, evecs = np.linalg.eigh(_jy_matrix())
    return evecs[:, target_eval_rank]

# ── Husimi kernel ─────────────────────────────────────────────────────────────

def husimi(c, Nsz=120, Nph=160):
    """
    Compute Q on a grid that is UNIFORM in sz = cos(theta) and phi.
    This ensures the flat (phi, sz) projection has no coordinate distortion:
    row i maps directly to sz[i].

    Returns phi (Nph,), sz (Nsz,), Q (Nsz, Nph).
    sz runs from +1 (north pole, row 0) to -1 (south pole, last row).
    """
    sz_arr = np.linspace(1, -1, Nsz)          # top → bottom
    theta  = np.arccos(np.clip(sz_arr, -1, 1))
    phi    = np.linspace(-np.pi, np.pi, Nph)
    THETA, PHI = np.meshgrid(theta, phi, indexing='ij')

    cos_h = np.cos(THETA / 2)
    sin_h = np.sin(THETA / 2)

    overlap = np.zeros((Nsz, Nph), dtype=complex)
    for i in range(N):
        jpm = int(j + ms[i])
        jmm = int(j - ms[i])
        cp  = cos_h ** jpm if jpm > 0 else np.ones_like(cos_h)
        sp  = sin_h ** jmm if jmm > 0 else np.ones_like(sin_h)
        overlap += c[i] * BINOM[i] * cp * sp * np.exp(1j * ms[i] * PHI)

    Q = (2*j + 1) / (4*np.pi) * np.abs(overlap)**2
    return phi, sz_arr, Q

# ── plotting helpers ──────────────────────────────────────────────────────────
CMAP = 'inferno'

def _norm(Q):
    lo, hi = Q.min(), Q.max()
    return (Q - lo) / (hi - lo + 1e-15)

def add_sphere(fig, pos, Q, sz_arr, phi, row_label):
    ax = fig.add_axes(pos, projection='3d')
    theta = np.arccos(np.clip(sz_arr, -1, 1))
    THETA, PHI = np.meshgrid(theta, phi, indexing='ij')
    X = np.sin(THETA) * np.cos(PHI)
    Y = np.sin(THETA) * np.sin(PHI)
    Z = np.cos(THETA)

    fcolors = plt.colormaps[CMAP](_norm(Q))
    # plot_surface facecolors: shape (rows-1, cols-1, 4)
    ax.plot_surface(X, Y, Z,
                    facecolors=fcolors[:-1, :-1, :],
                    rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)

    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(-1.1, 1.1)
    ax.set_box_aspect([1, 1, 1])
    ax.axis('off')
    ax.view_init(elev=35, azim=45)
    ax.text2D(-0.06, 0.5, row_label, transform=ax.transAxes,
              fontsize=14, va='center', rotation=90)
    return ax

def add_flat(fig, pos, _sz, phi, Q, title, hline=None):
    ax = fig.add_axes(pos)
    ax.imshow(Q, extent=[-np.pi, np.pi, -1, 1],
              origin='upper', aspect='auto',
              cmap=CMAP, interpolation='bilinear')
    if hline is not None:
        ax.axhline(hline, color='white', lw=0.8, ls='--', alpha=0.7)
    ax.set_xlabel(r'$\phi$', fontsize=13)
    ax.set_ylabel(r'$s_z$', fontsize=13)
    ax.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax.set_xticklabels([r'$-\pi$', r'$-\pi/2$', r'$0$',
                        r'$\pi/2$', r'$\pi$'], fontsize=12)
    ax.tick_params(labelsize=12)
    ax.set_title(title, fontsize=13, pad=5)
    return ax

# ── states ────────────────────────────────────────────────────────────────────
# (coefficients, short_label_for_sphere, title_for_flat)
# (coefficients, short_label, flat_title, hline_sz_or_None)
states = [
    (coherent_coeffs(np.pi/2, np.pi/4),
     'Coh.',
     r'Spin coherent state $|\theta=\pi/2,\,\phi=\pi/4\rangle$',
     None),

    (jz_eigenstate(j // 2),
     r'$|j,5\rangle$',
     r'$\hat{J}_z$ eigenstate $|j,m=5\rangle$  ($s_z=0.5$)',
     None),

    (jz_eigenstate(0),
     r'$|j,0\rangle$',
     r'$\hat{J}_z$ eigenstate $|j,m=0\rangle$ (equatorial ring)',
     None),

    (jx_eigenstate(N - 3),
     r'$J_x$, $m_x=8$',
     r'$\hat{J}_x$ eigenstate ($m_x=8$)',
     None),

    (jy_eigenstate(N - 3),
     r'$J_y$, $m_y=8$',
     r'$\hat{J}_y$ eigenstate ($m_y=8$)',
     None),
]

# ── build figure ──────────────────────────────────────────────────────────────
# Manual axis placement so 3D spheres fill their allocated space.
# Figure coordinates: (left, bottom, width, height), all in [0,1].
nrows = len(states)
fig = plt.figure(figsize=(14, 22))

# Layout constants
top    = 0.94   # top of first row
bottom = 0.02   # bottom of last row
row_h  = (top - bottom) / nrows        # height per row
gap    = 0.015                          # vertical gap between rows

sphere_l = 0.02;  sphere_w = 0.58      # sphere column: left edge & width
flat_l   = 0.63;  flat_w   = 0.35      # flat column:   left edge & width

for row, (c, short_label, flat_title, hline) in enumerate(states):
    phi, sz, Q = husimi(c, Nsz=120, Nph=160)
    row_bottom = top - (row + 1) * row_h + gap / 2
    sphere_pos = [sphere_l, row_bottom, sphere_w, row_h - gap]
    flat_pos   = [flat_l,   row_bottom + 0.01, flat_w, row_h - gap - 0.02]
    add_sphere(fig, sphere_pos, Q, sz, phi, short_label)
    add_flat(fig, flat_pos, sz, phi, Q, flat_title, hline=hline)

# Column headers
fig.text(sphere_l + sphere_w / 2, top + 0.01, 'Sphere',
         ha='center', fontsize=15, fontweight='bold')
fig.text(flat_l + flat_w / 2, top + 0.01, r'Flat projection  ($\phi$ vs $s_z$)',
         ha='center', fontsize=15, fontweight='bold')
fig.suptitle(r'Husimi $Q$-functions on $S^2$  ($j=10$)',
             fontsize=16, y=0.99)

outpath = 'Thesis_LaTeX_Template/figures/husimi_sphere_states.png'
fig.savefig(outpath, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f'Saved {outpath}')
