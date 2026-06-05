"""
Generate Husimi Q-function plots for HO Fock states, coherent states,
and a position eigenstate.
Saves: Thesis_LaTeX_Template/figures/husimi_HO_states.png
"""

import numpy as np
import matplotlib.pyplot as plt

# ── helpers ──────────────────────────────────────────────────────────────────

def log_factorial(N):
    lf = np.zeros(N)
    for n in range(1, N):
        lf[n] = lf[n-1] + np.log(n)
    return lf

def coeffs_fock(k, N=70):
    c = np.zeros(N, dtype=complex)
    if k < N:
        c[k] = 1.0
    return c

def coeffs_coherent(alpha, N=70):
    """c_n = e^{-|alpha|^2/2} alpha^n / sqrt(n!)"""
    lf = log_factorial(N)
    ns = np.arange(N)
    if abs(alpha) < 1e-15:
        c = np.zeros(N, dtype=complex)
        c[0] = 1.0
        return c
    c = np.exp(-abs(alpha)**2 / 2 + ns * np.log(alpha) - 0.5 * lf)
    return c

def husimi_fock(c, q_arr, p_arr):
    """
    Q(q,p) = (1/pi) |<alpha|psi>|^2,  alpha = (q + ip)/sqrt(2).
    Uses the iterative formula <alpha|n> = e^{-|a|^2/2} (a*)^n / sqrt(n!).
    """
    N = len(c)
    lf = log_factorial(N)
    sqrt_fact = np.sqrt(np.exp(lf))

    QQ, PP = np.meshgrid(q_arr, p_arr)
    a = (QQ + 1j * PP) / np.sqrt(2)
    a_conj = np.conj(a)
    exp_prefactor = np.exp(-np.abs(a)**2 / 2)

    a_conj_pow = np.ones_like(a)
    overlap = exp_prefactor * c[0] + 0j
    for n in range(1, N):
        a_conj_pow = a_conj_pow * a_conj
        overlap += exp_prefactor * a_conj_pow / sqrt_fact[n] * c[n]

    return np.abs(overlap)**2 / np.pi

def husimi_position_exact(x0, sigma, q_arr, p_arr):
    """
    Exact Husimi Q for the squeezed Gaussian psi(x) ~ exp(-(x-x0)^2/(4*sigma^2)).
    Derived analytically:
        Q(q,p) proportional to exp(-(q-x0)^2 / (2*sigma^2+1))
                             * exp(-2*sigma^2 * p^2 / (2*sigma^2+1))
    For sigma -> 0 this is a vertical stripe: Gaussian in q, uniform in p.
    """
    s2 = sigma**2
    denom = 2 * s2 + 1
    QQ, PP = np.meshgrid(q_arr, p_arr)
    Q = np.exp(-(QQ - x0)**2 / denom) * np.exp(-2 * s2 * PP**2 / denom)
    return Q   # unnormalised; shape is what matters

# ── panel definitions ─────────────────────────────────────────────────────────
# Each entry: (compute_fn, args, title, q_lo, q_hi, p_lo, p_hi)

Ng = 220
LIM = 5.5       # standard axis half-range
P_POS = 18.0    # half p-range for position eigenstate panel

panels = [
    (husimi_fock,           (coeffs_fock(0),),        r'Fock state $|n=0\rangle$',
     -LIM, LIM, -LIM, LIM),
    (husimi_fock,           (coeffs_fock(2),),        r'Fock state $|n=2\rangle$',
     -LIM, LIM, -LIM, LIM),
    (husimi_fock,           (coeffs_fock(5),),        r'Fock state $|n=5\rangle$',
     -LIM, LIM, -LIM, LIM),
    (husimi_fock,           (coeffs_coherent(2.0),),  r'Coherent state $|\alpha=2\rangle$',
     -LIM, LIM, -LIM, LIM),
    (husimi_fock,           (coeffs_coherent(1+1.5j),), r'Coherent state $|\alpha=1+1.5i\rangle$',
     -LIM, LIM, -LIM, LIM),
    # Position eigenstate: sigma=0.01 so p-variation is negligible within ±P_POS
    (husimi_position_exact, (2.0, 0.01),
     r'Position eigenstate $|x_0=2\rangle$',
     -LIM, LIM, -P_POS, P_POS),
]

# ── figure ────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.6),
                         gridspec_kw=dict(hspace=0.46, wspace=0.36))
axes = axes.ravel()

for ax, (fn, args, title, ql, qh, pl, ph) in zip(axes, panels):
    q_arr = np.linspace(ql, qh, Ng)
    p_arr = np.linspace(pl, ph, Ng)
    Q = fn(*args, q_arr, p_arr)
    vmax = np.percentile(Q, 99.8)
    ext = [ql, qh, pl, ph]
    aspect = (qh - ql) / (ph - pl)   # keep correct physical aspect
    im = ax.imshow(Q, extent=ext, origin='lower', aspect=aspect,
                   cmap='inferno', vmin=0, vmax=vmax, interpolation='bilinear')
    cb = plt.colorbar(im, ax=ax, shrink=0.87, pad=0.02)
    cb.ax.tick_params(labelsize=7)
    cb.set_label(r'$Q(\alpha)$', fontsize=7)
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel(r'$q$', fontsize=9)
    ax.set_ylabel(r'$p$', fontsize=9)
    ax.tick_params(labelsize=7)

fig.suptitle(r'Husimi $Q$-functions: Fock states, coherent states, and a position eigenstate',
             fontsize=10)

outpath = 'Thesis_LaTeX_Template/figures/husimi_HO_states.png'
fig.savefig(outpath, dpi=160, bbox_inches='tight')
plt.close(fig)
print(f'Saved {outpath}')
