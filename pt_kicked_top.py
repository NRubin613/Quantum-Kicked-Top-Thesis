"""
Core utilities for the PT-symmetric kicked top thesis figures.

The functions here are deliberately small and reusable.  The main workflow is:

1. Build the quantum Floquet operator.
2. Compute the ordered Schur decomposition.
3. Compute summed Schur-Husimi densities for gain/stable/loss sectors.
4. Compute the adjoint classical norm landscape.
5. Threshold the landscape by Schur-sector counts and Gaussian-smooth the
   resulting support indicators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
from scipy.linalg import expm, schur
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import jensenshannon
from scipy.special import gammaln


TAU_DEFAULT = 1.0
TOL_DEFAULT = 1e-5


@dataclass(frozen=True)
class KickedTopParams:
    """Numerical parameters for one kicked-top run."""

    p: float = 2.0
    gamma: float = 0.3
    k: float = 0.5
    L: int = 40
    tau: float = TAU_DEFAULT
    tf: int = 11
    ngrid: int = 144
    sigma_factor: float = 0.35
    tol: float = TOL_DEFAULT


def angular_momentum_matrices(L: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return spin-L angular momentum matrices Lx, Ly, Lz in the Lz basis."""
    m = np.arange(-L, L + 1, dtype=float)
    d = len(m)

    Lz = np.diag(m)
    Lp = np.zeros((d, d), dtype=complex)
    for j, mj in enumerate(m[:-1]):
        coeff = np.sqrt(L * (L + 1) - mj * (mj + 1))
        Lp[j + 1, j] = coeff

    Lm = Lp.conj().T
    Lx = 0.5 * (Lp + Lm)
    Ly = (Lp - Lm) / (2j)
    return Lx, Ly, Lz


def build_floquet(L: int, p: float, gamma: float, k: float, tau: float = TAU_DEFAULT) -> np.ndarray:
    """Build the PT-symmetric kicked-top Floquet matrix used in the thesis."""
    Lx, _, Lz = angular_momentum_matrices(L)
    H_free = p * Lx + 1j * gamma * Lz
    U_half = expm(-1j * H_free * tau / 2.0)
    U_kick = expm(-1j * (k / L) * (Lz @ Lz))
    return U_half @ U_kick @ U_half


def ordered_schur(F: np.ndarray, tau: float = TAU_DEFAULT) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Schur vectors ordered by decreasing beta=log(|lambda|)/tau.

    Important: Schur vectors cannot be reordered by simply permuting the
    columns of Q after an ordinary Schur decomposition.  That would generally
    destroy the triangular Schur relation.  This routine uses the same
    iterative Schur reordering strategy as the thesis figures.
    """
    T_cur, Q_cur = schur(F, output="complex")
    dim = F.shape[0]

    for i in range(dim - 1):
        cur_abs = np.abs(np.diag(T_cur)[i:])
        if len(cur_abs) < 2:
            break

        target = np.max(cur_abs)
        thresh = target * (1.0 - 1e-9)

        T_sub = T_cur[i:, i:].copy()
        T_new, Q_new, _ = schur(
            T_sub,
            output="complex",
            sort=lambda ev, t=thresh: abs(ev) >= t,
        )

        T_cur[i:, i:] = T_new
        Q_cur[:, i:] = Q_cur[:, i:] @ Q_new

    eigvals = np.diag(T_cur)
    beta = np.log(np.abs(eigvals) + 1e-300) / tau
    return Q_cur, beta, eigvals



def spin_coherent(L: int, phi: float, sz: float) -> np.ndarray:
    """Spin coherent state |theta,phi> in the Lz basis, with sz=cos(theta).

    This convention matches the thesis figures and the original working
    scripts: the azimuthal phase is exp(-i m phi), where m is the Lz quantum
    number.  Changing this phase convention reflects/shifts the Husimi plots
    even though the classical densities are unchanged.
    """
    sz = float(np.clip(sz, -1.0, 1.0))
    theta = np.arccos(sz)
    m = np.arange(-L, L + 1, dtype=float)
    Lm = (L + m).astype(int)

    log_binom = 0.5 * (
        gammaln(2 * L + 1) - gammaln(Lm + 1) - gammaln(2 * L - Lm + 1)
    )

    ct = np.cos(theta / 2.0)
    st = np.sin(theta / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ct = np.where(Lm == 0, 0.0, Lm * np.log(np.maximum(ct, 1e-300)))
        log_st = np.where(
            2 * L - Lm == 0,
            0.0,
            (2 * L - Lm) * np.log(np.maximum(st, 1e-300)),
        )

    log_amp = log_binom + log_ct + log_st
    amp = np.exp(log_amp - log_amp.max())
    v = amp * np.exp(-1j * m * phi)

    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v


def coherent_state_matrix(L: int, phi_v: np.ndarray, sz_v: np.ndarray) -> np.ndarray:
    """Return CS[i,j,:] = coherent state on an equal-area (phi,sz) grid.

    The thesis uses the Poincare convention phi=atan2(s_y,s_x).  With the
    `spin_coherent` phase convention above, this corresponds to evaluating the
    coherent ket at -phi.  This minus sign is important: without it the Husimi
    plots are reflected relative to the thesis figures.
    """
    out = np.empty((len(sz_v), len(phi_v), 2 * L + 1), dtype=complex)
    for i, sz in enumerate(sz_v):
        for j, phi in enumerate(phi_v):
            out[i, j, :] = spin_coherent(L, -phi, sz)
    return out


def husimi_sum(states: Iterable[np.ndarray], CS: np.ndarray) -> np.ndarray:
    """Sum Husimi functions |<CS|psi>|^2 over a list of states."""
    states = list(states)
    if not states:
        return np.zeros(CS.shape[:2], dtype=float)

    H = np.zeros(CS.shape[:2], dtype=float)
    for psi in states:
        psi = psi / np.linalg.norm(psi)
        overlap = np.tensordot(np.conj(CS), psi, axes=([2], [0]))
        H += np.abs(overlap) ** 2
    return H


def schur_husimis(F: np.ndarray, CS: np.ndarray, tau: float = TAU_DEFAULT, tol: float = TOL_DEFAULT):
    """Return summed gain/stable/loss Schur-Husimi arrays and index sets."""
    Q, beta, eigvals = ordered_schur(F, tau=tau)
    sectors = {
        "gain": np.where(beta > tol)[0],
        "stable": np.where(np.abs(beta) <= tol)[0],
        "loss": np.where(beta < -tol)[0],
    }
    H = {
        name: husimi_sum([Q[:, i] for i in idx], CS)
        for name, idx in sectors.items()
    }
    return H, sectors, Q, beta, eigvals


def initial_grid(phi_v: np.ndarray, sz_v: np.ndarray):
    """Initial classical points on the sphere from equal-area coordinates."""
    Phi, Sz = np.meshgrid(phi_v, sz_v)
    r = np.sqrt(np.clip(1.0 - Sz * Sz, 0.0, 1.0))
    return r * np.cos(Phi), r * np.sin(Phi), Sz.copy()


def _free_half_log(sx, sy, sz, logN, p_eff: float, gamma: float, L: int, tau: float):
    """One non-Hermitian free half-step for the projective classical variables."""
    M = np.array(
        [[0.0, 0.0, gamma],
         [0.0, 0.0, -p_eff],
         [gamma, p_eff, 0.0]],
        dtype=float,
    )
    E = expm(M * tau / 2.0)
    V = np.stack([np.ones_like(sx), sy, sz], axis=0).reshape(3, -1)
    Vn = E @ V

    Gamma = Vn[0].reshape(sx.shape)
    Y = Vn[1].reshape(sx.shape)
    Z = Vn[2].reshape(sx.shape)

    Gamma = np.where(np.abs(Gamma) < 1e-300, 1e-300, Gamma)
    return sx / Gamma, Y / Gamma, Z / Gamma, logN + 2.0 * L * np.log(np.abs(Gamma))


def _kick(sx, sy, sz, k_eff: float):
    """Classical kicked-top torsion around the z-axis."""
    a = 2.0 * k_eff * sz
    c = np.cos(a)
    s = np.sin(a)
    return c * sx - s * sy, s * sx + c * sy, sz


def adjoint_norm_landscape(
    p: float,
    gamma: float,
    k: float,
    L: int,
    phi_v: np.ndarray,
    sz_v: np.ndarray,
    tf: int,
    tau: float = TAU_DEFAULT,
    reflect_phi: bool = True,
) -> np.ndarray:
    """Return log N after tf iterations of the adjoint classical map.

    The adjoint prescription used in the thesis is p -> -p, k -> -k and
    gamma unchanged.  `reflect_phi=True` puts the output in the same plotting
    convention as the ket-Husimi grids.
    """
    sx, sy, sz = initial_grid(phi_v, sz_v)
    logN = np.zeros_like(sz)

    p_eff = -p
    k_eff = -k

    for _ in range(tf):
        sx, sy, sz, logN = _free_half_log(sx, sy, sz, logN, p_eff, gamma, L, tau)
        sx, sy, sz = _kick(sx, sy, sz, k_eff)
        sx, sy, sz, logN = _free_half_log(sx, sy, sz, logN, p_eff, gamma, L, tau)

        # Suppress roundoff drift from the unit sphere.
        r = np.sqrt(sx * sx + sy * sy + sz * sz)
        r = np.where(r <= 1e-300, 1.0, r)
        sx, sy, sz = sx / r, sy / r, sz / r

    return logN[:, ::-1] if reflect_phi else logN


def spherical_gaussian_smooth(w: np.ndarray, L: int, phi_v: np.ndarray, sz_v: np.ndarray, sigma_factor: float = 0.35):
    """Gaussian blur on the equal-area cylinder, periodic in phi."""
    dphi = float(phi_v[1] - phi_v[0])
    dsz = float(sz_v[1] - sz_v[0])
    sigma = sigma_factor / np.sqrt(L)

    sigma_phi = sigma / dphi
    sigma_sz = sigma / dsz

    # Periodic in phi, reflective at the polar boundaries.
    return gaussian_filter(w, sigma=(sigma_sz, sigma_phi), mode=("reflect", "wrap"))


def support_mask(LM: np.ndarray, sector: str, fractions: Dict[str, float]) -> np.ndarray:
    """Hard gain/stable/loss support by equal-area state counting."""
    fg = fractions["gain"]
    fl = fractions["loss"]

    if sector == "gain":
        hi = np.percentile(LM, 100.0 * (1.0 - fg))
        return (LM >= hi).astype(float)

    if sector == "loss":
        lo = np.percentile(LM, 100.0 * fl)
        return (LM <= lo).astype(float)

    if sector == "stable":
        lo = np.percentile(LM, 100.0 * fl)
        hi = np.percentile(LM, 100.0 * (1.0 - fg))
        return ((LM >= lo) & (LM <= hi)).astype(float)

    raise ValueError(f"Unknown sector: {sector}")


def classical_density(LM: np.ndarray, sector: str, fractions: Dict[str, float], L: int, phi_v: np.ndarray, sz_v: np.ndarray, sigma_factor: float = 0.35):
    """Gaussian-smoothed, normalised hard support density."""
    mask = support_mask(LM, sector, fractions)
    D = spherical_gaussian_smooth(mask, L, phi_v, sz_v, sigma_factor=sigma_factor)
    dA = (phi_v[1] - phi_v[0]) * (sz_v[1] - sz_v[0])
    integral = D.sum() * dA
    return D / integral if integral > 0 else D


def jsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Jensen-Shannon divergence between two nonnegative arrays."""
    p = np.maximum(np.asarray(P, dtype=float), 0.0)
    q = np.maximum(np.asarray(Q, dtype=float), 0.0)
    if p.sum() <= 0 or q.sum() <= 0:
        return float("nan")
    p = (p / p.sum()).ravel()
    q = (q / q.sum()).ravel()
    return float(jensenshannon(p, q, base=2.0) ** 2)


def corr(P: np.ndarray, Q: np.ndarray) -> float:
    """Pearson correlation between two arrays."""
    p = np.asarray(P, dtype=float).ravel()
    q = np.asarray(Q, dtype=float).ravel()
    if p.std() == 0 or q.std() == 0:
        return float("nan")
    return float(np.mean((p - p.mean()) * (q - q.mean())) / (p.std() * q.std()))


def sector_fractions(sectors: Dict[str, np.ndarray], dim: int) -> Dict[str, float]:
    """Fractions of Hilbert space in gain/stable/loss sectors."""
    return {name: len(idx) / dim for name, idx in sectors.items()}


def equal_area_grid(ngrid: int):
    """Return phi and sz vectors for an equal-area grid on the sphere."""
    phi_v = np.linspace(-np.pi, np.pi, ngrid, endpoint=False)
    # Avoid exactly hitting the poles, where phi is degenerate.
    sz_v = np.linspace(-0.97, 0.97, ngrid)
    return phi_v, sz_v
