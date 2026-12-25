# -*- coding: utf-8 -*-
"""Common kernel for the spectral-stability benchmark.

Self-contained (numpy only).  Provides the generators of the Krein collision
subspace, the Cayley projection onto Sp(4), the Sp(4) Gauss--Newton group fit,
full 4x4 eigenvalue stability flags, and the reusable `evaluate_stability`
interface.

Conventions:  J2 = [[0,1],[-1,0]],  Omega = diag(J2, J2).
E0 = I/2, E1 = (E02+E20-E13-E31)/2, E2 = (E03+E30+E12+E21)/2 are the orthonormal
generators of the three-dimensional collision subspace (Frobenius inner product).
X_k = Omega E_k are the corresponding symplectic generators.
"""
import math

import numpy as np

J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])
OM = np.block([[J2, np.zeros((2, 2))], [np.zeros((2, 2)), J2]])
I4 = np.eye(4)
TRAPZ = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')

E0 = 0.5 * I4
E1 = np.zeros((4, 4)); E1[0, 2] = E1[2, 0] = 0.5; E1[1, 3] = E1[3, 1] = -0.5
E2 = np.zeros((4, 4)); E2[0, 3] = E2[3, 0] = 0.5; E2[1, 2] = E2[2, 1] = 0.5
E = (E0, E1, E2)
X = (OM @ E0, OM @ E1, OM @ E2)          # collision-subspace sp(4) generators
G_MINUS = OM @ np.diag([1.0, 1.0, -1.0, -1.0]) / 2.0


def proj_sp(A):
    """Frobenius projection onto sp(4):  A -> (A - A^#)/2,  A^# = -Omega A^T Omega."""
    return 0.5 * (A + OM @ A.T @ OM)


def expm(A):
    """Matrix exponential by scaling and squaring with a 12-term Taylor series.

    Dimension-agnostic (works for Sp(6) as well as Sp(4)), pure NumPy.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    norm = float(np.max(np.sum(np.abs(A), axis=1))) if n else 0.0
    s = max(0, int(math.ceil(math.log2(max(norm, 1e-16)))) + 1)
    B = np.ldexp(A, -s)
    E = np.eye(n)
    term = np.eye(n)
    for k in range(1, 13):
        term = term @ B / k
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


def logm(M):
    w, V = np.linalg.eig(M)
    return np.real(V @ np.diag(np.log(w.astype(complex))) @ np.linalg.inv(V))


def cayley_project(M):
    """Project M onto Sp(4) through the Cayley chart of the identity."""
    S = proj_sp(np.linalg.solve(M + I4, M - I4))
    return np.linalg.solve(I4 - S, I4 + S)


def cayley_map(S):
    """Map a generator S (Hamiltonian generator chart) to Sp(4): (I-S)^-1 (I+S)."""
    return np.linalg.solve(I4 - S, I4 + S)


def inv_cayley(M):
    """Inverse of cayley_map: S = proj_sp((M+I)^-1 (M-I))."""
    return proj_sp(np.linalg.solve(M + I4, M - I4))


def spectral_radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def is_unstable(M, tol=1e-12):
    return spectral_radius(M) > 1.0 + tol


def phase_components(M, M0, log=True, first_order=False):
    """Phase-unit components u_k = <H, E_k>, H = -Omega proj (log(M M0^-1) or M M0^-1 - I)."""
    D = M @ np.linalg.inv(M0)
    if first_order:
        B = D - I4
    else:
        B = logm(D) if log else (D - I4)
    H = -OM @ proj_sp(B)
    return np.array([float(np.sum(H * Ek)) for Ek in E])


def sp_basis():
    """Orthonormal basis of sp(4) starting with X0, X1, X2 and G_MINUS (Gram-Schmidt)."""
    S = []
    for i in range(4):
        s = np.zeros((4, 4)); s[i, i] = 1.0
        S.append(OM @ s)
    for i in range(4):
        for j in range(i + 1, 4):
            s = np.zeros((4, 4)); s[i, j] = s[j, i] = 1.0 / math.sqrt(2.0)
            S.append(OM @ s)
    out = []
    for B in list(X) + [G_MINUS] + S:
        v = B.copy()
        for o in out:
            v = v - np.trace(o.T @ v) * o
        nv = math.sqrt(float(np.trace(v.T @ v)))
        if nv > 1e-10:
            out.append(v / nv)
    return out


SYM = []
for _i in range(4):
    _s = np.zeros((4, 4)); _s[_i, _i] = 1.0; SYM.append(_s)
for _i in range(4):
    for _j in range(_i + 1, 4):
        _s = np.zeros((4, 4)); _s[_i, _j] = _s[_j, _i] = 1.0 / math.sqrt(2.0); SYM.append(_s)
SYM = np.array(SYM)                      # 10 orthonormal symmetric matrices


def group_fit(Xd, Yd, M0, iters=25, tol=1e-10):
    """Sp(4) Gauss--Newton fit  M(theta) = M0 exp(Omega sum_a theta_a SYM_a)."""
    def M_of(theta):
        return M0 @ expm(OM @ np.tensordot(theta, SYM, axes=(0, 0)))

    def resid(theta):
        return (Yd - Xd @ M_of(theta).T).ravel()

    theta = np.zeros(10)
    r = resid(theta); s = float(r @ r)
    for _ in range(iters):
        J = np.empty((r.size, 10))
        eps = 1e-7
        for a in range(10):
            tp = theta.copy(); tp[a] += eps
            tm = theta.copy(); tm[a] -= eps
            J[:, a] = (resid(tp) - resid(tm)) / (2 * eps)
        step = np.linalg.solve(J.T @ J + 1e-18 * np.eye(10), -(J.T @ r))
        lam = 1.0
        trial = theta + step
        st = s
        for _ in range(30):
            trial = theta + lam * step
            rt = resid(trial)
            st = float(rt @ rt)
            if st < s:
                break
            lam *= 0.5
        if st >= s:
            break
        theta, r, s = trial, rt, st
        if np.max(np.abs(lam * step)) < tol:
            break
    return M_of(theta), s


BASIS10 = np.array([OM @ s for s in SYM])      # (10,4,4) orthonormal sp(4) generators


def group_fit_batch(Bhat, M_init, W, basis=BASIS10, max_iter=12, tol=1e-11):
    """Vectorised 10-dim Gauss-Newton on Sp(4): minimise the weighted residual.

    Bhatt  : (N,4,4) OLS maps;  M_init : (4,4);  W : (4,4) or (N,4,4) right factor.
    """
    M = np.repeat(np.asarray(M_init, float)[None], Bhat.shape[0], axis=0).copy()
    W = np.asarray(W, float)
    if W.ndim == 2:
        W = W[None]
    I = np.eye(4)[None]
    for _ in range(max_iter):
        MW = M @ W
        jac = (basis @ MW[:, None]).reshape(-1, 10, 16)
        rhs = jac @ ((Bhat - M) @ W).reshape(-1, 16, 1)
        da = np.linalg.solve(jac @ jac.swapaxes(1, 2), rhs)[:, :, 0]
        A = np.einsum('nk,kij->nij', da, basis)
        M = np.linalg.solve(I - 0.5 * A, I + 0.5 * A) @ M
        if np.abs(da).max() < tol:
            break
    return M


def evaluate_stability(estimated_maps, true_map, detuning=0.0, threshold=1e-10,
                       return_components=False, truth_unstable=None):
    """Spectral-stability diagnostics for a batch of learned one-turn maps.

    Parameters
    ----------
    estimated_maps : array (K, 4, 4)
        Learned symplectic maps (or fixed-point Jacobians).
    true_map : array (4, 4)
        Nominal truth map (stable reference).
    detuning : float
        Detuning delta of the working point from the sum line (phase units
        enter through a = sqrt(2) pi delta / sigma_phi).
    threshold : float
        Log-growth threshold h: flagged when log(max |lambda|) > h + 1e-12
        (the numerical tolerance is separate from h).
    return_components : bool
        Also return the 3x3 component table and its covariance.
    truth_unstable : bool or None
        Set True if the truth itself is unstable (then the flag rate is a
        detection rate) or False if it is stable (then it is a false-alarm rate);
        None returns both equal to flag_rate.

    Returns a dict (flag_rate first) with the growth-rate statistics, the three
    components (u0,u1,u2) and the Eq. (1)/(3) benchmarks.
    """
    M = np.asarray(estimated_maps, dtype=float)
    K = M.shape[0]
    rhos = np.array([spectral_radius(Mk) for Mk in M])
    unstable = np.log(rhos) > threshold + 1e-12
    flag_rate = float(np.mean(unstable))
    u = np.array([phase_components(Mk, true_map, log=False, first_order=True) for Mk in M])
    # empirical covariance / eta of the three components
    cov = np.cov(u.T) if K > 1 else np.zeros((3, 3))
    sd0 = math.sqrt(max(cov[0, 0], 1e-300))
    sdc = math.sqrt(max(0.5 * (cov[1, 1] + cov[2, 2]), 1e-300))
    eta = (sd0 / sdc) ** 2
    sigma_phi = sdc / math.sqrt(2.0)
    # cone criterion, including the detuning: (2 pi delta + u0)^2 < u1^2 + u2^2
    cone = np.mean((2.0 * math.pi * detuning + u[:, 0]) ** 2 < u[:, 1] ** 2 + u[:, 2] ** 2)
    out = dict(
        flag_rate=flag_rate,
        false_alarm_rate=None if truth_unstable is True else flag_rate,
        detection_rate=None if truth_unstable is False else flag_rate,
        unstable_rate=flag_rate,
        cone_rate=float(cone),
        log_rho_mean=float(np.mean(np.log(rhos))),
        log_rho_std=float(np.std(np.log(rhos))),
        eta=float(eta),
        sigma_phi=float(sigma_phi),
        n=K,
        eq1_at_detuning=float(math.exp(-(math.pi * detuning) ** 2 / (2.0 * sigma_phi ** 2)) / math.sqrt(2.0)),
        eq3_peak=float(1.0 / math.sqrt(1.0 + eta)),
    )
    if return_components:
        out["components"] = u
        out["covariance"] = cov
    return out


def expm_selftest():
    """Regression: nilpotent shear and a Sp(6)-sized rotation generator."""
    A = np.zeros((4, 4)); A[1, 2] = 0.7
    assert np.allclose(expm(A), np.eye(4) + A, atol=1e-14)
    th = 0.4
    G = np.zeros((6, 6)); G[0, 1] = th; G[1, 0] = -th
    R = np.eye(6); R[0, 0] = R[1, 1] = math.cos(th); R[0, 1] = math.sin(th); R[1, 0] = -math.sin(th)
    assert np.allclose(expm(G), R, atol=1e-14)
    return True
