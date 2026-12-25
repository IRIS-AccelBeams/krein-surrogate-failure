# -*- coding: utf-8 -*-
"""03_learning.py -- SM S2.5 (H-step rollout, Table V) and SM S2.6 (Frobenius regularization, Table VI)."""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import krein as K

SYM = K.SYM
XB = np.array([K.OM @ s for s in SYM])


def rot2(th):
    return np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])


M0 = np.block([[rot2(0.4 * math.pi), np.zeros((2, 2))], [np.zeros((2, 2)), rot2(1.6 * math.pi)]])


def expm_t(A):
    return K.expm(A)


def _res(a, Y0, Yk):
    R = Y0.shape[0]
    A = np.tensordot(a, XB, axes=(1, 0))
    M = M0[None] @ np.array([expm_t(A[r]) for r in range(R)])
    Mk = M.copy()
    res = np.empty_like(Yk)
    for k in range(Yk.shape[1]):
        res[:, k] = np.einsum("rij,rnj->rni", Mk, Y0) - Yk[:, k]
        Mk = Mk @ M
    return res


def fit(a, Y0, Yk, n_iter=8, lam=1e-8, eps=1e-6):
    R = Y0.shape[0]
    for _ in range(n_iter):
        res = _res(a, Y0, Yk)
        Js = []
        for p in range(10):
            ap = a.copy(); ap[:, p] += eps
            Js.append(((_res(ap, Y0, Yk) - res) / eps).reshape(R, -1))
        Js = np.stack(Js, axis=1)
        JTJ = Js @ np.swapaxes(Js, 1, 2)
        JTr = np.einsum("rpm,rm->rp", Js, res.reshape(R, -1))
        da = np.linalg.solve(JTJ + lam * np.eye(10)[None], JTr[:, :, None])[:, :, 0]
        a = a - da
    return a


def rollout(quick):
    NS = (1, 2, 5, 10, 20)
    Nmc = 40 if quick else 1000
    rows = []
    for eiv in (False, True):
        for H in NS:
            rng = np.random.default_rng(100 + H + (1000 if eiv else 0))
            n = 40; r0 = 1.0; sigma = 0.03
            X0 = rng.normal(0.0, r0, size=(Nmc, n, 4))
            Y0 = X0 + (rng.normal(0.0, sigma, size=X0.shape) if eiv else 0.0)
            Yk = np.empty((Nmc, H, n, 4))
            for k in range(1, H + 1):
                Mk = np.linalg.matrix_power(M0, k)
                Yk[:, k - 1] = np.einsum("ij,rnj->rni", Mk, X0) + rng.normal(0.0, sigma, size=(Nmc, n, 4))
            a = np.zeros((Nmc, 10))
            for i0 in range(0, Nmc, 20):
                i1 = min(Nmc, i0 + 20)
                a[i0:i1] = fit(a[i0:i1], Y0[i0:i1], Yk[i0:i1])
            M = M0[None] @ np.array([K.expm(np.tensordot(a[r], XB, axes=(0, 0))) for r in range(Nmc)])
            rho = np.max(np.abs(np.linalg.eigvals(M)), axis=1)
            u = a @ np.einsum("pij,kij->pk", SYM, np.asarray(K.E))
            uc = u - u.mean(axis=0)
            eta = uc[:, 0].var() / (0.5 * (uc[:, 1].var() + uc[:, 2].var()))
            rows.append(dict(eiv=eiv, H=H, P=float(np.mean(rho > 1 + 1e-12)), eta=float(eta),
                             sphi=float(math.sqrt(uc.var(axis=0).mean() / 2.0))))
            print("  rollout eiv=%-5s H=%2d P=%.3f eta=%.2f" % (eiv, H, rows[-1]["P"], eta), flush=True)
    return rows


def _kfit(X, Y, lam, ridge=False, iters=10):
    """Penalised 4x4 fit: min ||Y - X M(a)^T||^2 + lam*||M(a)||_F^2 (or lam*||A||_F^2)."""
    def M_of(a):
        return M0 @ K.expm(np.tensordot(a, XB, axes=(0, 0)))

    def res(a):
        M = M_of(a)
        r1 = (Y - X @ M.T).ravel()
        if ridge:
            r2 = math.sqrt(max(lam, 0.0)) * a
        else:
            r2 = math.sqrt(max(lam, 0.0)) * M.ravel()
        return np.concatenate([r1, r2])

    a = np.zeros(10)
    for _ in range(iters):
        r = res(a); s = float(r @ r)
        J = np.empty((r.size, 10))
        eps = 1e-6
        for p in range(10):
            ap = a.copy(); ap[p] += eps
            am = a.copy(); am[p] -= eps
            J[:, p] = (res(ap) - res(am)) / (2 * eps)
        step = np.linalg.solve(J.T @ J + 1e-12 * np.eye(10), -(J.T @ r))
        lam_ = 1.0
        at = a + step
        for _ in range(20):
            at = a + lam_ * step
            st = float(res(at) @ res(at))
            if st < s:
                break
            lam_ *= 0.5
        else:
            break
        a = at
        if np.max(np.abs(lam_ * step)) < 1e-10:
            break
    return a


def kappa(quick):
    """SM S2.6: Frobenius-regularised 4x4 matrix fits (n=100, r0=1, sigma=0.03)."""
    reps = 100 if quick else 800
    n, r0, sig = 100, 1.0, 0.03
    rng = np.random.default_rng(2626)
    rows = []
    for kap in (0, 1, 2, 4, 8):
        lam = kap * n * r0 * r0 / 2.0
        hits = 0
        for _ in range(reps):
            X = rng.normal(0.0, r0, size=(n, 4))
            Y = X @ M0.T + sig * rng.normal(size=(n, 4))
            a = _kfit(X, Y, lam)
            M = M0 @ K.expm(np.tensordot(a, XB, axes=(0, 0)))
            hits += int(K.is_unstable(M))
        P = hits / reps
        Pr = float("nan")
        if kap in (1, 4, 8):
            hr = 0
            for _ in range(reps):
                X = rng.normal(0.0, r0, size=(n, 4))
                Y = X @ M0.T + sig * rng.normal(size=(n, 4))
                a = _kfit(X, Y, lam, ridge=True)
                M = M0 @ K.expm(np.tensordot(a, XB, axes=(0, 0)))
                hr += int(K.is_unstable(M))
            Pr = hr / reps
        rows.append(dict(kappa=kap, P_FI=P, pred=1 / math.sqrt(1 + (1 + kap) ** 2), ridge_P=Pr))
        print("  kappa=%d P_FI=%.3f pred=%.3f ridge=%.3f"
              % (kap, P, rows[-1]["pred"], Pr), flush=True)
    return rows


def main(quick, outdir=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = outdir or os.path.join(here, "results_full" if not quick else "results_quick"); os.makedirs(res, exist_ok=True)
    print("== 03_learning ==", flush=True)
    rows = rollout(quick)
    with open(os.path.join(res, "table5_rollout.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    rows = kappa(quick)
    with open(os.path.join(res, "table6_kappa.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("03 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    main(a.quick, a.outdir)
