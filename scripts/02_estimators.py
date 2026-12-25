# -*- coding: utf-8 -*-
"""02_estimators.py -- Fig. 1(b) / Table III (five flatness ratios), Fig. 1(c) /
SM S2.2 (100:1 paired comparison, matched shrinkage, Fisher group fit, NP bound),
SM S1.4 general covariance, and the 10-dimensional orthogonality / Fisher ratio.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import krein as K

SIG = 0.02
N = 6400


def rot(p):
    c, s = math.cos(2 * math.pi * p), math.sin(2 * math.pi * p)
    return np.array([[c, s], [-s, c]])


M0 = np.block([[rot(0.2), np.zeros((2, 2))], [np.zeros((2, 2)), rot(0.8)]])


def stats(Z, mats):
    sd = Z.std(axis=0)
    eta = sd[0] ** 2 / (0.5 * (Z[:, 1].var() + Z[:, 2].var()))
    P = float(np.mean([K.is_unstable(m) for m in mats]))
    return eta, P


def flatbeam_run(ratio, reps, rng):
    epsy = ratio
    L = np.linalg.cholesky(np.diag([1.0, 1.0, epsy, epsy]))
    Bs, Ws, zp, Mp = [], [], [], []
    for _ in range(reps):
        X = rng.normal(size=(N, 4)) @ L.T
        Y = X @ M0.T + SIG * rng.normal(size=(N, 4))
        B, *_ = np.linalg.lstsq(X, Y, rcond=None)
        Bs.append(B.T)
        Ws.append(np.linalg.cholesky(X.T @ X / N))
        M = K.cayley_project(B.T)
        Mp.append(M)
        zp.append(K.phase_components(M, M0, log=True))
    Mg = K.group_fit_batch(np.array(Bs), M0, np.array(Ws))
    zc = [K.phase_components(m, M0, log=True) for m in Mg]
    return np.array(zc), np.array(zp), list(Mg), Mp


def table3(quick):
    reps = 5 if quick else 150
    rng = np.random.default_rng(31)
    rows = []
    for ratio in (1.0, 0.25, 0.10, 0.04, 0.01):
        zc, zp, Mg, Mp = flatbeam_run(ratio, reps, rng)
        eg, Pg = stats(zc, Mg); ep, Pp = stats(zp, Mp)
        epred = (1.0 + ratio) ** 2 / (4.0 * ratio)
        rows.append(dict(ratio=ratio, eta_grp=eg, P_grp=Pg, eta_pred=epred,
                         P_pred=1 / math.sqrt(1 + epred), eta_Cayley=ep, P_Cayley=Pp))
        print("  Table III ratio=%.2f  eta_grp=%.3f P_grp=%.3f  eta_Cayley=%.3f P_Cayley=%.3f"
              % (ratio, eg, Pg, ep, Pp), flush=True)
    return rows


def verify_10d():
    """Ten-dimensional orthogonality, (G0,G-) coupling, and 1/eta_grp = beta^2."""
    B = K.sp_basis()
    D = np.diag([1.0, 1.0, 0.01, 0.01])
    n = N; sig = SIG
    C = np.array([[sig ** 2 / n * np.trace(B[i] @ np.linalg.inv(D) @ B[j].T)
                   for j in range(10)] for i in range(10)])
    F = np.array([[n / sig ** 2 * np.trace(B[i] @ D @ B[j].T)
                   for j in range(10)] for i in range(10)])
    v2 = sig ** 2 / (2 * n) * (1 + 1 / 0.01)
    off = [float(abs(C[1, j])) for j in range(10) if j != 1] + \
          [float(abs(C[2, j])) for j in range(10) if j != 2]
    Fi = np.linalg.inv(F)
    ib = [i for i in range(10) if abs(np.trace(B[i] @ K.G_MINUS)) > 0.9][0]
    return dict(
        c_11_over_v2=float(C[1, 1] / v2), c_22_over_v2=float(C[2, 2] / v2),
        max_offdiag_G1G2=float(max(off)),
        F_0_minus=float(F[0, ib]),
        Finv_11_over_v2=float(Fi[1, 1] / v2),
        beta2=float(1.0 / ((1 + 0.01) ** 2 / (4 * 0.01))),
        eta_grp=float((1 + 0.01) ** 2 / (4 * 0.01)),
    )


def fig1c(quick):
    ratio = 0.01
    L = np.linalg.cholesky(np.diag([1.0, 1.0, ratio, ratio]))
    n, sig = N, SIG
    v = math.sqrt(sig ** 2 / (2 * n) * (1 + 1 / ratio))
    beta = 2 * math.sqrt(1.0 * ratio) / (1.0 + ratio)
    reps = 200 if quick else 20000
    rows = []
    rng = np.random.default_rng(7)
    for q in (0.0, 1.0, 2.5):
        c = q * v
        Mtrue = M0 @ K.expm(c * (K.OM @ K.E1))
        cnt = {"proj": 0, "shrink": 0, "group": 0}
        Bs = []
        Wf = np.diag(np.sqrt([1.0, 1.0, ratio, ratio]))
        for _ in range(reps):
            X = rng.normal(size=(n, 4)) @ L.T
            Y = X @ Mtrue.T + sig * rng.normal(size=(n, 4))
            B, *_ = np.linalg.lstsq(X, Y, rcond=None)
            Bs.append(B.T)
            Mproj = K.cayley_project(B.T)
            cnt["proj"] += int(K.is_unstable(Mproj))
            # matched shrinkage: scale G1,G2 in the relative Cayley chart, rebuild the 4x4 map
            a = K.inv_cayley(Mproj @ M0.T)
            u0 = float(np.trace(a @ K.X[0].T))
            u1 = float(np.trace(a @ K.X[1].T))
            u2 = float(np.trace(a @ K.X[2].T))
            a_sh = a + (beta - 1.0) * (u1 * K.X[1] + u2 * K.X[2])
            cnt["shrink"] += int(K.is_unstable(K.cayley_map(a_sh) @ M0))
        Mg = K.group_fit_batch(np.array(Bs), M0, Wf)
        for m in Mg:
            cnt["group"] += int(K.is_unstable(m))
        rows.append(dict(q=q, proj=cnt["proj"] / reps, shrink=cnt["shrink"] / reps,
                         group=cnt["group"] / reps, reps=reps))
        print("  Fig1(c) q=%.1f proj=%.3f shrink=%.3f group=%.3f"
              % (q, cnt["proj"] / reps, cnt["shrink"] / reps, cnt["group"] / reps), flush=True)
    return rows


def rice(quick):
    """Marcum-Q single integral for the three arms (eta, a=q or q sqrt(eta))."""

    def i0e(z):
        z = np.asarray(z, float)
        out = np.empty_like(z)
        small = z <= 600.0
        out[small] = np.exp(-z[small]) * np.i0(z[small])
        zz = z[~small]
        out[~small] = 1.0 / np.sqrt(2.0 * np.pi * zz)
        return out

    def Q1(a, b):
        if b <= 0:
            return 1.0
        z = np.linspace(max(b, a - 12.0), max(b, a) + 12.0, 4000)
        f = z * np.exp(-0.5 * (z - a) ** 2) * i0e(z * a)
        return float(K.TRAPZ(f, z))

    def Pdet(eta, a):
        zz = np.linspace(-9, 9, 401)
        w = np.exp(-0.5 * zz ** 2) / math.sqrt(2 * math.pi)
        vals = np.array([Q1(a, abs(zi) * math.sqrt(eta)) for zi in zz])
        return float(K.TRAPZ(w * vals, zz))

    eta_g = (1.01 ** 2) / (4 * 0.01)
    rows = []
    for q in (0.0, 0.1, 1.0, 2.5):
        rows.append(dict(q=q, proj=Pdet(1.0, q), shrink=Pdet(eta_g, q),
                         group=Pdet(eta_g, q * math.sqrt(eta_g))))
    return rows


def np_bound():
    """Neyman-Pearson bound Phi(q + Phi^-1(alpha)) at alpha = beta/sqrt(1+beta^2)."""
    from statistics import NormalDist
    nd = NormalDist()
    alpha = 0.194248
    z = nd.inv_cdf(alpha)
    return {q: nd.cdf(q + z) for q in (0.0, 0.1, 1.0, 2.5)}


def s14(quick):
    """SM S1.4: equal variances, Corr(u1,u2)=0.6 -> peak 0.6845 (four million samples)."""
    reps = 200000 if quick else 4000000
    rng = np.random.default_rng(141)
    rho = 0.6
    u0 = rng.normal(size=reps)
    u1 = rng.normal(size=reps)
    u2 = rho * u1 + math.sqrt(1 - rho ** 2) * rng.normal(size=reps)
    return float(np.mean(u0 ** 2 < u1 ** 2 + u2 ** 2))


def main(quick, outdir=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = outdir or os.path.join(here, "results_full" if not quick else "results_quick"); os.makedirs(res, exist_ok=True)
    print("== 02_estimators ==", flush=True)
    rows = table3(quick)
    with open(os.path.join(res, "table3_flatbeam.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    d = verify_10d()
    print("  10D check:", {k: round(v, 6) if isinstance(v, float) else v for k, v in d.items()})
    with open(os.path.join(res, "02_10d_check.json"), "w") as f:
        import json; json.dump(d, f, indent=1)
    rows = fig1c(quick)
    with open(os.path.join(res, "fig1c_paired.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    rows = rice(quick)
    with open(os.path.join(res, "02_rice_closed_form.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    nb = np_bound()
    print("  NP bound (alpha=0.194248):", {q: round(v, 3) for q, v in nb.items()})
    with open(os.path.join(res, "02_np_bound.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["q", "np_bound"])
        for q, v in nb.items(): w.writerow([q, "%.6f" % v])
    print("  S1.4 Corr=0.6 peak (MC):", s14(quick))
    print("02 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    main(a.quick, a.outdir)
