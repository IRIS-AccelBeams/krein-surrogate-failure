# -*- coding: utf-8 -*-
"""07_froeschle.py -- SM-6: the counter-rotating 4D Froeschle map.

Independent checks: Table IX (n=256,1024,4096), the n=64 diagnostics, r0=0.10 spreads, K_x^* (1e7-sample
population OLS), the b=0 control, the X=0.5 and X=1.5 small-radius scaling.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import krein as K

NU = 0.2
TH = 2 * math.pi * NU
K1 = 2 - 2 * math.cos(TH)
SIG = 0.01


def rot2(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, s], [-s, c]])


def froeschle(X, b=1.0, Kk=None, K2k=None):
    X = np.asarray(X, float)
    q1, p1, q2, p2 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    k1 = K1 if Kk is None else Kk
    k2 = k1 if K2k is None else K2k
    p1 = p1 - (k1 / (2 * math.pi)) * np.sin(2 * math.pi * q1) - b * q1 * q2 ** 2
    p2 = p2 + (k2 / (2 * math.pi)) * np.sin(2 * math.pi * q2) - b * q1 ** 2 * q2
    q1 = q1 + p1
    q2 = q2 - p2
    return np.column_stack([q1, p1, q2, p2])


def K_of(nu):
    return 2.0 - 2.0 * math.cos(2.0 * math.pi * nu)


def jac0():
    return np.array([[1 - K1, 1.0, 0, 0], [-K1, 1.0, 0, 0],
                     [0, 0, 1 - K1, -1.0], [0, 0, K1, 1.0]])


def find_S(M, th):
    A = np.kron(M.T, np.eye(2)) - np.kron(np.eye(2), rot2(th))
    w, V = np.linalg.eig(A)
    S = np.real(V[:, int(np.argmin(np.abs(w)))]).reshape(2, 2, order="F")
    if np.linalg.det(S) < 0:
        S = -S
    return S / math.sqrt(abs(np.linalg.det(S)))


M0 = jac0()
S1 = find_S(M0[:2, :2], TH)
S2 = find_S(M0[2:, 2:], -TH)
S4 = np.block([[S1, np.zeros((2, 2))], [np.zeros((2, 2)), S2]])
S4i = np.linalg.inv(S4)
M0n = S4 @ M0 @ S4i


def comps(M, ref):
    H = -K.OM @ K.proj_sp(M @ np.linalg.inv(ref) - np.eye(4))
    return np.array([float(np.sum(H * E)) for E in K.E])


def run(n, r0, nrep, seed, b=1.0):
    rng = np.random.default_rng(seed)
    hits = 0
    Z = []
    for _ in range(nrep):
        Xn = rng.normal(0.0, r0, size=(n, 4))
        Yraw = froeschle(Xn @ S4i.T, b=b)
        Yn = (S4 @ Yraw.T).T + rng.normal(0.0, SIG, size=(n, 4))
        B, *_ = np.linalg.lstsq(Xn, Yn, rcond=None)
        Mn = K.cayley_project(B.T)
        hits += int(K.is_unstable(Mn))
        Z.append(comps(Mn, M0n))
    Z = np.array(Z)
    eta = Z[:, 0].var() / (0.5 * (Z[:, 1].var() + Z[:, 2].var()))
    return hits / nrep, eta, Z


def table9(quick):
    reps = 50 if quick else 2000
    rows = []
    for n in (64, 256, 1024, 4096):
        sphi = SIG / (math.sqrt(2.0 * n) * 0.01)
        P, eta, Z = run(n, 0.01, reps, 1000 + n)
        kurt = [float(((Z[:, k] - Z[:, k].mean()) ** 4).mean() / Z[:, k].var() ** 2) for k in range(3)]
        rows.append(dict(n=n, sphi=sphi, P0=P, eta=eta, kurt0=kurt[0], kurt1=kurt[1], kurt2=kurt[2]))
        print("  Table IX n=%5d P=%.3f eta=%.2f kurt=%s" % (n, P, eta, np.round(kurt, 1)), flush=True)
    return rows


def r010(quick):
    reps = 40 if quick else 400
    P, eta, Z = run(1024, 0.10, reps, 99)
    nom = math.sqrt(2.0) * SIG / (math.sqrt(2.0 * 1024) * 0.10)
    sd = Z.std(axis=0) / nom
    print("  r0=0.10: P=%.3f eta=%.2f sd ratios=%s" % (P, eta, np.round(sd, 2)), flush=True)
    return dict(P=P, eta=eta, sd0=float(sd[0]), sd1=float(sd[1]), sd2=float(sd[2]))


def Kstar(quick):
    N = 100000 if quick else 10000000
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 0.10, size=(N, 4))
    Y = froeschle(X @ S4i.T)
    Yc = (S4 @ Y.T).T
    G = X.T @ X; C = X.T @ Yc
    Mpop = np.linalg.solve(G, C).T
    Mph = S4i @ Mpop @ S4
    k_eff = -Mph[1, 0]
    Bv = 1.0 / math.sin(TH)
    pred = K1 * math.exp(-2 * math.pi ** 2 * Bv * 0.01) + 1.0 * Bv * 0.01
    print("  K*_x=%.6f (analytic %.6f)" % (k_eff, pred), flush=True)
    return float(k_eff), float(pred)


def b0_control(quick):
    reps = 40 if quick else 1500
    out = {}
    for r0 in (0.046, 0.074):
        p1 = run(1024, r0, reps, 9001, b=1.0)[0]
        p0 = run(1024, r0, reps, 9002, b=0.0)[0]
        out[r0] = (p1, p0)
        print("  b=1/0 r0=%.3f: P1=%.3f P0=%.3f" % (r0, p1, p0), flush=True)
    return out


def scaling(quick, X, ns):
    reps = 100 if quick else (5000 if abs(X - 1.5) < 1e-9 else 1500)
    pred = math.exp(-X) / math.sqrt(2.0)
    rows = []
    for n in ns:
        r = (X * 4 * SIG ** 2 * math.sin(TH) ** 4 / n) ** (1.0 / 6.0)
        P, eta, _ = run(n, r, reps, 7100 + n)
        rows.append(dict(X=X, n=n, r0=r, P0=P, pred=pred))
        print("  X=%.1f n=%5d r0=%.4f P=%.3f (asym %.3f)" % (X, n, r, P, pred), flush=True)
    return rows


def detuning_scan(quick):
    """Six-point +- detuning scan (SM-6): symmetric tune split nu_x=0.2+d/2,
    nu_y=0.8+d/2, K_1=K(nu_x), K_2=K(nu_y); n=1024, r0=sigma=0.01."""
    n, r0 = 1024, 0.01
    nrep = 400 if quick else 2000
    sphi = SIG / (math.sqrt(2.0 * n) * r0)
    rows = []
    for d in (-0.0075, -0.0050, -0.0025, 0.0025, 0.0050, 0.0075):
        k1 = K_of(0.2 + d / 2.0)
        k2 = K_of(0.8 + d / 2.0)
        rng = np.random.default_rng(2026)
        hits = 0
        for _ in range(nrep):
            Xn = rng.normal(0.0, r0, size=(n, 4))
            Yraw = froeschle(Xn @ S4i.T, b=1.0, Kk=k1, K2k=k2)
            Yn = (S4 @ Yraw.T).T + rng.normal(0.0, SIG, size=(n, 4))
            B, *_ = np.linalg.lstsq(Xn, Yn, rcond=None)
            Mn = K.cayley_project(B.T)
            hits += int(K.is_unstable(Mn))
        a = math.sqrt(2.0) * math.pi * d / sphi
        rows.append(dict(delta=d, a=a, K1=k1, K2=k2, n=n, r0=r0, sigma=SIG,
                         reps=nrep, P=hits / nrep))
        print("  detuning d=%+.4f a=%+.2f P=%.3f" % (d, a, hits / nrep), flush=True)
    return rows


def main(quick, outdir=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = outdir or os.path.join(here, "results_full" if not quick else "results_quick"); os.makedirs(res, exist_ok=True)
    print("== 07_froeschle ==", flush=True)
    rows = table9(quick)
    with open(os.path.join(res, "table9_froeschle.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    r010(quick)
    Kstar(quick)
    b0_control(quick)
    rows = scaling(quick, 0.5, (256, 1024, 4096, 16384))
    rows += scaling(quick, 1.5, (256, 1024, 16384))
    with open(os.path.join(res, "froeschle_scaling.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    rows = detuning_scan(quick)
    with open(os.path.join(res, "froeschle_detuning.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("07 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    main(a.quick, a.outdir)
