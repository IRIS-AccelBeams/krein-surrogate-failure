# -*- coding: utf-8 -*-
"""01_probability.py -- Fig. 1(a), Eq. (2) half line, End Matter shape / inverse,
Sp(6) Table I, non-Gaussian CLT (S5.1), and the deterministic Krein band (Fig. S1).

The sum-line fits follow the full estimation chain:
true symplectic map -> noisy samples -> OLS -> Cayley projection to Sp(4)
-> 4x4 eigenvalues -> flag max|eig| > 1 + tol.
The half-integer test uses the analogous chain. The Sp(6) check draws tangential perturbations directly from
a random sp(6) generator (no OLS fit) -- it is not part of the full fitting chain.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import krein as K

R0 = 0.2
SIGMA = 0.10 * R0
PRED = 1.0 / math.sqrt(2.0)


def rot(p):
    c, s = math.cos(2 * math.pi * p), math.sin(2 * math.pi * p)
    return np.array([[c, s], [-s, c]])


def m0_sum(delta):
    return np.block([[rot(0.21 + delta / 2.0), np.zeros((2, 2))],
                     [np.zeros((2, 2)), rot(0.79 + delta / 2.0)]])


def _ols_cayley(X, Y):
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return K.cayley_project(B.T)


def p_unstable_sum(n, sig, delta, trials, seed, r0=R0):
    rng = np.random.default_rng(seed)
    M0 = m0_sum(delta)
    hits = 0
    for _ in range(trials):
        X = rng.normal(0.0, r0, size=(n, 4))
        Y = X @ M0.T + rng.normal(0.0, sig, size=(n, 4))
        hits += int(K.is_unstable(_ols_cayley(X, Y)))
    return hits / trials


def fig1a(quick, out):
    settings = ((400, 0.10), (1600, 0.10), (6400, 0.10), (1600, 0.05), (1600, 0.20))
    ag = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    nrep = 40 if quick else 600
    rows = []
    for n, sig in settings:
        rng = np.random.default_rng(n + int(1000 * sig))
        sphi = sig / (math.sqrt(2.0 * n) * 1.0)
        for a in ag:
            delta = a * sphi / (math.sqrt(2.0) * math.pi)
            M0 = np.block([[rot(0.2), np.zeros((2, 2))],
                           [np.zeros((2, 2)), rot(0.8 + delta)]])
            hits = 0
            for _ in range(nrep):
                X = rng.normal(0.0, 1.0, size=(n, 4))
                Y = X @ M0.T + rng.normal(0.0, sig, size=(n, 4))
                hits += int(K.is_unstable(_ols_cayley(X, Y)))
            rows.append(dict(n=n, sig=sig, a=a, sphi=sphi, P=hits / nrep, reps=nrep))
        print("  fig1a n=%5d sig=%.2f  done" % (n, sig), flush=True)
    return rows


def exact_peaks(quick):
    """T1: peak vs n on the sum line; T2: half-integer line (same peak)."""
    trials = 200 if quick else 4000
    out = []
    for n in (400, 1600, 6400, 25600):
        p = p_unstable_sum(n, SIGMA, 0.0, trials, 200 + n % 1000)
        out.append(("T1", n, p))
        print("  T1 n=%5d P(0)=%.4f" % (n, p), flush=True)
    # T2 half-integer: 2 nu_x = 1 + 2 delta, nu_y = 0.31
    n = 6400
    sphi = SIGMA / (math.sqrt(2.0 * n) * R0)
    M0h = np.block([[rot(0.5), np.zeros((2, 2))],
                    [np.zeros((2, 2)), rot(0.31)]])
    rng = np.random.default_rng(301)
    ph = 0
    for _ in range(trials):
        X = rng.normal(0.0, R0, size=(n, 4))
        Y = X @ M0h.T + rng.normal(0.0, SIGMA, size=(n, 4))
        ph += int(K.is_unstable(_ols_cayley(X, Y)))
    out.append(("T2", n, ph / trials))
    print("  T2 half-integer peak n=%d P=%.4f" % (n, ph / trials), flush=True)
    return out


def shape(quick, out):
    """Median and mean of the per-estimate unstable-band half-width, n=1600, sigma/r0=0.10."""
    n, sig = 1600, SIGMA
    sphi = sig / (math.sqrt(2.0 * n) * R0)
    nobs = 300 if quick else 3000
    rng = np.random.default_rng(1600)
    M0 = m0_sum(0.0)
    hw = []
    for _ in range(nobs):
        X = rng.normal(0.0, R0, size=(n, 4))
        Y = X @ M0.T + rng.normal(0.0, sig, size=(n, 4))
        Mh = _ols_cayley(X, Y)
        u = K.phase_components(Mh, M0, log=False, first_order=True)
        hw.append(math.sqrt(u[1] ** 2 + u[2] ** 2) / (2.0 * math.pi * sphi))
    hw = np.array(hw)
    out = dict(median=float(np.median(hw)), mean=float(np.mean(hw)),
               pred_median=math.sqrt(math.log(2.0)) / math.pi,
               pred_mean=1.0 / (2.0 * math.sqrt(math.pi)))
    print("  shape: median=%.4f (pred %.5f)  mean=%.4f (pred %.5f)"
          % (out["median"], out["pred_median"], out["mean"], out["pred_mean"]), flush=True)
    return out


def inverse(quick, out):
    n = 6400
    sig = SIGMA
    sphi = sig / (math.sqrt(2.0 * n) * R0)
    trials = 200 if quick else 6000
    rows = []
    for target in (0.5, 0.3, 0.2, 0.1, 0.05):
        u = math.sqrt(2.0 * math.log(1.0 / (math.sqrt(2.0) * target))) / math.pi
        d = u * sphi
        p = p_unstable_sum(n, sig, d, trials, 777 + int(u * 1000))
        rows.append(dict(target=target, u=u, P=p))
        print("  inverse P*=%.2f -> P=%.4f" % (target, p), flush=True)
    return rows


def sp6(quick, out):
    """Sp(6) Table I: spectator plane, generic sp(6) perturbations."""
    Om6 = np.block([[K.J2, np.zeros((2, 2)), np.zeros((2, 2))],
                    [np.zeros((2, 2)), K.J2, np.zeros((2, 2))],
                    [np.zeros((2, 2)), np.zeros((2, 2)), K.J2]])
    M0 = np.eye(6)
    M0[0:2, 0:2] = rot(0.3); M0[2:4, 2:4] = rot(0.7); M0[4:6, 4:6] = rot(0.45)
    Eb = []
    for E in K.E:
        B = np.zeros((6, 6)); B[:4, :4] = E; Eb.append(B)

    def proj6(A):
        return 0.5 * (A + Om6 @ A.T @ Om6)

    trials = 200 if quick else 4000
    rows = []
    rng = np.random.default_rng(17)
    for eps in (1e-3, 1e-2):
        agree = exact = cone = 0
        for _ in range(trials):
            A = rng.normal(size=(6, 6))
            X = proj6(A) * eps
            M = M0 @ K.expm(X)
            e = float(np.max(np.abs(np.linalg.eigvals(M)))) > 1 + 1e-10
            z = np.array([float(np.sum((-Om6 @ X) * B)) for B in Eb])
            c = z[0] ** 2 < z[1] ** 2 + z[2] ** 2
            agree += int(e == c); exact += int(e); cone += int(c)
        rows.append(dict(eps=eps, agree=agree / trials, P_exact=exact / trials, P_cone=cone / trials))
        print("  Sp(6) eps=%.0e agree=%.3f P_cone=%.3f P_exact=%.3f"
              % (eps, agree / trials, cone / trials, exact / trials), flush=True)
    return rows


def clt(quick, out):
    """S5.1: P(0) vs sample size for five noise laws (non-Gaussian CLT)."""
    NUX, NUY = 0.21, 0.79
    SIG = 0.020
    NS = [50, 200, 800, 3200, 25600] if not quick else [50, 200, 800]
    trials = 100 if quick else 2000
    M0 = np.block([[rot(NUX), np.zeros((2, 2))], [np.zeros((2, 2)), rot(NUY)]])
    laws = ["normal", "uniform", "laplace", "t5", "t3"]
    rows = []
    for idx, law in enumerate(laws):
        rng = np.random.default_rng(500 + idx)
        vals = []
        for n in NS:
            hits = 0
            for _ in range(trials):
                X = rng.normal(0.0, R0, size=(n, 4))
                if law == "normal":
                    N = rng.normal(0.0, SIG, size=(n, 4))
                elif law == "uniform":
                    a = SIG * math.sqrt(3.0); N = rng.uniform(-a, a, size=(n, 4))
                elif law == "laplace":
                    N = rng.laplace(0.0, SIG / math.sqrt(2.0), size=(n, 4))
                elif law == "t5":
                    N = rng.standard_t(5, size=(n, 4)) * (SIG / math.sqrt(5.0 / 3.0))
                else:
                    N = rng.standard_t(3, size=(n, 4)) * (SIG / math.sqrt(3.0))
                Y = X @ M0.T + N
                hits += int(K.is_unstable(_ols_cayley(X, Y)))
            vals.append(hits / trials)
        rows.append(dict(law=law, P=vals))
        print("  CLT %-8s %s" % (law, np.round(vals, 3)), flush=True)
    return rows


def figs1(out):
    """Deterministic Krein band (SM Fig. S1 panel a): rho(delta) for a fixed random symmetric S."""
    E = np.random.default_rng(11).normal(size=(4, 4))
    S = (E + E.T) / math.sqrt(8)
    eps = 0.03
    rows = []
    for delta in np.linspace(-0.02, 0.02, 41):
        M0 = np.block([[rot(0.2 + delta / 2.0), np.zeros((2, 2))],
                       [np.zeros((2, 2)), rot(0.8 + delta / 2.0)]])
        M = M0 @ K.expm(K.OM @ (eps * S))
        rows.append(dict(delta=float(delta), rho=K.spectral_radius(M)))
    return rows


def main(quick, outdir=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    resdir = outdir or os.path.join(here, "results_full" if not quick else "results_quick")
    os.makedirs(resdir, exist_ok=True)
    print("== 01_probability ==", flush=True)
    rows = fig1a(quick, resdir)
    with open(os.path.join(resdir, "fig1_data.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(resdir, "01_exact_peaks.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["test", "n", "P"])
        for r in exact_peaks(quick): w.writerow(r)
    sh = shape(quick, resdir)
    with open(os.path.join(resdir, "01_shape.json"), "w") as _f:
        json.dump(sh, _f, indent=1)
    with open(os.path.join(resdir, "01_inverse.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["target", "u", "P"]); w.writeheader()
        for r in inverse(quick, resdir): w.writerow(r)
    with open(os.path.join(resdir, "01_sp6.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["eps", "agree", "P_exact", "P_cone"]); w.writeheader()
        for r in sp6(quick, resdir): w.writerow(r)
    clt(quick, resdir)
    with open(os.path.join(resdir, "01_figS1_band.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["delta", "rho"]); w.writeheader()
        for r in figs1(resdir): w.writerow(r)
    print("01 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    main(a.quick, a.outdir)
