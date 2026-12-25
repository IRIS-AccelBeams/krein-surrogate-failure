# -*- coding: utf-8 -*-
"""05_damping.py -- SM S1.7 Table II (damped law), h = sigma_phi reversal, SM S1.8 growth rate.

Protocol: z_k ~ N(0, sqrt2 sigma_phi); M_sp = M0(delta) exp(Omega (u0 E0 + u1 E1 + u2 E2));
M = D M_sp with D = diag(e^-gx, e^-gx, e^-gy, e^-gy).  Full 4x4 eigenvalue verdict.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import krein as K


def rot(p):
    c, s = math.cos(2 * math.pi * p), math.sin(2 * math.pi * p)
    return np.array([[c, s], [-s, c]])


def M0_delta(delta):
    return np.block([[rot(0.21 + delta / 2.0), np.zeros((2, 2))],
                     [np.zeros((2, 2)), rot(0.79 + delta / 2.0)]])


def samp(rng, nsamp, sphi):
    return rng.normal(0.0, math.sqrt(2.0) * sphi, size=(nsamp, 3))


def verd(M0, u, gx, gy, h=0.0):
    D = np.diag([math.exp(-gx), math.exp(-gx), math.exp(-gy), math.exp(-gy)])
    A = (u[:, 0][:, None, None] * K.E[0] + u[:, 1][:, None, None] * K.E[1]
         + u[:, 2][:, None, None] * K.E[2])
    out = np.empty(len(u))
    for i in range(len(u)):
        M = D @ M0 @ K.expm(K.OM @ A[i])
        out[i] = math.log(K.spectral_radius(M))
    return out > h + 1e-12


def s11a(delta, gx, gy, sphi):
    # The undamped cone and the one-plane limit have different boundaries.
    if gx == 0 and gy == 0:
        return math.exp(-math.pi ** 2 * delta ** 2 / (2 * sphi ** 2)) / math.sqrt(2.0)
    if gx == 0 or gy == 0:
        return 1.0
    r = gx / gy
    eta = 4 * r / (1 + r) ** 2
    return math.exp(-gx * gy / sphi ** 2 - math.pi ** 2 * eta * delta ** 2 / ((1 + eta) * sphi ** 2)) / math.sqrt(1 + eta)


def table2(quick):
    sphi = 1e-3
    nsamp = 200 if quick else 8000
    rng = np.random.default_rng(2026)
    rows = []
    for du in (0.0, 0.25, 0.5, 0.75, 1.0):
        delta = du * sphi
        u = samp(rng, nsamp, sphi)
        M0 = M0_delta(delta)
        vals = {}
        for name, gx, gy in (("undamped", 0.0, 0.0),
                             ("r1", 1e-3, 1e-3),
                             ("r10", 1e-3, 0.1 * sphi)):
            vals[name] = float(np.mean(verd(M0, u, gx, gy)))
        rows.append(dict(delta_over_sphi=du, undamped=vals["undamped"], eqS4=1 / math.sqrt(2) * math.exp(-math.pi ** 2 * du ** 2 / 2),
                         r1=vals["r1"], eqS11a_r1=s11a(delta, 1e-3, 1e-3, sphi),
                         r10=vals["r10"], eqS11a_r10=s11a(delta, 1e-3, 0.1 * sphi, sphi)))
        print("  Table II delta/sphi=%.2f undamped=%.4f r1=%.4f r10=%.4f"
              % (du, vals["undamped"], vals["r1"], vals["r10"]), flush=True)
    return rows


def reversal(quick):
    """h = sigma_phi: (gx,gy)=(sigma_phi,0) vs (0,0)."""
    sphi = 1e-2
    nsamp = 2000 if quick else 20000
    rng = np.random.default_rng(55)
    u = samp(rng, nsamp, sphi)
    M0 = M0_delta(0.0)
    p1 = float(np.mean(verd(M0, u, sphi, 0.0, h=sphi)))
    p0 = float(np.mean(verd(M0, u, 0.0, 0.0, h=sphi)))
    closed = dict(single_plane=3 * math.exp(-2) / math.sqrt(17),
                  undamped=math.exp(-1) / math.sqrt(2))
    print("  reversal h=sigma_phi: single=%.4f (closed %.4f) undamped=%.4f (closed %.4f)"
          % (p1, closed["single_plane"], p0, closed["undamped"]), flush=True)
    return dict(mc_single=p1, mc_undamped=p0, **closed)


def growth(quick):
    """SM S1.8: E[ln rho | rho>1] / sigma_phi for sigma_phi = 1e-3, 2e-3 (30 000 samples)."""
    nsamp = 3000 if quick else 30000
    rng = np.random.default_rng(88)
    out = {}
    for sphi in (1e-3, 2e-3):
        u = samp(rng, nsamp, sphi)
        M0 = M0_delta(0.0)
        vals = []
        for i in range(nsamp):
            A = (u[i, 0] * K.E[0] + u[i, 1] * K.E[1] + u[i, 2] * K.E[2])
            M = M0 @ K.expm(K.OM @ A)
            vals.append(math.log(K.spectral_radius(M)))
        vals = np.array(vals)
        sel = vals[vals > 1e-9]
        out[sphi] = float(sel.mean() / sphi)
        print("  S1.8 sphi=%.0e  mean/sphi=%.4f  median/sphi=%.4f (pred %.4f, %.4f)"
              % (sphi, sel.mean() / sphi, float(np.median(sel)) / sphi,
                 math.sqrt(math.pi) / 2, math.sqrt(math.log(2))), flush=True)
    return out


def main(quick, outdir=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = outdir or os.path.join(here, "results_full" if not quick else "results_quick"); os.makedirs(res, exist_ok=True)
    print("== 05_damping ==", flush=True)
    rows = table2(quick)
    with open(os.path.join(res, "table2_damping.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    reversal(quick)
    growth(quick)
    print("05 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    main(a.quick, a.outdir)
