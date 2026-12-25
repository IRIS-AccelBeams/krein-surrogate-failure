# -*- coding: utf-8 -*-
"""08_half_interface.py -- generic transplant interface for a user-supplied one-turn map.

NO HALF lattice file is included.  The caller supplies F_real (a callable acting on
an (N,4) array of (x, p_x, y, p_y)) and R_true (the 4x4 linear rotation at the
native working point).  The transplanted map is

    F_delta(z) = R_delta R_true^{-1} F_real(z),   R_delta = R(nu_x+d/2) (+) R(nu_y+d/2).

The synthetic test map below stands in for the real HALF map (a linear rotation plus
a cubic kick); the HALF statistics quoted in the paper are collected in
results/half_summary.csv (values copied from the paper; the HALF lattice is not part
of this package).

The skew-quadrupole test inserts the thin quadrupole at the quadrature phase
psi_x + psi_y = pi/2 (0.25 turns), i.e. with the phase transport of the original HALF
experiment:  F_k = F . R(-px,-py) K R(px,py),  px = py = 0.125.  With that transport the
relative generator of the inserted coupling lies along E_2 (u_2 = O(k_s), u_1 = 0);
inserting K directly at the observation point would instead put it along E_1.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import krein as K


def rot2(th):
    return np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])


def R_true_of(nx, ny):
    return np.block([[rot2(2 * math.pi * nx), np.zeros((2, 2))],
                     [np.zeros((2, 2)), rot2(2 * math.pi * ny)]])


def synthetic_F(sext=0.0):
    """A synthetic 4D map: linear rotation plus a cubic kick."""
    R = R_true_of(0.21, 0.21)

    def F(z):
        q = z.copy()
        q[:, 1] = q[:, 1] + sext * (q[:, 0] ** 3)
        q[:, 3] = q[:, 3] + sext * (q[:, 2] ** 3)
        return q @ R.T

    return F


def transplant(F_real, R_true, nx, ny):
    Rt = np.linalg.inv(R_true)
    Rd = R_true_of(nx, ny)

    def F(z):
        return (Rd @ Rt @ F_real(z).T).T

    return F, Rd


def area_test(F_real, R_true, n=2000, r0=1e-4, sig=1e-5, reps=80, quick=True, seed=2026):
    rng = np.random.default_rng(seed)
    ds = np.linspace(-4e-3, 4e-3, 17) if not quick else np.linspace(-4e-3, 4e-3, 9)
    Ps = []
    for d in ds:
        Fd, Rd = transplant(F_real, R_true, 0.30 + d / 2.0, 0.70 + d / 2.0)
        cnt = 0
        for _ in range(reps):
            X = rng.normal(0.0, r0, size=(n, 4))
            Y = Fd(X) + rng.normal(0.0, sig, size=(n, 4))
            B, *_ = np.linalg.lstsq(X, Y, rcond=None)
            M = K.cayley_project(B.T)
            cnt += int(K.is_unstable(M))
        Ps.append(cnt / reps)
    area = float(K.TRAPZ(Ps, ds))
    return ds, np.array(Ps), area


def skew_quad_test(F, Rd, n=2000, r0=1e-4, sig=1e-5, reps=40, ks=2e-3, seed=7,
                   px=0.125, py=0.125):
    """Insert a thin skew quadrupole at the quadrature phase (psi_x+psi_y = pi/2).

    Phase transport, as in the original HALF experiment: the quadrupole sits px,py
    turns away from the observation point, so F_k = F . R(-px,-py) K R(px,py)
    (px = py = 0.125, i.e. 0.25 turns of sum phase).  Inserting K directly at the
    observation point would put the generator along E_1 instead of E_2.
    """
    rng = np.random.default_rng(seed)
    Ks = np.eye(4); Ks[1, 2] = ks; Ks[3, 0] = ks
    Keff = R_true_of(-px, -py) @ Ks @ R_true_of(px, py)

    def Fk(z):
        return F((Keff @ z.T).T)

    hit = 0
    for _ in range(reps):
        X = rng.normal(0.0, r0, size=(n, 4))
        Y = Fk(X) + rng.normal(0.0, sig, size=(n, 4))
        B, *_ = np.linalg.lstsq(X, Y, rcond=None)
        hit += int(K.is_unstable(K.cayley_project(B.T)))
    return hit / reps


def main(quick, outdir=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = outdir or os.path.join(here, "results_full" if not quick else "results_quick"); os.makedirs(res, exist_ok=True)
    print("== 08_half_interface ==", flush=True)
    F0 = synthetic_F(sext=0.0)
    Rt = R_true_of(0.21, 0.21)
    Fd, Rd = transplant(F0, Rt, 0.30, 0.70)
    ds, Ps, area = area_test(F0, Rt, quick=quick)
    print("  synthetic area (no sextupole): area=%.3e" % area)
    print("  skew-quad flag rate (synthetic): %.2f" % skew_quad_test(Fd, Rd, reps=40 if quick else 200))
    rows = [
        dict(quantity="P(0) at (0.30,0.70), sextupoles off", value="0.705", stat="0.032", note="paper summary; 200 estimates; HALF lattice (not included)"),
        dict(quantity="area ratio, 17 detunings, sextupoles off", value="1.003", stat="", note="paper summary; HALF lattice (not included)"),
        dict(quantity="skew quad k_s=2e-3, linear estimator", value="4/4", stat="", note="paper summary; HALF lattice (not included)"),
        dict(quantity="skew quad k_s=2e-3, network", value="1/4", stat="", note="paper summary; HALF lattice (not included)"),
        dict(quantity="spectral radius after skew insertion", value="1.0010", stat="", note="paper summary; HALF lattice (not included)"),
    ]
    with open(os.path.join(res, "half_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(res, "08_synthetic_area.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["delta", "P"])
        for d, p in zip(ds, Ps): w.writerow(["%.5e" % d, "%.4f" % p])
    print("08 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    main(a.quick, a.outdir)
