# -*- coding: utf-8 -*-
"""06_sps.py -- Fig. 3 and SM-4 (CERN SPS 4D turn-by-turn).

Usage:  python 06_sps.py --sps-file external_data/083_BPH.60408.txt [--quick]

The 60 windows are analysed with a two-half cross fit: the reference map of the
first 30 windows is fitted from the last 1500 turns and vice versa.  The scan
uses the plus convention |u0 + 2*pi*delta| < R, R = sqrt(u1^2+u2^2).

If the raw file is absent (default path), the script falls back to
results/sps_60windows_summary.csv.  An explicitly supplied --sps-file that does
not exist is an error.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import krein as K

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOI = "10.5281/zenodo.8278600"


def build(win):
    h1, h2, v1, v2 = win[:, 0], win[:, 1], win[:, 2], win[:, 3]
    return np.column_stack([h1 / h1.std(), h2 / h2.std(), v1 / v1.std(), v2 / v2.std()])


def fit(Z):
    A = Z[0::2]; B = Z[1::2]
    m = min(len(A), len(B))
    M, *_ = np.linalg.lstsq(A[:m], B[:m], rcond=None)
    return M.T


def zvec(M, Mref):
    H = -K.OM @ K.proj_sp(K.logm(M @ np.linalg.inv(Mref)))
    return np.array([float(np.sum(H * E)) for E in K.E])


def build_exact(win):
    """Exact two-point reconstruction: measured delta-psi and r_BPM."""
    h1, h2, v1, v2 = win[:, 0], win[:, 1], win[:, 2], win[:, 3]
    ch = math.cos(math.radians(90.1)); sh = math.sin(math.radians(90.1))
    cv = math.cos(math.radians(89.9)); sv = math.sin(math.radians(89.9))
    cols = [h1, (h2 / 0.995 - h1 * ch) / sh, v1, (v2 / 0.999 - v1 * cv) / sv]
    return np.column_stack([c / c.std() for c in cols])


def scan_counts(u, delta):
    """Cone criterion with the plus convention: |u0 + 2*pi*delta| < sqrt(u1^2+u2^2)."""
    R = np.hypot(u[:, 1], u[:, 2])
    return float(np.mean(np.abs(u[:, 0] + 2.0 * math.pi * delta) < R))


def _windows(data, W=50):
    nwin = data.shape[0] // W
    return nwin, [data[w * W:(w + 1) * W] for w in range(nwin)]


def crossfit_Z(data, build_fn=build, W=50, nwin=None):
    """Two-half cross fit: windows 0..nwin/2-1 use the second-half reference, the rest
    use the first-half reference."""
    n = data.shape[0]
    if nwin is None:
        nwin = n // W
    half = n // 2
    Mref_A = fit(build_fn(data[:half]))
    Mref_B = fit(build_fn(data[half:]))
    Z = []
    for w in range(nwin):
        Mw = fit(build_fn(data[w * W:(w + 1) * W]))
        Mref = Mref_B if w < nwin // 2 else Mref_A
        Z.append(zvec(Mw, Mref))
    return np.array(Z)


def analyse(spsfile):
    data = np.loadtxt(spsfile, skiprows=1)
    n, W = data.shape[0], 50
    nwin = n // W
    Z = crossfit_Z(data, build, W, nwin)
    sd = Z.std(axis=0)                      # ddof = 0
    sdc = math.sqrt(0.5 * (sd[1] ** 2 + sd[2] ** 2))
    sphi = sdc / math.sqrt(2.0)
    eta = float(Z[:, 0].var() / (0.5 * (Z[:, 1].var() + Z[:, 2].var())))
    P0 = scan_counts(Z, 0.0)
    out = []
    for npt, rng_ in ((41, 0.026), (51, 0.025)):
        d = np.linspace(-rng_, rng_, npt)
        P = np.array([scan_counts(Z, x) for x in d])
        area = float(K.TRAPZ(P, d))
        out.append(dict(n_points=npt, peak=float(P.max()), d_peak=float(d[int(P.argmax())]),
                        area=area, ratio=area / (sphi / math.sqrt(math.pi))))
    # global one-step residual asymmetry (A_x/A_y)
    Zg = build(data)
    B, *_ = np.linalg.lstsq(Zg[:-1], Zg[1:], rcond=None)
    R = Zg[1:] - Zg[:-1] @ B
    Ax = float(R[:, 0].var() + R[:, 1].var()); Ay = float(R[:, 2].var() + R[:, 3].var())

    def area_of(idx):
        Zs = Z[idx]
        sd2 = Zs.std(axis=0)
        s2 = math.sqrt(0.5 * (sd2[1] ** 2 + sd2[2] ** 2)); sp2 = s2 / math.sqrt(2.0)
        d = np.linspace(-0.025, 0.025, 51)
        P2 = np.array([scan_counts(Zs, x) for x in d])
        return float(K.TRAPZ(P2, d) / (sp2 / math.sqrt(math.pi)))

    splits = (area_of(np.arange(nwin // 2)), area_of(np.arange(nwin // 2, nwin)))
    quarters = tuple(area_of(np.arange(q * (nwin // 4), (q + 1) * (nwin // 4))) for q in range(4))
    # exact two-point reconstruction (SM S4.1 self-check)
    Zx = crossfit_Z(data, build_exact, W, nwin)
    sdx = Zx.std(axis=0)
    sdcx = math.sqrt(0.5 * (sdx[1] ** 2 + sdx[2] ** 2))
    etax = float(Zx[:, 0].var() / (0.5 * (Zx[:, 1].var() + Zx[:, 2].var())))
    P0x = scan_counts(Zx, 0.0)
    cov = np.cov(Z.T, ddof=1)
    return dict(Z=Z, eta=eta, sphi=sphi, P0=P0, sd=sd, mean=Z.mean(axis=0), cov=cov,
                scans=out, Ax_over_Ay=Ax / Ay, split=splits, quarters=quarters,
                exact=(etax, sdcx / math.sqrt(2.0), P0x))


def main(quick, spsfile, outdir=None, explicit=False):
    res = outdir or os.path.join(HERE, "results_full" if not quick else "results_quick")
    os.makedirs(res, exist_ok=True)
    print("== 06_sps ==", flush=True)
    if spsfile and os.path.exists(spsfile):
        print("  branch: raw SPS data (%s)" % spsfile)
        r = analyse(spsfile)
        with open(os.path.join(res, "sps_60windows_summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["window", "u0", "u1", "u2"])
            for i, z in enumerate(r["Z"]):
                w.writerow([i] + ["%.6e" % x for x in z])
        print("  eta=%.6f  sphi=%.6f  P(0)=%.4f  Ax/Ay=%.2f  split=%.4f/%.4f  quarters=%s"
              % (r["eta"], r["sphi"], r["P0"], r["Ax_over_Ay"], *r["split"],
                 "/".join("%.4f" % q for q in r["quarters"])))
        print("  exact two-point: eta=%.6f  sphi=%.6f  P(0)=%.4f" % r["exact"])
        for s in r["scans"]:
            print("  scan %d pts: peak %.4f at d=%.5f  area=%.6f  ratio=%.6f"
                  % (s["n_points"], s["peak"], s["d_peak"], s["area"], s["ratio"]))
        with open(os.path.join(res, "sps_scan_summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(r["scans"][0].keys())); w.writeheader()
            for s in r["scans"]: w.writerow(s)
    else:
        if explicit:
            print("  ERROR: --sps-file %r not found; refusing to fall back silently." % spsfile)
            sys.exit(2)
        print("  branch: archived summary (raw SPS file missing)")
        print("  Download the CERN SPS dataset (doi:%s) and pass --sps-file." % DOI)
        p = os.path.join(HERE, "results", "sps_60windows_summary.csv")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            Z = np.array([[float(r["u0"]), float(r["u1"]), float(r["u2"])] for r in rows])
            print("  archived summary: n=%d  sd=(%.4f, %.4f, %.4f)"
                  % (len(rows), *Z.std(axis=0)))
            sdc = math.sqrt(0.5 * (Z[:, 1].var() + Z[:, 2].var()))
            sphi = sdc / math.sqrt(2.0)
            eta = Z[:, 0].var() / (0.5 * (Z[:, 1].var() + Z[:, 2].var()))
            P0 = scan_counts(Z, 0.0)
            print("  eta=%.6f  P(0)=%.4f  sphi=%.6f" % (eta, P0, sphi))
            for npt, rg in ((41, 0.026), (51, 0.025)):
                d = np.linspace(-rg, rg, npt)
                P = np.array([scan_counts(Z, x) for x in d])
                area = float(K.TRAPZ(P, d))
                print("  scan %d pts: peak %.4f  area %.6f  ratio %.6f"
                      % (npt, P.max(), area, area / (sphi / math.sqrt(math.pi))))
    print("06 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sps-file", default=None)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    spsf = a.sps_file if a.sps_file else os.path.join(HERE, "external_data", "083_BPH.60408.txt")
    main(a.quick, spsf, a.outdir, explicit=bool(a.sps_file))
