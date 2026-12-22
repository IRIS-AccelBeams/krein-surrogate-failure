# -*- coding: utf-8 -*-
"""06_sps.py -- Fig. 3 and SM-4 (CERN SPS 4D turn-by-turn).

Usage:  python 06_sps.py --sps-file external_data/083_BPH.60408.txt [--quick]

If the raw file is absent, the script falls back to results/sps_60windows_summary.csv
and prints the CERN download pointer (doi:10.5281/zenodo.8278600).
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


def analyse(spsfile):
    data = np.loadtxt(spsfile, skiprows=1)
    n, W = data.shape[0], 50
    nwin = n // W
    Mref = fit(build(data[n // 2:]))
    Z = np.array([zvec(fit(build(data[w * W:(w + 1) * W])), Mref) for w in range(nwin)])
    sdc = math.sqrt(0.5 * (Z[:, 1].var() + Z[:, 2].var()))
    sphi = sdc / math.sqrt(2.0)
    Zn = Z / sdc
    eta = Z[:, 0].var() / (0.5 * (Z[:, 1].var() + Z[:, 2].var()))
    P0 = float(np.mean(Zn[:, 0] ** 2 < Zn[:, 1] ** 2 + Zn[:, 2] ** 2))
    # scan
    out = []
    for npt, rng_ in ((41, 0.026), (51, 0.025)):
        d = np.linspace(-rng_, rng_, npt)
        aa = math.sqrt(2) * math.pi * d / sphi
        P = np.array([float(np.mean((x - Zn[:, 0]) ** 2 < Zn[:, 1] ** 2 + Zn[:, 2] ** 2)) for x in aa])
        area = float(K.TRAPZ(P, d))
        out.append(dict(n_points=npt, peak=float(P.max()), d_peak=float(d[int(P.argmax())]),
                        area=area, ratio=area / (sphi / math.sqrt(math.pi))))
    # global one-step residual asymmetry (A_x/A_y)
    Zg = build(data)
    B, *_ = np.linalg.lstsq(Zg[:-1], Zg[1:], rcond=None)
    R = Zg[1:] - Zg[:-1] @ B
    Ax = float(R[:, 0].var() + R[:, 1].var()); Ay = float(R[:, 2].var() + R[:, 3].var())
    # split-half area ratio
    def area_of(idx):
        Zs = Z[idx]
        sdc2 = math.sqrt(0.5 * (Zs[:, 1].var() + Zs[:, 2].var())); sp2 = sdc2 / math.sqrt(2.0)
        Zn2 = Zs / sdc2
        d = np.linspace(-0.025, 0.025, 51); a2 = math.sqrt(2) * math.pi * d / sp2
        P2 = np.array([float(np.mean((x - Zn2[:, 0]) ** 2 < Zn2[:, 1] ** 2 + Zn2[:, 2] ** 2)) for x in a2])
        return float(K.TRAPZ(P2, d) / (sp2 / math.sqrt(math.pi)))
    half = area_of(np.arange(nwin // 2)); half2 = area_of(np.arange(nwin // 2, nwin))
    return dict(Z=Z, eta=eta, sphi=sphi, P0=P0, scans=out, Ax_over_Ay=Ax / Ay,
                split=(half, half2))


def main(quick, spsfile, outdir=None):
    res = outdir or os.path.join(HERE, "results" if not quick else "results_quick"); os.makedirs(res, exist_ok=True)
    print("== 06_sps ==", flush=True)
    if spsfile and os.path.exists(spsfile):
        r = analyse(spsfile)
        with open(os.path.join(res, "sps_60windows_summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["window", "u0", "u1", "u2"])
            for i, z in enumerate(r["Z"]):
                w.writerow([i] + ["%.6e" % x for x in z])
        print("  eta=%.2f  sphi=%.4f  P(0)=%.3f  Ax/Ay=%.2f  split=%.3f/%.3f"
              % (r["eta"], r["sphi"], r["P0"], r["Ax_over_Ay"], *r["split"]))
        for s in r["scans"]:
            print("  scan %d pts: peak %.3f at d=%.4f  area=%.5f  ratio=%.3f"
                  % (s["n_points"], s["peak"], s["d_peak"], s["area"], s["ratio"]))
        with open(os.path.join(res, "sps_scan_summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(r["scans"][0].keys())); w.writeheader()
            for s in r["scans"]: w.writerow(s)
    else:
        print("  raw SPS file missing; expecting results/sps_60windows_summary.csv")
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
            Zn = Z / sdc
            P0 = float(np.mean(Zn[:, 0] ** 2 < Zn[:, 1] ** 2 + Zn[:, 2] ** 2))
            print("  eta=%.2f  P(0)=%.3f  sphi=%.4f" % (eta, P0, sphi))
            for npt, rg in ((41, 0.026), (51, 0.025)):
                d = np.linspace(-rg, rg, npt)
                aa = math.sqrt(2) * math.pi * d / sphi
                P = np.array([float(np.mean((x - Zn[:, 0]) ** 2 < Zn[:, 1] ** 2 + Zn[:, 2] ** 2))
                              for x in aa])
                area = float(K.TRAPZ(P, d))
                print("  scan %d pts: peak %.3f  area %.5f  ratio %.3f"
                      % (npt, P.max(), area, area / (sphi / math.sqrt(math.pi))))
            nwin = len(Z)
            halves = []
            for idx in (np.arange(nwin // 2), np.arange(nwin // 2, nwin)):
                Zs = Z[idx]
                s2 = math.sqrt(0.5 * (Zs[:, 1].var() + Zs[:, 2].var()))
                sp2 = s2 / math.sqrt(2.0)
                d = np.linspace(-0.025, 0.025, 51)
                a2 = math.sqrt(2) * math.pi * d / sp2
                P2 = np.array([float(np.mean((x - (Zs[:, 0] / s2)) ** 2
                                             < (Zs[:, 1] / s2) ** 2 + (Zs[:, 2] / s2) ** 2))
                               for x in a2])
                halves.append(float(K.TRAPZ(P2, d) / (sp2 / math.sqrt(math.pi))))
            print("  split halves: %.3f / %.3f" % tuple(halves))
    print("06 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sps-file", default=os.path.join(HERE, "external_data", "083_BPH.60408.txt"))
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    main(a.quick, a.sps_file, a.outdir)
