# -*- coding: utf-8 -*-
"""04_network.py -- Fig. 2 / SM-3: per-seed archive check.

Default: verifies the archived results/fig2_per_seed.csv (8 seeds 9101-9108).
If results/fig2_jacobians.csv is present, the spectral radius and the three
components are recomputed independently from the exported fixed-point Jacobians
and compared with the per-seed table; the wedge count of the phase-complete
model (u1^2 > u0^2, u2 removed) is reported (expected 3/8).
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import krein as K


def _M0():
    """Nominal map of Fig. 2: R(0.21) (+) R(0.79)."""
    j2 = np.array([[0.0, 1.0], [-1.0, 0.0]])
    c21, s21 = math.cos(2 * math.pi * 0.21), math.sin(2 * math.pi * 0.21)
    c79, s79 = math.cos(2 * math.pi * 0.79), math.sin(2 * math.pi * 0.79)
    r21 = np.array([[c21, s21], [-s21, c21]])
    r79 = np.array([[c79, s79], [-s79, c79]])
    return np.block([[r21, np.zeros((2, 2))], [np.zeros((2, 2)), r79]])


def verify():
    p = os.path.join(HERE, "results", "fig2_per_seed.csv")
    if not os.path.exists(p):
        print("  results/fig2_per_seed.csv missing")
        sys.exit(1)
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    seeds = [r["seed"] for r in rows]
    print("  n seeds:", len(rows))
    if len(rows) != 8 or len(set(seeds)) != 8:
        print("  ERROR: need 8 unique seeds; got %d (%d unique)" % (len(rows), len(set(seeds))))
        sys.exit(1)
    for r in rows:
        for k in ("ols_u2", "net_u2", "ols_rho", "net_rho", "comp_u2", "comp_rho"):
            if not math.isfinite(float(r[k])):
                print("  ERROR: non-finite value in seed", r["seed"], k)
                sys.exit(1)
        print("   seed %s: ols |u2|=%.3e net |u2|=%.3e comp |u2|=%.3e  rho=%.5f/%.5f/%.5f"
              % (r["seed"], abs(float(r["ols_u2"])), abs(float(r["net_u2"])),
                 abs(float(r["comp_u2"])), float(r["ols_rho"]), float(r["net_rho"]),
                 float(r["comp_rho"])))
    ols_flag = sum(float(r["ols_rho"]) > 1 + 1e-12 for r in rows)
    net_flag = sum(float(r["net_rho"]) > 1 + 1e-12 for r in rows)
    comp_flag = sum(float(r["comp_rho"]) > 1 + 1e-12 for r in rows)
    ols_med = float(np.median([abs(float(r["ols_u2"])) for r in rows]))
    net_med = float(np.median([abs(float(r["net_u2"])) for r in rows]))
    print("  table recount: OLS %d/8, separable %d/8, phase-complete %d/8;  median |u2|: %.5f / %.2e"
          % (ols_flag, net_flag, comp_flag, ols_med, net_med))

    jp = os.path.join(HERE, "results", "fig2_jacobians.csv")
    if not os.path.exists(jp):
        print("  (no fig2_jacobians.csv: table-level check only)")
        return
    with open(jp, encoding="utf-8") as f:
        jr = list(csv.DictReader(f))
    seeds_j = sorted(set(r["seed"] for r in jr))
    models = sorted(set(r["model"] for r in jr))
    print("  Jacobian archive: %d rows, seeds %s..%s, models %s"
          % (len(jr), seeds_j[0], seeds_j[-1], ",".join(models)))
    if len(jr) != 16 or len(seeds_j) != 8 or models != ["SympNet4", "SympNet4C"]:
        print("  ERROR: Jacobian archive is not 8 seeds x 2 models")
        sys.exit(1)
    by = {(r["seed"], r["model"]): r for r in jr}
    u_by = {}
    bad = 0
    for r in rows:
        sd = r["seed"]
        for model, uk, rk in (("SympNet4", "net_u2", "net_rho"), ("SympNet4C", "comp_u2", "comp_rho")):
            row = by[(sd, model)]
            J = np.array([float(row["J%d%d" % (i, j)]) for i in range(4) for j in range(4)]).reshape(4, 4)
            if not np.all(np.isfinite(J)):
                print("  ERROR: non-finite Jacobian", sd, model)
                bad += 1
                continue
            rho = float(np.max(np.abs(np.linalg.eigvals(J))))
            M0 = np.array([[float(row["M0_%d%d" % (i, j)]) for j in range(4)]
                           for i in range(4)])
            u = K.phase_components(J, M0, log=True, first_order=False)
            np.testing.assert_allclose(u, [float(row["u%d" % i]) for i in range(3)],
                                       rtol=0, atol=1e-12)
            np.testing.assert_allclose(rho, float(row["rho"]), rtol=0, atol=1e-12)
            if int(rho > 1 + 1e-12) != int(row["flag"]):
                raise ValueError("Flag mismatch for %s, %s" % (sd, model))
            u_by[(sd, model)] = u
            # loose rounding comparison with the old plotted table
            du = abs(abs(u[2]) - abs(float(r[uk])))
            if du > 5e-5 or abs(rho - float(r[rk])) > 5e-5:
                print("  WARN: row mismatch", sd, model, "du=%.2e drho=%.2e" % (du, abs(rho - float(r[rk]))))
                bad += 1
    nw = sum(1 for sd in seeds_j if u_by[(sd, "SympNet4C")][1] ** 2 > u_by[(sd, "SympNet4C")][0] ** 2)
    if nw != 3:
        bad += 1
    print("  recomputed from J: wedge count (SympNet4C, u1^2>u0^2) = %d/%d" % (nw, len(seeds_j)))
    if bad:
        print("  Jacobian cross-check: %d mismatches" % bad)
        sys.exit(1)
    print("  Jacobian cross-check: OK")



def main(args):
    print("== 04_network ==", flush=True)
    verify()
    print("04 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    main(ap.parse_args())
