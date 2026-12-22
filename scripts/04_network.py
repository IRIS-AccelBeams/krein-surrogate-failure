# -*- coding: utf-8 -*-
"""04_network.py -- Fig. 2 / SM-3: per-seed archive check.

Default: verifies the archived results/fig2_per_seed.csv (8 seeds 9101-9108).
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def verify():
    p = os.path.join(HERE, "results", "fig2_per_seed.csv")
    if not os.path.exists(p):
        print("  results/fig2_per_seed.csv missing")
        return
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("  n seeds:", len(rows))
    for r in rows:
        print("   seed %s: ols |u2|=%.3e net |u2|=%.3e comp |u2|=%.3e  rho=%.5f/%.5f"
              % (r["seed"], abs(float(r["ols_u2"])), abs(float(r["net_u2"])),
                 abs(float(r["comp_u2"])), float(r["ols_rho"]), float(r["net_rho"])))
    ols_flag = sum(float(r["ols_rho"]) > 1 + 1e-12 for r in rows)
    net_flag = sum(float(r["net_rho"]) > 1 + 1e-12 for r in rows)
    comp_flag = sum(float(r["comp_rho"]) > 1 + 1e-12 for r in rows)
    ols_med = float(np.median([abs(float(r["ols_u2"])) for r in rows]))
    net_med = float(np.median([abs(float(r["net_u2"])) for r in rows]))
    print("  flags: OLS %d/8, separable %d/8, phase-complete %d/8;  median |u2|: %.2e / %.2e"
          % (ols_flag, net_flag, comp_flag, ols_med, net_med))


def main(args):
    print("== 04_network ==", flush=True)
    verify()
    print("04 done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--outdir", default=None)
    main(ap.parse_args())
