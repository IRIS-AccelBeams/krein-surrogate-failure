# -*- coding: utf-8 -*-
"""reproduce.py -- command-line entry point for the reproducibility package.

    python reproduce.py --quick      (~1 min) small-sample checks -> results_quick/
    python reproduce.py --full       full verification runs -> results_full/
    python reproduce.py --quick --sps-file external_data/083_BPH.60408.txt   (optional)
    python reproduce.py --quick --outdir DIR redirect the output directory
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["01_probability.py", "02_estimators.py", "03_learning.py", "04_network.py",
           "05_damping.py", "06_sps.py", "07_froeschle.py", "08_half_interface.py"]


def run(script, quick, extra=()):
    cmd = [sys.executable, os.path.join(HERE, "scripts", script)] + (["--quick"] if quick else []) + list(extra)
    t0 = time.time()
    print("\n>>> " + " ".join([os.path.basename(cmd[1])] + cmd[2:]), flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    print("<<< %s: exit %d in %.1f s" % (script, r.returncode, time.time() - t0), flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--sps-file", default="")
    ap.add_argument("--outdir", default="")
    a = ap.parse_args()
    if not (a.quick or a.full):
        ap.error("choose --quick or --full")
    if a.outdir:
        dest = os.path.normcase(os.path.realpath(os.path.join(HERE, a.outdir)))
        archive = os.path.normcase(os.path.realpath(os.path.join(HERE, "results")))
        if dest == archive or dest.startswith(archive + os.sep):
            ap.error("choose an output directory outside the archived results/ directory")
    quick = a.quick and not a.full
    t0 = time.time()
    rc = 0
    for s in SCRIPTS:
        extra = []
        if s == "06_sps.py" and a.sps_file:
            extra = ["--sps-file", a.sps_file]
        if a.outdir:
            extra += ["--outdir", a.outdir]
        rc |= run(s, quick, extra)
    print("\ntotal %.1f s, worst exit %d" % (time.time() - t0, rc))
    sys.exit(1 if rc else 0)


if __name__ == "__main__":
    main()
