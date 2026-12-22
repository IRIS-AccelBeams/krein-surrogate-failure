# P6 — Minimal reproducibility package & spectral-stability benchmark

Companion code and summary data for *Persistent failure of learned Hamiltonian
surrogates at Krein resonances*.

## What is here

| path | content |
|---|---|
| `krein.py` | common kernel: collision-subspace generators `E0,E1,E2` / `X0,X1,X2`, Cayley projection to Sp(4), Sp(4) Gauss-Newton group fit, full-spectrum stability flag, `evaluate_stability()` interface |
| `reproduce.py` | command-line driver (`--quick`, `--full`) |
| `scripts/01…08` | per-topic verification scripts (Fig. 1, Fig. 2 data, SPS Fig. 3, damping, Froeschlé, HALF interface) |
| `results/` | archived source-data CSV (Fig. 1 collapse, per-seed Fig. 2, SPS 60 windows, HALF summary) |

## Install and run

```bash
pip install -r requirements.txt          # numpy, matplotlib (torch not required)
python reproduce.py --quick              # ~18 s, small-sample checks -> results_quick/
python reproduce.py --full               # ~180 s, paper sample sizes -> results/
python reproduce.py --outdir DIR         # optional: write all outputs to DIR
# CERN SPS data (not included):
python reproduce.py --quick --sps-file external_data/083_BPH.60408.txt
```

`--quick` writes to `results_quick/` and never touches `results/`, which is the
frozen `--full` archive of the paper numbers. `--full` (re)writes `results/` by
default, so a reviewer can `git diff results/` after running it; pass `--outdir`
to keep the archive untouched. `04_network.py` and the `06_sps.py` fallback
branch always read from `results/` (read-only).

Measured on this machine (Windows 11, Python 3.14.11, numpy 2.5.4, matplotlib 3.11.2,
CPU): `--quick` 17.4 s, `--full` 180.3 s (01: 82.9 s, 02: 44.9 s, 03: 32.9 s, 05: 5.0 s,
06: 0.2 s, 07: 8 s, 08: 0.7 s; 04: 0.2 s). No GPU required.

**Tested environment**: Python 3.14.11, numpy 2.5.4, matplotlib 3.11.2 (Windows 11, CPU).
The requirement bounds (`numpy>=1.26`, `matplotlib>=3.8`) are deliberately loose so that
Python 3.10-3.12 environments can install them; only `numpy.linalg`,
`numpy.trapezoid`/`numpy.trapz` (via `krein.TRAPZ`) and `statistics.NormalDist` are used.

The CERN SPS turn-by-turn dataset (doi:10.5281/zenodo.8278600) is **not**
redistributed; download it from CERN and pass `--sps-file`. Without it,
`06_sps.py` falls back to `results/sps_60windows_summary.csv` and prints the
download pointer. The HALF lattice file is **not** included either;
`08_half_interface.py` is a generic transplant interface for a user-supplied
`(F_real, R_true)`.

## Map: scripts ↔ paper

| script | figure / table |
|---|---|
| `01_probability.py` | Fig. 1(a) collapse; Eq. (2) half line; End Matter shape / 5-target inverse; SM Table I (Sp(6)); SM Fig. S1 band; SM S5.1 non-Gaussian CLT |
| `02_estimators.py` | Fig. 1(b) + SM Table III; Fig. 1(c) + SM S2.2 (100:1 paired, matched shrinkage, group fit, NP bound); SM S1.4 general covariance; 10D orthogonality and 3.92 % Fisher ratio |
| `03_learning.py` | SM S2.5 Table V (rollout H); SM S2.6 Table VI (kappa) |
| `04_network.py` | Fig. 2 per-seed archive check (8 seeds 9101-9108) |
| `05_damping.py` | SM S1.7 Table II; h=sigma_phi reversal; SM S1.8 growth rate |
| `06_sps.py` | Fig. 3 / SM-4 (CERN SPS) |
| `07_froeschle.py` | SM-6 Table IX; r0=0.10; K*; b=0; X=0.5 and X=1.5 |
| `08_half_interface.py` | generic transplant `F_delta = R_delta R_true^{-1} F_real`; area test; skew-quad insertion |

## Benchmarking your own surrogate

The same kernel can diagnose learned one-turn maps against the Krein resonance:

```python
import numpy as np
import krein as K

# M_true: true 4x4 symplectic map at/near sum resonance
# M_est:  array of shape (N, 4, 4) of learned symplectic surrogates
report = K.evaluate_stability(M_est, M_true, detuning=0.0, return_components=True)
print(report["false_alarm_rate"], report["eta"], report["eq1_at_detuning"])
```

## License

Code: MIT; Summary data (in `results/`): CC BY 4.0. See `LICENSE`.

## Scope / caveats

* All quoted numbers are reproduced at the `--full` sample sizes and written to
  `results/*.csv`; small residual deviations are at the level of the quoted
  statistical errors.
* `04_network.py` verifies the archived per-seed table; it does **not** retrain
  the networks (a full retrain is 8 seeds x 2 architectures at 6400 samples,
  1500 Adam epochs, which is ~38 s/model on this CPU). The archived training
  configuration: `SympNet4(4, hidden=64)` (potential kick `H` = 2-hidden-layer
  tanh MLP, per-plane rotation `theta`, skew `k=tanh(ks)`) and the
  phase-complete variant `SympNet4C` adding `exp(k2 Omega E2)`
  (`a=cosh(k2/2)`, `b=2 sinh(k2/2)`, `out -> a out + b out E2^T`); Adam,
  lr 3e-3, 1500 epochs, `r0=0.2`, `sigma=0.02`, `n=6400`, seeds 9101-9108.
* `torch` is not required for `--quick`/`--full`.
