# Minimal reproducibility package & spectral-stability benchmark

Companion code and summary data for *Persistent failure of learned Hamiltonian
surrogates at Krein resonances*.

## What is here

| path | content |
|---|---|
| `krein.py` | common kernel: collision-subspace generators `E0,E1,E2` / `X0,X1,X2`, Cayley projection to Sp(4), Sp(4) Gauss-Newton group fit, full-spectrum stability flag, `evaluate_stability()` interface |
| `reproduce.py` | command-line driver (`--quick`, `--full`) |
| `scripts/01…08` | per-topic verification scripts (Fig. 1, Fig. 2 data, SPS Fig. 3, damping, Froeschlé, HALF interface) |
| `results/` | archived plotting data, saved model outputs, and independent simulation checks (see the table below) |

## Install and run

```bash
pip install -r requirements.txt          # numpy only (torch not required)
python reproduce.py --quick              # ~18 s, small-sample checks -> results_quick/
python reproduce.py --full               # ~180 s on the reference machine, full checks -> results_full/
python reproduce.py --quick --outdir DIR # optional: write all outputs to DIR
# CERN SPS data (not included):
python reproduce.py --quick --sps-file external_data/083_BPH.60408.txt
```

By default the driver writes to `results_quick/` or `results_full/`. An explicit
`--outdir` is resolved relative to the package root by the driver. Keep all
standalone scripts' output directories separate from `results/`. The network
check is read-only. If no raw SPS record is supplied, the SPS check reads
the archived window table and prints the scan statistics.

Measured on this machine (Windows 11, Python 3.14.11, numpy 2.5.4, CPU): `--quick` 17.4 s, `--full` 180.3 s (01: 82.9 s, 02: 44.9 s, 03: 32.9 s, 05: 5.0 s,
06: 0.2 s, 07: 8 s, 08: 0.7 s; 04: 0.2 s). No GPU required.

**Tested environment**: Python 3.14.11, numpy 2.5.4 (Windows 11, CPU).
The verification scripts require NumPy >= 1.26 and the Python standard library.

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
| `04_network.py` | Fig. 2 per-seed archive check (8 seeds 9101-9108) + Jacobian cross-check |
| `05_damping.py` | SM S1.7 Table II; h=sigma_phi reversal; SM S1.8 growth rate |
| `06_sps.py` | Fig. 3 / SM-4 (CERN SPS); two-half cross fit, plus-convention scan |
| `07_froeschle.py` | SM-6 Table IX; r0=0.10; K*; b=0; X=0.5 and X=1.5 |
| `08_half_interface.py` | generic transplant `F_delta = R_delta R_true^{-1} F_real`; area test; skew-quad insertion |

## Benchmarking your own surrogate

The same kernel can diagnose learned one-turn maps against the Krein resonance:

```python
import numpy as np
import krein as K

# M_true: stable 4x4 reference at the sum resonance
# M_est:  array of shape (N, 4, 4) of learned symplectic surrogates
report = K.evaluate_stability(M_est, M_true, detuning=0.0, threshold=0.0, truth_unstable=False, return_components=True)
print(report["false_alarm_rate"], report["eta"], report["eq1_at_detuning"])
```

The convenience interface uses first-order components. For Fig. 2 use the matrix logarithm in `04_network.py`. The cone and analytic benchmarks refer to zero growth threshold.

## License

Code: MIT; Summary data (in `results/`): CC BY 4.0. See `LICENSE`.

## Scope / caveats

* `results/fig2_jacobians.csv` holds the fixed-point Jacobians `J_fit` (4x4, double
  precision) for the 8 seeds x 2 models at coupling `c=0.02`: columns `seed, model,
  coupling_case, J00..J33, M0_00..M0_33, u0, u1, u2, rho, flag`. Coordinates are
  `(x, p_x, y, p_y)`; the components are read from the relative generator
  `u_k = < -Omega proj_sp(log(J M0^{-1})), E_k >`. `rho = max|eig(J)|`, `flag = rho > 1+1e-12`. `04_network.py`
  recomputes `rho` and `u` from these Jacobians and checks the wedge count
  `u1^2 > u0^2` (after removing `u2`) = 3/8 for `SympNet4C`.
* `04_network.py` verifies the archived per-seed table and (if `results/fig2_jacobians.csv` is present) cross-checks it from the exported Jacobians; it does **not** retrain
  the networks (a full retrain is 8 seeds x 2 architectures at 6400 samples,
  1500 Adam epochs, which is ~30 s/model on this CPU). The archived training
  configuration: `SympNet4(4, hidden=64)` (potential kick `H` = 2-hidden-layer
  tanh MLP, per-plane rotation `theta`, skew `k=tanh(ks)`) and the
  phase-complete variant `SympNet4C` adding the `G2 = Omega E2` layer
  `exp(k2 Omega E2)` with `G2 = Omega @ E2` (`a=cosh(k2/2)`, `b=2 sinh(k2/2)`,
  `out -> a*out + b*(out @ G2.T)`);
  Adam, lr 3e-3, 1500 epochs, `r0=0.2`, `sigma=0.02`, `n=6400`, seeds 9101-9108.
  Measured here: ~30 s/model for the 16-model sweep.
* `torch` is not required for `--quick`/`--full`.

## Archived values and independent simulations

`results/` includes both original figure data and independent checks. Full runs
use the sizes below. Quick runs check execution with smaller samples.
A different Monte Carlo draw can change the counts. In the Froeschlé example
the numerical choice of a basis in a degenerate eigenspace can also change
the finite sample across platforms.

| Paper item | Saved data and scope | Verification |
|---|---|---|
| Fig. 1(a), main panel | `fig1_data.csv` contains the 35 plotted points. | `01_probability.py` uses a separate random stream, 600 estimates per point. |
| Fig. 1(b), Table III | `table3_flatbeam.csv` gives five beam ratios. | `02_estimators.py` fits 150 random designs per ratio at (0.20, 0.80), weighted by the sample Gram matrix through its Cholesky factor. |
| Fig. 1(c), S2.2 | `fig1c_paired.csv` is an independent simulation. The paper reports the fixed-design comparison at (0.30, 0.70). | `02_estimators.py` uses fresh random inputs at (0.20, 0.80) and a fixed population weight, 20,000 repetitions per signal. The Rice integral and projected-data bound are in `02_rice_closed_form.csv` and `02_np_bound.csv`. |
| Fig. 2, S3 | `fig2_per_seed.csv` and `fig2_jacobians.csv` are saved outputs at c = 0.02. | `04_network.py` checks eight seeds for each network, including the three flags after removing u2. Training and the zero-coupling controls are outside the archive. |
| Fig. 3, Tables VII–VIII | `sps_60windows_summary.csv` and `sps_scan_summary.csv` cover one record. | Supply the original file to `06_sps.py` for the cross-fit, two-point reconstruction and split checks. The fallback uses saved components for the two scans. |
| End Matter, S1.3 | `01_exact_peaks.csv`, `01_shape.json`, `01_inverse.csv` | `01_probability.py` checks four sum-line peaks and five inverse targets. The half-integer peak and half-width statistics are independent simulations. The twelve-point half-integer scan is outside the package. |
| Fig. S1 | `01_figS1_band.csv` contains 41 points on the panel (a) profile. | `01_probability.py` checks panel (a) only. |
| Table I | `01_sp6.csv` is a partial independent check. | Generic perturbations at two amplitudes, 4000 samples per point. The paper compares two populations at three amplitudes with 6000 samples per point. |
| Table II and S1.8 | `table2_damping.csv` includes the analytical columns and an independent simulation. | `05_damping.py` also checks the positive-threshold reversal and conditional growth rates. |
| Table V and S2.5 | `table5_rollout.csv` gives five horizons with and without input noise. | `03_learning.py` uses 1000 fits per setting. |
| Table VI | `table6_kappa.csv` contains kappa, P_FI, prediction and ridge P_FI (columns 1, 2, 3 and 7). | `03_learning.py` independently simulates null cases. Ridge entries are available at kappa = 1, 4, 8. Columns 4–6 require a true signal and are outside the script. |
| S5.1 | The fixed-design Gaussian comparison in the paper uses 3000 trials per point. | `01_probability.py` checks random designs with 2000 trials for each of five noise laws. |
| Table IX and SM-6 | `table9_froeschle.csv` and `froeschle_detuning.csv` cover the peak and six detunings. | `07_froeschle.py` also runs separate finite-radius checks, including the n = 64 diagnostics and r0 = 0.10. |
| SM-6 scaling | The archived X = 0.5 probabilities (0.390–0.435) in `froeschle_scaling.csv` come from an independent check. | `07_froeschle.py` checks X = 0.5 and X = 1.5. |
| HALF | `half_summary.csv` contains the quoted lattice results. | `08_half_interface.py` copies the reported values into its summary. It computes `08_synthetic_area.csv` and a skew test on a synthetic map. The actual lattice is not distributed. |
