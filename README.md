# Certified feasible sets for sampled input/output requirements

Code and results that reproduce the experiments of the paper *Minimum-Norm Tube Corrections and Certified
Feasible Sets for Wymorian Input/Output Requirements* (submitted). The paper text is not part of this repository.

The method computes an inner approximation of the set of component values and initial states whose simulated
outputs stay within the tolerances of a sampled requirement. It has three steps: a minimum-norm correction that
reaches a feasible design (a witness), a reduced certificate that shapes a region around it, and a steered covering
rule that chooses the next start by the coverage it is expected to add per unit cost.

## Results at a glance

**Coverage over wall time** (Experiment 5, Duffing chain, tolerance 15 percent of the peak reference, 64 free
quantities). Valid coverage is the share of reference feasible designs within the median (left) and 0.1 quantile
(middle) distance of a method's output, counted only while the output's sampled bad fraction, the share of its
designs that violate the requirement (right), is at most 0.01. Hollow markers show the raw coverage of outputs above
that threshold. The steered rule of this work is valid from its first snapshot; the solution-space box becomes
valid only after it consolidates, and the product of polygons and level-set estimation (GP-LSE) stay invalid.

![Coverage and bad fraction over wall time](figures/e16v2_anytime_N16_duffing_eps0.15.png)

**Scaling with the problem size** (number of free quantities n, half of them initial states). (a) Share of starts
that reach a feasible design: minimum-norm correction against hard-min and soft-min margin ascent. (b) Certification
time of the full ellipsoid and of the reduced certificate. (c) Wall time to the first valid output and (d) to a valid
coverage of 0.25, for the steered rule, Sobol starts and the box, at a tolerance of 5 percent. Points that never
reached the target are not drawn.

![Scaling with the number of free quantities](figures/scaling.png)

The same coverage-over-time plot for the other 13 settings is in `figures/e16v2_anytime_N<masses>_<model>_eps<tolerance>.png`
(`duffing` or `dwell` for the double-well chain; 4, 8, 16 and 32 masses give n = 16, 32, 64 and 128).

## Reproduce

### 1. Environment

```bash
conda env create -f environment.yml
conda activate certified-feasible-sets
```

or `pip install -r requirements.txt` in a Python 3.12 environment. The level-set estimation (LSE) and
Gaussian-process steps use PyTorch; the wall times of the paper were measured with CUDA on an RTX 2050 laptop GPU,
and every other step runs on the CPU (AMD Ryzen 5 7535HS, at most 4 worker processes).

### 2. Run

```bash
bash regenerate_all.sh --list            # print every step and its command, in dependency order
bash regenerate_all.sh                   # run every step
bash regenerate_all.sh fig figscale      # redraw the two figures above from the stored results (seconds)
bash regenerate_all.sh e17 e18           # rerun only the named steps
PY=/path/to/python PYGPU=/path/to/cuda/python bash regenerate_all.sh e13 e16
```

`PY` is the interpreter for the CPU steps (default `python`), and `PYGPU` the one for the LSE and
Gaussian-process steps (default: `PY`). Several steps take hours (e13, e15, e16, e16v2, e19, e19ext). `e21` measures
wall time and should run alone on an idle machine. Wall times depend on the machine, so a rerun reproduces the
comparisons between methods rather than the absolute seconds.

### 3. Where the results are stored

The results of the paper's runs are committed, so any later step or figure can be rerun without repeating the long
steps. A rerun overwrites them.

| Path | Contents |
|---|---|
| `results/<file>.json` | raw results of each step (see the table below) |
| `results/regen_<step>.log` | console output of each step run through `regenerate_all.sh` (not committed) |
| `figures/` | figures written by `fig` and `figscale` (PNG committed, PDF written on each run) |

| Experiment | Step | Script | Output in `results/` |
|---|---|---|---|
| 1. Local step: correction against hard-min and soft-min ascent | `e2`, `e2base` | `e2_nonlinear_witness.py`, `e2_designset.py`, `e2_baseline.py` | `e2.json`, `e2_baseline.json` |
| 2. Dimension: spring-mass chains, cases A and C | `e3` | `e3_chain_scaling.py` | `e3.json` |
| 3. Reduced against full certificate | `e9`, `e11`, `e12` | `e9_reduced.py`, `e11_reduction_cost.py`, `e12_energy_curvature.py` | `e9_reduced.json`, `e11.json`, `e12*.json` |
| 4. Covering rules: Gaussian-process guide, Sobol starts, continuation | `e13`, `e14` | `e10_union_reduced.py`, `e14_gain_check.py` | `e13_rerun.json`, `e14.json` |
| 4. Count rule | `e15` | `e15_thin.py` | `e15.json` |
| 4. Equal wall time against Sobol starts | `e21` | `e21_equal_time.py` | `e21_equal_time.json` |
| 5. Box and LSE baselines, internal rules | `e16` | `e16_baselines.py` | `e16.json` |
| 5. Steered rule on the shared reference sample | `e16v2` | `e16_add_v2.py` | `e16_v2.json` |
| 5. Product of polygons: published schedule, extended runs | `e19`, `e19ext` | `e19_polygon.py` | `e19.json`, `e19_ext.json` |
| 5. Product of polygons on the published test problems | `e22` | `e22_repro_harbrecht.py` | `e22_repro_p1.json`, `e22_repro_p2.json` |
| 6. Binding samples and multipliers | `e17` | `e17_binding.py` | `e17.json` |
| Cost of a sensitivity rollout | `e18` | `e18_rollout_cost.py` | `e18.json` |
| Product regions: coupling of the binding walls | `e20`, `e20conn` | `e20_pair_spread.py`, `e20_connect.py` | `e20.json`, `e20_connect.json` |
| Symbolic checks of the proofs | `proofs` | `proofs/check_proofs.py`, `proofs/steering.py` | console log (PASS or FAIL per check) |
| Figures | `fig`, `figscale` | `fig_e19.py`, `fig_scaling.py` | `figures/e16v2_anytime_*.png`, `figures/scaling.png` |

`e22` runs the product-of-polygons implementation on the two published test problems of Harbrecht, Tröndle and
Zimmermann (2021); it gave mean volumes of 4.29 and 16.0 over 100 runs, against the published 4.28 and 16.4.

Shared modules: `fast_dyn.py` (compiled chain dynamics and sensitivities), `witness.py` (minimum-norm correction),
`ellipsoid.py` (certificates), `gpu_gp.py` (Gaussian processes on the GPU). Scripts not listed in the table are
earlier experiments that the listed ones import or that the paper no longer reports; their results are the
remaining files in `results/`.

## License

MIT, see `LICENSE`.
