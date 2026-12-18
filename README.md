# Certified feasible sets for sampled input/output requirements

Code and results that reproduce the experiments of the paper *Minimum-Norm Tube Corrections and Certified
Feasible Sets for Wymorian Input/Output Requirements* (submitted). The paper text is not part of this repository.

The method computes an inner approximation of the set of component values and initial states whose simulated
outputs stay within the tolerances of a sampled requirement. It has three steps: a minimum-norm correction that
reaches a feasible design (a witness), a reduced certificate that shapes a region around it, and a steered covering
rule that chooses the next start by the coverage it is expected to add per unit cost.

## Install

```bash
conda env create -f environment.yml
conda activate certified-feasible-sets
```

or `pip install -r requirements.txt` in a Python 3.12 environment. The level-set estimation (LSE) and
Gaussian-process steps use PyTorch; the wall times of the paper were measured with CUDA on an RTX 2050.

## Reproduce

```bash
bash regenerate_all.sh --list      # print the steps in dependency order
bash regenerate_all.sh             # run every step
bash regenerate_all.sh e17 e18     # run only the named steps
PYGPU=/path/to/cuda/python bash regenerate_all.sh e13 e16   # LSE and GP steps with another interpreter
```

Each step writes its results to `results/` and a log to `results/regen_<step>.log`; figure scripts write to
`figures/`. Several steps take hours on a laptop (e13, e15, e16, e16v2, e19, e19ext); `e21` measures wall time
and should run alone on an idle machine. The results of the paper's runs are already in `results/`, so later
steps and the figures can be rerun without repeating the long ones.

| Experiment | Steps | Main scripts |
|---|---|---|
| 1. Local step: correction against hard-min and soft-min ascent | `e2`, `e2base` | `e2_nonlinear_witness.py`, `e2_designset.py`, `e2_baseline.py` |
| 2. Dimension: spring-mass chains, cases A and C | `e3` | `e3_chain_scaling.py` |
| 3. Reduced against full certificate | `e9`, `e11`, `e12` | `e9_reduced.py`, `ellipsoid.py` |
| 4. Covering rules (Sobol starts, continuation, GP guide, count rule) | `e13`, `e14`, `e15`, `e21` | `e10_union_reduced.py`, `e14_gain_check.py`, `e15_thin.py`, `e21_equal_time.py` |
| 5. Published baselines (box, product of polygons, LSE) | `e16`, `e16v2`, `e19`, `e19ext`, `e22`, `fig`, `figscale` | `e16_baselines.py`, `e16_add_v2.py`, `e19_polygon.py`, `e22_repro_harbrecht.py` |
| 6. Binding samples and multipliers | `e17` | `e17_binding.py` |
| Cost of a sensitivity rollout | `e18` | `e18_rollout_cost.py` |
| Product regions: coupling of the binding walls | `e20`, `e20conn` | `e20_pair_spread.py`, `e20_connect.py` |
| Symbolic checks of the proofs | `proofs` | `proofs/check_proofs.py`, `proofs/steering.py` |

`e22` runs the product-of-polygons implementation on the two published test problems of Harbrecht, Tröndle and
Zimmermann (2021); it gave mean volumes of 4.29 and 16.0 over 100 runs, against the published 4.28 and 16.4.

Shared modules: `fast_dyn.py` (compiled chain dynamics and sensitivities), `witness.py` (minimum-norm correction),
`ellipsoid.py` (certificates), `gpu_gp.py` (Gaussian processes on the GPU). Scripts not listed in the table are
earlier experiments that the listed ones import or that the paper no longer reports.

## License

MIT, see `LICENSE`.
