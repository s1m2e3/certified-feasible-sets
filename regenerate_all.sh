#!/usr/bin/env bash
# Regenerate every result, figure and proof check of the paper, in dependency order.
#
# Usage:
#   bash regenerate_all.sh            run every step
#   bash regenerate_all.sh --list     print the steps without running them
#   bash regenerate_all.sh e16 e19    run only the steps whose names are given
#
# Environment: see environment.yml. PY runs the CPU steps; PYGPU runs the LSE and Gaussian-process steps,
# which need PyTorch (with CUDA for the wall times of the paper).
# Machine of the paper: 7 GB RAM, at most 4 worker processes, RTX 2050 with 4 GB for LSE.
# Long steps (hours on that machine): e13, e15, e16, e16v2, e19, e19ext. Each step writes a log next to its output.
# Inputs of later steps: e16v2 reads results/e16.json; e19 reads results/e16_v2.json; fig reads both;
# e21 reads e16_v2.json; figscale reads e3, e9_reduced, e16_v2, e19 and e19_ext.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python}"
PYGPU="${PYGPU:-$PY}"
SETTINGS64="duffing:0.15:16 duffing:0.05:16 duffing:0.02:16 dwell:0.15:16 dwell:0.05:16 dwell:0.02:16"

declare -a NAMES CMDS
add() { NAMES+=("$1"); CMDS+=("$2"); }

# Experiment 1: correction against hard-min and soft-min ascent on the oscillator and pendulum
add e2        "$PY e2_nonlinear_witness.py && $PY e2_designset.py"
add e2base    "$PY e2_baseline.py"
# Experiment 2: dimension, chains N = 1 to 16, cases A and C, Monte Carlo hit rates (MC1)
add e3        "$PY e3_chain_scaling.py"
# Experiment 3: reduced against full certificate
add e9        "$PY e9_reduced.py 8 16 32 64"
# Reduced certificate: reduction cost and curvature energy
add e11       "$PY e11_reduction_cost.py"
add e12       "$PY e12_energy_curvature.py"
# Experiment 4: Gaussian-process guide, Sobol starts, continuation (n = 64 and 128, eps 0.15)
add e13       "E10_SMOKE=1 E10_NWIT=10 E10_MODES=gp,sobol,cont,contgp E10_ONLY=3,4 E10_TAG=e13_rerun $PYGPU e10_union_reduced.py"
add e14       "E14_MODES=sobol,cont,hyb $PY e14_gain_check.py"
# Experiment 4: count rule (mode hyb of e10_union_reduced.py) at the six n = 64 settings
add e15       "$PY e15_thin.py"
# Experiment 5: internal rules and published baselines (box, LSE) with anytime curves, all chain sizes
add e16       "E16_N=4,8,16,32 $PYGPU e16_baselines.py"
# Experiment 5: steered rule on the same 6,400-point reference sample, every chain size
add e16v2     "E16A_ALLN=1 $PY e16_add_v2.py"
# Experiment 5: product of polygons at the published schedule, then the extended consolidation runs
add e19       "$PY e19_polygon.py"
add e19ext    "E19_NCON=1000 E19_TMAX=600 E19_OUT=e19_ext.json $PY e19_polygon.py $SETTINGS64"
# Experiment 5: the polygon implementation on the published Problems 1 and 2 (about 18 min)
add e22       "$PY e22_repro_harbrecht.py . 1 100 results/e22_repro_p1.json && $PY e22_repro_harbrecht.py . 2 100 results/e22_repro_p2.json"
# Figures of Experiment 5 (anytime curves)
add fig       "$PY fig_e19.py"
add e21       "$PY e21_equal_time.py"          # alone on an idle machine: it measures wall time
add figscale  "$PY fig_scaling.py"
# Experiment 6: binding samples and multipliers
add e17       "$PY e17_binding.py"
# Cost of a sensitivity rollout
add e18       "$PY e18_rollout_cost.py"
# Product regions: pair spread and connected block of the binding walls
add e20       "$PY e20_pair_spread.py"
add e20conn   "$PY e20_connect.py"
# Symbolic checks of the proofs
add proofs    "$PY proofs/check_proofs.py && $PY proofs/steering.py"

want=" ${*:-} "
for i in "${!NAMES[@]}"; do
  n="${NAMES[$i]}"; c="${CMDS[$i]}"
  if [[ "$want" == " --list " ]]; then printf '%-8s %s\n' "$n" "$c"; continue; fi
  if [[ "$want" != "  " && "$want" != *" $n "* ]]; then continue; fi
  echo "== $n: $c"
  bash -c "$c" 2>&1 | tee "results/regen_$n.log"
done
