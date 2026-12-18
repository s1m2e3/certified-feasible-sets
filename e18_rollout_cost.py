"""E18 (2026-12-11): wall time of a sensitivity rollout against a plain rollout on the chains of E16 (case C), batch of
256 designs, median of 5 repetitions after one warm-up. Writes results/e18.json."""
import os, json, time, pathlib
os.environ.setdefault("E10_SMOKE", "1")
import numpy as np
import e10_union_reduced as E10  # installs the numba rollouts used by every E10 to E16 run
import e3_chain_scaling as e3
out = []
for N in (4, 8, 16, 32):
    rs, rp = e3.make_roll(N, 2.0), e3.make_roll(N, 2.0, sens=False)
    lo, hi = e3.box(N); Z = lo + (hi - lo) * np.random.default_rng(0).uniform(size=(256, len(lo)))
    def tm(f):
        f(Z); ts = []
        for _ in range(5):
            t0 = time.perf_counter(); f(Z); ts.append(time.perf_counter() - t0)
        return float(np.median(ts))
    a, b = tm(rs), tm(rp); out.append({"N": N, "n": 4 * N, "t_sens": a, "t_plain": b, "ratio": a / b})
    print(out[-1], flush=True)
(pathlib.Path(__file__).parent / "results" / "e18.json").write_text(json.dumps(out))
