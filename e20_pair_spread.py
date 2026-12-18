"""E20: how the output gradients of the tightest samples spread over the pairs of the product of polygons.
At the start witness of each Experiment 5 setting (n = 64, the witness every baseline receives), take the 12 walls with
the smallest slack and measure, for each gradient, the share of its squared norm in the single largest pair and the number
of pairs holding more than 0.1 percent of it. Pairs as in e19_polygon.pairs_struct. Writes results/e20.json."""
import os
os.environ.setdefault("E10_SMOKE", "1")
import json, pathlib
import numpy as np
import e10_union_reduced as E10
import e4_cover as C
import e19_polygon as E19

HERE = pathlib.Path(__file__).parent; out = []
for sp, (al, k0) in {"duffing": (2.0, 0.0), "dwell": (8.0, 12.0)}.items():
    for ef in (0.15, 0.05, 0.02):
        E10.AL, E10.K0, E10.EPSF = al, k0, ef; P = E10.problem(16, "C"); cols = P["cols"]
        x0, _ = E19.start_witness(P, 1); Y, J = P["roll"](C.full(P, x0[None])); Y, J = Y[0], J[0][:, cols] * (P["hi"] - P["lo"])[cols]
        s = P["eps"] - np.abs(Y - P["r"]); act = np.argsort(s)[:12]; G = J[act]; tot = (G ** 2).sum(1)
        blk = np.stack([(G[:, list(p)] ** 2).sum(1) for p in E19.pairs_struct(16)], 1) / tot[:, None]; nz = (blk > 1e-3).sum(1)
        r = {"spring": sp, "epsf": ef, "max_share_median": float(np.median(blk.max(1))), "max_share_max": float(blk.max()),
             "pairs_over_0.1pct_min": int(nz.min()), "pairs_over_0.1pct_median": float(np.median(nz))}
        out.append(r); print(r, flush=True)
(HERE / "results" / "e20.json").write_text(json.dumps(out, indent=1))
