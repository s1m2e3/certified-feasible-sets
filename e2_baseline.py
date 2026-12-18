"""E2 baseline: same starts, same rollout budget accounting, minimum-norm step (witness.qp_search) against
gradient ascent on the margin (witness.grad_ascent, robustness-gradient falsification run for satisfaction).
Reads the ground truth stored in results/e2.json; writes results/e2_baseline.json.
Records per start: success, rollouts, and the size of the correction ||z_witness - z_start|| in box-normalized units.
"""
import json, pathlib
import numpy as np
import e2_nonlinear_witness as e2
import witness as W

HERE = pathlib.Path(__file__).parent
d = json.loads((HERE / "results" / "e2.json").read_text())
NS = 40
out = []
for s in d["systems"]:
    kind, al = s["kind"], s["alpha"]; th = np.array(s["gt"]["B"]["theta"])
    roll = lambda Z: e2.rollout(Z, kind, al)
    rec = {"kind": kind, "alpha": al, "cases": {}}
    for case, cols in e2.CASES.items():
        base = np.zeros(4)
        if case == "A": base[:2] = e2.X0_REQ
        if case == "B": base[2:] = th
        rng = np.random.default_rng(7); zn0 = rng.uniform(0, 1, (NS, len(cols)))
        res = {}
        for name, fn in [("qp", lambda: W.qp_search(roll, e2.LO, e2.HI, cols, base, zn0, e2.R, e2.EPS, maxit=30)),
                         ("ga", lambda: W.grad_ascent(roll, e2.LO, e2.HI, cols, base, zn0, e2.R, e2.EPS, maxit=150)),
                         ("sm", lambda: W.softmin_ascent(roll, e2.LO, e2.HI, cols, base, zn0, e2.R, e2.EPS, maxit=150))]:
            r = fn(); sm = W.summarize(r, len(cols))
            z0 = e2.LO[cols] + e2.DW[cols] * zn0
            dist = np.linalg.norm((r["z"][:, cols] - z0) / e2.DW[cols], axis=1)
            sm["dist_med"] = float(np.median(dist[r["succ"]])) if r["succ"].any() else None
            sm["rolls"] = r["rolls"].tolist(); sm["succ"] = r["succ"].tolist(); sm["dist"] = dist.tolist()
            res[name] = sm
        rec["cases"][case] = res
        print(f"{kind:8s} a={al:4.1f} {case}: QP succ {res['qp']['success']:.2f} rolls {res['qp']['rolls_med']} dist {res['qp']['dist_med']:.3f} | "
              f"GA succ {res['ga']['success']:.2f} rolls {res['ga']['rolls_med']} | SM succ {res['sm']['success']:.2f} rolls {res['sm']['rolls_med']} dist {res['ga']['dist_med'] and round(res['ga']['dist_med'],3)}", flush=True)
    out.append(rec)
    (HERE / "results" / "e2_baseline.json").write_text(json.dumps(out))
