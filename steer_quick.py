"""Quick check of the steered rule against Sobol starts and hyb (ours only, no baselines): C_q at the Sobol quantiles."""
import os, sys, time, json, pathlib
import numpy as np
import e10_union_reduced as E10
E10.KEEP_RAW = True
SPR = {"duffing": (2.0, 0.0), "dwell": (8.0, 12.0)}
modes = os.environ.get("SQ_MODES", "sobol,hyb,steer").split(",")
out = pathlib.Path(__file__).parent / "results" / "steer_quick.json"
res = json.loads(out.read_text()) if out.exists() else []
for arg in sys.argv[1:]:
    sp, ef = arg.split(":"); ef = float(ef); N = int(os.environ.get("SQ_N", "16"))
    E10.AL, E10.K0 = SPR[sp]; E10.EPSF = ef
    P = E10.problem(N, "C"); n = len(P["cols"]); budget = E10.NWIT_BUDGET * (2 * n * (1 + n) + 15 * (1 + n))
    Xtr = E10.truth(P, 1001); X = Xtr["X"]; D = {}; info = {}
    for m in modes:
        t0 = time.perf_counter(); r = E10.grow(P, m, budget, 1, Xtr); w = time.perf_counter() - t0 - r["time"]["score"]
        D[m] = np.min(np.stack([E10.set_dist2(X, S) for S in r["raw"]]), 0)
        info[m] = {"wall": w, "n_sets": len(r["raw"]), "kinds": {k: sum(s["kind"] == k for s in r.get("steps", [])) for k in ("glob", "cont", "prom")},
                   **({"probes": r["probes"], "n_batch": r["n_batch"]} if m == "steer" else {})}
    rec = {"spring": sp, "epsf": ef, "N": N, "C": {}, "info": info}
    for q in (0.1, 0.5):
        d2 = float(np.quantile(D["sobol"], q))
        rec["C"][str(q)] = {m: float((D[m] <= d2).mean()) for m in modes}
    res = [r_ for r_ in res if not (r_["spring"] == sp and r_["epsf"] == ef and r_["N"] == N)] + [rec]
    out.write_text(json.dumps(res, indent=1))
    print(sp, ef, N, json.dumps(rec["C"]), {m: (round(v["wall"], 1), v["n_sets"], v["kinds"]) for m, v in info.items()}, info.get("steer", {}).get("probes"), flush=True)
