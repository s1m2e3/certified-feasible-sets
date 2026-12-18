"""E17 (2026-12-11): what the binding samples and multipliers tell the engineer.

At a start z, the unrelaxed minimum-norm program (eq:qp, without the elastic variable and with the trust region
opened to the whole box) is solved once from a single sensitivity rollout. Its wall multipliers lambda_i predict, by
Remark rem:minnorm, the change in the squared correction when the target slack of wall i rises: with objective
0.5||d||^2, d(0.5||d*||^2)/d(tol_i) = -lambda_i. The experiment tightens the tolerance of (1) the wall with the
largest multiplier and (2) the inactive wall with the largest slack by delta = 1 percent of that sample's tolerance,
re-solves, and compares the realized change in 0.5||d*||^2 with the prediction lambda_i * delta.

Systems: Duffing chains, case C, N = 8 and 16 (n = 32 and 64), eps = 0.05 of the peak reference, as in E16.
Writes results/e17.json. No torch. Run with MKL_THREADING_LAYER=SEQUENTIAL.
"""
import os, json, time, pathlib
os.environ.setdefault("E10_SMOKE", "1")
import numpy as np
import cvxpy as cp
from scipy.stats import qmc
import e10_union_reduced as E10

HERE = pathlib.Path(__file__).parent; OUT = HERE / "results" / "e17.json"
TAU, NSTART, DFRAC = 0.5, 32, 0.01


def solve(Jn, b, zn, tol):
    n = Jn.shape[1]; d = cp.Variable(n); lin = b + Jn @ d
    up, lo = lin <= tol, -lin <= tol
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(d)), [up, lo, zn + d >= 0, zn + d <= 1])
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"): return None
    return {"obj": float(prob.value), "d": d.value.copy(), "lam_up": np.maximum(up.dual_value, 0), "lam_lo": np.maximum(lo.dual_value, 0)}


def run(N):
    E10.AL, E10.K0, E10.EPSF = 2.0, 0.0, 0.05
    P = E10.problem(N, "C"); cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; dw = hi - lo
    K = len(P["r"]); eps = np.broadcast_to(np.asarray(P["eps"], float), (K,)).copy(); tol0 = eps * (1 - TAU)
    Zn = qmc.Sobol(n, scramble=True, seed=7).random(NSTART)
    Z = np.tile(P["base"], (NSTART, 1)); Z[:, cols] = lo[cols] + dw[cols] * Zn
    t0 = time.perf_counter(); Y, J = P["roll"](Z); t_roll = time.perf_counter() - t0
    rows = []
    for s in range(NSTART):
        Jn = J[s][:, cols] * dw[cols]; b = Y[s] - P["r"]
        base = solve(Jn, b, Zn[s], tol0)
        if base is None: rows.append({"start": s, "feasible": False}); continue
        lam = np.concatenate([base["lam_up"], base["lam_lo"]])          # walls 0..K-1 upper, K..2K-1 lower
        slack = np.concatenate([tol0 - (b + Jn @ base["d"]), tol0 + (b + Jn @ base["d"])])
        binding = np.flatnonzero(lam > 1e-6 * max(lam.max(), 1e-12))
        res = {"start": s, "feasible": True, "obj": base["obj"], "n_binding": int(len(binding)),
               "binding_samples": sorted({int(i % K) for i in binding}), "rank_binding": int(np.linalg.matrix_rank(
                   np.vstack([Jn[i % K] for i in binding])) if len(binding) else 0)}
        for tag, i in (("top", int(np.argmax(lam))), ("inactive", int(np.argmax(np.where(lam > 1e-6 * max(lam.max(), 1e-12), -np.inf, slack))))):
            j = i % K; delta = DFRAC * eps[j]; tol = tol0.copy()
            # tightening one wall of sample j: the upper wall i < K or the lower wall i >= K; both share tol[j] in the
            # program, so tighten only the side of wall i by shifting the reference of that side
            tu, tl = tol0.copy(), tol0.copy()
            (tu if i < K else tl)[j] -= delta
            d = cp.Variable(n); lin = b + Jn @ d
            prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(d)), [lin <= tu, -lin <= tl, Zn[s] + d >= 0, Zn[s] + d <= 1])
            prob.solve(solver=cp.CLARABEL)
            real = float(prob.value) - base["obj"] if prob.status in ("optimal", "optimal_inaccurate") else None
            res[tag] = {"wall": i, "sample": j, "side": "upper" if i < K else "lower", "lam": float(lam[i]),
                        "slack": float(slack[i]), "delta": float(delta), "pred": float(lam[i] * delta), "real": real}
        rows.append(res)
    return {"N": N, "n": n, "K": K, "tau": TAU, "eps": float(eps[0]), "nstart": NSTART, "t_roll": t_roll, "rows": rows}


if __name__ == "__main__":
    out = [run(N) for N in (8, 16)]
    OUT.write_text(json.dumps(out, default=float))
    for r in out:
        ok = [x for x in r["rows"] if x["feasible"]]
        top = [x["top"] for x in ok if x["top"]["real"] is not None and x["top"]["pred"] > 0]
        rel = np.array([abs(t["real"] - t["pred"]) / t["pred"] for t in top]) if top else np.array([np.nan])
        ina = [abs(x["inactive"]["real"]) for x in ok if x["inactive"]["real"] is not None]
        print(f"N={r['N']} n={r['n']}: feasible {len(ok)}/{r['nstart']}, binding walls median {np.median([x['n_binding'] for x in ok]):.0f} "
              f"of {2 * r['K']}, rank median {np.median([x['rank_binding'] for x in ok]):.0f}; top-wall prediction rel. error "
              f"median {np.median(rel):.4f} max {np.max(rel):.4f}; inactive-wall change max {max(ina) if ina else float('nan'):.2e}", flush=True)
