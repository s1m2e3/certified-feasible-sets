"""E14: predicted against realized gain per step, on the real feasible set (chain, case C, n = 64 and 128).

Score C_delta(U) = fraction of hit-and-run samples of F (uniform pi) within distance delta of the union.
delta = median distance from a sample to the final Sobol union (so the score is mid-range).
Distance to a set: exact for the pinned ellipsoid (Lagrange bisection) plus (||P y|| - tb)_+ on the free ball.

Per set, in growth order:
  g_true   = C_delta of the set alone,
  marg     = samples newly covered (realized marginal gain),
  g_or     = theory_gain prediction (Wilson-Hilferty, second-order mean) with the moments of pi from the samples
             (oracle) and the pinned part taken as a point,
  g_wit    = the same with moments estimated from the earlier witnesses only (what a running algorithm has).
Reported: rank agreement and error of g_or and g_wit against g_true, overlap 1 - marg / g_true by move kind
(global or continuation), and the GP break-even pick cost c_S (q_G g_G / (q_S g_S) - 1) against the GP's actual
pick cost (wall time converted to rollouts). Same settings as E13 (smoke truth, 10 witness-equivalents).
"""
import json, os, pathlib, time
os.environ.setdefault("E10_SMOKE", "1"); os.environ.setdefault("E10_NWIT", "10")
import numpy as np
from scipy.stats import norm, spearmanr
import e10_union_reduced as E10

E10.KEEP_RAW = True
HERE = pathlib.Path(__file__).parent
MODES = os.environ.get("E14_MODES", "sobol,cont,gp,hyb").split(",")
CONFS = [(16, "C"), (32, "C")] if not os.environ.get("E14_ONLY") else [E10.CONFIGS[int(i)] for i in os.environ["E14_ONLY"].split(",")]


def dist2(X, S):
    Y = X - S["c"]; a = Y @ S["U"]; free = np.maximum(np.linalg.norm(Y - a @ S["U"].T, axis=1) - S["tb"], 0) ** 2
    _, sg, Rt = np.linalg.svd(S["Ad"]); q = a @ Rt.T; s2 = sg ** 2                  # pinned ellipsoid: axes Rt, semi-axes sg
    out = (q * q / s2).sum(1) > 1; lo = np.zeros(len(X)); hi = np.full(len(X), sg.max() * np.linalg.norm(q, axis=1) + 1e-12)
    for _ in range(60):
        lam = 0.5 * (lo + hi); f = ((q * q) * s2 / (s2 + lam[:, None]) ** 2).sum(1) > 1
        lo = np.where(f, lam, lo); hi = np.where(f, hi, lam)
    lam = 0.5 * (lo + hi); pin = ((q * lam[:, None] / (s2 + lam[:, None])) ** 2).sum(1)
    return np.where(out, pin, 0.0) + free


def g_pred(m, Sig, S, dl2):
    U = S["U"]; mu = m - S["c"]; t = S["tb"]
    SU = Sig @ U; UtSU = U.T @ SU; mU = U.T @ mu
    EA = np.trace(UtSU) + mU @ mU; EB = np.trace(Sig) - np.trace(UtSU) + mu @ mu - mU @ mU
    PS = Sig - U @ SU.T                                                              # Pi_P Sigma
    PSP = PS - PS @ U @ U.T
    VA = 2 * np.sum(UtSU * UtSU) + 4 * mU @ UtSU @ mU
    VB = 2 * np.sum(PSP * PSP.T) + 4 * mu @ PSP @ mu
    UtSP = SU.T - UtSU @ U.T                                                         # U^T Sigma Pi_P
    CAB = 2 * np.sum(UtSP * UtSP) + 4 * mU @ UtSP @ mu
    k = 1 - t / np.sqrt(EB)
    muQ = EA + EB - 2 * t * (np.sqrt(EB) - VB / (8 * EB ** 1.5)) + t * t
    var = max(VA + k * k * VB + 2 * k * CAB, 1e-30)
    nu = 2 * muQ * muQ / var; a = var / (2 * muQ)
    return float(norm.cdf((np.cbrt(dl2 / (a * nu)) - (1 - 2 / (9 * nu))) / np.sqrt(2 / (9 * nu))))


def run(N, case, seed=1):
    P = E10.problem(N, case); n = len(P["cols"]); budget = E10.NWIT_BUDGET * (2 * n * (1 + n) + 15 * (1 + n))
    Xtr = E10.truth(P, 1000 + seed); X = Xtr["X"]; m, Sig = X.mean(0), np.cov(X.T)
    Z = np.random.default_rng(0).uniform(0, 1, (64, n)); t0 = time.perf_counter(); P["roll"](E10.C.full(P, Z))
    t_roll = (time.perf_counter() - t0) / 64                                         # seconds per sensitivity rollout
    runs = {}
    for mode in MODES:
        t0 = time.perf_counter(); r = E10.grow(P, mode, budget, seed, Xtr); r["wall"] = time.perf_counter() - t0
        runs[mode] = r; print(f"{P['name']} {mode}: {len(r['raw'])} sets, {r['wall']:.0f} s", flush=True)
    D = {mode: np.stack([dist2(X, S) for S in r["raw"]]) for mode, r in runs.items()}
    dl2 = float(np.median(D["sobol"].min(0))) if "sobol" in D else float(np.median(next(iter(D.values())).min(0)))
    rec = {"name": P["name"], "n": n, "delta": dl2 ** 0.5, "t_roll": t_roll, "modes": {},
           "truth": {k: Xtr[k] for k in ("n_start_wit", "mean_shrinks", "n_evals")} | {"axis_sd_top5": Xtr["axis_sd"][:5].tolist(), "axis_sd_med": float(np.median(Xtr["axis_sd"]))}}
    print(f"{P['name']} n={n} delta {dl2 ** 0.5:.3f}  (sec per sensitivity rollout {t_roll:.4f})", flush=True)
    for mode, r in runs.items():
        sets = r["raw"]; cov = np.zeros(len(X), bool); rows = []; prev = 0.0
        for i, S in enumerate(sets):
            inS = D[mode][i] <= dl2; marg = float((inS & ~cov).mean()); cov |= inS
            row = {"g_true": float(inS.mean()), "marg": marg, "cont": S["cont"], "cost": S["cost_at"] - prev,
                   "g_or": g_pred(m, Sig, S, dl2), "ta_max": float(np.linalg.svd(S["Ad"], compute_uv=False).max()), "tb": S["tb"]}
            if i >= 3:
                Wc = np.array([T["c"] for T in sets[:i]]); Sw = np.cov(Wc.T); lam = np.trace(Sw) / n
                row["g_wit"] = g_pred(Wc.mean(0), 0.7 * Sw + 0.3 * lam * np.eye(n), S, dl2)
            rows.append(row); prev = S["cost_at"]
        h = r["hist"][-1]; nfail = h["n_fail"]; nset = len(sets)
        gt = np.array([w["g_true"] for w in rows]); go = np.array([w["g_or"] for w in rows])
        iw = [i for i, w in enumerate(rows) if "g_wit" in w]; gw = np.array([rows[i]["g_wit"] for i in iw])
        kinds = np.array([w["cont"] for w in rows]); mg = np.array([w["marg"] for w in rows])
        ov = 1 - mg / np.maximum(gt, 1e-12)
        summ = {"C_final": float(cov.mean()), "n_sets": nset, "n_fail": nfail, "q": nset / max(nset + nfail, 1),
                "g_true_mean": float(gt.mean()), "g_or_mean": float(go.mean()),
                "rho_or": float(spearmanr(go, gt)[0]) if nset > 2 else None, "mae_or": float(np.abs(go - gt).mean()),
                "rho_wit": float(spearmanr(gw, gt[iw])[0]) if len(iw) > 2 else None,
                "mae_wit": float(np.abs(gw - gt[iw]).mean()) if iw else None,
                "overlap_global": float(np.mean(ov[1:][~kinds[1:]])) if (~kinds[1:]).any() else None,
                "overlap_cont": float(np.mean(ov[kinds])) if kinds.any() else None,
                "pick_s": r["time"]["pick"], "cost_total": float(sets[-1]["cost_at"]) if sets else 0.0}
        rec["modes"][mode] = {"summary": summ, "rows": rows}
        if mode == "hyb":
            st = [w for w in r["steps"] if w["pred"] is not None and w["real"] is not None]
            pr, re_ = np.array([w["pred"] for w in st]), np.array([w["real"] for w in st])
            nk = {k: sum(w["kind"] == k for w in r["steps"]) for k in ("glob", "cont")}
            summ.update({"kinds": nk, "rho_step": float(spearmanr(pr, re_)[0]) if len(st) > 2 else None,
                         "pred_over_real": float(np.median(pr / np.maximum(re_, 1e-9))) if len(st) else None,
                         "delta_int": r["delta_int"], "stat": r["stat"]})
            w, ft = r["wpool"], r["pool_true"]
            ess = w.sum() ** 2 / (w * w).sum(); dpool = np.stack([E10.set_dist2(r["pool"], S) for S in sets]).min(0)
            print(f"  hyb pool: truly feasible {ft.sum()}/{len(ft)}, weight ESS {ess:.0f}, weight on feasible {w[ft].sum() / w.sum():.2f}, "
                  f"AUC-ish mean w feasible {w[ft].mean() if ft.any() else float('nan'):.2f} vs infeasible {w[~ft].mean():.2f}; "
                  f"pool-weighted C_delta {(w * (dpool <= dl2)).sum() / w.sum():.3f} vs truth {cov.mean():.3f}", flush=True)
            print(f"  hyb steps {nk}, predicted vs realized pool gain rho {summ['rho_step']}, median ratio "
                  f"{summ['pred_over_real']}, internal delta {r['delta_int']}", flush=True)
        print(f"  {mode:5s} C {summ['C_final']:.3f} sets {nset} q {summ['q']:.2f} | g true {summ['g_true_mean']:.3f} "
              f"oracle {summ['g_or_mean']:.3f} rho {summ['rho_or']:.2f} mae {summ['mae_or']:.3f} | witness-moments rho "
              f"{summ['rho_wit'] if summ['rho_wit'] is None else round(summ['rho_wit'], 2)} mae "
              f"{summ['mae_wit'] if summ['mae_wit'] is None else round(summ['mae_wit'], 3)} | overlap global "
              f"{summ['overlap_global']} cont {summ['overlap_cont']}", flush=True)
    if "gp" in rec["modes"] and "sobol" in rec["modes"]:
        G, S_ = rec["modes"]["gp"]["summary"], rec["modes"]["sobol"]["summary"]
        cS = S_["cost_total"] / max(S_["n_sets"] + S_["n_fail"], 1)                 # rollout-cost units per start
        cstar = cS * (G["q"] * G["g_true_mean"] / (S_["q"] * S_["g_true_mean"]) - 1)
        cpick = G["pick_s"] / t_roll * (1 + n) / max(G["n_sets"] + G["n_fail"], 1)    # wall time in the same units
        rec["gp_breakeven"] = {"c_S": cS, "c_pick_star": cstar, "c_pick_actual": cpick}
        print(f"  GP break-even pick cost {cstar:.0f} vs actual {cpick:.0f} (per start, rollout units; c_S {cS:.0f})", flush=True)
    return rec


def _full_z(P, Zn):
    cols = P["cols"]; lo, hi = P["lo"], P["hi"]; Z = np.tile(P["base"], (len(Zn), 1)); Z[:, cols] = lo[cols] + Zn * (hi - lo)[cols]
    return Z


if __name__ == "__main__":
    out = [run(N, c) for N, c in CONFS]
    (HERE / "results" / "e14.json").write_text(json.dumps(out, default=float))
