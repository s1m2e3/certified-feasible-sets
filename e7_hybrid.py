"""E7: find with walls, map with a GP. Samples (trajectory evaluations) to estimate F, three methods at equal budgets.

  lse     : GP level-set estimation (straddle, Bryan et al. 2005) on plain rollouts (cost 1), from a Sobol batch.
  taylor  : the E4 sampler (taylor_gp): sensitivities (cost 1 + n), min-norm witnesses, Hessians, ellipsoids;
            output the estimate {mu > 0} of its Taylor + residual GP surrogate.
  hybrid  : phase 1 runs the taylor sampler for a fraction F1 of the budget (finds F, certifies witnesses); phase 2 runs
            lse on plain rollouts, its GP seeded with every phase-1 rollout (exact margins). Output {mu > 0}.
Both GP phases draw candidates half uniform in the box and half Gaussian (sd 0.05, normalized) around the feasible
points seen so far, so lse gets the same local pool once it has found F. Scores: IoU, precision, recall of the
estimate on uniform truth samples. Writes results/e7.json (resumes).
"""
import json, os, pathlib, time, warnings
import numpy as np
from scipy.stats import qmc
import e4_cover as C
import witness as W

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).parent
C.NCHECK = 20
F1 = float(os.environ.get("E7_F1", "0.25"))
TSCALE = float(os.environ.get("E7_TRUTH_SCALE", "0.33"))


def pool(rng, X, y, n, m=300):
    Q = rng.uniform(0, 1, (m, n)); f = X[y >= 0]
    if len(f):
        Q[m // 2:] = np.clip(f[rng.integers(len(f), size=m - m // 2)] + 0.05 * rng.standard_normal((m - m // 2, n)), 0, 1)
    return Q


def lse(P, Xt, ft, budget, seed, X=None, y=None, cost0=0.0):
    n = len(P["cols"]); rng = np.random.default_rng(seed); sob = qmc.Sobol(n, scramble=True, seed=seed)
    batch = max(int(budget // C.NCHECK), 5)
    if X is None:
        X = sob.random(batch); y = np.clip(C.margins(P, X), -2, 2); cost = float(batch)
    else:
        cost = cost0
    hist, kern = [], None
    while True:
        idx = np.arange(len(X))
        if len(X) > 2500:                                # memory cap as in E4: feasible points plus a random rest
            fz = idx[y >= 0]; o = rng.permutation(idx[y < 0])[:2500 - min(len(fz), 2500)]; idx = np.r_[fz[:2500], o]
        g = C.gp_fit(X[idx], y[idx], kern if len(idx) > 150 else None); kern = g.kernel_
        h = {"cost": cost, "n_feasible_seen": int((y >= 0).sum())}
        if Xt is not None:
            mu = np.concatenate([g.predict(Xt[i:i + 2000]) for i in range(0, len(Xt), 2000)])
            h.update(C.scores(mu > 0, ft))
        hist.append(h)
        if cost >= budget: break
        nb = int(min(batch, budget - cost)); pick = []
        for _ in range(nb):
            Q = pool(rng, X, y, n); m_, s_ = g.predict(Q, return_std=True); pick.append(Q[np.argmax(1.96 * s_ - np.abs(m_))])
        Xb = np.array(pick); X = np.vstack([X, Xb]); y = np.concatenate([y, np.clip(C.margins(P, Xb), -2, 2)]); cost += nb
    return {"hist": hist}


def hybrid(P, Xt, ft, budget, seed):
    cols = P["cols"]; n = len(cols); lo, dw = P["lo"], P["hi"] - P["lo"]; rec = []
    roll0 = P["roll"]

    def roll(Z):
        Y, J = roll0(Z); rec.append((np.array(Z), Y)); return Y, J
    P1 = dict(P, roll=roll)
    ph1 = C.cover(P1, "taylor_gp", Xt, ft, F1 * budget, seed)
    Z = np.vstack([z for z, _ in rec]); Y = np.vstack([y for _, y in rec])
    X = (Z[:, cols] - lo[cols]) / dw[cols]; y = np.clip(W.margin(Y, P["r"], P["eps"]), -2, 2)
    keep = np.all(np.abs(Z - np.tile(P["base"], (len(Z), 1)))[:, [i for i in range(Z.shape[1]) if i not in set(cols)]] < 1e-9, 1) \
        if Z.shape[1] > n else np.ones(len(Z), bool)      # drop finite-difference points off the free coordinates (none expected)
    X, y = X[keep], y[keep]
    ph2 = lse(P, Xt, ft, budget, seed, X, y, ph1["hist"][-1]["cost"])
    return {"phase1": ph1, "hist": ph2["hist"], "n_seed": int(len(X)), "n_seed_feasible": int((y >= 0).sum())}


PROBLEMS = [  # (builder, budget, truth samples at scale 1)
    (lambda: C.e2_problem(2, "A"), 900, 200_000),
    (lambda: C.e2_problem(2, "C"), 2000, 3_000_000),
    (lambda: C.e3_problem(2, 0.0, "A", 41), 2000, 400_000),
    (lambda: C.e3_problem(2, 0.0, "C", 41), 5000, 2_000_000),
    (lambda: C.e3_problem(4, 0.0, "A", 42), 5000, 2_000_000),
]


def at(hist, key, cost):
    v = [h.get(key) for h in hist if h["cost"] <= cost + 1e-9]
    return v[-1] if v else None


if __name__ == "__main__":
    fout = HERE / "results" / "e7.json"; out = json.loads(fout.read_text()) if fout.exists() else []
    seeds = [int(s) for s in os.environ.get("E7_SEEDS", "1,2").split(",")]
    sel = os.environ.get("E7_ONLY"); probs = [PROBLEMS[int(i)] for i in sel.split(",")] if sel else PROBLEMS
    for build, budget, ntruth in probs:
        P = build(); n = len(P["cols"]); ntruth = int(ntruth * (1 if n == 2 else TSCALE))
        Xt = None
        for seed in seeds:
            if any(r["name"] == P["name"] and r["seed"] == seed for r in out): print("skip", P["name"], seed, flush=True); continue
            if Xt is None:
                Xt = np.random.default_rng(31).uniform(0, 1, (ntruth, n)); ft = C.margins(P, Xt) >= 0
            t0 = time.perf_counter()
            rec = {"name": P["name"], "seed": seed, "n": n, "budget": budget, "f1": F1, "n_truth": ntruth, "p_true": float(ft.mean())}
            rec["lse"] = lse(P, Xt, ft, budget, seed)
            rec["taylor"] = C.cover(P, "taylor_gp", Xt, ft, budget, seed)
            rec["hybrid"] = hybrid(P, Xt, ft, budget, seed)
            out.append(rec); fout.write_text(json.dumps(out))
            cs = [budget * f for f in (0.25, 0.5, 1.0)]
            row = {m: [at(rec[m]["hist"], "iou" if m != "taylor" else "est_iou", c) for c in cs] for m in ["lse", "taylor", "hybrid"]}
            print(f"{P['name']} seed {seed} n={n} p={rec['p_true']:.2e} IoU at cost {cs}: "
                  + " | ".join(f"{m} {[None if v is None else round(v, 3) for v in vals]}" for m, vals in row.items())
                  + f" | seeds {rec['hybrid']['n_seed']} ({rec['hybrid']['n_seed_feasible']} feasible) | {time.perf_counter() - t0:.0f} s", flush=True)
