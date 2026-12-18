"""E8: the price of a guarantee. Trajectory evaluations needed to deliver a set that is GUARANTEED inside F and holds
a given share of F, for three routes, across a rarity sweep (tolerance eps scaled by s, F shrinks with s).

  walls    : min-norm witnesses with sensitivities (cost 1 + n per rollout) and Hessians (2n(1 + n)); deliverable is the
             union of certified ellipsoids with the third-order term: |Y_j(z0 + D) - Y_j - g_j D| <= L_j t^2 / 2 + M_j t^3 / 6,
             t the largest semi-axis. Guarantee: deterministic, every point, given M. M from Prop. weaknl where it applies
             (Duffing case B, first order in alpha), otherwise estimated from witness Hessian differences (1.5 x the
             largest change per unit distance; labelled 'estimated').
  lse      : GP level-set estimation on plain rollouts (cost 1). Deliverable is a GP set S_beta = {mu - beta sigma > 0}
             that passes a statistical check: m = ceil(ln(k / delta) / e) uniform points of S_beta rolled out, all
             feasible (k = 4 levels beta = 0..3 tried in turn, Bonferroni; delta = 0.05, e = 0.01), so the share of S_beta
             that is infeasible is below 1 percent with 95 percent confidence. Verification rollouts count toward cost.
  hybrid   : walls for a quarter of the budget (finds F), then lse seeded with every phase-1 rollout; same check.
For each route and checkpoint c, the cost of a deliverable is c plus its verification; reported: cost to reach a
guaranteed share of 50, 75, 90 percent of F (truth: uniform samples), cost to the first feasible point.
Writes results/e8.json (resumes).
"""
import json, math, os, pathlib, time, warnings
import numpy as np
import cvxpy as cp
from scipy.stats import qmc
import fast_dyn; fast_dyn.install()                      # numba integrators, identical outputs
import e4_cover as C
from gpu_gp import GPU
import e6_sample_count as S6
import witness as W
import ellipsoid as E

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).parent
NCHECK, F1, TARGETS = 10, 0.25, [0.5, 0.75, 0.9]
KLEV, DELTA, EBAD = 4, 0.05, 0.01
MREQ = math.ceil(math.log(KLEV / DELTA) / EBAD)          # 439


def scaled(P, s):
    """Tolerance eps -> s eps. margin m = 1 - max|e| / eps, so m' = 1 - (1 - m) / s exactly."""
    Q = dict(P); mf = P["mfun"]; Q["mfun"] = lambda Z: 1 - (1 - mf(Z)) / s
    Q["eps"] = P["eps"] * s; Q["name"] = f"{P['name']} s={s:g}"; return Q


# ---------------------------------------------------------------- third-order certificate
def certify3(e, G, L, M, eps):
    K, n = G.shape; sl = eps - np.abs(e)
    if np.any(sl <= 0): return None
    A = cp.Variable((n, n), PSD=True); t = cp.Variable(nonneg=True)
    cons = [cp.norm(A @ G.T, 2, axis=0) + 0.5 * cp.multiply(L, cp.square(t)) + cp.multiply(M / 6, cp.power(t, 3)) <= sl,
            A << t * np.eye(n)]
    try:
        cp.Problem(cp.Maximize(cp.log_det(A)), cons).solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if A.value is None: return None
    Av = 0.5 * (A.value + A.value.T); w, _ = np.linalg.eigh(Av); w = np.maximum(w, 0); sc = 1.0
    for _ in range(80):                                   # shrink until the bound holds exactly
        tt = sc * w.max()
        if np.all(np.abs(e) + np.linalg.norm(sc * Av @ G.T, axis=0) + 0.5 * L * tt ** 2 + M * tt ** 3 / 6 <= eps * (1 + 1e-9)): break
        sc *= 0.98
    return sc * Av


# ---------------------------------------------------------------- statistical check of a GP set
def gp_ms(g, Q):
    """mean and std where the mean is positive (necessary for mu - beta sd > 0, beta >= 0); -inf elsewhere."""
    mu = g.mean(Q); sd = np.zeros(len(Q)); ok = mu > 0
    if ok.any(): mu[ok], sd[ok] = g.mean_std(Q[ok])
    mu[~ok] = -np.inf; return mu, sd


def verify(P, g, Xf, XtF, rng):
    """Smallest beta in 0..3 whose set passes MREQ feasible draws. Uniform draws in S_beta by rejection inside the
    bounding box of seen feasible points widened by 0.1 (the GP mean falls to the prior mean away from data)."""
    n = Xf.shape[1]; lo_b = np.clip(Xf.min(0) - 0.1, 0, 1); hi_b = np.clip(Xf.max(0) + 0.1, 0, 1); cost = 0
    for beta in range(KLEV):
        pts, tried = [], 0
        while sum(len(p) for p in pts) < MREQ and tried < 200_000:
            Q = lo_b + (hi_b - lo_b) * rng.uniform(size=(10_000, n)); mu, sd = gp_ms(g, Q); tried += len(Q)
            pts.append(Q[mu - beta * sd > 0])
        Sd = np.vstack(pts)[:MREQ]
        if len(Sd) < MREQ: return {"pass": False, "cost": cost, "beta": beta, "why": "set too small to sample"}
        bad = np.flatnonzero(C.margins(P, Sd) < 0)
        if len(bad) == 0:
            inb = np.all((XtF >= lo_b) & (XtF <= hi_b), 1); mu, sd = gp_ms(g, XtF[inb])   # the checked set is S_beta in the box
            return {"pass": True, "cost": cost + MREQ, "beta": beta, "share": float((mu - beta * sd > 0).sum() / len(XtF))}
        cost += int(bad[0]) + 1                               # sequential draws stop at the first failure
    return {"pass": False, "cost": cost, "beta": KLEV}


# ---------------------------------------------------------------- routes
def walls(P, budget, seed, XtF, Mfix=None, record=None, ncheck=NCHECK):
    """E4 taylor_gp search; deliverable recertified at each checkpoint with the third-order term."""
    cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; dw = hi - lo
    eps_v = np.full(len(P["r"]), P["eps"]); rng = np.random.default_rng(seed)
    T = C.Taylor(P); nroll = [0]; sob = qmc.Sobol(n, scramble=True, seed=seed); first = [None]

    def roll(Z):
        Y, J = P["roll"](Z); nroll[0] += len(Z)
        for z, y, j in zip(Z, Y, J):
            m = float(W.margin(y[None], P["r"], P["eps"])[0])
            T.add((z[cols] - lo[cols]) / dw[cols], y - P["r"], j[:, cols] * dw[cols], m)
            if record is not None: record.append(((z[cols] - lo[cols]) / dw[cols], m))
            if m >= 0 and first[0] is None: first[0] = cost[0] + nroll[0] * (1 + n)
        return Y, J
    jac = lambda Z: P["roll"](Z)[1]
    ells, wit, hist, Ls = [], [], [], []; cost = [0.0]; every = budget / ncheck; nextchk = every
    while cost[0] < budget:
        if len(T.X) >= 2:
            T.fit(); pool = rng.uniform(0, 1, (C.NPOOL, n))
            if ells: pool = pool[~C.in_union(ells, pool)]
            mu, sd = T.predict(pool); z0 = pool[np.argmax(mu + C.KAPPA * sd)]
        else:
            z0 = sob.random(1)[0]
        k0 = nroll[0]; nroll[0] = 0
        res = W.qp_search(roll, lo, hi, cols, P["base"], z0[None], P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
        cost[0] += nroll[0] * (1 + n); nroll[0] = 0
        if res["succ"][0]:
            z = res["z"][0]; zn = (z[cols] - lo[cols]) / dw[cols]
            H = E.hessians(jac, z, cols, dw); L = np.abs(np.linalg.eigvalsh(H)).max(1); cost[0] += 2 * n * (1 + n)
            Ls.append(float(L.max())); T.L = float(np.median(Ls)); e = res["Y"][0] - P["r"]; Gn = res["J"][0][:, cols] * dw[cols]
            ells.append((zn, E.certify(e, Gn, L, eps_v, zn)["A"]))      # second-order ellipsoid: search guidance only
            wit.append({"zn": zn, "e": e, "G": Gn, "H": H, "L": L})
        if cost[0] >= nextchk or cost[0] >= budget:
            nextchk += every; Mk = Mfix if Mfix is not None else S6.estimate_M(wit); share = 0.0; nce = 0
            if Mk is not None:
                key = np.asarray(Mk, float).tobytes(); cert = []
                for w in wit:
                    if w.get("Mkey") != key: w["A3"] = certify3(w["e"], w["G"], w["L"], Mk, eps_v); w["Mkey"] = key
                    if w["A3"] is not None: cert.append((w["zn"], w["A3"]))
                nce = len(cert); share = float(C.in_union(cert, XtF).mean()) if cert else 0.0
            hist.append({"cost": cost[0], "n_wit": len(wit), "n_cert": nce, "share": share,
                         "M_max": None if Mk is None else float(np.max(Mk))})
    return {"hist": hist, "first_feasible": first[0]}


def lse(P, budget, seed, XtF, X=None, y=None, cost0=0.0, ncheck=NCHECK):
    n = len(P["cols"]); rng = np.random.default_rng(seed); vr = np.random.default_rng(seed + 100)
    sob = qmc.Sobol(n, scramble=True, seed=seed); batch = max(int((budget - cost0) // ncheck), 5); first = None
    if X is None:
        X = sob.random(batch); y = np.clip(C.margins(P, X), -2, 2); cost = float(batch)
        if (y >= 0).any(): first = float(np.argmax(y >= 0) + 1)
    else:
        cost = cost0
    hist, kern = [], None
    while True:
        idx = np.arange(len(X))
        if len(X) > 2500:
            fz = idx[y >= 0]; o = rng.permutation(idx[y < 0])[:2500 - min(len(fz), 2500)]; idx = np.r_[fz[:2500], o]
        g0 = C.gp_fit(X[idx], y[idx], kern if len(idx) > 150 else None); kern = g0.kernel_; g = GPU(g0)
        h = {"cost": cost, "n_feasible_seen": int((y >= 0).sum())}
        if (y >= 0).any():
            v = verify(P, g, X[y >= 0], XtF, vr); h.update({"ver_" + k: v[k] for k in v})
        hist.append(h)
        if cost >= budget: break
        nb = int(min(batch, budget - cost)); Q = rng.uniform(0, 1, (nb, 300, n)); f = X[y >= 0]   # one pool per pick, all at once
        if len(f): Q[:, 150:] = np.clip(f[rng.integers(len(f), size=(nb, 150))] + 0.05 * rng.standard_normal((nb, 150, n)), 0, 1)
        m_, s_ = g.mean_std(Q.reshape(-1, n)); a = (1.96 * s_ - np.abs(m_)).reshape(nb, 300)
        Xb = Q[np.arange(nb), a.argmax(1)]; yb = np.clip(C.margins(P, Xb), -2, 2)
        if first is None and (yb >= 0).any(): first = cost + float(np.argmax(yb >= 0) + 1)
        X = np.vstack([X, Xb]); y = np.concatenate([y, yb]); cost += nb
    return {"hist": hist, "first_feasible": first}


def hybrid(P, budget, seed, XtF, Mfix=None):
    rec = []; ph1 = walls(P, F1 * budget, seed, XtF, Mfix, record=rec, ncheck=2)
    X = np.array([a for a, _ in rec]); y = np.clip(np.array([b for _, b in rec]), -2, 2)
    ph2 = lse(P, budget, seed, XtF, X, y, ph1["hist"][-1]["cost"])
    return {"phase1": ph1, "hist": ph2["hist"], "first_feasible": ph1["first_feasible"]}


def cost_to(hist, route, t):
    best = None
    for h in hist:
        if route == "walls":
            c = h["cost"] if h["share"] >= t else None
        else:
            c = h["cost"] + h["ver_cost"] if h.get("ver_pass") and h.get("ver_share", 0) >= t else None
        if c is not None and (best is None or c < best): best = c
    return best


PROBLEMS = [  # (builder, budget, truth samples, eps scales, M source)
    (lambda: C.e2_problem(1, "B"), 1500, 200_000, [1.0, 0.7], "weaknl"),
    (lambda: C.e2_problem(2, "C"), 3000, 1_000_000, [2.0, 1.4, 1.0], "estimate"),
    (lambda: C.e3_problem(2, 0.0, "C", 41), 6000, 700_000, [1.5, 1.0], "estimate"),
]

if __name__ == "__main__":
    fout = HERE / "results" / "e8.json"; out = json.loads(fout.read_text()) if fout.exists() else []
    seeds = [int(s) for s in os.environ.get("E8_SEEDS", "1").split(",")]
    sel = os.environ.get("E8_ONLY"); probs = [PROBLEMS[int(i)] for i in sel.split(",")] if sel else PROBLEMS
    for build, budget, ntruth, scales, msrc in probs:
        P0 = build(); n = len(P0["cols"]); Xt = None
        for s in scales:
            P = scaled(P0, s)
            for seed in seeds:
                if any(r["name"] == P["name"] and r["seed"] == seed for r in out): print("skip", P["name"], seed, flush=True); continue
                if Xt is None:
                    Xt = np.random.default_rng(31).uniform(0, 1, (ntruth, n)); mt = C.margins(P0, Xt)
                ft = mt >= 1 - s; XtF = Xt[ft]
                if len(XtF) < 50: print("too rare to score", P["name"], len(XtF), flush=True); continue
                Mfix = S6.weaknl_M(P, json.loads((HERE / "results" / "e2.json").read_text())["systems"][1]["alpha"]) if msrc == "weaknl" else None
                t0 = time.perf_counter()
                rec = {"name": P["name"], "seed": seed, "n": n, "budget": budget, "scale": s, "p_true": float(ft.mean()),
                       "n_truth_feasible": int(ft.sum()), "M_source": msrc, "m_verify": MREQ}
                rec["walls"] = walls(P, budget, seed, XtF, Mfix)
                rec["lse"] = lse(P, budget, seed, XtF)
                rec["hybrid"] = hybrid(P, budget, seed, XtF, Mfix)
                rec["cost_to"] = {r: [cost_to(rec[r]["hist"], r, t) for t in TARGETS] for r in ["walls", "lse", "hybrid"]}
                rec["first"] = {r: rec[r]["first_feasible"] for r in ["walls", "lse", "hybrid"]}
                out.append(rec); fout.write_text(json.dumps(out))
                print(f"{P['name']} seed {seed} n={n} p={rec['p_true']:.2e} first {rec['first']} cost to {TARGETS}: {rec['cost_to']} "
                      f"| final walls share {rec['walls']['hist'][-1]['share']:.3f} | {time.perf_counter() - t0:.0f} s", flush=True)
