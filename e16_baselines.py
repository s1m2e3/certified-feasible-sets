"""E16: the certified union against baselines from the literature, at equal budget, on the E15 settings.

Problems: chain, case C, N = 16 (n = 64); springs Duffing (alpha 2) or double well (alpha 8, k shifted by -12);
tolerance eps in {0.15, 0.05, 0.02} x max|r|.
Ours (E10.grow): sobol, cont, hyb (local pool), hyb2 (pool from uncertified min-norm probes at fresh Sobol starts).
Baselines:
  box : solution-space box (Zimmermann and von Hoessle 2013; trimming as in Graff et al. 2016). Start from one min-norm
        witness; exploration: grow the box, sample NMC uniform points, trim each bad point by the single face cut that
        loses the fewest good points; consolidation (last 30 percent of the budget): no growth, trim until a sample is
        all good. Output: one box, with a sampled (not certified) good fraction.
  lse : GP level-set estimation (Gotovos et al. 2013) on the margin, threshold 0, beta^(1/2) = 3, batches of 32 by
        largest ambiguity beta sigma - |mu|, candidates uniform in the box and Gaussian around known feasible points.
        Output: the points of a 20000-point candidate set classified feasible (mu - beta sigma > 0).
Budgets: (units) the E10 budget in rollout units, a plain rollout = 1, a sensitivity rollout = 1 + n; (wall) the
largest wall time of our methods on that setting. Measured on this machine a sensitivity rollout costs 8 to 12 plain
ones, not 1 + n = 65, so the units budget favours ours and the wall budget is the fair one for plain-rollout methods.
Scores (same for every output): C_delta = share of hit-and-run samples of F within delta of the output (delta = median
distance to the final Sobol union); bad = share of points drawn in the output that violate the tube (exact rollouts).
Writes results/e16.json (appended per setting).
"""
import json, os, pathlib, time
os.environ.setdefault("E10_SMOKE", "1"); os.environ.setdefault("E10_NWIT", "10"); os.environ.setdefault("E10_GAMMAS", "2,4,8")
import numpy as np
import torch
from scipy.stats import qmc
import e10_union_reduced as E10
import e4_cover as C
import witness as W

E10.KEEP_RAW = True
HERE = pathlib.Path(__file__).parent; OUT = HERE / "results" / os.environ.get("E16_OUT", "e16.json")
SPRINGS = {"duffing": (2.0, 0.0), "dwell": (8.0, 12.0)}
EPS = [float(e) for e in os.environ.get("E16_EPS", "0.15,0.05,0.02").split(",")]
KINDS = os.environ.get("E16_SPRINGS", "duffing,dwell").split(",")
OURS = os.environ.get("E16_OURS", "sobol,cont,hyb,hyb2").split(",")
HZ, NSNAP = float(os.environ.get("E16_HZ", "2")), 12         # anytime runs go to HZ x the slowest of ours; snapshots log-spaced
NS = [int(v) for v in os.environ.get("E16_N", "16").split(",")]          # chain length; n = 4 N design variables
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NMC, GROW0, CONSOL = 100, 0.2, 0.3
BETA, BATCH, NCAP, NC = 3.0, 32, 3000, 4000


def start_witness(P, seed):
    """One min-norm witness from a Sobol start (what every method is given to begin with); returns x, rollout units."""
    cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; sob = qmc.Sobol(n, scramble=True, seed=seed); cnt = [0]

    def roll(Z):
        cnt[0] += len(Z); return P["roll"](Z)
    for _ in range(20):
        r = W.qp_search(roll, lo, hi, cols, P["base"], sob.random(1), P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
        if r["succ"][0]: return (r["z"][0][cols] - lo[cols]) / (hi - lo)[cols], cnt[0] * (1 + n)
    raise RuntimeError("no witness")


# ---------------------------------------------------------------- box (Zimmermann 2013)
def box(P, units, wall, seed, snaps=()):
    """snaps: algorithm times at which the box is copied (anytime curve); copying is outside the clock."""
    rng = np.random.default_rng(seed); t0 = time.perf_counter(); x0, cost = start_witness(P, seed); n = len(x0)
    snaps = list(snaps); shots = []
    mf = lambda X: P["mfun"](C.full(P, X)); lo, hi = np.clip(x0 - 0.005, 0, 1), np.clip(x0 + 0.005, 0, 1)
    g = GROW0; it = 0; hist = []; trace = []
    def over(frac=1.0): return cost >= frac * units or time.perf_counter() - t0 >= frac * wall
    while not over():
        consol = over(1 - CONSOL)
        if not consol:
            w = hi - lo; lo = np.clip(lo - g * w / 2, 0, 1); hi = np.clip(hi + g * w / 2, 0, 1)
        X = lo + (hi - lo) * rng.uniform(size=(NMC, n)); good = mf(X) >= 0; cost += NMC; it += 1
        a = good.mean(); hist.append(a)
        if it % 10 == 1: trace.append((cost, time.perf_counter() - t0, float(np.log10(np.maximum(hi - lo, 1e-300)).sum())))
        while snaps and time.perf_counter() - t0 >= snaps[0]: snaps.pop(0); shots.append({"t": time.perf_counter() - t0, "cost": cost, "lo": lo.copy(), "hi": hi.copy()})
        if not consol: g = float(np.clip(g * (1.2 if a > 0.8 else 0.7 if a < 0.5 else 1.0), 1e-3, 1.0))
        Gd, Bd = X[good], X[~good]
        for b in Bd[rng.permutation(len(Bd))]:
            if np.any(b < lo) or np.any(b > hi): continue           # already cut away
            keep = np.all((Gd >= lo) & (Gd <= hi), 1); Gk = Gd[keep]
            lowcut = (Gk <= b).sum(0).astype(float); highcut = (Gk >= b).sum(0).astype(float)   # good points lost by lo_i = b_i or hi_i = b_i
            w = np.maximum(hi - lo, 1e-300)                            # tie-break: the cut that removes the least volume
            lowcut += 1e-3 * (b - lo) / w; highcut += 1e-3 * (hi - b) / w
            lowcut[b >= x0] = np.inf; highcut[b <= x0] = np.inf        # every cut keeps the start design inside
            i = int(np.argmin(np.minimum(lowcut, highcut)))
            if lowcut[i] <= highcut[i]: lo[i] = b[i] + 1e-12
            else: hi[i] = b[i] - 1e-12
    walg = time.perf_counter() - t0; Xv = lo + (hi - lo) * rng.uniform(size=(2000, n)); bad = float((mf(Xv) < 0).mean())
    return {"lo": lo, "hi": hi, "cost": cost, "wall": walg, "wall_check": time.perf_counter() - t0 - walg, "iters": it, "bad": bad,
            "t_hist": trace, "shots": shots + [{"t": walg, "cost": cost, "lo": lo.copy(), "hi": hi.copy()}],
            "width_med": float(np.median(hi - lo)), "log10_vol": float(np.log10(np.maximum(hi - lo, 1e-300)).sum()),
            "good_hist_last": float(np.mean(hist[-10:])) if hist else None}


def box_dist2(X, B):
    return (np.maximum(B["lo"] - X, 0) ** 2 + np.maximum(X - B["hi"], 0) ** 2).sum(1)


# ---------------------------------------------------------------- GP level-set estimation (Gotovos 2013)
class TGP:
    """Exact GP, Matern 5/2 with one length scale, hyperparameters by marginal likelihood (Adam), on the GPU."""
    def __init__(self): self.p = None

    def _k(self, A, B, ell, sf):
        d = torch.cdist(A / ell, B / ell); s5 = 5 ** 0.5 * d
        return sf * (1 + s5 + s5 ** 2 / 3) * torch.exp(-s5)

    def fit(self, X, y, steps):
        X = torch.as_tensor(X, dtype=torch.float64, device=DEV); y = torch.as_tensor(y, dtype=torch.float64, device=DEV)
        self.ym, self.ys = y.mean(), y.std() + 1e-9; yn = (y - self.ym) / self.ys
        if self.p is None: self.p = [torch.tensor(v, dtype=torch.float64, device=DEV, requires_grad=True) for v in (np.log(0.5 * X.shape[1] ** 0.5), 0.0, np.log(1e-2))]
        opt = torch.optim.Adam(self.p, lr=0.05)
        sub = torch.randperm(len(X), device=DEV)[:1000]
        for _ in range(steps):
            ell, sf, sn = (torch.exp(v) for v in self.p); K = self._k(X[sub], X[sub], ell, sf) + (sn + 1e-6) * torch.eye(len(sub), device=DEV, dtype=torch.float64)
            L = torch.linalg.cholesky(K); a = torch.cholesky_solve(yn[sub, None], L)
            nll = 0.5 * (yn[sub] @ a[:, 0]) + torch.log(torch.diagonal(L)).sum()
            opt.zero_grad(); nll.backward(); opt.step()
        with torch.no_grad():
            ell, sf, sn = (torch.exp(v) for v in self.p); self.h = (ell, sf, sn); self.X = X
            K = self._k(X, X, ell, sf) + (sn + 1e-6) * torch.eye(len(X), device=DEV, dtype=torch.float64)
            self.L = torch.linalg.cholesky(K); self.a = torch.cholesky_solve(yn[:, None], self.L)[:, 0]

    @torch.no_grad()
    def predict(self, Q, chunk=1000):
        ell, sf, sn = self.h; mu, sd = [], []
        for i in range(0, len(Q), chunk):
            q = torch.as_tensor(Q[i:i + chunk], dtype=torch.float64, device=DEV); Ks = self._k(q, self.X, ell, sf)
            V = torch.linalg.solve_triangular(self.L, Ks.T, upper=False)
            mu.append((Ks @ self.a * self.ys + self.ym).cpu().numpy())
            sd.append((torch.sqrt(torch.clamp(sf - (V ** 2).sum(0), min=1e-12)) * self.ys).cpu().numpy())
        return np.concatenate(mu), np.concatenate(sd)


def lse(P, units, wall, seed, snaps=()):
    rng = np.random.default_rng(seed); t0 = time.perf_counter(); x0, cost = start_witness(P, seed); n = len(x0)
    snaps = list(snaps); shots = []; paused = [0.0]
    clock = lambda: time.perf_counter() - t0 - paused[0]
    mf = lambda X: np.clip(P["mfun"](C.full(P, X)), -2, 1)
    X = np.vstack([x0, qmc.Sobol(n, scramble=True, seed=seed).random(64)]); y = mf(X); cost += 64; gp = TGP(); it = 0; trace = []

    def cands(m):
        F = X[y >= 0]; h = m // 4; Q = rng.uniform(size=(m, n))       # a quarter uniform, the rest around feasible points
        sc = np.array([0.005, 0.02, 0.05])[rng.integers(3, size=m - h)][:, None]
        Q[h:] = np.clip(F[rng.integers(len(F), size=m - h)] + sc * rng.standard_normal((m - h, n)), 0, 1)
        return Q
    while cost < units and clock() < wall and len(X) < NCAP:
        gp.fit(X, y, 60 if it % 10 == 0 else 0); Q = cands(NC); mu, sd = gp.predict(Q); amb = BETA * sd - np.abs(mu)
        pick = []
        for j in np.argsort(-amb):                                        # top ambiguity, kept apart
            if all(np.sum((Q[j] - Q[k]) ** 2) > 1e-4 for k in pick): pick.append(j)
            if len(pick) == BATCH: break
        Xn = Q[pick]; X = np.vstack([X, Xn]); y = np.concatenate([y, mf(Xn)]); cost += len(Xn); it += 1
        if it % 10 == 1: trace.append((cost, clock()))
        while snaps and clock() >= snaps[0]:
            snaps.pop(0); ts = clock(); tp = time.perf_counter()
            gp.fit(X, y, 0); Qs = cands(5000); m_, s_ = gp.predict(Qs)
            shots.append({"t": ts, "cost": cost, "R": Qs[m_ - BETA * s_ > 0], "Ro": Qs[m_ > 0]}); paused[0] += time.perf_counter() - tp
    gp.fit(X, y, 60); Q = cands(20000); mu, sd = gp.predict(Q); R = Q[mu - BETA * sd > 0]; Ro = Q[mu > 0]; walg = clock(); tq = time.perf_counter()
    Rv = R[rng.permutation(len(R))[:2000]]; bad = float((P["mfun"](C.full(P, Rv)) < 0).mean()) if len(Rv) else None
    Rov = Ro[rng.permutation(len(Ro))[:2000]]; bad_o = float((P["mfun"](C.full(P, Rov)) < 0).mean()) if len(Rov) else None
    shots.append({"t": walg, "cost": cost, "R": R, "Ro": Ro})
    return {"R": R, "Ro": Ro, "cost": cost, "wall": walg, "wall_check": time.perf_counter() - tq, "t_hist": trace, "shots": shots, "n_eval": len(X), "iters": it, "bad": bad, "bad_opt": bad_o,
            "n_R": int(len(R)), "n_Ro": int(len(Ro)), "feas_frac_data": float((y >= 0).mean())}


def pts_dist2(X, R, chunk=2000):
    if len(R) == 0: return np.full(len(X), np.inf)
    Rt = torch.as_tensor(R, dtype=torch.float64, device=DEV); out = []
    for i in range(0, len(X), chunk):
        out.append((torch.cdist(torch.as_tensor(X[i:i + chunk], dtype=torch.float64, device=DEV), Rt).min(1).values ** 2).cpu().numpy())
    return np.concatenate(out)


def shadow_box(B, Xtr):
    """Share of F's 5 to 95 percent interval along each principal axis covered by the box's projection."""
    V = Xtr["pc"]; c = 0.5 * (B["lo"] + B["hi"]) @ V; h = np.abs(V).T @ (0.5 * (B["hi"] - B["lo"]))
    a, b = np.maximum(c - h, Xtr["flo"]), np.minimum(c + h, Xtr["fhi"]); return np.maximum(b - a, 0) / (Xtr["fhi"] - Xtr["flo"])


def shadow_pts(R, Xtr):
    """Same for a point set (its projected range; generous, gaps not removed)."""
    if len(R) == 0: return np.zeros(Xtr["pc"].shape[1])
    pr = R @ Xtr["pc"]; a, b = np.maximum(pr.min(0), Xtr["flo"]), np.minimum(pr.max(0), Xtr["fhi"])
    return np.maximum(b - a, 0) / (Xtr["fhi"] - Xtr["flo"])


# ---------------------------------------------------------------- one setting
def union_bad(P, sets, rng, m=2000):
    w = np.array([np.exp(S["lv"] - max(T["lv"] for T in sets)) for S in sets]); w /= w.sum()
    idx = rng.choice(len(sets), size=m, p=w); Xs = np.vstack([E10.sample_set(sets[i], 1, rng) for i in idx])
    Xs = Xs[np.all((Xs >= 0) & (Xs <= 1), 1)]
    return float((P["mfun"](C.full(P, Xs)) < 0).mean()) if len(Xs) else None


def run(sp, ef, N=16, seed=1):
    E10.AL, E10.K0 = SPRINGS[sp]; E10.EPSF = ef
    P = E10.problem(N, "C"); n = len(P["cols"]); budget = E10.NWIT_BUDGET * (2 * n * (1 + n) + 15 * (1 + n))
    t0 = time.perf_counter(); Xtr = E10.truth(P, 1000 + seed); X = Xtr["X"]; rng = np.random.default_rng(5)
    rec = {"spring": sp, "epsf": ef, "N": N, "name": P["name"], "n": n, "budget_units": budget, "wall_truth": time.perf_counter() - t0, "methods": {}}; D = {}; Dset = {}; CUR = {}
    for mode in OURS:
        t0 = time.perf_counter(); r = E10.grow(P, mode, budget, seed, Xtr); wall = time.perf_counter() - t0; sets = r["raw"]
        Ds = np.stack([E10.set_dist2(X, S) for S in sets]) if sets else np.full((1, len(X)), np.inf)
        D[mode] = Ds.min(0); Dset[mode] = (Ds, sets)
        walg = wall - r["time"]["score"]                                   # algorithm time: total minus the in-loop truth scoring
        m = {"wall_total": wall, "wall": walg, "time": r["time"], "t_sets": [(float(S["cost_at"]), float(S["t_at"])) for S in sets], "cost": float(sets[-1]["cost_at"]) if sets else None, "n_sets": len(sets), "n_fail": r["hist"][-1]["n_fail"],
             "bad": union_bad(P, sets, rng) if sets else None}
        if sets:
            cv = E10.proj_coverage(sets, Xtr); m.update({"log10_vol": E10.union_stats(sets, rng)[0]["log10_vol"], "shadow_mean": float(cv.mean()), "shadow_top10": float(cv[:10].mean())})
        if mode in ("hyb", "hyb2", "steer"): m["kinds"] = {k: sum(w["kind"] == k for w in r["steps"]) for k in ("glob", "cont", "prom", "wit")}; m["delta_int"] = r["delta_int"]
        if mode == "steer": m["probes"] = r["probes"]; m["n_batch"] = r["n_batch"]
        rec["methods"][mode] = m; print(f"{P['name']} {mode}: {len(sets)} sets, {walg:.0f} s algorithm ({wall:.0f} s with scoring), bad {m['bad']}", flush=True)
    wall_ref = max(m["wall"] for m in rec["methods"].values()); rec["wall_ref"] = wall_ref
    for tag, (u, wl) in {"units": (budget, 1e9), "wall": (1e12, wall_ref)}.items():
        B = box(P, u, wl, seed); D[f"box_{tag}"] = box_dist2(X, B)
        cv = shadow_box(B, Xtr); rec["methods"][f"box_{tag}"] = {k: v for k, v in B.items() if k not in ("lo", "hi", "shots")} | {"shadow_mean": float(cv.mean()), "shadow_top10": float(cv[:10].mean())}
        print(f"  box_{tag}: cost {B['cost']:.0f}, {B['wall']:.0f} s, iters {B['iters']}, bad {B['bad']:.3f}, median width {B['width_med']:.2e}", flush=True)
        L = lse(P, u, wl, seed); D[f"lse_{tag}"] = pts_dist2(X, L["R"]); D[f"lseopt_{tag}"] = pts_dist2(X, L["Ro"])
        cv, cvo = shadow_pts(L["R"], Xtr), shadow_pts(L["Ro"], Xtr)
        rec["methods"][f"lse_{tag}"] = {k: v for k, v in L.items() if k not in ("R", "Ro", "shots")} | {"shadow_mean": float(cv.mean()), "shadow_top10": float(cv[:10].mean())}
        rec["methods"][f"lseopt_{tag}"] = {"bad": L["bad_opt"], "shadow_mean": float(cvo.mean()), "shadow_top10": float(cvo[:10].mean())}
        print(f"  lse_{tag}: cost {L['cost']:.0f}, {L['wall']:.0f} s, evals {L['n_eval']}, |R| {L['n_R']} bad {L['bad']}, |R opt| {L['n_Ro']} bad {L['bad_opt']}", flush=True)
        torch.cuda.empty_cache()
    H = HZ * wall_ref; grid = list(H * np.geomspace(0.01, 1, NSNAP)); rec["horizon"] = H
    B = box(P, 1e12, H, seed, grid); vb = np.random.default_rng(9); CUR["box"] = []
    for sh in B["shots"]:
        Xv = sh["lo"] + (sh["hi"] - sh["lo"]) * vb.uniform(size=(500, n))
        CUR["box"].append({"t": sh["t"], "cost": sh["cost"], "d2": box_dist2(X, sh), "log10_vol": float(np.log10(np.maximum(sh["hi"] - sh["lo"], 1e-300)).sum()),
                           "shadow_mean": float(shadow_box(sh, Xtr).mean()), "bad": float((P["mfun"](C.full(P, Xv)) < 0).mean())})
    L = lse(P, 1e12, H, seed, grid); CUR["lse"], CUR["lseopt"] = [], []
    for sh in L["shots"]:
        for key, Rk in (("lse", sh["R"]), ("lseopt", sh["Ro"])):
            Rv = Rk[vb.permutation(len(Rk))[:500]]
            CUR[key].append({"t": sh["t"], "cost": sh["cost"], "d2": pts_dist2(X, Rk), "log10_vol": None, "shadow_mean": float(shadow_pts(Rk, Xtr).mean()),
                             "bad": float((P["mfun"](C.full(P, Rv)) < 0).mean()) if len(Rv) else None})
    torch.cuda.empty_cache()
    for mode, (Ds, sets) in Dset.items():
        if not sets: CUR[mode] = []; continue
        ts = np.array([S["t_at"] for S in sets]); ks = sorted({int(np.searchsorted(ts, t, "right")) for t in grid} | {len(sets)}); CUR[mode] = []
        for k in ks:
            if k == 0: continue
            CUR[mode].append({"t": float(ts[k - 1]), "cost": float(sets[k - 1]["cost_at"]), "d2": Ds[:k].min(0), "log10_vol": E10.union_stats(sets[:k], rng)[0]["log10_vol"],
                              "shadow_mean": float(E10.proj_coverage(sets[:k], Xtr).mean()), "bad": 0.0 if k < len(sets) else rec["methods"][mode]["bad"]})
    QS = (0.05, 0.1, 0.25, 0.5); dls = {q: float(np.quantile(D["sobol"], q)) for q in QS}; dl2 = dls[0.5]
    rec["delta"] = dl2 ** 0.5; rec["deltas"] = {str(q): v ** 0.5 for q, v in dls.items()}
    for k, d in D.items():
        mm = rec["methods"].setdefault(k, {}); mm["C_delta"] = float((d <= dl2).mean()); mm["C_0"] = float((d <= 1e-12).mean())
        mm["C_q"] = {str(q): float((d <= v).mean()) for q, v in dls.items()}
    print(f"  deltas {[round(v ** 0.5, 3) for v in dls.values()]} (Sobol distance quantiles {QS})", flush=True)
    rec["curves"] = {k: [{kk: vv for kk, vv in pt.items() if kk != "d2"} | {"C_0": float((pt["d2"] <= 1e-12).mean()),
                                                                           "C_q": {str(q): float((pt["d2"] <= v).mean()) for q, v in dls.items()}} for pt in pts]
                     for k, pts in CUR.items()}
    for k, pts in rec["curves"].items():
        print(f"  curve {k:7s} " + " ".join(f"{p['t']:.0f}s:{p['C_q']['0.5']:.2f}" for p in pts), flush=True)
    for k in D:
        mm = rec["methods"][k]; print(f"  {k:12s} C_0 {mm['C_0']:.3f} C_q " + " ".join(f"{v:.3f}" for v in mm["C_q"].values()) + f" bad {mm.get('bad')} | shadow {mm.get('shadow_mean', float('nan')):.3f} top10 {mm.get('shadow_top10', float('nan')):.3f} | log10 vol {mm.get('log10_vol', float('nan')):.1f}", flush=True)
    return rec


if __name__ == "__main__":
    out = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(r["spring"], r["epsf"], r.get("N", 16)) for r in out}
    for N in NS:
        for sp in KINDS:
            for ef in EPS:
                if (sp, ef, N) in done: continue
                out.append(run(sp, ef, N)); OUT.write_text(json.dumps(out, default=float)); print(f"== saved N {N} {sp} eps {ef}", flush=True)
