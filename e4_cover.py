"""E4: the feasible set as output, built by targeted sampling.

Every rollout with sensitivities gives the output errors e(z) and their Jacobian J(z) (first order); every certified
witness adds per-sample Hessians (second order) and a certified ellipsoid. The sampler (this work) predicts the margin
at a candidate from the nearest rollout's linearization, corrects it with a GP fitted to the residuals of that
prediction, widens it by the curvature band 0.5 L ||delta||^2 / eps, and starts the next search at the uncovered
candidate with the largest optimistic margin (mu + kappa sigma). The min-norm step then moves it to a centered witness
(target margin 0.4), where a max-volume certified ellipsoid is added. The set is output twice: a certified inner set
(union of ellipsoids) and an estimate {mu > 0}.

Baselines at equal budgets of trajectory evaluations (a rollout with sensitivities costs 1 + n):
  sobol_cover : the same witness and ellipsoid steps, starts from a scrambled Sobol sequence (skipping covered points).
  sobol_gp    : Sobol points with plain rollouts (cost 1), GP on the margin, estimate {mu > 0}: the sampling route of
                solution-space methods with a surrogate.
  lse         : GP level-set estimation, straddle acquisition (Bryan et al. 2005), plain rollouts, estimate {mu > 0}.
Truth: uniform samples labeled by exact rollouts (only where the feasible fraction is large enough to measure).
Writes results/e4.json.
"""
import json, os, pathlib, time, warnings
import numpy as np
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
import e2_nonlinear_witness as e2
import e3_chain_scaling as e3
import witness as W
import ellipsoid as E

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).parent
KAPPA, NPOOL, NCHECK = 1.5, 3000, 20
QUICK = bool(os.environ.get("E4_QUICK"))


# ---------------------------------------------------------------- problems
def e2_problem(si, case):
    d = json.loads((HERE / "results" / "e2.json").read_text()); s = d["systems"][si]
    kind, al = s["kind"], s["alpha"]; th = np.array(s["gt"]["B"]["theta"])
    base = {"A": np.r_[e2.X0_REQ, 0, 0], "B": np.r_[0, 0, th], "C": np.zeros(4)}[case]
    return {"name": f"{kind} a={al:g} case {case}", "roll": lambda Z: e2.rollout(Z, kind, al),
            "mfun": lambda Z: e2.margin_batch(Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], kind, al),
            "lo": e2.LO, "hi": e2.HI, "cols": np.array(e2.CASES[case]), "base": base, "r": e2.R, "eps": e2.EPS}


def e3_problem(N, al, case, seed):
    rng = np.random.default_rng(seed); lo, hi = e3.box(N)
    th0 = np.concatenate([rng.uniform(6, 14, N), rng.uniform(0.3, 0.8, N)])
    x0n = np.concatenate([rng.uniform(-0.3, 0.3, N), rng.uniform(-1, 1, N)]); znom = np.concatenate([x0n, th0])
    roll = e3.make_roll(N, al); rollY = e3.make_roll(N, al, sens=False)
    r = roll(znom[None])[0][0]; eps = 0.15 * np.abs(r).max()
    cols = np.arange(2 * N, 4 * N) if case == "A" else np.arange(4 * N)
    return {"name": f"chain N={N} a={al:g} case {case}", "roll": roll,
            "mfun": lambda Z: W.margin(rollY(Z)[0], r, eps), "lo": lo, "hi": hi, "cols": cols, "base": znom,
            "r": r, "eps": eps}


def full(P, Xn):
    Z = np.tile(P["base"], (len(Xn), 1)); c = P["cols"]
    Z[:, c] = P["lo"][c] + (P["hi"] - P["lo"])[c] * Xn
    return Z


def margins(P, Xn, chunk=5000):
    return np.concatenate([P["mfun"](full(P, Xn[i:i + chunk])) for i in range(0, len(Xn), chunk)])


# ---------------------------------------------------------------- helpers
def gp_fit(X, y, kern=None):
    if kern is None:
        n = X.shape[1]
        kern = ConstantKernel(0.5, (1e-3, 1e2)) * Matern([0.2] * n, (1e-3, 20.0), nu=2.5) + WhiteKernel(1e-3, (1e-8, 1.0))
        g = GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=1, random_state=0)
    else:
        g = GaussianProcessRegressor(kern, normalize_y=True, optimizer=None)
    return g.fit(X, y)


def scores(pred, ft):
    tp = (pred & ft).sum()
    return {"iou": float(tp / max((pred | ft).sum(), 1)), "precision": float(tp / max(pred.sum(), 1)),
            "recall": float(tp / max(ft.sum(), 1))}


def in_union(ells, Xn):
    out = np.zeros(len(Xn), bool)
    for c, A in ells: out |= E.inside(A, Xn - c)
    return out


class Taylor:
    """Margin prediction from the nearest rollout's linearization + GP on its residuals + curvature band."""
    def __init__(self, P):
        self.P = P; self.X, self.Ee, self.G, self.m, self.res = [], [], [], [], []; self.L = None; self.g = None
        self.kern = None; self.eps = np.full(len(P["r"]), P["eps"]) if np.ndim(P["eps"]) == 0 else P["eps"]

    def lin(self, Q, exclude_last=False):
        X = np.array(self.X[:-1] if exclude_last else self.X)
        d2 = ((Q[:, None, :] - X[None]) ** 2).sum(-1); k = np.argmin(d2, 1)
        D = Q - X[k]; Ee = np.array(self.Ee)[k]; G = np.array(self.G)[k]
        mT = np.min((self.eps - np.abs(Ee + np.einsum("pkn,pn->pk", G, D))) / self.eps, 1)
        band = 0.0 if self.L is None else 0.5 * self.L * (D ** 2).sum(1) / self.eps.min()
        return mT, band

    def add(self, xn, e, Gn, m):
        self.X.append(xn); self.Ee.append(e); self.G.append(Gn); self.m.append(m)
        if len(self.X) > 1:
            mT, _ = self.lin(xn[None], exclude_last=True); self.res.append((xn, float(np.clip(m - mT[0], -2, 2))))

    def fit(self):
        if len(self.res) >= 3:
            X = np.array([a for a, _ in self.res]); y = np.array([b for _, b in self.res])
            self.g = gp_fit(X, y, self.kern if len(y) > 150 else None); self.kern = self.g.kernel_

    def predict(self, Q, chunk=2000):
        mu, sd = [], []
        for i in range(0, len(Q), chunk):
            q = Q[i:i + chunk]; mT, band = self.lin(q)
            if self.g is not None:
                gm, gs = self.g.predict(q, return_std=True)
            else:
                gm, gs = 0.0, 0.5
            mu.append(mT + gm); sd.append(np.sqrt(gs ** 2 + band ** 2))
        return np.concatenate(mu), np.concatenate(sd)


# ---------------------------------------------------------------- methods
def cover(P, mode, Xt, ft, budget, seed):
    cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; dw = hi - lo
    eps_v = np.full(len(P["r"]), P["eps"]); rng = np.random.default_rng(seed)
    T = Taylor(P); nroll = [0]; sob = qmc.Sobol(n, scramble=True, seed=seed)

    def roll(Z):
        Y, J = P["roll"](Z); nroll[0] += len(Z)
        for z, y, j in zip(Z, Y, J):
            T.add((z[cols] - lo[cols]) / dw[cols], y - P["r"], j[:, cols] * dw[cols], float(W.margin(y[None], P["r"], P["eps"])[0]))
        return Y, J
    jac = lambda Z: P["roll"](Z)[1]
    ells, cost, hist, Ls = [], 0.0, [], []; every = max(1, budget // NCHECK); nextchk = 0
    while cost < budget:
        if mode == "taylor_gp" and len(T.X) >= 2:
            T.fit(); pool = rng.uniform(0, 1, (NPOOL, n))
            if ells: pool = pool[~in_union(ells, pool)]
            mu, sd = T.predict(pool); z0 = pool[np.argmax(mu + KAPPA * sd)]
        else:
            while True:
                z0 = sob.random(1)[0]
                if not ells or not in_union(ells, z0[None])[0]: break
        k0 = nroll[0]
        res = W.qp_search(roll, lo, hi, cols, P["base"], z0[None], P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
        cost += (nroll[0] - k0) * (1 + n)
        if res["succ"][0]:
            z = res["z"][0]; zn = (z[cols] - lo[cols]) / dw[cols]
            H = E.hessians(jac, z, cols, dw); L = np.abs(np.linalg.eigvalsh(H)).max(1); cost += 2 * n * (1 + n)
            Ls.append(float(L.max())); T.L = float(np.median(Ls))
            c = E.certify(res["Y"][0] - P["r"], res["J"][0][:, cols] * dw[cols], L, eps_v, zn)
            ells.append((zn, c["A"]))
        if cost >= nextchk or cost >= budget:
            nextchk += every
            h = {"cost": cost, "n_ell": len(ells), "logvol": float(np.log(sum(np.prod(np.linalg.eigvalsh(A)) for _, A in ells) + 1e-300))}
            if Xt is not None:
                iu = in_union(ells, Xt) if ells else np.zeros(len(Xt), bool)
                h.update(cover=float((iu & ft).sum() / max(ft.sum(), 1)), bad_inside=int((iu & ~ft).sum()))
                if mode == "taylor_gp" and T.g is not None:
                    h.update({"est_" + k: v for k, v in scores(T.predict(Xt)[0] > 0, ft).items()})
            hist.append(h)
    return {"hist": hist, "n_ell": len(ells)}


def plain_gp(P, mode, Xt, ft, budget, seed):
    n = len(P["cols"]); rng = np.random.default_rng(seed); sob = qmc.Sobol(n, scramble=True, seed=seed)
    batch = max(budget // NCHECK, 5)
    X = sob.random(batch); y = np.clip(margins(P, X), -2, 2); hist = []; kern = None
    while True:
        idx = np.arange(len(X))
        if len(X) > 2500:                               # memory cap: all feasible points plus a random rest
            f = idx[y >= 0]; o = rng.permutation(idx[y < 0])[:2500 - min(len(f), 2500)]; idx = np.r_[f[:2500], o]
        g = gp_fit(X[idx], y[idx], kern if len(X) > 150 else None); kern = g.kernel_
        h = {"cost": float(len(X)), "n_feasible_seen": int((y >= 0).sum())}
        if Xt is not None:
            pred = np.concatenate([g.predict(Xt[i:i + 2000]) for i in range(0, len(Xt), 2000)]) > 0
            h.update(scores(pred, ft))
        hist.append(h)
        if len(X) >= budget: break
        if mode == "sobol_gp":
            Xb = sob.random(batch)
        else:
            pick = []
            for _ in range(batch):
                Q = rng.uniform(0, 1, (300, n)); mu, sd = g.predict(Q, return_std=True)
                pick.append(Q[np.argmax(1.96 * sd - np.abs(mu))])
            Xb = np.array(pick)
        X = np.vstack([X, Xb]); y = np.concatenate([y, np.clip(margins(P, Xb), -2, 2)])
    return {"hist": hist}


# ---------------------------------------------------------------- runs
PROBLEMS = [  # (builder, budget in trajectory evaluations, truth samples)
    (lambda: e2_problem(5, "A"), 600, 200_000),
    (lambda: e2_problem(5, "B"), 600, 200_000),
    (lambda: e2_problem(2, "C"), 2000, 3_000_000),
    (lambda: e3_problem(2, 0.0, "A", 41), 2000, 400_000),
    (lambda: e3_problem(2, 0.0, "C", 41), 5000, 2_000_000),
    (lambda: e3_problem(4, 0.0, "A", 42), 5000, 2_000_000),
]
if QUICK: PROBLEMS = [(b, bud // 4, nt // 4) for b, bud, nt in PROBLEMS[:3]]
sel = os.environ.get("E4_ONLY")
if sel: PROBLEMS = [PROBLEMS[int(i)] for i in sel.split(",")]
TSCALE = float(os.environ.get("E4_TRUTH_SCALE", "1"))   # fewer truth samples when memory is short

if __name__ == "__main__":
    fout = HERE / "results" / ("e4_quick.json" if QUICK else "e4.json")
    out = json.loads(fout.read_text()) if fout.exists() else []   # resume: keep finished problems
    for build, budget, ntruth in PROBLEMS:
        P = build(); n = len(P["cols"]); t0 = time.perf_counter(); ntruth = int(ntruth * TSCALE)
        if any(r["name"] == P["name"] for r in out): print("skip", P["name"], flush=True); continue
        Xt = np.random.default_rng(31).uniform(0, 1, (ntruth, n)); ft = margins(P, Xt) >= 0
        if ft.sum() < 100: Xt, ft = None, None
        rec = {"name": P["name"], "n": n, "budget": budget, "p_true": None if ft is None else float(ft.mean()),
               "n_true_feasible": None if ft is None else int(ft.sum())}
        for mode in ["taylor_gp", "sobol_cover"]:
            rec[mode] = cover(P, mode, Xt, ft, budget, 1)
        for mode in ["sobol_gp", "lse"]:
            rec[mode] = plain_gp(P, mode, Xt, ft, budget, 1)
        rec["n_truth"] = ntruth; out.append(rec); fout.write_text(json.dumps(out))
        a, b, c, d_ = (rec[m]["hist"][-1] for m in ["taylor_gp", "sobol_cover", "sobol_gp", "lse"])
        print(f"{P['name']} n={n} p={rec['p_true']}: taylor_gp cover {a.get('cover')} ell {a['n_ell']} bad {a.get('bad_inside')} "
              f"est IoU {a.get('est_iou')} | sobol_cover {b.get('cover')} ell {b['n_ell']} | sobol_gp IoU {c.get('iou')} "
              f"seen {c['n_feasible_seen']} | lse IoU {d_.get('iou')} seen {d_['n_feasible_seen']} | {time.perf_counter() - t0:.0f} s", flush=True)
