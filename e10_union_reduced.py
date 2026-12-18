"""E10: GP-guided growth of the certified union with the reduced certificate, oscillator chain (alpha = 2), n = 8 to 64.

The E8 walls route with the E9 inner block: each min-norm witness gets per-sample Hessians (L_j) and a reduced
certificate (ellipsoid on the local pinned subspace U = row space of the normalized Jacobian, times a ball of radius tb
on its orthogonal complement; zero leak, one convex solve of size d = rank G). Two ways to pick the next start, same
budget in trajectory evaluations (sensitivity rollout 1 + n, Hessians 2n(1 + n)):
  gp    : E4 Taylor + residual GP, UCB mu + kappa sigma over a pool (half uniform in the box, half Gaussian around the
          witnesses, sd 0.05), points already in the union removed.
  sobol : scrambled Sobol starts, points already in the union skipped.
Scores per checkpoint:
  log10 volume of the union (sets clipped to the box, box volume 1), Karp-Luby estimate from the mixture of the sets;
  share of F inside the union, F sampled by hit-and-run (shrinkage slice along random lines, exact plain rollouts),
  chains started at independent min-norm witnesses (an estimate of the reachable part of F, not of all of F);
  bad: exact rollouts of points drawn uniformly in the union that violate the tube (final checkpoint).
Writes results/e10.json (or e10_smoke.json with E10_SMOKE=1). Run with MKL_THREADING_LAYER=SEQUENTIAL.
"""
import json, math, os, pathlib, sys, time, warnings
import numpy as np
from scipy.stats import qmc
from scipy.special import gammaln, logsumexp
from scipy.stats import norm
import fast_dyn; fast_dyn.install()
import e3_chain_scaling as e3
import e4_cover as C
import witness as W
import ellipsoid as E
from gpu_gp import GPU

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).parent
SMOKE = bool(os.environ.get("E10_SMOKE"))
AL = float(os.environ.get("E10_AL", "2.0"))
K0 = float(os.environ.get("E10_K0", "0"))        # linear stiffness shift: k in [2 - K0, 30 - K0]; K0 > 0 makes springs double wells
EPSF = float(os.environ.get("E10_EPSF", "0.15"))  # tolerance as a fraction of max|r|
GAMMAS = [float(g) for g in os.environ.get("E10_GAMMAS", "2").split(",")]   # continuation step lengths in units of tb
CONFIGS = [(4, "A"), (8, "A"), (8, "C"), (16, "C"), (32, "C")]   # n = 8, 16, 32, 64 (the E9 problems), 128
NWIT_BUDGET = int(os.environ.get("E10_NWIT", "6" if SMOKE else "40"))   # budget in witness-equivalents
NCHECK = 4 if SMOKE else 10
NCH, BURN, KEEP, THIN = (128, 200, 200, 4) if SMOKE else (256, 400, 600, 4)
NVAL = 1000 if SMOKE else 4000
KAPPA, NPOOL = C.KAPPA, C.NPOOL


# ---------------------------------------------------------------- problem (identical to E9)
def problem(N, case):
    rng = np.random.default_rng(100 + N); lo, hi = e3.box(N); lo[2 * N:3 * N] -= K0; hi[2 * N:3 * N] -= K0
    th0 = np.concatenate([rng.uniform(6, 14, N) - K0, rng.uniform(0.3, 0.8, N)])
    x0n = np.concatenate([rng.uniform(-0.3, 0.3, N), rng.uniform(-1, 1, N)]); znom = np.concatenate([x0n, th0])
    roll = e3.make_roll(N, AL); rollY = e3.make_roll(N, AL, sens=False)
    r = roll(znom[None])[0][0]; eps = EPSF * np.abs(r).max()
    cols = np.arange(2 * N, 4 * N) if case == "A" else np.arange(4 * N)
    mf = lambda Z: np.concatenate([W.margin(rollY(Z[i:i + 4096])[0], r, eps) for i in range(0, len(Z), 4096)])
    return {"name": f"chain N={N} a={AL:g} k0={K0:g} eps={EPSF:g} case {case}", "N": N, "case": case, "roll": roll, "mfun": mf,
            "lo": lo, "hi": hi, "cols": cols, "base": znom, "r": r, "eps": eps}


# ---------------------------------------------------------------- reduced sets
def log_ball(k):
    return 0.5 * k * math.log(math.pi) - gammaln(0.5 * k + 1)


SPLIT = os.environ.get("E10_SPLIT", "1") == "1"       # curvature split by subspace (ellipsoid.certify_reduced_split)
CERT = os.environ.get("E10_CERT", "proj")           # proj: energy-cut U and projected Hessian (E12); full: all of H
ETA = float(os.environ.get("E10_ETA", "0.9999"))    # Jacobian energy kept in the pinned subspace
PROBE = int(os.environ.get("E10_PROBE", "8"))       # random complement probes for the Frobenius estimate of Lbb
MODES = os.environ.get("E10_MODES", "gp,sobol").split(",")   # gp, sobol, cont, contgp
HWARM, HREFIT, HCH, HIT = 4, 5, 16, 40               # hybrid: Sobol warm-up sets, new chains every k sets, chains, steps
KEEP_RAW = False
STEER_HR = os.environ.get("E10_STEER_HR", "1") == "1"   # steer: gain measured on hit-and-run spread of the probes
STEER_WIT = os.environ.get("E10_STEER_WIT", "1") == "1"  # steer: add hit-and-run spread of the witnesses as candidates
HPB = 16                                              # steer: probes per batch (uncertified min-norm searches at Sobol starts)
HPROBE, HPIT = 8, 20                                  # hyb2: uncertified min-norm probes per refit (Sobol starts), HR steps from them                                     # set True by importers that need the full sets (e14)
NCAND, GAMMA = 256, 2.0                              # continuation candidates per pick, step in units of the set radius


def make_set(zn, e, G, H, eps_v):
    _, sv, vt = np.linalg.svd(G, full_matrices=False); U = vt[sv > 1e-9 * sv[0]].T
    if SPLIT and U.shape[1] < len(zn):          # split only matters when a complement exists
        R = E.certify_reduced_split(e, G, H, eps_v, U)
    else:
        R = E.certify_reduced(e, G, np.abs(np.linalg.eigvalsh(H)).max(1), eps_v, U)
    n, d = len(zn), U.shape[1]
    lv = R["logvol"] + log_ball(d) + (log_ball(n - d) if n > d else 0.0)
    if n > d and R["tb"] <= 1e-12: lv = -np.inf
    return {"c": zn, "U": U, "Ad": R["Ad"], "Adinv": R["Adinv"], "tb": R["tb"], "ta": R["ta"], "d": d, "lv": float(lv),
            "n_split": R.get("n_split")}


def dir_jac(P, z, D, dw, cols, h=1e-4):
    """Directional differences of the normalized Jacobian along the columns of D (n,p): (K, n, p) = H_j D."""
    Z = np.tile(z, (2 * D.shape[1], 1))
    for a in range(D.shape[1]):
        Z[2 * a, cols] += h * D[:, a] * dw[cols]; Z[2 * a + 1, cols] -= h * D[:, a] * dw[cols]
    J = np.concatenate([P["roll"](Z[i:i + 32])[1] for i in range(0, len(Z), 32)])[:, :, cols] * dw[cols]
    return np.stack([(J[2 * a] - J[2 * a + 1]) / (2 * h) for a in range(D.shape[1])], -1)


def proj_curv(P, z, G, cols, dw, rng):
    """Energy-cut pinned subspace U (fraction ETA of sum sigma^2) and split curvatures from 2(d + p) Jacobian
    rollouts: Laa, Lab exact from H U, Lbb Frobenius estimate from p complement probes, L the 2x2 block bound."""
    n = G.shape[1]; _, sv, vt = np.linalg.svd(G, full_matrices=False); en = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    rank = int((sv > 1e-9 * sv[0]).sum()); d = min(rank, int(np.searchsorted(en, ETA) + 1)); U = vt[:d].T
    Pb = np.eye(n) - U @ U.T; HU = dir_jac(P, z, U, dw, cols)
    Laa = np.linalg.norm(0.5 * (np.einsum("nd,knp->kdp", U, HU) + np.einsum("nd,knp->kpd", U, HU)), 2, axis=(1, 2))
    if d < n:
        p = min(PROBE, n - d); Q, _ = np.linalg.qr(Pb @ rng.standard_normal((n, p)))
        Lab = np.linalg.norm(np.einsum("mn,knd->kmd", Pb, HU), 2, axis=(1, 2))
        Lbb = np.sqrt((n - d) / p) * np.linalg.norm(np.einsum("mn,knp->kmp", Pb, dir_jac(P, z, Q, dw, cols)), axis=(1, 2))
    else:
        p = 0; Lab = Lbb = np.zeros(len(Laa))
    L = np.array([np.linalg.norm(np.array([[a, b], [b, c]]), 2) for a, b, c in zip(Laa, Lab, Lbb)])
    return U, (Laa, Lab, Lbb, L), 2 * (d + p) * (1 + n)


def make_set_curv(zn, e, G, U, curv, eps_v):
    R = E.certify_reduced_curv(e, G, U, eps_v, E.curvature_options(*curv))
    n, d = len(zn), U.shape[1]
    if R is None: return None
    lv = R["logvol"] + log_ball(d) + (log_ball(n - d) if n > d else 0.0)
    if n > d and R["tb"] <= 1e-12: lv = -np.inf
    if n == d: R["tb"] = 0.0
    return {"c": zn, "U": U, "Ad": R["Ad"], "Adinv": np.linalg.inv(R["Ad"]), "tb": R["tb"], "ta": R["ta"], "d": d,
            "lv": float(lv), "n_split": None}


def inside(S, X):
    D = X - S["c"]; A = D @ S["U"]; B = D - A @ S["U"].T
    ok = ((A @ S["Adinv"].T) ** 2).sum(1) <= 1.0
    if S["U"].shape[1] < X.shape[1]: ok &= (B * B).sum(1) <= S["tb"] ** 2
    return ok


def in_union(sets, X):
    out = np.zeros(len(X), bool)
    for S in sets: out |= inside(S, X)
    return out


def sample_set(S, m, rng):
    n, d = len(S["c"]), S["d"]
    v = rng.standard_normal((m, d)); v *= (rng.uniform(size=m) ** (1 / d) / np.linalg.norm(v, axis=1))[:, None]
    X = S["c"] + (v @ S["Ad"]) @ S["U"].T
    if n > d:
        b = rng.standard_normal((m, n)); b -= (b @ S["U"]) @ S["U"].T
        b *= (S["tb"] * rng.uniform(size=m) ** (1 / (n - d)) / np.linalg.norm(b, axis=1))[:, None]; X += b
    return X


def set_extent(S, V):
    """Radial extent of a set along unit directions V (n,k) (columns), symmetric sets."""
    A = V.T @ S["U"]; q = np.linalg.norm(A @ S["Adinv"].T, axis=1); ext = np.where(q > 1e-15, 1 / np.maximum(q, 1e-300), np.inf)
    if S["U"].shape[1] < V.shape[0]:
        Bn = np.linalg.norm(V.T - A @ S["U"].T, axis=1); ext = np.minimum(ext, np.where(Bn > 1e-15, S["tb"] / np.maximum(Bn, 1e-300), np.inf))
    return ext


def scaled_set(S, g):
    T = dict(S); T["Ad"] = g * S["Ad"]; T["Adinv"] = S["Adinv"] / g; T["tb"] = g * S["tb"]
    T["lv"] = S["lv"] + len(S["c"]) * np.log(g); return T


GROW = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def union_growth(P, sets, rng, m=500):
    """Largest scale g in GROW at which m uniform points of the union of scaled sets all pass exact rollouts."""
    best = 0.0
    for g in GROW:
        _, Xu = union_stats([scaled_set(S, g) for S in sets], rng, m=4 * m, nval=m)
        if len(Xu) == 0 or np.any(P["mfun"](C.full(P, Xu)) < 0): break
        best = g
    return best


def union_stats(sets, rng, m=20000, nval=0):
    """Karp-Luby: vol(U (S_i cap box)) = sum V_i * E_mix[1(x in box) / c(x)]. Also nval uniform points of the union."""
    lv = np.array([S["lv"] for S in sets]); ok = np.isfinite(lv)
    if not ok.any(): return {"log10_vol": -np.inf}, np.zeros((0, len(sets[0]["c"]) if sets else 0))
    idx = np.flatnonzero(ok); p = np.exp(lv[idx] - logsumexp(lv[idx])); cnt = rng.multinomial(m, p)
    X = np.vstack([sample_set(sets[i], k, rng) for i, k in zip(idx, cnt) if k])
    cX = np.zeros(len(X)); inb = np.all((X >= 0) & (X <= 1), 1)
    for S in sets: cX += inside(S, X)
    w = inb / np.maximum(cX, 1)
    out = {"log10_vol": float((logsumexp(lv[idx]) + np.log(max(w.mean(), 1e-300))) / np.log(10)),
           "inbox_frac": float(inb.mean()), "mean_overlap": float(cX[inb].mean()) if inb.any() else float("nan")}
    keep = rng.uniform(size=len(X)) < w                          # accept 1/c(x) in the box: uniform on the union
    return out, X[keep][:nval]


def cont_pool(sets, m, rng):
    """Continuation candidates: a step of GAMMA x tb out of a random set along a random free direction (along a
    pinned direction, GAMMA x ta, when the set has no complement); clipped to the box, points in the union dropped."""
    n = len(sets[0]["c"]); X = np.empty((m, n))
    for a, i in enumerate(rng.integers(len(sets), size=m)):
        S = sets[i]; w = rng.standard_normal(n); Uw = S["U"] @ (S["U"].T @ w)
        gm = GAMMAS[rng.integers(len(GAMMAS))]
        if S["d"] < n and S["tb"] > 0: w, r = w - Uw, gm * S["tb"]
        else: w, r = Uw, gm * S["ta"]
        X[a] = S["c"] + r * w / np.linalg.norm(w)
    X = np.clip(X, 0, 1); keep = ~in_union(sets, X)
    return X[keep] if keep.any() else X


def set_dist2(X, S):
    """Squared distance from points X to the set S: pinned ellipsoid exact (Lagrange bisection), free ball closed form."""
    Y = X - S["c"]; a = Y @ S["U"]
    free = np.maximum(np.linalg.norm(Y - a @ S["U"].T, axis=1) - S["tb"], 0) ** 2 if S["d"] < X.shape[1] else 0.0
    _, sg, Rt = np.linalg.svd(S["Ad"]); q = a @ Rt.T; s2 = np.maximum(sg ** 2, 1e-300)
    out = (q * q / s2).sum(1) > 1; lo = np.zeros(len(X)); hi = sg.max() * np.linalg.norm(q, axis=1) + 1e-12
    for _ in range(60):
        lam = 0.5 * (lo + hi); f = ((q * q) * s2 / (s2 + lam[:, None]) ** 2).sum(1) > 1
        lo = np.where(f, lam, lo); hi = np.where(f, hi, lam)
    lam = 0.5 * (lo + hi); pin = ((q * lam[:, None] / (s2 + lam[:, None])) ** 2).sum(1)
    return np.where(out, pin, 0.0) + free


def sqdist(A, B):
    return np.maximum((A * A).sum(1)[:, None] - 2 * A @ B.T + (B * B).sum(1)[None], 0)


def novelty(X, Wz):
    return np.sqrt(np.maximum(((X * X).sum(1)[:, None] - 2 * X @ Wz.T + (Wz * Wz).sum(1)[None]), 0)).min(1)


def proj_coverage(sets, Xtr):
    """Shadow coverage: along each principal direction v of F, the length of the union of the sets' projections
    [c.v - h(v), c.v + h(v)] (h the support function) inside F's 5 to 95 percent interval, over that interval."""
    V = Xtr["pc"]; flo, fhi = Xtr["flo"], Xtr["fhi"]; C_ = np.array([S["c"] @ V for S in sets])
    Hs = np.array([np.linalg.norm(S["Ad"] @ (S["U"].T @ V), axis=0)
                   + S["tb"] * np.linalg.norm(V - S["U"] @ (S["U"].T @ V), axis=0) for S in sets])
    a, b = np.maximum(C_ - Hs, flo), np.minimum(C_ + Hs, fhi); cov = np.zeros(V.shape[1])
    for k in range(V.shape[1]):
        o = np.argsort(a[:, k]); cur_a, cur_b, tot = 0.0, 0.0, 0.0
        for i in o:
            if b[i, k] <= a[i, k]: continue
            if cur_b <= cur_a or a[i, k] > cur_b: tot += max(cur_b - cur_a, 0); cur_a, cur_b = a[i, k], b[i, k]
            else: cur_b = max(cur_b, b[i, k])
        tot += max(cur_b - cur_a, 0); cov[k] = tot / max(fhi[k] - flo[k], 1e-12)
    return cov


# ---------------------------------------------------------------- truth: hit-and-run in F
def truth(P, seed):
    """NCH chains of hit-and-run with shrinkage on the line (uniform target on F cap box), started at independent
    min-norm witnesses; directions isotropic for half the burn-in, then N(0, Sigma) with Sigma the chain covariance."""
    cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; dw = hi - lo; rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    sr = W.qp_search(P["roll"], lo, hi, cols, P["base"], rng.uniform(0, 1, (NCH, n)), P["r"], P["eps"], tau=0.3,
                     maxit=40, target=0.05)
    ok = np.flatnonzero(sr["succ"]); X = (sr["z"][ok][:, cols] - lo[cols]) / dw[cols]
    X = X[rng.integers(len(X), size=NCH)]                       # refill failed starts from found witnesses
    mf = lambda Xn: P["mfun"](C.full(P, Xn)); nev = 0; samples = []; acc_shr = []
    Lc = np.eye(n)
    for it in range(BURN + KEEP):
        if it == BURN // 2:
            Sg = np.cov(X.T) + 1e-10 * np.eye(n); Lc = np.linalg.cholesky(Sg)
        Dd = rng.standard_normal((NCH, n)) @ Lc.T; Dd /= np.linalg.norm(Dd, axis=1, keepdims=True)
        up = np.where(Dd > 1e-15, (1 - X) / np.maximum(Dd, 1e-300), np.inf); dn = np.where(Dd < -1e-15, -X / np.minimum(Dd, -1e-300), np.inf)
        a = -np.min(np.stack([np.where(Dd > 1e-15, X / np.maximum(Dd, 1e-300), np.inf),
                              np.where(Dd < -1e-15, (1 - X) / np.maximum(-Dd, 1e-300), np.inf)]), 0).min(1)
        b = np.minimum(up, dn).min(1); act = np.ones(NCH, bool); t = np.zeros(NCH); ns = np.zeros(NCH)
        for _ in range(40):
            ia = np.flatnonzero(act)
            if len(ia) == 0: break
            tt = rng.uniform(a[ia], b[ia]); m = mf(np.clip(X[ia] + tt[:, None] * Dd[ia], 0, 1)); nev += len(ia); ns[ia] += 1
            good = m >= 0; t[ia[good]] = tt[good]; act[ia[good]] = False
            bad = ia[~good]; tb_ = tt[~good]; a[bad] = np.where(tb_ < 0, tb_, a[bad]); b[bad] = np.where(tb_ >= 0, tb_, b[bad])
        X = np.clip(X + t[:, None] * Dd, 0, 1); acc_shr.append(float(ns.mean()))
        if it >= BURN and (it - BURN) % THIN == 0: samples.append(X.copy())
    Xs = np.concatenate(samples); wv, pc = np.linalg.eigh(np.cov(Xs.T)); pc = pc[:, ::-1]
    pr = (Xs - Xs.mean(0)) @ pc; hw = 0.5 * (np.quantile(pr, 0.95, 0) - np.quantile(pr, 0.05, 0))
    pa = Xs @ pc; flo, fhi = np.quantile(pa, 0.05, 0), np.quantile(pa, 0.95, 0)
    return {"X": Xs, "pc": pc, "hw": hw, "flo": flo, "fhi": fhi, "half": len(samples) // 2 * NCH, "n_evals": nev, "n_start_wit": int(len(ok)),
            "mean_shrinks": float(np.mean(acc_shr)), "t": time.perf_counter() - t0,
            "axis_sd": np.sort(np.linalg.eigvalsh(np.cov(Xs.T)))[::-1] ** 0.5}


def hr_chains(P, X0, iters, rng, keep_from, thin=2):
    """Hit-and-run with shrinkage on the line, uniform on F cap box, from feasible starts X0 (normalized). Directions
    from the spread of X0 (plus an isotropic part). Returns samples after keep_from iterations and the rollout count."""
    n = X0.shape[1]; X = X0.copy(); m = len(X); nev = 0; out = []
    mf = lambda Xn: P["mfun"](C.full(P, Xn))
    Sg = np.cov(X.T) + 1e-4 * np.eye(n) if m > 2 else np.eye(n); Lc = np.linalg.cholesky(Sg)
    for it in range(iters):
        Dd = rng.standard_normal((m, n)) @ Lc.T; Dd /= np.linalg.norm(Dd, axis=1, keepdims=True)
        a = -np.min(np.stack([np.where(Dd > 1e-15, X / np.maximum(Dd, 1e-300), np.inf),
                              np.where(Dd < -1e-15, (1 - X) / np.maximum(-Dd, 1e-300), np.inf)]), 0).min(1)
        b = np.min(np.stack([np.where(Dd > 1e-15, (1 - X) / np.maximum(Dd, 1e-300), np.inf),
                             np.where(Dd < -1e-15, -X / np.minimum(Dd, -1e-300), np.inf)]), 0).min(1)
        act = np.ones(m, bool); t = np.zeros(m)
        for _ in range(30):
            ia = np.flatnonzero(act)
            if len(ia) == 0: break
            tt = rng.uniform(a[ia], b[ia]); g = mf(np.clip(X[ia] + tt[:, None] * Dd[ia], 0, 1)) >= 0; nev += len(ia)
            t[ia[g]] = tt[g]; act[ia[g]] = False; bad = ia[~g]; tb_ = tt[~g]
            a[bad] = np.where(tb_ < 0, tb_, a[bad]); b[bad] = np.where(tb_ >= 0, tb_, b[bad])
        X = np.clip(X + t[:, None] * Dd, 0, 1)
        if it == iters // 3: Sg = np.cov(X.T) + 1e-4 * np.eye(n); Lc = np.linalg.cholesky(Sg)
        if it >= keep_from and (it - keep_from) % thin == 0: out.append(X.copy())
    return np.concatenate(out), nev


# ---------------------------------------------------------------- sampler
class TaylorG(C.Taylor):
    def fit(self):
        super().fit(); self.gg = GPU(self.g) if self.g is not None else None

    def predict(self, Q, chunk=2000):
        mu, sd = [], []
        for i in range(0, len(Q), chunk):
            q = Q[i:i + chunk]; mT, band = self.lin(q)
            gm, gs = self.gg.mean_std(q) if getattr(self, "gg", None) is not None else (0.0, 0.5)
            mu.append(mT + gm); sd.append(np.sqrt(gs ** 2 + band ** 2))
        return np.concatenate(mu), np.concatenate(sd)


def grow(P, mode, budget, seed, Xtr):
    cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; dw = hi - lo
    eps_v = np.full(len(P["r"]), P["eps"]); rng = np.random.default_rng(seed); vr = np.random.default_rng(seed + 7)
    T = TaylorG(P); nroll = [0]; sob = qmc.Sobol(n, scramble=True, seed=seed)
    tm = {"pick": 0.0, "search": 0.0, "hess": 0.0, "cert": 0.0, "score": 0.0}; tstart = time.perf_counter()

    def roll(Z):
        Y, J = P["roll"](Z); nroll[0] += len(Z)
        if mode in ("gp", "contgp"):
            for z, y, j in zip(Z, Y, J):
                T.add((z[cols] - lo[cols]) / dw[cols], y - P["r"], j[:, cols] * dw[cols], float(W.margin(y[None], P["r"], P["eps"])[0]))
        return Y, J
    jac = lambda Z: np.concatenate([P["roll"](Z[i:i + 32])[1] for i in range(0, len(Z), 32)])
    sets, hist, Ls, wit = [], [], [], []; cost = 0.0; every = budget / NCHECK; nextchk = every; nfail = 0
    if mode == "hyb2":                                  # hybrid v2: pi from cheap uncertified probes spread over F
        pool = np.zeros((0, n)); dmin = np.zeros(0); isprobe = np.zeros(0, bool); dint = None; nref = -1; nhr = 0
        stat = {"glob": [0, 0, 0.0], "cont": [0, 0, 0.0]}; steps = []; nprobe = 0
    if mode == "steer":                                 # steered hybrid: nu-probes priced by the drop in truncated mean distance
        pool = np.zeros((0, n)); dmin = np.zeros(0); used = np.zeros(0, bool); isprobe = np.zeros(0, bool); dint = None; Dtr = None; nhr = 0; steps = []
        stat = {"prom": [0, 0, 0.0], "cont": [0, 0, 0.0], "glob": [0, 0, 0.0], "wit": [0, 0, 0.0]}; pst = {"n": 0, "ok": 0, "cost": 0.0}
        ghat_new, nbatch = [], 0; iswit = np.zeros(0, bool); nref = -1

        def sgain(Xc, rh):                              # estimated drop of E_nu min(d(z,U), D) if a region of radius rh is certified at Xc
            d0 = np.minimum(np.sqrt(dmin), Dtr); out_ = []
            for i in range(0, len(Xc), 256):
                dc = np.maximum(np.sqrt(sqdist(Xc[i:i + 256], pool)) - rh, 0.0)
                out_.append((d0[None, :] - np.minimum(d0[None, :], dc)).mean(1))
            return np.concatenate(out_) if out_ else np.zeros(0)

        def draw_batch():
            nonlocal pool, dmin, used, isprobe, iswit, dint, Dtr, nbatch, cost, nhr
            nroll[0] = 0
            st0 = sob.random(4 * HPB); st0 = st0[~in_union(sets, st0)][:HPB]           # free rejection of starts inside U
            if not len(st0): st0 = sob.random(HPB)
            pr = W.qp_search(roll, lo, hi, cols, P["base"], st0, P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
            c_ = nroll[0] * (1 + n); cost += c_; pst["n"] += len(st0); pst["cost"] += c_; nbatch += 1
            ok_ = np.flatnonzero(pr["succ"]); pst["ok"] += len(ok_)
            if not len(ok_): return
            Xp = (pr["z"][ok_][:, cols] - lo[cols]) / dw[cols]
            if STEER_HR:                                  # spread each probe uniformly within its component (target: uniform on F)
                Xh, nev = hr_chains(P, Xp, HPIT, rng, keep_from=HPIT // 2, thin=5); cost += nev; nhr += nev
            else:
                Xh = np.zeros((0, n))
            Xn = np.vstack([Xp, Xh]); dn = np.min(np.stack([set_dist2(Xn, S) for S in sets]), 0)
            if dint is None: dint = float(np.sqrt(np.median(dn))); Dtr = float(np.sqrt(np.quantile(dn, 0.9)))   # truncation D
            pool = np.vstack([pool, Xn]); dmin = np.concatenate([dmin, dn]); used = np.concatenate([used, np.zeros(len(Xn), bool)])
            isprobe = np.concatenate([isprobe, np.arange(len(Xn)) < len(Xp)]); iswit = np.concatenate([iswit, np.zeros(len(Xn), bool)])

        def draw_wit():                                   # uniform on F near the union: hit-and-run from the witnesses
            nonlocal pool, dmin, used, isprobe, iswit, cost, nhr, nref
            W0 = np.array(wit)[rng.integers(len(wit), size=HCH)]
            Xn, nev = hr_chains(P, W0, HIT, rng, keep_from=HIT // 2); cost += nev; nhr += nev; nref = len(sets)
            dn = np.min(np.stack([set_dist2(Xn, S) for S in sets]), 0)
            pool = np.vstack([pool, Xn]); dmin = np.concatenate([dmin, dn]); used = np.concatenate([used, np.zeros(len(Xn), bool)])
            isprobe = np.concatenate([isprobe, np.zeros(len(Xn), bool)]); iswit = np.concatenate([iswit, np.ones(len(Xn), bool)])

    if mode == "hyb":                                   # hybrid state: on-F sample of pi, uncovered mass, per-kind stats
        pool = np.zeros((0, n)); dmin = np.zeros(0); dint = None; nref = -1; nhr = 0
        stat = {"glob": [0, 0, 0.0], "cont": [0, 0, 0.0]}          # tries, successes, cost spent
        steps = []
    while cost < budget:
        t0 = time.perf_counter(); cost0 = cost; kind, pred = "glob", None
        if mode == "hyb2" and len(sets) >= HWARM:
            if len(sets) - nref >= HREFIT:                 # probes: min-norm searches from fresh Sobol starts, not certified
                nroll[0] = 0
                pr = W.qp_search(roll, lo, hi, cols, P["base"], sob.random(HPROBE), P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
                cost += nroll[0] * (1 + n); ok = np.flatnonzero(pr["succ"]); nprobe += len(ok); nref = len(sets)
                if len(ok):
                    Xp = (pr["z"][ok][:, cols] - lo[cols]) / dw[cols]
                    Xh, nev = hr_chains(P, Xp, HPIT, rng, keep_from=HPIT // 2, thin=5); cost += nev; nhr += nev
                    Xn = np.vstack([Xp, Xh]); dn = np.min(np.stack([set_dist2(Xn, S) for S in sets]), 0)
                    pool = np.vstack([pool, Xn]); dmin = np.concatenate([dmin, dn]); isprobe = np.concatenate([isprobe, np.arange(len(Xn)) < len(Xp)])
                if isprobe.any(): dint = float(np.sqrt(np.median(dmin[isprobe])))   # delta: median probe distance to the union
            if dint is None:
                for _ in range(1000):
                    z0 = sob.random(1)[0]
                    if not in_union(sets, z0[None])[0]: break
            else:
                unc = (dmin > dint ** 2).astype(float); rhat = float(np.median([S["tb"] for S in sets]))
                gi = np.flatnonzero(unc > 0); gi = gi[rng.permutation(len(gi))[:NCAND]]
                cand = np.vstack([pool[gi], cont_pool(sets, NCAND, rng)]); kinds = np.array(["glob"] * len(gi) + ["cont"] * (len(cand) - len(gi)))
                gain = np.concatenate([(sqdist(cand[i:i + 256], pool) <= (dint + rhat) ** 2) @ unc for i in range(0, len(cand), 256)]) / len(pool)
                q = {k: (v[1] + 1) / (v[0] + 2) for k, v in stat.items()}
                cg = stat["glob"][2] / max(stat["glob"][0], 1); cc = stat["cont"][2] / stat["cont"][0] if stat["cont"][0] else cg
                cpk = {"glob": max(cg, 1.0), "cont": max(cc, 1.0)}
                score = np.array([q[k] * g_ / cpk[k] for k, g_ in zip(kinds, gain)])
                b = int(np.argmax(score)); z0 = cand[b]; kind = str(kinds[b]); pred = float(gain[b])
        elif mode == "steer" and len(sets) >= HWARM:
            if STEER_WIT and dint is not None and len(sets) - nref >= HREFIT: draw_wit()
            for _ in range(4):                          # at most 4 refreshes per pick
                if dint is None: draw_batch(); continue
                rhat = float(np.median([S["tb"] for S in sets]))
                si = np.flatnonzero(~used); si = si[rng.permutation(len(si))[:NCAND]]
                cand = np.vstack([pool[si], cont_pool(sets, NCAND, rng)])
                kinds = np.array([("prom" if isprobe[i] else "wit" if iswit[i] else "glob") for i in si] + ["cont"] * NCAND)
                gain = sgain(cand, rhat)
                q = {k: (v[1] + 1) / (v[0] + 2) for k, v in stat.items()}
                cdef = stat["glob"][2] / stat["glob"][0] if stat["glob"][0] else 1.0
                cpk = {k: max(v[2] / v[0] if v[0] else cdef, 1.0) for k, v in stat.items()}
                score = np.array([q[k] * g_ / cpk[k] for k, g_ in zip(kinds, gain)])
                cprobe = pst["cost"] / max(pst["ok"], 1)                   # cost per probe witness
                pp = np.flatnonzero(isprobe); gnew = float(sgain(pool[pp[rng.permutation(len(pp))[:NCAND]]], rhat).mean())   # probes are iid nu
                rate_new = q["prom"] * gnew / (cprobe + cpk["prom"])       # a fresh probe, then certified
                if len(si) == 0 or rate_new > score.max():
                    draw_batch(); continue
                break
            if dint is None or not (~used).any():
                for _ in range(1000):                   # no probe witness in hand: plain Sobol start
                    z0 = sob.random(1)[0]
                    if not in_union(sets, z0[None])[0]: break
                kind = "glob"
            else:
                b = int(np.argmax(score)); z0 = cand[b]; kind = str(kinds[b]); pred = float(gain[b])
                if kind in ("prom", "glob", "wit"): used[si[b]] = True
        elif mode == "hyb" and len(sets) >= HWARM:
            if len(sets) - nref >= HREFIT:                 # pi: short hit-and-run chains from the witnesses (plain rollouts)
                W0 = np.array(wit)[rng.integers(len(wit), size=HCH)]
                Xn, nev = hr_chains(P, W0, HIT, rng, keep_from=HIT // 2); cost += nev; nhr += nev; nref = len(sets)
                dn = np.min(np.stack([set_dist2(Xn, S) for S in sets]), 0)
                pool = np.vstack([pool, Xn]); dmin = np.concatenate([dmin, dn])
                if dint is None: dint = float(np.sqrt(np.median(dmin)))          # delta: median distance at warm-up
            unc = (dmin > dint ** 2).astype(float); rhat = float(np.median([S["tb"] for S in sets]))
            gi = np.flatnonzero(unc > 0); gi = gi[rng.permutation(len(gi))[:NCAND]]
            cand = np.vstack([pool[gi], cont_pool(sets, NCAND, rng)]); kinds = np.array(["glob"] * len(gi) + ["cont"] * (len(cand) - len(gi)))
            gain = np.concatenate([(sqdist(cand[i:i + 256], pool) <= (dint + rhat) ** 2) @ unc for i in range(0, len(cand), 256)]) / len(pool)
            q = {k: (v[1] + 1) / (v[0] + 2) for k, v in stat.items()}
            cg = stat["glob"][2] / max(stat["glob"][0], 1)
            cc = stat["cont"][2] / stat["cont"][0] if stat["cont"][0] else cg
            cpk = {"glob": max(cg, 1.0), "cont": max(cc, 1.0)}
            score = np.array([q[k] * g_ / cpk[k] for k, g_ in zip(kinds, gain)])
            b = int(np.argmax(score)); z0 = cand[b]; kind = str(kinds[b]); pred = float(gain[b])
        elif mode in ("cont", "contgp") and sets:
            cands = cont_pool(sets, NCAND, rng); score = novelty(cands, np.array(wit))
            if mode == "contgp" and len(T.X) >= 2:
                T.fit(); mu, sd = T.predict(cands); score = score * norm.cdf(mu / np.maximum(sd, 1e-9))
            z0 = cands[np.argmax(score)]
        elif mode == "gp" and len(T.X) >= 2:
            T.fit(); pool = rng.uniform(0, 1, (NPOOL, n))
            if wit:
                Wz = np.array(wit); h = NPOOL // 2
                pool[h:] = np.clip(Wz[rng.integers(len(Wz), size=NPOOL - h)] + 0.05 * rng.standard_normal((NPOOL - h, n)), 0, 1)
            if sets: pool = pool[~in_union(sets, pool)]
            mu, sd = T.predict(pool); z0 = pool[np.argmax(mu + KAPPA * sd)]
        else:
            for _ in range(1000):
                z0 = sob.random(1)[0]
                if not sets or not in_union(sets, z0[None])[0]: break
        tm["pick"] += time.perf_counter() - t0; t0 = time.perf_counter()
        nroll[0] = 0
        res = W.qp_search(roll, lo, hi, cols, P["base"], z0[None], P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
        cost += nroll[0] * (1 + n); tm["search"] += time.perf_counter() - t0
        if res["succ"][0]:
            z = res["z"][0]; zn = (z[cols] - lo[cols]) / dw[cols]; t0 = time.perf_counter()
            Gn = res["J"][0][:, cols] * dw[cols]; e = res["Y"][0] - P["r"]
            if CERT == "proj":
                U, curv, hc = proj_curv(P, z, Gn, cols, dw, rng); L = curv[3]
            else:
                H = E.hessians(jac, z, cols, dw); L = np.abs(np.linalg.eigvalsh(H)).max(1); hc = 2 * n * (1 + n)
            cost += hc; Ls.append(float(L.max())); T.L = float(np.median(Ls)); tm["hess"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            S = make_set_curv(zn, e, Gn, U, curv, eps_v) if CERT == "proj" else make_set(zn, e, Gn, H, eps_v)
            tm["cert"] += time.perf_counter() - t0
            if S is not None:
                if sets:
                    Xs_ = sample_set(S, 200, vr); ib = np.all((Xs_ >= 0) & (Xs_ <= 1), 1)
                    S["redund"] = float(in_union(sets, Xs_[ib]).mean()) if ib.any() else float("nan")
                S["cost_at"] = cost; S["t_at"] = time.perf_counter() - tstart - tm["score"]; S["cont"] = bool(mode in ("cont", "contgp") and len(sets) > 0) or kind == "cont"
                if mode in ("hyb", "hyb2", "steer") and len(pool):
                    d2 = set_dist2(pool, S)
                    real = float(((dmin > dint ** 2) & (d2 <= dint ** 2)).mean()) if dint else None
                    dmin = np.minimum(dmin, d2); steps.append({"kind": kind, "pred": pred, "real": real, "cost": cost - cost0})
                sets.append(S); wit.append(zn)
        else:
            nfail += 1
        if mode in ("hyb", "hyb2", "steer"):
            st_ = stat[kind]; st_[0] += 1; st_[1] += int(bool(res["succ"][0])); st_[2] += cost - cost0
        if cost >= nextchk or cost >= budget:
            nextchk += every; t0 = time.perf_counter(); last = cost >= budget
            h = {"cost": cost, "n_wit": len(sets), "n_fail": nfail}
            if sets:
                st, Xu = union_stats(sets, vr, nval=NVAL if last else 0); h.update(st)
                h["share"] = float(in_union(sets, Xtr["X"]).mean())
                cv = proj_coverage(sets, Xtr); h["cov_mean"] = float(cv.mean()); h["cov_top10"] = float(cv[:10].mean())
                h["redund_mean"] = float(np.nanmean([S.get("redund", np.nan) for S in sets[1:]])) if len(sets) > 1 else float("nan")
                h["share_halves"] = [float(in_union(sets, Xtr["X"][:Xtr["half"]]).mean()), float(in_union(sets, Xtr["X"][Xtr["half"]:]).mean())]
                if last and len(Xu):
                    mv = P["mfun"](C.full(P, Xu)); h["val_n"] = int(len(Xu)); h["val_bad"] = int((mv < 0).sum())
                    h["val_min_margin"] = float(mv.min())
                if last:
                    ext = np.max([set_extent(S, Xtr["pc"]) for S in sets], 0); ratio = ext / Xtr["hw"]
                    h["radius_ratio_q"] = np.quantile(ratio, [0, 0.25, 0.5, 0.75, 1]).tolist()
                    h["radius_ratio_top10"] = float(np.median(ratio[:10]))     # the ten widest directions of F
                    h["growth"] = union_growth(P, sets, vr)
            tm["score"] += time.perf_counter() - t0; hist.append(h)
    return {"hist": hist, "time": tm,
            "sets": [{"d": S["d"], "tb": S["tb"], "ta": S["ta"], "lv10": S["lv"] / np.log(10), "n_split": S.get("n_split")} for S in sets],
            **({"raw": sets} if KEEP_RAW else {}),
            **({"steps": steps, "stat": {k: v[:3] for k, v in stat.items()}, "delta_int": dint, "pool": pool, "wpool": np.ones(len(pool)),
                "pool_true": (P["mfun"](C.full(P, pool)) >= 0) if len(pool) else np.zeros(0, bool), "hr_cost": nhr, **({"probes": pst, "n_batch": nbatch} if mode == "steer" else {})} if mode in ("hyb", "hyb2", "steer") else {})}


if __name__ == "__main__":
    fout = HERE / "results" / (os.environ["E10_TAG"] + ".json") if os.environ.get("E10_TAG") else HERE / "results" / (("e10_smoke" if SMOKE else "e10") + ("_proj" if CERT == "proj" else "") + ("" if SPLIT else "_iso") + ".json")
    out = json.loads(fout.read_text()) if fout.exists() else []
    seeds = [int(s) for s in os.environ.get("E10_SEEDS", "1").split(",")]
    sel = os.environ.get("E10_ONLY"); confs = [CONFIGS[int(i)] for i in sel.split(",")] if sel else CONFIGS
    for N, case in confs:
        P = problem(N, case); n = len(P["cols"])
        budget = NWIT_BUDGET * (2 * n * (1 + n) + 15 * (1 + n))
        for seed in seeds:
            if any(r["name"] == P["name"] and r["seed"] == seed for r in out): print("skip", P["name"], seed, flush=True); continue
            Xtr = truth(P, 1000 + seed)
            print(f"{P['name']} n={n} truth: {len(Xtr['X'])} samples from {Xtr['n_start_wit']}/{NCH} start witnesses, "
                  f"{Xtr['n_evals']} rollouts, {Xtr['mean_shrinks']:.1f} per step, {Xtr['t']:.0f} s; "
                  f"chain sd max/min {Xtr['axis_sd'][0]:.3g}/{Xtr['axis_sd'][-1]:.3g}", flush=True)
            rec = {"name": P["name"], "seed": seed, "n": n, "budget": budget,
                   "truth": {k: (v.tolist() if isinstance(v, np.ndarray) and k != "X" else v) for k, v in Xtr.items() if k not in ("X", "pc")}}
            for mode in MODES:
                t0 = time.perf_counter(); rec[mode] = grow(P, mode, budget, seed, Xtr); rec[mode]["wall"] = time.perf_counter() - t0
                hl = rec[mode]["hist"][-1]
                print(f"  {mode:5s}: wit {hl['n_wit']} fail {hl['n_fail']} log10vol {hl.get('log10_vol', float('nan')):.1f} "
                      f"share {hl.get('share', 0):.3f} cov {hl.get('cov_mean', 0):.3f}/{hl.get('cov_top10', 0):.3f} redund {hl.get('redund_mean', float('nan')):.2f} bad {hl.get('val_bad')}/{hl.get('val_n')} growth {hl.get('growth')} "
                      f"radius/F q {np.round(hl.get('radius_ratio_q', []), 3).tolist()} top10 {hl.get('radius_ratio_top10', float('nan')):.3f} "
                      f"| {rec[mode]['wall']:.0f} s {({k: round(v, 1) for k, v in rec[mode]['time'].items()})}", flush=True)
            out.append(rec); fout.write_text(json.dumps(out))
