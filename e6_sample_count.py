"""E6: how many trajectory evaluations it takes to cover the feasible set F, at three levels of information.

  M1 pure GP      : GP level-set estimation (straddle, Bryan et al. 2005) on plain rollouts (cost 1 each). Output: the
                    estimate {mu > 0} and the conservative set {mu - 2 sigma > 0}.
  M2 GP + walls   : the E4 sampler (taylor_gp): rollouts with sensitivities (cost 1 + n), min-norm witness step,
                    per-witness Hessians (cost 2n(1 + n)), certified ellipsoids, residual GP with UCB on uncovered points.
  M2b M2 + boundary witnesses: after each centered witness, min-norm searches started just past the NBOUND nearest
                    walls (tau 0.05) land on the boundary of F; each gets Hessians and a certified ellipsoid.
  M3 M2b + shape  : M2b plus what the wall curvature implies, at no rollout cost:
                    (i)   second-order Taylor mean at the nearest witness and the GP std capped by the cubic bound
                          M ||delta||^3 / 6 (Prop. certreg (a)); M from Prop. weaknl (case B, first order in alpha) or,
                          where no bound is derived, estimated from witness Hessian differences (labelled uncertified);
                    (ii)  convex balls (Prop. certreg (a), (b)): every wall that may be active in the ball is concave
                          there, so F meets the ball in a convex set and the hull of certified points in it is covered;
                    (iii) dents (Prop. certreg (d)): a pair p+, p- certified feasible with the midpoint m certified
                          infeasible. m enters the GP as a known infeasible point, p+ and p- are visited first;
                    (iv)  case B only: the first start is the Chebyshev center of the alpha = 0 feasible set, which is a
                          polytope in the initial state (closed form, no rollout of the nonlinear model).
Coverage of M2 and M3 is the fraction of true F inside the certified set (bad_inside counts truth-infeasible points in
it). Writes results/e6b.json (results/e6.json holds the first version, without boundary witnesses). Run with MKL_THREADING_LAYER=SEQUENTIAL in the minnorm env.
"""
import json, os, pathlib, sys, time, warnings
import numpy as np
import cvxpy as cp
from scipy.spatial import Delaunay
from scipy.stats import qmc
import e4_cover as C
import e2_nonlinear_witness as e2
import witness as W
import ellipsoid as E

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).parent
C.NCHECK = 40
TARGETS = [0.5, 0.75, 0.9]


# ---------------------------------------------------------------- third-derivative bounds
def weaknl_M(P, al):
    """Prop. weaknl: M_j = 6 alpha int_0^{t_j} |h(t_j - s)| ||phi(s) o dw||^3 ds in normalized coordinates (case B)."""
    k, c = P["base"][2], P["base"][3]; wd = np.sqrt(k - c * c / 4); dw = (P["hi"] - P["lo"])[P["cols"]]
    S = np.linspace(0, e2.TK[-1], 8001)
    h = lambda t: np.exp(-c * t / 2) * np.sin(wd * t) / wd
    ph = np.stack([np.exp(-c * S / 2) * (np.cos(wd * S) + c / (2 * wd) * np.sin(wd * S)), h(S)])
    nphi3 = np.linalg.norm(ph * dw[:, None], axis=0) ** 3
    return np.array([6 * al * np.trapezoid(np.abs(h(tj - S[S <= tj + 1e-12])) * nphi3[S <= tj + 1e-12], S[S <= tj + 1e-12])
                     for tj in e2.TK])


def estimate_M(wit):
    """Uncertified: 1.5 x the largest Hessian change per unit distance over witness pairs, per output."""
    if len(wit) < 2: return None
    Z = np.array([w["zn"] for w in wit]); H = np.array([w["H"] for w in wit]); best = None
    for a in range(len(wit)):
        for b in range(a):
            d = np.linalg.norm(Z[a] - Z[b])
            if d < 1e-6: continue
            r = np.linalg.norm(H[a] - H[b], ord=2, axis=(1, 2)) / d
            best = r if best is None else np.maximum(best, r)
    return None if best is None else 1.5 * best


# ---------------------------------------------------------------- wall geometry at a witness
def walls(w):
    """Both sides of each tube constraint: slack c = eps - sigma e, gradient -sigma G, Hessian -sigma H."""
    e, G, H, eps = w["e"], w["G"], w["H"], w["eps"]
    c = np.r_[eps - e, eps + e]; g = np.r_[-G, G]; Hc = np.r_[-H, H]
    return c, g, Hc


def bounds(w, M2, Dn):
    """Lower and upper bounds of every wall slack at offsets Dn (P,n): quadratic model -/+ M ||D||^3 / 6."""
    c, g, Hc = walls(w)
    q = c[None] + Dn @ g.T + 0.5 * np.einsum("pn,knm,pm->pk", Dn, Hc, Dn)
    r3 = M2[None] * (np.linalg.norm(Dn, axis=1) ** 3)[:, None] / 6
    return q - r3, q + r3


def convex_radius(w, M2, rmax=0.5):
    """Largest rho such that every wall either stays positive on the ball or is concave on it (Prop. certreg (a), (b))."""
    c, g, Hc = walls(w); gn = np.linalg.norm(g, axis=1); Hn = np.linalg.norm(Hc, ord=2, axis=(1, 2))
    lam = np.linalg.eigvalsh(Hc)[:, -1]

    # tangent version (Prop. certreg (c)): phi_mu(c) = (1 - exp(-mu c)) / mu has the same zero superlevel set and
    # Hessian exp(-mu c)(H - mu g g^T), negative definite at z0 once mu > mu* = (Lam + Lam^2 / kT) / A^2, where -kT is the
    # largest tangent eigenvalue; its Hessian moves by at most exp(mu C-)(mu^2 G^3 + 3 mu G Lb + M) per unit distance.
    n = g.shape[1]; kT = np.full(len(c), -np.inf); lam_mu = np.full((len(c), 3), np.inf); MU = np.zeros((len(c), 3))
    for j in range(len(c)):
        nh = g[j] / max(gn[j], 1e-12); Pt = np.eye(n) - np.outer(nh, nh); V = np.linalg.svd(Pt)[0][:, :n - 1]
        kT[j] = -np.linalg.eigvalsh(V.T @ Hc[j] @ V)[-1]
        if kT[j] > 0:
            mus = (Hn[j] + Hn[j] ** 2 / kT[j]) / max(gn[j], 1e-12) ** 2 * np.array([1.5, 2.0, 4.0])
            MU[j] = mus; lam_mu[j] = [np.linalg.eigvalsh(Hc[j] - m * np.outer(g[j], g[j]))[-1] for m in mus]

    def good(r):
        low = c - gn * r - 0.5 * Hn * r * r - M2 * r ** 3 / 6
        inactive = low > 0
        concave = lam + M2 * r <= 0
        G = gn + Hn * r + 0.5 * M2 * r * r; Lb = Hn + M2 * r; Cm = np.maximum(0.0, -low)
        with np.errstate(over="ignore", invalid="ignore"):
            Mg = np.exp(MU * Cm[:, None]) * (MU ** 2 * G[:, None] ** 3 + 3 * MU * (G * Lb)[:, None] + M2[:, None])
            tang = (np.exp(-MU * c[:, None]) * lam_mu + Mg * r <= 0).any(1)
        return bool(np.all(inactive | concave | tang))
    if not good(1e-9): return 0.0
    lo_, hi_ = 0.0, rmax
    if good(hi_): return hi_
    for _ in range(40):
        mid = 0.5 * (lo_ + hi_); lo_, hi_ = (mid, hi_) if good(mid) else (lo_, mid)
    return lo_


def find_dent(w, M2, box_ok):
    """Prop. certreg (d) by search: for a wall convex along its tangent, a pair p+-, certified feasible on every wall and
    in the box, whose midpoint m is certified infeasible on that wall. Returns (p+, p-, m, upper bound at m) or None."""
    c, g, Hc = walls(w); zn = w["zn"]; n = len(zn); A = np.linalg.norm(g, axis=1)
    S = np.r_[0.0, np.geomspace(1e-3, 0.6, 40)]; Dl = np.geomspace(2e-3, 0.6, 40)   # fine near the wall
    order = np.argsort(c / np.maximum(A, 1e-12))                  # nearest walls first
    for j in order[:12]:
        nh = g[j] / max(A[j], 1e-12); Pt = np.eye(n) - np.outer(nh, nh)
        lam, V = np.linalg.eigh(Pt @ Hc[j] @ Pt); v = V[:, -1]; kap = lam[-1]
        if kap <= 1e-9: continue
        ss, dd = np.meshgrid(S, Dl, indexing="ij"); ss, dd = ss.ravel(), dd.ravel()
        Dm = -ss[:, None] * nh[None]; Dp, Dq = Dm + dd[:, None] * v[None], Dm - dd[:, None] * v[None]
        lp, _ = bounds(w, M2, Dp); lq, _ = bounds(w, M2, Dq); _, um = bounds(w, M2, Dm)
        okk = (lp.min(1) > 0) & (lq.min(1) > 0) & (um[:, j] < 0) & box_ok(zn + Dp) & box_ok(zn + Dq) & box_ok(zn + Dm)
        if okk.any():
            i = np.flatnonzero(okk)[np.argmin(dd[okk])]
            return zn + Dp[i], zn + Dq[i], zn + Dm[i], float(um[i, j] / w["eps"][j % len(w["eps"])])
    return None


def ell_points(ells, n, rng, m=200):
    pts = []
    for c, A in ells:
        p = c + E.sample_inside(A, m, rng); pts.append(p[(p >= 0).all(1) & (p <= 1).all(1)]); pts.append(c[None])
    return np.vstack(pts) if pts else np.zeros((0, n))


def hull_cover(balls, pts, Xq):
    out = np.zeros(len(Xq), bool); n = Xq.shape[1]
    for zc, rho in balls:
        Pb = pts[np.linalg.norm(pts - zc, axis=1) <= rho]
        if len(Pb) < n + 1: continue
        inB = np.flatnonzero(np.linalg.norm(Xq - zc, axis=1) <= rho)
        if not len(inB): continue
        try:
            out[inB] |= Delaunay(Pb).find_simplex(Xq[inB]) >= 0
        except Exception:
            pass
    return out


# ---------------------------------------------------------------- M3 surrogate
class Taylor3(C.Taylor):
    """Second-order mean at the nearest witness, GP std capped by the cubic bound there."""
    def __init__(self, P):
        super().__init__(P); self.H = {}; self.M2 = None

    def lin(self, Q, exclude_last=False, with_cap=False):
        X = np.array(self.X[:-1] if exclude_last else self.X)
        k = np.argmin(((Q[:, None, :] - X[None]) ** 2).sum(-1), 1)
        D = Q - X[k]; Y = np.array(self.Ee)[k] + np.einsum("pkn,pn->pk", np.array(self.G)[k], D)
        band = np.zeros(len(Q)) if self.L is None else 0.5 * self.L * (D ** 2).sum(1) / self.eps.min()
        cap = np.full(len(Q), np.inf)
        for key in set(k.tolist()) & set(self.H):
            rows = k == key; Dr = D[rows]
            Y[rows] += 0.5 * np.einsum("pn,knm,pm->pk", Dr, self.H[key], Dr)
            if self.M2 is not None:
                cap[rows] = (self.M2[:len(self.eps)][None] * (np.linalg.norm(Dr, axis=1) ** 3)[:, None] / 6 / self.eps).max(1)
                band[rows] = 0.0
        mT = np.min((self.eps - np.abs(Y)) / self.eps, 1)
        return (mT, band, cap) if with_cap else (mT, band)

    def predict(self, Q, chunk=2000):
        mu, sd = [], []
        for i in range(0, len(Q), chunk):
            q = Q[i:i + chunk]; mT, band, cap = self.lin(q, with_cap=True)
            gm, gs = self.g.predict(q, return_std=True) if self.g is not None else (np.zeros(len(q)), np.full(len(q), 0.5))
            gm = np.clip(gm, -cap, cap); s = np.minimum(np.sqrt(gs ** 2 + band ** 2), cap)
            mu.append(mT + gm); sd.append(s)
        return np.concatenate(mu), np.concatenate(sd)


def linear_anchor(P):
    """Chebyshev center (normalized coordinates) of {|Y_lin(z) - r| <= eps} in the box, alpha = 0 model, case B."""
    cols = P["cols"]; dw = (P["hi"] - P["lo"])[cols]; zb = P["base"].copy(); zb[cols] = P["lo"][cols] + 0.5 * dw
    Y, J = e2.rollout(zb[None], "duffing", 0.0); G = J[0][:, cols] * dw; e0 = Y[0] - P["r"]
    x = cp.Variable(len(cols)); t = cp.Variable(); gn = np.linalg.norm(G, axis=1)
    lin = e0 + G @ (x - 0.5)
    cp.Problem(cp.Maximize(t), [lin + gn * t <= P["eps"], -lin + gn * t <= P["eps"], x >= t, x <= 1 - t]).solve(solver=cp.CLARABEL)
    return np.clip(x.value, 0, 1), float(t.value)


# ---------------------------------------------------------------- M2 and M3
BSTEP, NBOUND = 0.05, 2       # overshoot past the linearized wall, boundary witnesses per centered witness


def cover3(P, Xt, ft, budget, seed, Mfix=None, anchor=None, shape=True, boundary=True):
    cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; dw = hi - lo
    eps_v = np.full(len(P["r"]), P["eps"]); rng = np.random.default_rng(seed)
    T = Taylor3(P); nroll = [0]; sob = qmc.Sobol(n, scramble=True, seed=seed)
    box_ok = lambda Z: (Z >= 0).all(1) & (Z <= 1).all(1)

    def roll(Z):
        Y, J = P["roll"](Z); nroll[0] += len(Z)
        for z, y, j in zip(Z, Y, J):
            T.add((z[cols] - lo[cols]) / dw[cols], y - P["r"], j[:, cols] * dw[cols], float(W.margin(y[None], P["r"], P["eps"])[0]))
        return Y, J
    jac = lambda Z: P["roll"](Z)[1]
    ells, wit, balls, dents, anchors = [], [], [], [], ([] if anchor is None else [anchor])
    cost, hist, Ls = 0.0, [], []; every = max(1, budget // C.NCHECK); nextchk = 0; rpts = np.random.default_rng(7)

    def covered(Q):
        out = C.in_union(ells, Q) if ells else np.zeros(len(Q), bool)
        if balls: out |= hull_cover(balls, np.vstack([ell_points(ells, n, rpts, 60)] + [d[:2] for d in dents]), Q)
        return out

    while cost < budget:
        z0 = None
        while anchors:
            a = anchors.pop(0)
            if not covered(a[None])[0]: z0 = a; break
        if z0 is None and len(T.X) >= 2:
            T.fit(); pool = rng.uniform(0, 1, (C.NPOOL, n)); pool = pool[~covered(pool)]
            mu, sd = T.predict(pool); z0 = pool[np.argmax(mu + C.KAPPA * sd)]
        if z0 is None:
            while True:
                z0 = sob.random(1)[0]
                if not covered(z0[None])[0]: break
        new = []
        def search(start, tau, target):
            nonlocal cost
            k0 = nroll[0]
            res = W.qp_search(roll, lo, hi, cols, P["base"], start[None], P["r"], P["eps"], tau=tau, maxit=30, target=target)
            cost += (nroll[0] - k0) * (1 + n)
            if not res["succ"][0]: return None
            z = res["z"][0]; zn = (z[cols] - lo[cols]) / dw[cols]
            H = E.hessians(jac, z, cols, dw); L = np.abs(np.linalg.eigvalsh(H)).max(1); cost += 2 * n * (1 + n)
            Ls.append(float(L.max())); T.L = float(np.median(Ls))
            e = res["Y"][0] - P["r"]; Gn = res["J"][0][:, cols] * dw[cols]
            c = E.certify(e, Gn, L, eps_v, zn); ells.append((zn, c["A"]))
            if shape: T.H[int(np.argmin(((np.array(T.X) - zn) ** 2).sum(1)))] = H
            w = {"zn": zn, "e": e, "G": Gn, "H": H, "eps": eps_v}; wit.append(w); new.append(w); return w
        w0 = search(z0, 0.5, 0.4)                              # centered witness
        if w0 is not None and boundary:                         # walk out: min-norm projection from past the nearest walls
            cw, gw, _ = walls(w0); A_ = np.linalg.norm(gw, axis=1); dist = cw / np.maximum(A_, 1e-12)
            seen = []
            for j in np.argsort(dist):
                u = -gw[j] / max(A_[j], 1e-12)
                if any(abs(u @ s) > 0.9 for s in seen): continue
                seen.append(u); search(np.clip(w0["zn"] + (dist[j] + BSTEP) * u, 0, 1), 0.05, 0.0)
                if len(seen) == NBOUND or cost >= budget: break
        if new and shape:
            Mk = Mfix if Mfix is not None else estimate_M(wit)
            if Mk is not None:
                M2 = np.r_[Mk, Mk]; T.M2 = M2; balls = []
                for w in wit:                                   # M may change (estimate): recompute all
                    rho = convex_radius(w, M2)
                    if rho > 1e-4: balls.append((w["zn"], rho))
                for w in new:
                    d = find_dent(w, M2, box_ok)
                    if d is not None:
                        dents.append(d); anchors += [d[0], d[1]]
                        mT, _ = T.lin(d[2][None]); T.res.append((d[2], float(np.clip(d[3] - mT[0], -2, 2))))
        if cost >= nextchk or cost >= budget:
            nextchk += every
            h = {"cost": cost, "n_ell": len(ells), "n_balls": len(balls), "n_dents": len(dents)}
            if Xt is not None:
                iu = C.in_union(ells, Xt) if ells else np.zeros(len(Xt), bool)
                ih = hull_cover(balls, np.vstack([ell_points(ells, n, rpts, 200)] + [d[:2] for d in dents]), Xt) if balls else np.zeros(len(Xt), bool)
                h.update(cover_ell=float((iu & ft).sum() / ft.sum()), cover=float(((iu | ih) & ft).sum() / ft.sum()),
                         bad_inside_ell=int((iu & ~ft).sum()), bad_inside_hull=int((ih & ~iu & ~ft).sum()))
                dm = np.array([d[2] for d in dents]) if dents else np.zeros((0, n))
                if len(dm):
                    h["dent_mid_truly_infeasible"] = int((C.margins(P, dm) < 0).sum())
            hist.append(h)
    return {"hist": hist, "n_ell": len(ells), "dents": [[d[0].tolist(), d[1].tolist(), d[2].tolist()] for d in dents],
            "balls": [[b[0].tolist(), b[1]] for b in balls]}


# ---------------------------------------------------------------- M1
def gp_lse(P, Xt, ft, budget, seed):
    n = len(P["cols"]); rng = np.random.default_rng(seed); sob = qmc.Sobol(n, scramble=True, seed=seed)
    batch = max(budget // C.NCHECK, 5); X = sob.random(batch); y = np.clip(C.margins(P, X), -2, 2); hist = []; kern = None
    while True:
        g = C.gp_fit(X, y, kern if len(X) > 150 else None); kern = g.kernel_
        h = {"cost": float(len(X)), "n_feasible_seen": int((y >= 0).sum())}
        if Xt is not None:
            mu, sd = [], []
            for i in range(0, len(Xt), 2000):
                a, b = g.predict(Xt[i:i + 2000], return_std=True); mu.append(a); sd.append(b)
            mu, sd = np.concatenate(mu), np.concatenate(sd)
            h.update({"est_" + k: v for k, v in C.scores(mu > 0, ft).items()})
            cons = mu - 2 * sd > 0
            h.update(cover=float((cons & ft).sum() / ft.sum()), bad_inside=int((cons & ~ft).sum()))
        hist.append(h)
        if len(X) >= budget: break
        pick = []
        for _ in range(batch):
            Q = rng.uniform(0, 1, (300, n)); m_, s_ = g.predict(Q, return_std=True); pick.append(Q[np.argmax(1.96 * s_ - np.abs(m_))])
        Xb = np.array(pick); X = np.vstack([X, Xb]); y = np.concatenate([y, np.clip(C.margins(P, Xb), -2, 2)])
    return {"hist": hist}


def cost_to(hist, key, t, prec_key=None, pmin=0.95):
    for h in hist:
        if h.get(key, 0) >= t and (prec_key is None or h.get(prec_key, 0) >= pmin): return h["cost"]
    return None


PROBLEMS = [  # (system index in e2.json, case, budget, M source)
    (1, "B", 900, "weaknl"),          # duffing alpha = 2, initial state free: M from Prop. weaknl (first order)
    (2, "A", 900, "estimate"),        # duffing alpha = 6, (k, c) free: dents certified by the chord test in E2
]

if __name__ == "__main__":
    seeds = [int(s) for s in os.environ.get("E6_SEEDS", "1,2,3").split(",")]
    fout = HERE / "results" / os.environ.get("E6_OUT", "e6b.json"); out = json.loads(fout.read_text()) if fout.exists() else []
    sel = os.environ.get("E6_ONLY"); probs = [PROBLEMS[int(i)] for i in sel.split(",")] if sel else PROBLEMS
    for si, case, budget, msrc in probs:
        P = C.e2_problem(si, case); n = len(P["cols"]); al = json.loads((HERE / "results" / "e2.json").read_text())["systems"][si]["alpha"]
        Xt = np.random.default_rng(31).uniform(0, 1, (200_000, n)); ft = C.margins(P, Xt) >= 0
        Mfix = weaknl_M(P, al) if msrc == "weaknl" else None
        anchor = linear_anchor(P) if case == "B" else None
        for seed in seeds:
            if any(r["name"] == P["name"] and r["seed"] == seed for r in out): print("skip", P["name"], seed, flush=True); continue
            t0 = time.perf_counter()
            rec = {"name": P["name"], "seed": seed, "n": n, "budget": budget, "p_true": float(ft.mean()), "M_source": msrc,
                   "M_max": None if Mfix is None else float(Mfix.max()),
                   "anchor": None if anchor is None else [anchor[0].tolist(), anchor[1]]}
            rec["M1"] = gp_lse(P, Xt, ft, budget, seed)
            rec["M2"] = C.cover(P, "taylor_gp", Xt, ft, budget, seed)
            rec["M2b"] = cover3(P, Xt, ft, budget, seed, Mfix, None, shape=False, boundary=True)
            rec["M3"] = cover3(P, Xt, ft, budget, seed, Mfix, None if anchor is None else anchor[0])
            rec["cost_to"] = {
                "M1_est": [cost_to(rec["M1"]["hist"], "est_recall", t, "est_precision") for t in TARGETS],
                "M1_cons": [cost_to(rec["M1"]["hist"], "cover", t) for t in TARGETS],
                "M2": [cost_to(rec["M2"]["hist"], "cover", t) for t in TARGETS],
                "M2b": [cost_to(rec["M2b"]["hist"], "cover", t) for t in TARGETS],
                "M3": [cost_to(rec["M3"]["hist"], "cover", t) for t in TARGETS]}
            out.append(rec); fout.write_text(json.dumps(out))
            l3 = rec["M3"]["hist"][-1]
            print(f"{P['name']} seed {seed} p={rec['p_true']:.3f} cost to {TARGETS}: {rec['cost_to']} | M3 final cover {l3.get('cover'):.3f} "
                  f"(ell {l3.get('cover_ell'):.3f}) bad {l3.get('bad_inside_ell')}+{l3.get('bad_inside_hull')} dents {l3['n_dents']} "
                  f"balls {l3['n_balls']} | {time.perf_counter() - t0:.0f} s", flush=True)
