"""E11: what a projected Hessian and a reduced search would save, measured before building them.

Chain, alpha = 2, case C (x0 and design free), n = 64, 96, 128; K = 40 outputs, so the pinned rank d <= 40.
Cost unit as in E10: a rollout with sensitivities costs 1 + n trajectory evaluations, a plain rollout 1.

Search (8 Sobol starts per problem, QP min-norm step as in E10, tau 0.5, target margin 0.4):
  full    : every iteration uses the full Jacobian, cost (1 + n) per rollout.
  reduced : the row space V of the Jacobian at the start (one full rollout) is kept; later iterations only see J V V^T,
            the cost of a rollout with d tangents, 1 + d. One more full rollout at the end gives the certificate's G.
Hessian at each full-search witness:
  full      : central differences of J along every coordinate, 2n(1 + n). Laa, Lab, Lbb, L exact.
  projected : differences along the d pinned directions U give H U, so Laa and Lab exactly, 2d(1 + n); Lbb from p
              random directions Q in the complement, ||Q^T H Q||, 2p(1 + n) (a lower estimate, its ratio to the exact
              Lbb is reported); L from the 2x2 block bound.
  Both feed the same split certificate; each set is checked with 500 exact rollouts drawn uniformly inside it.
Writes results/e11.json. Run with MKL_THREADING_LAYER=SEQUENTIAL OMP_NUM_THREADS=1.
"""
import json, os, pathlib, sys, time, warnings
import numpy as np
import cvxpy as cp
from scipy.stats import qmc
import fast_dyn; fast_dyn.install()
import e3_chain_scaling as e3
import e4_cover as C
import witness as W
import ellipsoid as E
import e10_union_reduced as E10

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).parent
NS = [int(x) for x in os.environ.get("E11_N", "16,24,32").split(",")]
NSTART, P_PROBE, NCERT, NVAL = 8, int(os.environ.get("E11_P", "8")), int(os.environ.get("E11_NCERT", "4")), 500


def certify_curv(e, G, U, eps, Laa, Lab, Lbb, L, rounds=3):
    """ellipsoid.certify_reduced_split with the curvatures given instead of H."""
    K, n = G.shape; d = U.shape[1]
    GU = G @ U; leak = np.sqrt(np.maximum((G * G).sum(1) - (GU * GU).sum(1), 0.0)); s = eps - np.abs(e)
    M = np.stack([np.stack([Laa, Lab], 1), np.stack([Lab, Lbb], 1)], 1)
    lmin = np.linalg.eigvalsh(M)[:, 0]; M = M + np.maximum(0, -lmin)[:, None, None] * np.eye(2)
    Ms = np.stack([L[:, None, None] * np.eye(2), M]); use = np.zeros(K, int); best = None
    for it in range(rounds):
        Mc = Ms[use, np.arange(K)]; w_, V_ = np.linalg.eigh(Mc)
        R = np.sqrt(np.maximum(w_, 0))[:, :, None] * V_.transpose(0, 2, 1)
        A = cp.Variable((d, d), PSD=True); v = cp.Variable(2, nonneg=True)
        quad = cp.sum(cp.square(cp.reshape(R.reshape(2 * K, 2) @ v, (K, 2), order="C")), axis=1)
        cons = [cp.norm(A @ GU.T, 2, axis=0) + leak * v[1] + 0.5 * quad <= s, A << v[0] * np.eye(d)]
        prob = cp.Problem(cp.Maximize(cp.log_det(A) + (n - d) * cp.log(v[1])), cons)
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            prob.solve(solver=cp.SCS, eps=1e-7, max_iters=20000)
        if A.value is None: break
        Ad = 0.5 * (A.value + A.value.T); w = np.maximum(np.linalg.eigvalsh(Ad), 1e-14); tbv = float(v.value[1]); sc = 1.0
        for _ in range(80):
            t2 = np.array([sc * w.max(), sc * tbv]); q = np.einsum("i,kij,j->k", t2, Mc, t2)
            if np.all(np.abs(e) + np.linalg.norm(sc * Ad @ GU.T, axis=0) + leak * sc * tbv + 0.5 * q <= eps * (1 + 1e-9)): break
            sc *= 0.99
        Ad_, tb_ = sc * Ad, sc * tbv
        lv = float(np.sum(np.log(sc * w)) + (n - d) * np.log(max(tb_, 1e-300)))
        cur = {"Ad": Ad_, "ta": float(sc * w.max()), "tb": float(tb_), "logvol": lv}
        if best is None or lv > best["logvol"]: best = cur
        t2 = np.array([cur["ta"], cur["tb"]]); new = np.argmin(np.einsum("i,mkij,j->mk", t2, Ms, t2), 0)
        if np.array_equal(new, use) and it > 0: break
        use = new
    return best


def dir_jac(P, z, D, dw, cols, h=1e-4):
    """Directional derivatives of the normalized Jacobian along the columns of D (n,p): returns (K, n, p) = H_j D."""
    Z = np.tile(z, (2 * D.shape[1], 1))
    for a in range(D.shape[1]):
        Z[2 * a, cols] += h * D[:, a] * dw[cols]; Z[2 * a + 1, cols] -= h * D[:, a] * dw[cols]
    J = np.concatenate([P["roll"](Z[i:i + 32])[1] for i in range(0, len(Z), 32)])[:, :, cols] * dw[cols]
    HD = np.stack([(J[2 * a] - J[2 * a + 1]) / (2 * h) for a in range(D.shape[1])], -1)
    return HD


def run(N):
    P = E10.problem(N, "C"); cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; dw = hi - lo
    eps_v = np.full(len(P["r"]), P["eps"]); starts = qmc.Sobol(n, scramble=True, seed=0).random(NSTART)
    out = {"name": P["name"], "n": n}; print(P["name"], "n =", n, flush=True)

    # ---- search, full Jacobian
    t0 = time.perf_counter(); full = []
    for z0 in starts:
        res = W.qp_search(P["roll"], lo, hi, cols, P["base"], z0[None], P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
        full.append({"succ": bool(res["succ"][0]), "rolls": int(res["rolls"][0]), "m": float(res["m"][0]),
                     "z": res["z"][0], "Y": res["Y"][0], "J": res["J"][0]})
    tf = time.perf_counter() - t0

    # ---- search, Jacobian seen only along the start's row space V
    t0 = time.perf_counter(); red = []
    for z0 in starts:
        Z0 = W._Space(lo, hi, cols, P["base"]).full(z0[None]); J0 = P["roll"](Z0)[1][0][:, cols] * dw[cols]
        _, sv, vt = np.linalg.svd(J0, full_matrices=False); V = vt[sv > 1e-9 * sv[0]].T; Pv = V @ V.T

        def roll_v(Z, Pv=Pv):
            Y, J = P["roll"](Z); J = J.copy(); J[:, :, cols] = ((J[:, :, cols] * dw[cols]) @ Pv) / dw[cols]
            return Y, J
        res = W.qp_search(roll_v, lo, hi, cols, P["base"], z0[None], P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
        red.append({"succ": bool(res["succ"][0]), "rolls": int(res["rolls"][0]), "m": float(res["m"][0]), "d": V.shape[1]})
    tr = time.perf_counter() - t0
    dS = int(np.median([r["d"] for r in red]))
    cs_full = [f["rolls"] * (1 + n) for f in full]
    cs_red = [(1 + n) + (r["rolls"] - 1) * (1 + r["d"]) + (1 + n) for r in red]
    out["search"] = {"full_succ": sum(f["succ"] for f in full), "red_succ": sum(r["succ"] for r in red), "n_start": NSTART,
                     "full_rolls": [f["rolls"] for f in full], "red_rolls": [r["rolls"] for r in red],
                     "full_m": [f["m"] for f in full], "red_m": [r["m"] for r in red],
                     "full_cost_mean": float(np.mean(cs_full)), "red_cost_mean": float(np.mean(cs_red)),
                     "full_wall_s": tf, "red_wall_s": tr, "d_start": [r["d"] for r in red]}
    s = out["search"]
    print(f"  search full: {s['full_succ']}/{NSTART} ok, rolls {np.mean(s['full_rolls']):.1f}, cost {s['full_cost_mean']:.0f} | "
          f"reduced: {s['red_succ']}/{NSTART} ok, rolls {np.mean(s['red_rolls']):.1f}, cost {s['red_cost_mean']:.0f} "
          f"(x{s['red_cost_mean'] / s['full_cost_mean']:.2f})", flush=True)

    # ---- Hessian and certificate at the full-search witnesses
    rows = []; rng = np.random.default_rng(1)
    for f in [f for f in full if f["succ"]][:NCERT]:
        z = f["z"]; zn = (z[cols] - lo[cols]) / dw[cols]; e = f["Y"] - P["r"]; G = f["J"][:, cols] * dw[cols]
        _, sv, vt = np.linalg.svd(G, full_matrices=False); U = vt[sv > 1e-9 * sv[0]].T; d = U.shape[1]
        jac = lambda Z: np.concatenate([P["roll"](Z[i:i + 32])[1] for i in range(0, len(Z), 32)])
        t0 = time.perf_counter(); H = E.hessians(jac, z, cols, dw); th_full = time.perf_counter() - t0
        L = np.abs(np.linalg.eigvalsh(H)).max(1); Laa, Lbb, Lab = E.split_curvature(H, U)
        t0 = time.perf_counter(); HU = dir_jac(P, z, U, dw, cols)                     # (K, n, d)
        Pb = np.eye(n) - U @ U.T; Q, _ = np.linalg.qr(Pb @ rng.standard_normal((n, P_PROBE)))
        HQ = dir_jac(P, z, Q, dw, cols); th_proj = time.perf_counter() - t0
        sym = lambda A: 0.5 * (A + A.transpose(0, 2, 1))
        Laa_p = np.linalg.norm(sym(np.einsum("nd,knp->kdp", U, HU)), 2, axis=(1, 2))
        Lab_p = np.linalg.norm(np.einsum("mn,knd->kmd", Pb, HU), 2, axis=(1, 2))
        Lbb_p = np.linalg.norm(sym(np.einsum("np,knq->kpq", Q, HQ)), 2, axis=(1, 2))
        L_p = np.array([np.linalg.norm(np.array([[a, b], [b, c]]), 2) for a, b, c in zip(Laa_p, Lab_p, Lbb_p)])
        row = {"d": d, "cost_full": 2 * n * (1 + n), "cost_proj": 2 * (d + P_PROBE) * (1 + n),
               "wall_full_s": th_full, "wall_proj_s": th_proj,
               "Laa_err": float(np.max(np.abs(Laa_p - Laa) / np.maximum(Laa, 1e-12))),
               "Lab_err": float(np.max(np.abs(Lab_p - Lab) / np.maximum(Lab, 1e-12))),
               "Lbb_ratio_med": float(np.median(Lbb_p / np.maximum(Lbb, 1e-12))),
               "Lbb_ratio_min": float(np.min(Lbb_p / np.maximum(Lbb, 1e-12))),
               "L_ratio_med": float(np.median(L_p / L))}
        for tag, cv in (("full", (Laa, Lab, Lbb, L)), ("proj", (Laa_p, Lab_p, Lbb_p, L_p))):
            t0 = time.perf_counter(); R = certify_curv(e, G, U, eps_v, *cv); tc = time.perf_counter() - t0
            S = {"c": zn, "U": U, "Ad": R["Ad"], "tb": R["tb"], "d": d}
            X = np.clip(E10.sample_set(S, NVAL, rng), 0, 1)
            bad = int((P["mfun"](C.full(P, X)) < 0).sum())
            row[tag] = {"log10vol": R["logvol"] / np.log(10), "ta": R["ta"], "tb": R["tb"], "bad": bad, "cert_s": tc}
        rows.append(row); del H, HU, HQ
        print(f"  witness d={d}: hess cost {row['cost_full']} -> {row['cost_proj']} (x{row['cost_proj'] / row['cost_full']:.2f}), "
              f"wall {th_full:.2f}s -> {th_proj:.2f}s | Laa err {row['Laa_err']:.1e} Lab err {row['Lab_err']:.1e} "
              f"Lbb probe/true med {row['Lbb_ratio_med']:.2f} min {row['Lbb_ratio_min']:.2f} L {row['L_ratio_med']:.2f} | "
              f"log10vol {row['full']['log10vol']:.1f} -> {row['proj']['log10vol']:.1f}, tb {row['full']['tb']:.3f} -> "
              f"{row['proj']['tb']:.3f}, bad {row['full']['bad']} -> {row['proj']['bad']}/{NVAL}", flush=True)
    out["hess"] = rows
    if rows:
        sf = out["search"]["full_cost_mean"]; sr = out["search"]["red_cost_mean"]
        hf = np.mean([r["cost_full"] for r in rows]); hp = np.mean([r["cost_proj"] for r in rows])
        out["per_witness"] = {"full": sf + hf, "hess_only": sf + hp, "both": sr + hp,
                              "x_hess_only": (sf + hp) / (sf + hf), "x_both": (sr + hp) / (sf + hf)}
        pw = out["per_witness"]
        print(f"  per witness: {pw['full']:.0f} -> proj hess {pw['hess_only']:.0f} (x{pw['x_hess_only']:.2f}) -> "
              f"+ reduced search {pw['both']:.0f} (x{pw['x_both']:.2f})", flush=True)
    return out


if __name__ == "__main__":
    res = [run(N) for N in NS]
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(res, open(HERE / "results" / "e11.json", "w"), indent=1, default=float)
