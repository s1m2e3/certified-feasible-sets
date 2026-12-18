"""E12: energy cut of the pinned subspace, probe bounds on the free curvature, and curvature away from the witness.

Chain, alpha = 2, case C, n = 64, 96, 128 (K = 40 outputs). Witnesses from the E10 min-norm QP search (Sobol starts).
At each witness the exact per-output Hessians H_j (2n(1 + n) evaluations) serve as ground truth; probe products H Q
are taken from them (E11 showed directional differences match the full Hessian to 1e-6).

1. Energy cut: U_eta = leading right singular vectors of the normalized Jacobian G carrying a fraction eta of
   sum sigma^2. Dropped directions join the complement and are paid for by the leak term ||G_j P||, so the
   certificate stays valid as written. For each eta: d, projected-Hessian cost 2(d + p)(1 + n), solve time, volume.
2. Free curvature Lbb = ||P H_j P|| from p random orthonormal probes Q in the complement (dimension m = n - d):
   spectral ||Q^T H_j Q|| (a lower estimate) and Frobenius sqrt(m / p) ||P H_j Q||_F (unbiased for ||P H_j P||_F^2,
   which bounds the spectral norm). Ratios to the exact Lbb for p = 8, 16, 32, 64; certificates for the
   Frobenius estimate at each p.
3. Away from the witness: per set, 200 points on the boundary (||v|| = 1 in the ellipsoid, ||b|| = tb), plain
   rollouts, ratio of the true second-order remainder |Y_j(z + delta) - Y_j(z) - G_j delta| to the bound
   0.5 t^T M_j t (t = pinned and free lengths of delta). Sample-checked repair: raise each M_j by 1.2 x its ratio,
   re-solve, check on fresh boundary points, up to 4 rounds.
Every certificate is validated by 500 exact rollouts uniform in the set (bad = tube violated).
Writes results/e12.json. Run with MKL_THREADING_LAYER=SEQUENTIAL OMP_NUM_THREADS=1.
"""
import json, os, pathlib, time, warnings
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
NS = [int(x) for x in os.environ.get("E12_N", "16,24,32").split(",")]
NWIT = int(os.environ.get("E12_NWIT", "3"))
ETAS = [0.9, 0.99, 0.999, 0.9999, 1.0]                 # 1.0 = numerical rank (E10, E11)
PS = [8, 16, 32, 64]
NVAL, NBND, NREP = 500, 200, 4


certify_M = E.certify_reduced_curv
options = E.curvature_options


def boundary(S, m, rng):
    n, d = len(S["c"]), S["d"]
    v = rng.standard_normal((m, d)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    b = rng.standard_normal((m, n)); b -= (b @ S["U"]) @ S["U"].T; b *= S["tb"] / np.linalg.norm(b, axis=1, keepdims=True)
    return S["c"] + (v @ S["Ad"]) @ S["U"].T + b


def remainder_ratio(P, rollY, S, R, z0Y, G, rng, m):
    """Per-output max over m boundary points of true remainder / 0.5 t^T Mc_j t."""
    X = np.clip(boundary(S, m, rng), 0, 1); D = X - S["c"]
    Y = rollY(C.full(P, X))[0]; rem = np.abs(Y - z0Y - D @ G.T)                     # (m, K)
    ta = np.linalg.norm(D @ S["U"], axis=1); tb = np.linalg.norm(D - (D @ S["U"]) @ S["U"].T, axis=1)
    t = np.stack([ta, tb], 1); bnd = 0.5 * np.einsum("mi,kij,mj->mk", t, R["Mc"], t)
    return np.max(rem / np.maximum(bnd, 1e-15), 0)


def validate(P, S, rng):
    X = np.clip(E10.sample_set(S, NVAL, rng), 0, 1)
    return int((P["mfun"](C.full(P, X)) < 0).sum())


def run(N):
    P = E10.problem(N, "C"); cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; dw = hi - lo
    rollY = e3.make_roll(N, E10.AL, sens=False)
    eps_v = np.full(len(P["r"]), P["eps"]); rng = np.random.default_rng(3)
    jac = lambda Z: np.concatenate([P["roll"](Z[i:i + 32])[1] for i in range(0, len(Z), 32)])
    out = {"name": P["name"], "n": n, "wit": []}; print(P["name"], "n =", n, flush=True)
    starts = qmc.Sobol(n, scramble=True, seed=0).random(4 * NWIT); got = 0
    for z0 in starts:
        if got >= NWIT: break
        res = W.qp_search(P["roll"], lo, hi, cols, P["base"], z0[None], P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
        if not res["succ"][0]: continue
        got += 1; z = res["z"][0]; zn = (z[cols] - lo[cols]) / dw[cols]; Yz = res["Y"][0]; e = Yz - P["r"]
        G = res["J"][0][:, cols] * dw[cols]
        H = E.hessians(jac, z, cols, dw); L = np.abs(np.linalg.eigvalsh(H)).max(1)
        _, sv, vt = np.linalg.svd(G, full_matrices=False); en = np.cumsum(sv ** 2) / np.sum(sv ** 2)
        rank = int((sv > 1e-9 * sv[0]).sum()); wrow = {"sv_energy": en.tolist(), "rank": rank, "eta": []}
        print(f" witness {got}: rank {rank}, d at eta 0.9/0.99/0.999/0.9999 = "
              + "/".join(str(int(np.searchsorted(en, t) + 1)) for t in ETAS[:-1]), flush=True)
        for eta in ETAS:
            d = rank if eta >= 1 else min(rank, int(np.searchsorted(en, eta) + 1)); U = vt[:d].T; m = n - d
            Pb = np.eye(n) - U @ U.T; Laa, Lbb, Lab = E.split_curvature(H, U)
            er = {"eta": eta, "d": d, "leak_max": float(np.sqrt(np.maximum((G * G).sum(1) - ((G @ U) ** 2).sum(1), 0)).max()),
                  "probe": {}, "cert": {}}
            PHP = Pb @ H @ Pb
            for p in PS:
                if p > m: continue
                Q, _ = np.linalg.qr(Pb @ rng.standard_normal((n, p)))
                HQ = PHP @ Q                                                               # (K, n, p)
                spec = np.linalg.norm(np.einsum("np,knq->kpq", Q, HQ), 2, axis=(1, 2))
                frob = np.sqrt(m / p) * np.linalg.norm(HQ, axis=(1, 2))
                er["probe"][p] = {"spec_med": float(np.median(spec / Lbb)), "spec_min": float(np.min(spec / Lbb)),
                                  "frob_med": float(np.median(frob / Lbb)), "frob_min": float(np.min(frob / Lbb)),
                                  "frob_max": float(np.max(frob / Lbb)), "Lbb_frob": frob}
            variants = [("exact", Lbb, L)]
            for p in PS:
                if p in er["probe"]:
                    fb = er["probe"][p]["Lbb_frob"]
                    Lp = np.array([np.linalg.norm(np.array([[a, b], [b, c]]), 2) for a, b, c in zip(Laa, Lab, fb)])
                    variants.append((f"frob{p}", fb, Lp))
            for p in er["probe"]: er["probe"][p].pop("Lbb_frob")
            for tag, lbb, Lv in variants:
                Ms = options(Laa, Lab, lbb, Lv); t0 = time.perf_counter(); R = certify_M(e, G, U, eps_v, Ms); tc = time.perf_counter() - t0
                if R is None: er["cert"][tag] = None; continue
                S = {"c": zn, "U": U, "Ad": R["Ad"], "tb": R["tb"], "d": d}
                ratio = remainder_ratio(P, rollY, S, R, Yz, G, rng, NBND)
                pcost = 2 * n * (1 + n) if tag == "exact" else 2 * (d + int(tag[4:])) * (1 + n)
                c = {"log10vol": R["logvol"] / np.log(10), "ta": R["ta"], "tb": R["tb"], "solve_s": tc,
                     "hess_cost": pcost, "rem_ratio_max": float(ratio.max()), "n_out_over": int((ratio > 1).sum()),
                     "bad": validate(P, S, rng)}
                if tag == "exact" or tag == "frob32":                                    # sample-checked repair
                    Mrep, Rr, Sr, rounds, rr = Ms.copy(), R, S, 0, ratio
                    while rr.max() > 1 and rounds < NREP:
                        Mrep = Mrep * np.maximum(1, 1.2 * rr)[None, :, None, None]
                        Rr = certify_M(e, G, U, eps_v, Mrep)
                        if Rr is None: break
                        Sr = {"c": zn, "U": U, "Ad": Rr["Ad"], "tb": Rr["tb"], "d": d}
                        rr = remainder_ratio(P, rollY, Sr, Rr, Yz, G, rng, NBND); rounds += 1
                    if Rr is not None:
                        c["repair"] = {"rounds": rounds, "log10vol": Rr["logvol"] / np.log(10), "ta": Rr["ta"], "tb": Rr["tb"],
                                       "rem_ratio_max": float(rr.max()), "bad": validate(P, Sr, rng),
                                       "check_rollouts": NBND * (rounds + 1)}
                er["cert"][tag] = c
                rp = c.get("repair")
                print(f"  eta {eta:<6} d {d:2d} {tag:7s} log10vol {c['log10vol']:8.1f} ta {c['ta']:.3f} tb {c['tb']:.3f} "
                      f"solve {tc:5.1f}s hess {pcost:6d} | rem ratio max {c['rem_ratio_max']:.2f} ({c['n_out_over']} outs) "
                      f"bad {c['bad']}/{NVAL}" + (f" | repair {rp['rounds']}r vol {rp['log10vol']:.1f} tb {rp['tb']:.3f} "
                      f"ratio {rp['rem_ratio_max']:.2f} bad {rp['bad']}" if rp else ""), flush=True)
            pr = er["probe"]
            print(f"  eta {eta} probes Lbb ratio (spec med / frob min..max): "
                  + "  ".join(f"p{p} {pr[p]['spec_med']:.2f} / {pr[p]['frob_min']:.2f}..{pr[p]['frob_max']:.2f}" for p in pr), flush=True)
            wrow["eta"].append(er)
        out["wit"].append(wrow); del H
        json.dump(out, open(HERE / "results" / f"e12_n{n}.json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    res = [run(N) for N in NS]
    json.dump(res, open(HERE / "results" / "e12.json", "w"), indent=1, default=float)
