"""E3 feasibility ellipsoid against the number of free quantities n (oscillator chain, same family and box as E3,
nominal systems drawn fresh). Per configuration: min-norm witnesses from NS starts; at each, per-sample Hessians
(2n extra rollouts), the certified ball and max-volume ellipsoid, exact rollouts of points inside and on the boundary,
and the growth factor before the first true violation. Writes results/e3_ellipsoid.json.
"""
import json, pathlib, time
import numpy as np
import witness as W
import ellipsoid as E
from e3_chain_scaling import make_roll, box, NLIST, ALIST

OUT = pathlib.Path(__file__).parent / "results"
NS, NCHK = 5, 1000

if __name__ == "__main__":
    rng = np.random.default_rng(21); f = OUT / "e3_ellipsoid.json"
    res = json.loads(f.read_text()) if f.exists() else []            # resume: finished (N, alpha) are kept
    done = {(x["N"], x["alpha"]) for x in res}
    for N in NLIST:
        lo, hi = box(N); dw = hi - lo
        th0 = np.concatenate([rng.uniform(6, 14, N), rng.uniform(0.3, 0.8, N)])
        x0n = np.concatenate([rng.uniform(-0.3, 0.3, N), rng.uniform(-1, 1, N)])
        for al in ALIST:
            if (N, al) in done:                                         # advance rng exactly as a full run would
                for case in "AC": rng.uniform(0, 1, (NS, 2 * N if case == "A" else 4 * N))
                continue
            roll = make_roll(N, al); rollY = make_roll(N, al, sens=False); znom = np.concatenate([x0n, th0])
            r = roll(znom[None])[0][0]; eps = 0.15 * np.abs(r).max(); K = len(r); eps_v = np.full(K, eps)
            mf = lambda Z: np.concatenate([W.margin(rollY(Z[i:i + 200])[0], r, eps) for i in range(0, len(Z), 200)])
            jac = lambda Z: roll(Z)[1]
            rec = {"N": N, "alpha": al, "cases": {}}
            for case in "AC":
                cols = np.arange(2 * N, 4 * N) if case == "A" else np.arange(4 * N); n = len(cols)
                zn0 = rng.uniform(0, 1, (NS, n))
                sr = W.qp_search(roll, lo, hi, cols, znom, zn0, r, eps, tau=0.5, maxit=40, target=0.3)   # centered witness
                items = []; t0 = time.perf_counter()
                for i in np.nonzero(sr["succ"])[0]:
                    z = sr["z"][i]; zn = (z[cols] - lo[cols]) / dw[cols]
                    G = sr["J"][i][:, cols] * dw[cols]
                    H = E.hessians(jac, z, cols, dw); L = np.abs(np.linalg.eigvalsh(H)).max(1)
                    c = E.certify(sr["Y"][i] - r, G, L, eps_v, zn)
                    Dn = E.sample_inside(c["A"], NCHK, np.random.default_rng(5))
                    Zc = np.tile(z, (NCHK, 1)); Zc[:, cols] += Dn * dw[cols]
                    Zc = Zc[np.all((Zc >= lo) & (Zc <= hi), axis=1)]   # E intersected with the box
                    mc = mf(Zc) if len(Zc) else np.zeros(0)            # high n: a witness on many box faces can leave no sample inside
                    sv = np.linalg.svd(G, compute_uv=False)
                    items.append({"m": float(sr["m"][i]), "rho": c["rho"], "axes": c["axes"].tolist(), "sv": sv.tolist(),
                                  "logvol_ratio": c["logvol_ratio"], "status": c["status"],
                                  "chk_n": len(Zc), "chk_feas": int((mc >= 0).sum()), "chk_min_m": float(mc.min()) if len(mc) else None,
                                  "grow_ell": E.growth(mf, z, cols, dw, c["A"], np.random.default_rng(6), lo=lo, hi=hi),
                                  "grow_ball": E.growth(mf, z, cols, dw, c["rho"] * np.eye(n), np.random.default_rng(6), lo=lo, hi=hi)})
                rec["cases"][case] = {"n": n, "items": items, "cert_s_per_witness": (time.perf_counter() - t0) / max(len(items), 1)}
                if items:
                    ax = np.array([x["axes"] for x in items])
                    print(f"N={N:2d} a={al} {case} n={n:2d}: {len(items)} wit, log10 vol ratio med "
                          f"{np.median([x['logvol_ratio'] for x in items]) / np.log(10):.1f}, axes max/min med "
                          f"{np.median(ax[:, 0] / ax[:, -1]):.0f}, rho {np.median([x['rho'] for x in items]):.4f}, "
                          f"grow ell/ball {np.median([x['grow_ell'] for x in items])}/{np.median([x['grow_ball'] for x in items])}, "
                          f"infeasible {sum(x['chk_n'] - x['chk_feas'] for x in items)}/{sum(x['chk_n'] for x in items)}, "
                          f"{rec['cases'][case]['cert_s_per_witness']:.1f} s/wit", flush=True)
            res.append(rec)
            (OUT / "e3_ellipsoid.json").write_text(json.dumps(res))
