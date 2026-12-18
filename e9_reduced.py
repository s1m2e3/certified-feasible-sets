"""E9: reduced certificate (pinned subspace times null-space ball) against the full MAXDET ellipsoid as the number of
free quantities grows (oscillator chain of E3, alpha = 2, n up to 256).

Per configuration: NS min-norm witnesses; pinned basis U_glob from all witnesses' Jacobians (99.9 percent energy) and
U_loc per witness (numerical row space, zero leak). Sets: full MAXDET (n <= FULLMAX), cylinder and polytope on each
basis. Checks by exact rollouts along three direction families (isotropic, inside U_glob, half and half): points on
the boundary of set intersected with the box, points inside, and the growth factor of the set (box kept fixed) before
the first violation. Writes results/e9_reduced.json (resumable per configuration).
"""
import json, pathlib, sys, time
import numpy as np
import witness as W
import ellipsoid as E
from e3_chain_scaling import make_roll, box

OUT = pathlib.Path(__file__).parent / "results"
NLIST = [int(x) for x in sys.argv[1:]] or [8, 16, 32, 64]
AL, NS, ND, FULLMAX, HCHUNK = 2.0, 3, 200, 64, 32
SCALES = E.SCALES


def directions(rng, n, U):
    iso = rng.standard_normal((ND, n))
    pin = rng.standard_normal((ND, U.shape[1])) @ U.T
    nul = rng.standard_normal((ND, n)); nul -= nul @ U @ U.T
    nul /= np.linalg.norm(nul, axis=1, keepdims=True); pin /= np.linalg.norm(pin, axis=1, keepdims=True)
    D = np.concatenate([iso / np.linalg.norm(iso, axis=1, keepdims=True), pin, (pin + nul) / np.sqrt(2)])
    return D / np.linalg.norm(D, axis=1, keepdims=True)


def check(mf, z, cols, dw, zn, D, sS, rng):
    sB = E.extent_box(zn, D); s = np.minimum(sS, sB); fam = np.repeat([0, 1, 2], ND)
    out = {}
    for name, frac in (("bnd", np.full(len(D), 0.999)), ("int", rng.uniform(0, 1, len(D)))):
        Z = np.tile(z, (len(D), 1)); Z[:, cols] += (frac * s)[:, None] * D * dw[cols]
        m = mf(Z); out[name + "_bad"] = [int((m[fam == k] < 0).sum()) for k in range(3)]
    out["log10_ext"] = [float(np.median(np.log10(np.maximum(s[fam == k], 1e-12)))) for k in range(3)]
    out["box_limited"] = [float(np.mean(sB[fam == k] <= sS[fam == k])) for k in range(3)]
    lim = sS < sB; g = 0.0                                          # growth: only directions where the set binds
    if lim.any():
        for gm in SCALES:
            Z = np.tile(z, (lim.sum(), 1)); Z[:, cols] += np.minimum(gm * sS[lim], sB[lim])[:, None] * D[lim] * dw[cols]
            if np.any(mf(Z) < 0): break
            g = gm
    out["grow"] = g; out["n_set_limited"] = int(lim.sum())
    return out


if __name__ == "__main__":
    f = OUT / "e9_reduced.json"; res = json.loads(f.read_text()) if f.exists() else []
    done = {(x["N"], x["case"]) for x in res}
    for N in NLIST:
        rng = np.random.default_rng(100 + N); lo, hi = box(N); dw = hi - lo
        th0 = np.concatenate([rng.uniform(6, 14, N), rng.uniform(0.3, 0.8, N)])
        x0n = np.concatenate([rng.uniform(-0.3, 0.3, N), rng.uniform(-1, 1, N)]); znom = np.concatenate([x0n, th0])
        roll = make_roll(N, AL); rollY = make_roll(N, AL, sens=False)
        r = roll(znom[None])[0][0]; eps = 0.15 * np.abs(r).max(); K = len(r); eps_v = np.full(K, eps)
        mf = lambda Z: np.concatenate([W.margin(rollY(Z[i:i + 200])[0], r, eps) for i in range(0, len(Z), 200)])
        jac = lambda Z: np.concatenate([roll(Z[i:i + HCHUNK])[1] for i in range(0, len(Z), HCHUNK)])
        for case in "AC":
            if (N, case) in done: continue
            cols = np.arange(2 * N, 4 * N) if case == "A" else np.arange(4 * N); n = len(cols)
            t0 = time.perf_counter()
            sr = W.qp_search(roll, lo, hi, cols, znom, rng.uniform(0, 1, (NS, n)), r, eps, tau=0.5, maxit=40, target=0.3)
            t_wit = (time.perf_counter() - t0) / NS
            idx = np.nonzero(sr["succ"])[0]
            if len(idx) == 0:
                print(f"N={N} {case}: no witness", flush=True); continue
            Gs = [sr["J"][i][:, cols] * dw[cols] for i in idx]
            Ug = E.basis(Gs)
            items = []
            for a, i in enumerate(idx):
                z = sr["z"][i]; zn = (z[cols] - lo[cols]) / dw[cols]; G = Gs[a]; e = sr["Y"][i] - r
                t0 = time.perf_counter(); H = E.hessians(jac, z, cols, dw); L = np.abs(np.linalg.eigvalsh(H)).max(1)
                t_h = time.perf_counter() - t0; del H
                u_, sv, vt = np.linalg.svd(G, full_matrices=False); Ul = vt[sv > 1e-9 * sv[0]].T
                it = {"m": float(sr["m"][i]), "sv": sv.tolist(), "t_hess": t_h, "d_glob": Ug.shape[1], "d_loc": Ul.shape[1]}
                sets = {}
                for nm, U in (("glob", Ug), ("loc", Ul)):
                    t0 = time.perf_counter(); R = E.certify_reduced(e, G, L, eps_v, U); tt = time.perf_counter() - t0
                    it[nm] = {"t": tt, "logvol": R["logvol"], "ta": R["ta"], "tb": R["tb"], "tbmax": R["tbmax"],
                              "leak_max": R["leak_max"]}
                    sets["cyl_" + nm] = lambda D, R=R: E.extent(R, D, "cyl")
                    sets["poly_" + nm] = lambda D, R=R: E.extent(R, D, "poly")
                if n <= FULLMAX:
                    t0 = time.perf_counter(); c = E.certify(e, G, L, eps_v); tt = time.perf_counter() - t0
                    it["full"] = {"t": tt, "logvol": float(np.sum(np.log(c["axes"]))), "rho": c["rho"], "status": c["status"]}
                    sets["full"] = lambda D, A=c["A"]: E.extent_ell(A, D)
                D = directions(np.random.default_rng(7), n, Ug)
                it["chk"] = {k: check(mf, z, cols, dw, zn, D, fn(D), np.random.default_rng(8)) for k, fn in sets.items()}
                items.append(it)
                ck = it["chk"]
                print(f"N={N:2d} {case} n={n:3d} w{a}: d glob/loc {it['d_glob']}/{it['d_loc']}  hess {t_h:.1f}s  "
                      f"cyl_glob {it['glob']['t']:.2f}s lv {it['glob']['logvol']:.1f}  cyl_loc {it['loc']['t']:.2f}s lv {it['loc']['logvol']:.1f}  "
                      + (f"full {it['full']['t']:.1f}s lv {it['full']['logvol']:.1f}  " if "full" in it else "")
                      + " | bad bnd " + " ".join(f"{k}:{sum(v['bnd_bad'])}" for k, v in ck.items())
                      + " | grow " + " ".join(f"{k}:{v['grow']}" for k, v in ck.items()), flush=True)
            res.append({"N": N, "case": case, "n": n, "eps": eps, "t_witness": t_wit, "n_wit": len(idx), "items": items})
            f.write_text(json.dumps(res))
