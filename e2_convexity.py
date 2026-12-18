"""Local convexity test at edge witnesses (Proposition convtest in proofs/proofs_minnorm.tex), E2 systems.
Edge witnesses: minimum-norm correction with tau ~ 0 and target 0, so the iterate stops on the edge of F.
Active walls: slack below ACT * eps. For each active wall i (c_i = eps - sigma (Y_j - r_j)), the Hessian of c_i
restricted to the tangent space a_i-perp: all eigenvalues < 0 -> locally convex, any > 0 -> not locally convex.
Eigenvalues are reported as curvatures (divided by |a_i|), small ones (|k| < FLAT * max|k|) count as flat.
Cases A and B also get a ground-truth check: the fraction of grid points inside the convex hull of the feasible grid
points that are infeasible (0 for a convex set). Exact chord test on the binding wall (smallest slack): along its
tangent direction v of largest curvature, boundary points p+ and p- at z + alpha v + beta n and z - alpha v + beta n
(n the inward normal, beta found by bisection on exact rollouts); an infeasible midpoint certifies nonconvexity.
Writes results/e2_convexity.json.
"""
import json, pathlib
import numpy as np
from scipy.spatial import Delaunay
import e2_nonlinear_witness as e2
import witness as W
import ellipsoid as E

HERE = pathlib.Path(__file__).parent
d = json.loads((HERE / "results" / "e2.json").read_text())
NS, ACT, FLAT = 10, 0.05, 1e-3
GRID = {"A": ("k", "c"), "B": ("q0", "w0")}


ALPHAS = (0.03, 0.1)


def chord(mf, z, cols, v, nrm, alpha, bmax=0.3, nb=61, iters=25):
    """Boundary points z +- alpha v + beta n (normalized offsets) by bisection; returns midpoint margin or None."""
    pts = []
    for sgn in (1, -1):
        B = np.linspace(-bmax, bmax, nb); D = sgn * alpha * v[None] + B[:, None] * nrm[None]
        Z = np.tile(z, (nb, 1)); Z[:, cols] += D * e2.DW[cols]
        ok = np.all((Z >= e2.LO) & (Z <= e2.HI), axis=1); m = np.full(nb, -np.inf); m[ok] = mf(Z[ok])
        up = np.nonzero((m[:-1] < 0) & (m[1:] >= 0))[0]           # crossings into F as beta grows
        if len(up) == 0: return None
        k = up[np.argmin(np.abs(B[up]))]; lo, hi = B[k], B[k + 1]
        for _ in range(iters):
            mid = 0.5 * (lo + hi); Zm = z.copy(); Zm[cols] += (sgn * alpha * v + mid * nrm) * e2.DW[cols]
            if mf(Zm[None])[0] >= 0: hi = mid
            else: lo = mid
        pts.append(sgn * alpha * v + hi * nrm)
    Zm = z.copy(); Zm[cols] += 0.5 * (pts[0] + pts[1]) * e2.DW[cols]
    return float(mf(Zm[None])[0])


def hull_violation(g, a0, a1):
    G0, G1 = np.meshgrid(g[a0], g[a1]); P = np.stack([G0.ravel(), G1.ravel()], 1)
    feas = np.array(g["m"]).ravel() >= 0
    if feas.sum() < 3: return None
    sc = P.max(0) - P.min(0); tri = Delaunay(P[feas] / sc)
    inhull = tri.find_simplex(P / sc) >= 0
    return {"n_feasible": int(feas.sum()), "n_in_hull": int(inhull.sum()),
            "infeasible_in_hull": int((inhull & ~feas).sum()), "frac": float((inhull & ~feas).sum() / max(inhull.sum(), 1))}


out = []
for s in d["systems"]:
    kind, al = s["kind"], s["alpha"]; th = np.array(s["gt"]["B"]["theta"])
    roll = lambda Z: e2.rollout(Z, kind, al); jac = lambda Z: e2.rollout(Z, kind, al)[1]
    rec = {"kind": kind, "alpha": al, "cases": {}}
    for case, cols in e2.CASES.items():
        cols = np.array(cols); base = np.zeros(4); n = len(cols)
        if case == "A": base[:2] = e2.X0_REQ
        if case == "B": base[2:] = th
        zn0 = np.random.default_rng(11).uniform(0, 1, (NS, n))
        res = W.qp_search(roll, e2.LO, e2.HI, cols, base, zn0, e2.R, e2.EPS, tau=0.0, maxit=30, target=0.0)
        wits = []
        for i in np.nonzero(res["succ"])[0]:
            z = res["z"][i]; e = res["Y"][i] - e2.R; G = res["J"][i][:, cols] * e2.DW[cols]
            slack = e2.EPS - np.abs(e); act = np.nonzero(slack < ACT * e2.EPS)[0]
            zn = (z[cols] - e2.LO[cols]) / e2.DW[cols]
            on_box = bool(np.any((zn < 1e-6) | (zn > 1 - 1e-6)))
            if len(act) == 0: wits.append({"active": 0, "on_box": on_box, "verdict": "interior or box only"}); continue
            H = E.hessians(jac, z, cols, e2.DW)
            walls = []
            for j in act:
                sig = np.sign(e[j]); a = -sig * G[j]; Hc = -sig * H[j]; na = np.linalg.norm(a)
                Q = np.linalg.svd(a[None])[2][1:].T          # orthonormal basis of a-perp, (n, n-1)
                k = np.linalg.eigvalsh(Q.T @ Hc @ Q) / na
                walls.append(k)
            jb = act[np.argmin(slack[act])]; sig = np.sign(e[jb]); a = -sig * G[jb]; nrm = a / np.linalg.norm(a)
            Q = np.linalg.svd(a[None])[2][1:].T; kk, U = np.linalg.eigh(Q.T @ (-sig * H[jb]) @ Q)
            v = Q @ U[:, -1]; v /= np.linalg.norm(v)
            mf = lambda Z: W.margin(e2.rollout(Z, kind, al)[0], e2.R, e2.EPS)
            chords = {str(alpha): chord(mf, z, cols, v, nrm, alpha) for alpha in ALPHAS}
            kall = np.concatenate(walls); kmax = np.abs(kall).max() + 1e-300
            pos = (kall > FLAT * kmax).any(); neg_all = all((w < -FLAT * kmax).all() for w in walls)
            verdict = "not locally convex" if pos else ("locally convex" if neg_all else "flat (undecided)")
            wits.append({"active": int(len(act)), "on_box": on_box, "m": float(res["m"][i]), "verdict": verdict,
                         "curv": [w.tolist() for w in walls],
                         "bind_curv_max": float(kk[-1] / np.linalg.norm(a)), "chord_mid_m": chords})
        rec["cases"][case] = {"witnesses": wits}
        if case in GRID: rec["cases"][case]["hull"] = hull_violation(s["gt"][case], *GRID[case])
        vs = [w["verdict"] for w in wits]
        cm = [min(x for x in w["chord_mid_m"].values() if x is not None) for w in wits
              if "chord_mid_m" in w and any(x is not None for x in w["chord_mid_m"].values())]
        rec["cases"][case]["chord_certified_nonconvex"] = int(sum(c < 0 for c in cm))
        hv = rec["cases"][case].get("hull")
        print(f"{kind:8s} a={al:4.1f} {case}: {len(wits)} edge witnesses | convex {vs.count('locally convex')}, "
              f"nonconvex {vs.count('not locally convex')}, flat {vs.count('flat (undecided)')}, "
              f"no active wall {vs.count('interior or box only')} | chord midpoint infeasible {sum(c < 0 for c in cm)}/{len(cm)}"
              + (f" | grid: {hv['infeasible_in_hull']}/{hv['n_in_hull']} hull points infeasible" if hv else ""), flush=True)
    out.append(rec)
    (HERE / "results" / "e2_convexity.json").write_text(json.dumps(out))
