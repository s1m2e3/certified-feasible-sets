"""E2 feasibility ellipsoid: at min-norm witnesses, the certified ball and the certified max-volume ellipsoid.
Cases A and B (2 free quantities): checked against the full ground-truth grid (every grid point inside must be
feasible). Case C (4 free): checked by exact rollouts of points sampled inside and on the boundary.
Writes results/e2_ellipsoid.json.
"""
import json, pathlib
import numpy as np
import e2_nonlinear_witness as e2
import witness as W
import ellipsoid as E

HERE = pathlib.Path(__file__).parent
d = json.loads((HERE / "results" / "e2.json").read_text())
NS, NCHK = 10, 2000
GRID = {"A": ("k", "c"), "B": ("q0", "w0")}
out = []
for s in d["systems"]:
    kind, al = s["kind"], s["alpha"]; th = np.array(s["gt"]["B"]["theta"])
    roll = lambda Z: e2.rollout(Z, kind, al)
    jac = lambda Z: e2.rollout(Z, kind, al)[1]
    rec = {"kind": kind, "alpha": al, "cases": {}}
    for case, cols in e2.CASES.items():
        cols = np.array(cols); base = np.zeros(4)
        if case == "A": base[:2] = e2.X0_REQ
        if case == "B": base[2:] = th
        rng = np.random.default_rng(11); zn0 = rng.uniform(0, 1, (NS, len(cols)))
        res = W.qp_search(roll, e2.LO, e2.HI, cols, base, zn0, e2.R, e2.EPS, tau=0.5, maxit=30, target=0.3)
        eps_v = np.full(e2.K, e2.EPS); items = []
        if case in GRID:
            g = s["gt"][case]; a0, a1 = GRID[case]; G0, G1 = np.meshgrid(g[a0], g[a1])
            P = np.stack([G0.ravel(), G1.ravel()], 1); true = np.array(g["m"]).ravel() >= 0
        for i in np.nonzero(res["succ"])[0]:
            z = res["z"][i]; zn = (z[cols] - e2.LO[cols]) / e2.DW[cols]
            Y, J = res["Y"][i], res["J"][i][:, cols] * e2.DW[cols]
            H = E.hessians(jac, z, cols, e2.DW); L = np.abs(np.linalg.eigvalsh(H)).max(1)
            c = E.certify(Y - e2.R, J, L, eps_v, zn)
            sv = np.linalg.svd(J, compute_uv=False)
            it = {"z": z.tolist(), "m": float(res["m"][i]), "rho": c["rho"], "axes": c["axes"].tolist(),
                  "logvol_ratio": c["logvol_ratio"], "A": c["A"].tolist(), "sv": sv.tolist(), "status": c["status"]}
            if case in GRID:
                Dn = (P - z[cols]) / e2.DW[cols]
                inE = E.inside(c["A"], Dn); inB = (Dn ** 2).sum(1) <= c["rho"] ** 2
                it.update(n_in_ell=int(inE.sum()), feas_in_ell=int((inE & true).sum()),
                          n_in_ball=int(inB.sum()), feas_in_ball=int((inB & true).sum()))
            # exact rollouts inside the ellipsoid (boundary half, interior half)
            Dn = E.sample_inside(c["A"], NCHK, np.random.default_rng(5))
            Zc = np.tile(z, (NCHK, 1)); Zc[:, cols] += Dn * e2.DW[cols]
            Zc = Zc[np.all((Zc >= e2.LO) & (Zc <= e2.HI), axis=1)]   # E intersected with the box
            mc = W.margin(e2.rollout(Zc, kind, al)[0], e2.R, e2.EPS)
            it.update(chk_n=len(Zc), chk_feas=int((mc >= 0).sum()), chk_min_m=float(mc.min()))
            mf = lambda Z: W.margin(e2.rollout(Z, kind, al)[0], e2.R, e2.EPS)
            it["grow_ell"] = E.growth(mf, z, cols, e2.DW, c["A"], np.random.default_rng(6), lo=e2.LO, hi=e2.HI)
            it["grow_ball"] = E.growth(mf, z, cols, e2.DW, c["rho"] * np.eye(len(cols)), np.random.default_rng(6), lo=e2.LO, hi=e2.HI)
            items.append(it)
        rec["cases"][case] = items
        lv = [x["logvol_ratio"] for x in items]
        ax = np.median([x["axes"][0] / x["axes"][-1] for x in items])
        bad = sum(x["chk_n"] - x["chk_feas"] for x in items)
        gb = sum(x.get("n_in_ell", 0) - x.get("feas_in_ell", 0) for x in items)
        print(f"{kind:8s} a={al:4.1f} {case}: {len(items)} witnesses, vol(ell)/vol(ball) med {np.exp(np.median(lv)):.1f}, "
              f"axis ratio med {ax:.1f}, rho med {np.median([x['rho'] for x in items]):.4f}, "
              f"grow ell/ball med {np.median([x['grow_ell'] for x in items])}/{np.median([x['grow_ball'] for x in items])}, sampled infeasible {bad}/{sum(x['chk_n'] for x in items)}, grid infeasible inside {gb}", flush=True)
    out.append(rec)
    (HERE / "results" / "e2_ellipsoid.json").write_text(json.dumps(out))
