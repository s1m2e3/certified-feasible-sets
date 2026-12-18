"""E20b: connectivity of the binding-wall supports at the Experiment 5 start witnesses (same walls and threshold as e20).
Coordinates are joined when one of the 12 tightest walls puts more than 0.1 percent of its squared gradient norm on each.
One component covering every supported coordinate means every partition into two or more groups splits some wall."""
import os, sys, json, pathlib
os.environ.setdefault("E10_SMOKE", "1")
sys.path.insert(0, os.getcwd())
import numpy as np
import e10_union_reduced as E10, e4_cover as C, e19_polygon as E19
out = []
for sp, (al, k0) in {"duffing": (2.0, 0.0), "dwell": (8.0, 12.0)}.items():
    for ef in (0.15, 0.05, 0.02):
        E10.AL, E10.K0, E10.EPSF = al, k0, ef; P = E10.problem(16, "C"); cols = P["cols"]
        x0, _ = E19.start_witness(P, 1); Y, J = P["roll"](C.full(P, x0[None])); Y, J = Y[0], J[0][:, cols] * (P["hi"] - P["lo"])[cols]
        s = P["eps"] - np.abs(Y - P["r"]); G = J[np.argsort(s)[:12]]; n = G.shape[1]
        sup = (G ** 2) / (G ** 2).sum(1, keepdims=True) > 1e-3
        par = list(range(n))
        def f(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        for row in sup:
            idx = np.flatnonzero(row)
            for j in idx[1:]: par[f(j)] = f(idx[0])
        used = np.flatnonzero(sup.any(0)); comps = {f(i) for i in used}
        out.append({"spring": sp, "epsf": ef, "n": int(n), "coupled": int(len(used)), "components": len(comps),
                    "per_wall_median": int(np.median(sup.sum(1)))})
        print(f"{sp:7} eps {ef}: n {n}, coordinates touched by a binding wall {len(used)}, components {len(comps)}, "
              f"coordinates per wall median {int(np.median(sup.sum(1)))}")
(pathlib.Path(__file__).parent / "results" / "e20_connect.json").write_text(json.dumps(out, indent=1))
