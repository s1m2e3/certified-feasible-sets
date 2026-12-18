"""Version 2 of e16_add.py (2026-12-11). Fixes found in the evidence ledger: (1) the reference sample is the one the
baselines were scored on (E10_SMOKE=1: 128 chains, 6,400 points, same truth seed), (2) the continuation step lengths
are Gamma = {2, 4, 8} as the paper states, (3) the sampled bad fraction of the union is measured at every snapshot,
not set to 0 before the last one. Reads results/e16.json, writes results/e16_v2.json (E16_OUT), originals untouched.
Usage: python e16_add_v2.py [spring:eps ...]; env E16A_N (default 16), E16A_ALLN=1 for every chain size."""
import os
os.environ.setdefault("E10_SMOKE", "1"); os.environ.setdefault("E10_NWIT", "10"); os.environ.setdefault("E10_GAMMAS", "2,4,8")

import os, sys, time, json, pathlib
import numpy as np
import e10_union_reduced as E10
import e4_cover as C

E10.KEEP_RAW = True
HERE = pathlib.Path(__file__).parent; SRC = HERE / "results" / "e16.json"; OUT = HERE / "results" / os.environ.get("E16_OUT", "e16_v2.json")
SPRINGS = {"duffing": (2.0, 0.0), "dwell": (8.0, 12.0)}
MODE = os.environ.get("E16A_MODE", "steer"); NN = int(os.environ.get("E16A_N", "16")); NSNAP = 12


def union_bad(P, sets, rng, m=2000):
    """Bad fraction of the union in the box: each set sampled alike, its in-box part weighted by volume x in-box share
    (a set whose volume lies mostly outside the box no longer swallows the whole sample)."""
    k = max(m // len(sets), 20); lw = np.array([S["lv"] for S in sets]); w = np.exp(lw - lw.max())
    num = den = 0.0
    for S, wi in zip(sets, w):
        Xs = E10.sample_set(S, k, rng); ib = np.all((Xs >= 0) & (Xs <= 1), 1)
        if not ib.any(): continue
        f = ib.mean(); bad = float((P["mfun"](C.full(P, Xs[ib])) < 0).mean())
        num += wi * f * bad; den += wi * f
    return num / den if den > 0 else None


out = json.loads((OUT if OUT.exists() else SRC).read_text())
assert E10.SMOKE and E10.GAMMAS == [2.0, 4.0, 8.0]
want = {(a.split(":")[0], float(a.split(":")[1])) for a in sys.argv[1:]}
for rec in out:
    if (os.environ.get("E16A_ALLN") != "1" and rec.get("N", 16) != NN) or (want and (rec["spring"], rec["epsf"]) not in want): continue
    if rec["methods"].get(MODE, {}).get("v2"): print("skip", rec["name"]); continue
    E10.AL, E10.K0 = SPRINGS[rec["spring"]]; E10.EPSF = rec["epsf"]; seed = 1; NN_ = rec.get("N", 16)
    P = E10.problem(NN_, "C"); n = len(P["cols"]); budget = rec["budget_units"]
    Xtr = E10.truth(P, 1000 + seed); X = Xtr["X"]; assert len(X) == 6400, len(X); rng = np.random.default_rng(5)
    t0 = time.perf_counter(); r = E10.grow(P, MODE, budget, seed, Xtr); wall = time.perf_counter() - t0; sets = r["raw"]
    Ds = np.stack([E10.set_dist2(X, S) for S in sets]); d = Ds.min(0)
    m = {"wall_total": wall, "wall": wall - r["time"]["score"], "time": r["time"], "t_sets": [(float(S["cost_at"]), float(S["t_at"])) for S in sets],
         "cost": float(sets[-1]["cost_at"]), "n_sets": len(sets), "n_fail": r["hist"][-1]["n_fail"], "bad": union_bad(P, sets, rng)}
    cv = E10.proj_coverage(sets, Xtr); m.update({"log10_vol": E10.union_stats(sets, rng)[0]["log10_vol"], "shadow_mean": float(cv.mean()), "shadow_top10": float(cv[:10].mean())})
    if "steps" in r: m["kinds"] = {k: sum(w["kind"] == k for w in r["steps"]) for k in ("glob", "cont", "prom", "wit")}; m["delta_int"] = r["delta_int"]
    if "probes" in r: m["probes"] = r["probes"]; m["n_batch"] = r["n_batch"]
    dls = {q: v ** 2 for q, v in rec["deltas"].items()}; dl2 = rec["delta"] ** 2
    m["C_delta"] = float((d <= dl2).mean()); m["C_0"] = float((d <= 1e-12).mean()); m["C_q"] = {q: float((d <= v).mean()) for q, v in dls.items()}
    grid = list(rec["horizon"] * np.geomspace(0.01, 1, NSNAP)); ts = np.array([S["t_at"] for S in sets])
    ks = sorted({int(np.searchsorted(ts, t, "right")) for t in grid} | {len(sets)}); cur = []
    for k in ks:
        if k == 0: continue
        d2 = Ds[:k].min(0)
        cur.append({"t": float(ts[k - 1]), "cost": float(sets[k - 1]["cost_at"]), "log10_vol": E10.union_stats(sets[:k], rng)[0]["log10_vol"],
                    "shadow_mean": float(E10.proj_coverage(sets[:k], Xtr).mean()), "bad": union_bad(P, sets[:k], rng) if k < len(sets) else m["bad"],
                    "C_0": float((d2 <= 1e-12).mean()), "C_q": {q: float((d2 <= v).mean()) for q, v in dls.items()}})
    m["v2"] = True; rec["methods"][MODE] = m; rec["curves"][MODE] = cur
    OUT.write_text(json.dumps(out, default=float))
    so = rec["methods"]["sobol"]["C_q"]; hy = rec["methods"]["hyb"]["C_q"]
    print(f"{rec['name']} {MODE}: {len(sets)} sets, {m['wall']:.0f} s, bad {m['bad']}, kinds {m.get('kinds')} | C_q {MODE} "
          + " ".join(f"{q}:{v:.3f}" for q, v in m["C_q"].items()) + " | sobol " + " ".join(f"{v:.3f}" for v in so.values())
          + " | hyb " + " ".join(f"{v:.3f}" for v in hy.values()), flush=True)
