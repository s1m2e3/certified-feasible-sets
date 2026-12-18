"""Experiment 4/5 addendum (2026-12-13): the steered rule against Sobol starts at equal wall time.

In e16_v2.json both rules spend the same budget in rollout units, but the steered rule finishes it sooner in wall time,
so their final coverages are read at different times. For every setting of e16_v2.json this script reruns, back to back
in one process and so under the same machine conditions, the Sobol rule with its original budget and then the steered
rule with its rollout budget enlarged by the ratio of the two rules' end times in e16_v2.json (times a margin). It reads
the steered union at the end time of the rerun Sobol rule, on the clock of grow (t_at of each set). The budget only sets
the checkpoint spacing of grow, so the steered rule builds the same sets at the same rollout costs as with the original
budget. Run it alone on an idle machine: wall time is the measurement. Coverage C_q uses the deltas of e16_v2.json, so the Sobol rule keeps C_0.5 = 0.5.
Reads results/e16_v2.json (untouched), writes results/e21_equal_time.json.
Usage: python e21_equal_time.py [spring:eps:N ...]; env E21_MARGIN (default 1.5)."""
import os
os.environ.setdefault("E10_SMOKE", "1"); os.environ.setdefault("E10_NWIT", "10"); os.environ.setdefault("E10_GAMMAS", "2,4,8")

import sys, time, json, pathlib
import numpy as np
import e10_union_reduced as E10
import e4_cover as C

E10.KEEP_RAW = True
HERE = pathlib.Path(__file__).parent; SRC = HERE / "results" / "e16_v2.json"; OUT = HERE / "results" / "e21_equal_time.json"
SPRINGS = {"duffing": (2.0, 0.0), "dwell": (8.0, 12.0)}
MARGIN = float(os.environ.get("E21_MARGIN", "1.5"))


def union_bad(P, sets, rng, m=2000):
    """Bad fraction of the union in the box, as in e16_add_v2.py."""
    k = max(m // len(sets), 20); lw = np.array([S["lv"] for S in sets]); w = np.exp(lw - lw.max())
    num = den = 0.0
    for S, wi in zip(sets, w):
        Xs = E10.sample_set(S, k, rng); ib = np.all((Xs >= 0) & (Xs <= 1), 1)
        if not ib.any(): continue
        f = ib.mean(); bad = float((P["mfun"](C.full(P, Xs[ib])) < 0).mean())
        num += wi * f * bad; den += wi * f
    return num / den if den > 0 else None


src = json.loads(SRC.read_text())
out = json.loads(OUT.read_text()) if OUT.exists() else {}
assert E10.SMOKE and E10.GAMMAS == [2.0, 4.0, 8.0]
want = {a for a in sys.argv[1:]}
for rec in src:
    key = f"{rec['spring']}:{rec['epsf']}:{rec.get('N', 16)}"
    if (want and key not in want) or key in out: continue
    t_sob = rec["curves"]["sobol"][-1]["t"]; t_st = rec["curves"]["steer"][-1]["t"]
    mult = max(1.2, MARGIN * t_sob / t_st)
    E10.AL, E10.K0 = SPRINGS[rec["spring"]]; E10.EPSF = rec["epsf"]; seed = 1
    P = E10.problem(rec.get("N", 16), "C"); budget = rec["budget_units"] * mult
    Xtr = E10.truth(P, 1000 + seed); X = Xtr["X"]; assert len(X) == 6400, len(X); rng = np.random.default_rng(5)
    rs = E10.grow(P, "sobol", rec["budget_units"], seed, Xtr); sob = rs["raw"]; t_sob = float(sob[-1]["t_at"])
    Ds_s = np.stack([E10.set_dist2(X, S) for S in sob]).min(0)
    sob_C = {q: float((Ds_s <= v ** 2).mean()) for q, v in rec["deltas"].items()}
    t0 = time.perf_counter(); r = E10.grow(P, "steer", budget, seed, Xtr); wall = time.perf_counter() - t0; sets = r["raw"]
    ts = np.array([S["t_at"] for S in sets]); Ds = np.stack([E10.set_dist2(X, S) for S in sets])
    dls = {q: v ** 2 for q, v in rec["deltas"].items()}
    def at(k):
        d2 = Ds[:k].min(0)
        return {"t": float(ts[k - 1]), "cost": float(sets[k - 1]["cost_at"]), "n_sets": k,
                "bad": union_bad(P, sets[:k], rng), "C_q": {q: float((d2 <= v).mean()) for q, v in dls.items()}}
    k_eq = int(np.searchsorted(ts, t_sob, "right"))
    res = {"name": rec["name"], "n": rec["n"], "N": rec.get("N", 16), "epsf": rec["epsf"], "spring": rec["spring"],
           "budget_mult": mult, "wall_total": wall, "t_sobol_end": t_sob, "t_steer_end_v2": t_st,
           "sobol_end": {"cost": float(sob[-1]["cost_at"]), "n_sets": len(sob), "bad": union_bad(P, sob, rng), "C_q": sob_C},
           "t_sobol_end_v2": rec["curves"]["sobol"][-1]["t"],
           "steer_v2_end": {"cost": rec["curves"]["steer"][-1]["cost"], "C_q": rec["curves"]["steer"][-1]["C_q"]},
           "steer_at_sobol_end": at(k_eq) if k_eq > 0 else None, "steer_end": at(len(sets)),
           "curve": [{"t": float(t), "C_q": {q: float((Ds[:k + 1].min(0) <= v).mean()) for q, v in dls.items()}}
                     for k, t in enumerate(ts)]}
    out[key] = res; OUT.write_text(json.dumps(out, default=float))
    eq = res["steer_at_sobol_end"]
    print(f"{key}: sobol end {t_sob:.1f} s C0.5 {sob_C['0.5']:.3f} | steer at that time {eq['C_q']['0.5'] if eq else None} "
          f"(bad {eq['bad'] if eq else None}, {eq['n_sets'] if eq else 0} sets) | steer run end {ts[-1]:.1f} s", flush=True)
