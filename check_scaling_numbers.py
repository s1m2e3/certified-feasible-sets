"""Recompute the numbers of claims 7.2.p3, 7.3.p2.c8, 7.5.p9, 8.1.p2.c2 from the artifacts, with the
extraction rules of fig_scaling.py. Usage: x5_numbers.py <experiments_minnorm dir>"""
import json, os, sys
import numpy as np
RES = os.path.join(sys.argv[1], "results"); VALID = 0.01

print("== (a) success rate, case C, mean over chain models (percent)")
E3 = json.load(open(os.path.join(RES, "e3.json")))["runs"]
for k in ("qp", "ga", "sm"):
    acc = {}
    for r in E3:
        v = r["cases"]["C"]; acc.setdefault(v["n"], []).append(v[k]["success"] or 0.0)
    print(k, {n: round(100 * np.mean(acc[n]), 1) for n in sorted(acc)}, "per model", {n: [round(100 * x, 1) for x in acc[n]] for n in sorted(acc)})

print("== (b) median certification time (s)")
E9 = json.load(open(os.path.join(RES, "e9_reduced.json"))); med = {}
for key in ("full", "glob"):
    pts = {}
    for r in E9: pts.setdefault(r["n"], []).extend(it[key]["t"] for it in r["items"])
    med[key] = {n: float(np.median(pts[n])) for n in sorted(pts)}; print(key, {n: round(v, 4) for n, v in med[key].items()})
for key in med:
    print(key, "growth 8 to 64:", round(med[key][64] / med[key][8], 1))
print("ratio of growths full/glob:", round((med["full"][64] / med["full"][8]) / (med["glob"][64] / med["glob"][8]), 1))

print("== (c, d) eps = 0.05: first valid and time to valid C_delta = 0.25 (s), per setting")
E16 = [r for r in json.load(open(os.path.join(RES, "e16_v2.json"))) if r["epsf"] == 0.05]


def times(curve):
    first = t25 = None
    for p in curve:
        ok = p.get("bad") is not None and p["bad"] <= VALID
        c = p.get("C_q", {}).get("0.5", 0) if ok else 0
        if c > 0 and first is None: first = p["t"]
        if c >= 0.25 and t25 is None: t25 = p["t"]
    return first, t25


for r in sorted(E16, key=lambda r: (r["n"], r["spring"])):
    s = " ".join(f"{k}: first {times(r['curves'][k])[0]} t25 {times(r['curves'][k])[1]}" for k in ("steer", "sobol", "box"))
    print(r["n"], r["spring"], s)
for f in ("e19.json", "e19_ext.json"):
    for r in json.load(open(os.path.join(RES, f))):
        if r["epsf"] == 0.05: print(f, r.get("N"), r["spring"], "poly", times(r["curves"]["poly"]))
