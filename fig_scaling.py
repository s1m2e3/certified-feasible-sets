"""Scaling figure (2026-12-13): how each step and each baseline scales with the number n of free quantities.
(a) Experiment 2 (results/e3.json): success rate of the correction, hard-min and soft-min ascent against n in case C
    (half of the free quantities are initial states); mean over the two chain models.
(b) Experiment 3 (results/e9_reduced.json): certification time of the full and of the global reduced certificate
    against n, median over the witnesses of each configuration.
(c, d) Experiment 5 (results/e16_v2.json, results/e19.json, results/e19_ext.json): wall time to the first valid output
    (c) and to valid C_delta = 0.25 (d) against n, at eps = 0.05; geometric mean over the chain models that reached
    the target. Runs that never reach it (the product of polygons and LSE almost always) are stated in the caption,
    not drawn, to keep the plot simple.
Writes figures/scaling.pdf and .png."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); OUT = os.path.join(HERE, "figures")
VALID = 0.01
plt.rcParams.update({"font.size": 8, "axes.titlesize": 7.5, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3), constrained_layout=True)
LEG = dict(frameon=False, fontsize=6)

# (a) success rate against n, case C
E3 = json.load(open(os.path.join(RES, "e3.json")))["runs"]
STY = {"qp": ("correction", "#1b6ca8", "o"), "ga": ("hard-min", "#c0392b", "s"), "sm": ("soft-min", "#e67e22", "^")}
for k, (lab, col, mk) in STY.items():
    acc = {}
    for r in E3:
        v = r["cases"]["C"]; acc.setdefault(v["n"], []).append(v[k]["success"] or 0.0)
    ns = sorted(acc); ax[0].plot(ns, [100 * np.mean(acc[n]) for n in ns], "-", color=col, marker=mk, ms=3.5, label=lab)
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("free quantities $n$"); ax[0].set_ylabel("successful starts (%)")
ax[0].set_ylim(-3, 103); ax[0].set_title("(a) Local step", loc="left"); ax[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.5), **LEG)

# (b) certification time against n
E9 = json.load(open(os.path.join(RES, "e9_reduced.json")))
for key, lab, col, mk in (("full", "full ellipsoid", "#7f7f7f", "s"), ("glob", "reduced (global basis)", "#1b6ca8", "o")):
    pts = {}
    for r in E9:
        pts.setdefault(r["n"], []).extend(it[key]["t"] for it in r["items"])
    ns = sorted(pts); ax[1].plot(ns, [np.median(pts[n]) for n in ns], "-", color=col, marker=mk, ms=3.5, label=lab)
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("free quantities $n$")
ax[1].set_ylabel("certification time (s)"); ax[1].set_title("(b) Certificate", loc="left"); ax[1].legend(loc="upper left", **LEG)

# (c) time to the first valid output and to valid C_delta = 0.25 against n
E16 = [r for r in json.load(open(os.path.join(RES, "e16_v2.json"))) if r["epsf"] == 0.05]
POLY = {}
for f in ("e19.json", "e19_ext.json"):
    p = os.path.join(RES, f)
    if os.path.exists(p):
        for r in json.load(open(p)):
            POLY.setdefault((r["spring"], r["epsf"], r.get("N", 16)), []).append(r["curves"]["poly"])


def times(curve):
    first = t25 = None
    for p in curve:
        ok = p.get("bad") is not None and p["bad"] <= VALID   # as fig_e16.validity: unmeasured is not valid
        c = p.get("C_q", {}).get("0.5", 0) if ok else 0
        if c > 0 and first is None: first = p["t"]
        if c >= 0.25 and t25 is None: t25 = p["t"]
    return first, t25


MS = {"steer": ("steered rule", "#1b6ca8", "o"), "sobol": ("Sobol starts", "#2ca02c", "D"), "box": ("box", "#7f7f7f", "s")}
for k, (lab, col, mk) in MS.items():
    f_pts, t_pts = {}, {}
    for r in E16:
        a, b = times(r["curves"][k])
        if a is not None: f_pts.setdefault(r["n"], []).append(a)
        if b is not None: t_pts.setdefault(r["n"], []).append(b)
    for a, pts in ((ax[2], f_pts), (ax[3], t_pts)):
        ns = sorted(pts)
        if ns: a.plot(ns, [np.exp(np.mean(np.log(pts[n]))) for n in ns], "-", color=col, marker=mk, ms=3.5, label=lab)
for a, ttl in ((ax[2], "(c) First valid output"), (ax[3], "(d) Coverage 0.25")):
    a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlim(12, 170)
    a.set_xlabel("free quantities $n$"); a.set_ylabel("wall time (s)"); a.set_title(ttl, loc="left")
ax[2].legend(loc="upper left", **LEG)
for a in ax[:2]: a.set_xticks([4, 8, 16, 32, 64]); a.set_xticklabels(["4", "8", "16", "32", "64"])
from matplotlib.ticker import NullFormatter, FixedLocator
for a, tk in ((ax[2], [0.3, 1, 3, 10, 30, 100, 300]), (ax[3], [1, 3, 10, 30, 100])):
    a.yaxis.set_major_locator(FixedLocator(tk)); a.yaxis.set_minor_formatter(NullFormatter()); a.set_yticklabels([f"{t:g}" for t in tk])
for a in ax[2:]: a.set_xticks([16, 32, 64, 128]); a.set_xticklabels(["16", "32", "64", "128"])
os.makedirs(OUT, exist_ok=True)
p = os.path.join(OUT, "scaling.pdf"); fig.savefig(p); fig.savefig(p[:-3] + "png", dpi=200); print(p)
