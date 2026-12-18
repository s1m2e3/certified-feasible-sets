"""Anytime figures of Experiment 5 with the product of polygons added: the curves of results/e16_v2.json (steered
rule rescored) merged with the polygon curves of results/e19.json (published schedule), drawn by fig_e16.plot.
Writes figures/e16v2_anytime_<setting>.pdf and .png (overwrites the earlier e16v2 figures)."""
import json, os
import fig_e16 as F
KEYS = "steer,box,poly,lse,lseopt"

F.STY_ALL["poly"] = ("polygons [Harbrecht]", "#b45f06", "h", "--")
F.STY = {k: F.STY_ALL[k] for k in KEYS.split(",")}
F.tag = lambda r: f"N{r['N']}_{r['spring']}_eps{r['epsf']}"
_save = F.plt.Figure.savefig


def savefig(self, p, *a, **k):                       # e16_anytime_* -> e16v2_anytime_*
    return _save(self, p.replace("e16_anytime_", "e16v2_anytime_"), *a, **k)


F.plt.Figure.savefig = savefig
R = json.load(open(os.path.join(F.HERE, "results", "e16_v2.json")))
P = {(r["spring"], r["epsf"], r["N"]): r for r in json.load(open(os.path.join(F.HERE, "results", "e19.json")))}
for r in R:
    r.setdefault("N", 16); q = P.get((r["spring"], r["epsf"], r["N"]))
    if q: r["curves"]["poly"] = q["curves"]["poly"]
    print(F.plot(r).replace("e16_anytime_", "e16v2_anytime_"))
