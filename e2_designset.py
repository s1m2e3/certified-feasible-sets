"""Case A: linearized set of designs (k, c) from one witness's Jacobian, against the true set on the 80x80 grid.
Adds cases.A.poly to results/e2.json (same measure as case B's X0 set)."""
import json, pathlib
import numpy as np
import e2_nonlinear_witness as e2

p = pathlib.Path(__file__).parent / "results" / "e2.json"; d = json.loads(p.read_text())
for s in d["systems"]:
    g, c = s["gt"]["A"], s["cases"]["A"]
    th = np.array(c["witness"][2:]); Y = np.array(c["witness_Y"]); Jt = np.array(c["witness_J"])[:, 2:]
    KK, CC = np.meshgrid(g["k"], g["c"]); D = np.stack([KK.ravel() - th[0], CC.ravel() - th[1]], 1)
    poly = (np.abs(Y[None] + D @ Jt.T - e2.R[None]) <= e2.EPS).all(1); true = np.array(g["m"]).ravel() >= 0
    i, u = (poly & true).sum(), (poly | true).sum()
    c["poly"] = {"iou": float(i / u), "precision": float(i / max(poly.sum(), 1)), "recall": float(i / max(true.sum(), 1)),
                 "mask": poly.reshape(KK.shape).astype(int).tolist()}
    print(s["kind"], s["alpha"], {k: round(v, 3) for k, v in c["poly"].items() if k != "mask"})
p.write_text(json.dumps(d))
