"""E15: thin and curved feasible sets. Chain, case C, N = 16 (n = 64), tolerance eps in {0.15, 0.05, 0.02} x max|r|,
springs Duffing (alpha 2, k in [2, 30]) or double well (alpha 8, k shifted by -12, nominal springs mostly bistable).
Modes sobol, cont, hyb (continuation steps of 2, 4 or 8 set radii, min-norm QP corrector), scored as in E14.
Question: does the hybrid move toward continuation when F thins, and does it still beat the best single method?
Writes results/e15.json (one record per setting, appended).
"""
import json, os, pathlib, sys
os.environ.setdefault("E10_SMOKE", "1"); os.environ.setdefault("E10_NWIT", "10"); os.environ.setdefault("E14_MODES", "sobol,cont,hyb")
os.environ.setdefault("E10_GAMMAS", "2,4,8")
import e10_union_reduced as E10
import e14_gain_check as E14

HERE = pathlib.Path(__file__).parent; OUT = HERE / "results" / "e15.json"
SPRINGS = {"duffing": (2.0, 0.0), "dwell": (8.0, 12.0)}
EPS = [float(e) for e in os.environ.get("E15_EPS", "0.15,0.05,0.02").split(",")]
KINDS = os.environ.get("E15_SPRINGS", "duffing,dwell").split(",")

if __name__ == "__main__":
    out = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(r["spring"], r["epsf"]) for r in out}
    for sp in KINDS:
        for ef in EPS:
            if (sp, ef) in done: continue
            E10.AL, E10.K0 = SPRINGS[sp]; E10.EPSF = ef
            rec = E14.run(16, "C"); rec.update({"spring": sp, "epsf": ef})
            for m in rec["modes"].values(): m.pop("rows", None) if os.environ.get("E15_LEAN") else None
            out.append(rec); OUT.write_text(json.dumps(out, default=float)); print(f"== saved {sp} eps {ef}", flush=True)
