"""E19: polytope optimization (Harbrecht, Troendle and Zimmermann 2021, product of polygons) as a further baseline on
the E16 settings, scored exactly like the box and LSE in results/e16_v2.json.

Implementation follows the paper (preprint 2019-13, Universitaet Basel; published in Struct. Multidiscip. Optim. 2021):
  representation  Sec. 3 and 4: every 2d-space polygon has a fixed number NV of ordered vertices, simple, not
                  necessarily convex; the solution space is the product of the polygons (all variables are paired).
  pairs           Sec. 2: the design problem gives the coupling; here the variables one designer controls are paired,
                  position with velocity and stiffness with damping of each mass.
  sampling        Sec. 3.1 and 4.1.1: each pair is sampled uniformly in the polygon's bounding box and kept if it lies
                  in the polygon (winding number test), NS design points per step.
  trimming        Algorithms 1 to 3: bad points in decreasing order of the objective; for each bad point still inside,
                  every good point inside is an anchor; for each pair and each edge (v_k, v_k+1) whose triangle with the
                  anchor contains the bad point, the two candidates of trim_triangle (move v_k, or v_k+1, toward the
                  anchor until the edge passes through the bad point) are formed; the candidate polytope is chosen by
                  the quality measures of Sec. 3.3 in order: most polygons free of self-intersections, most vertex
                  angles inside (alpha, 2 pi - alpha), most good points kept, ties at random.
  reshape         Sec. 3.4 and 3.5, applied after trimming: vertices with spike angles are relocated (to the midpoint
                  of their neighbours); every RELOC-th exploration step the shortest edge is collapsed to its midpoint
                  and a vertex is added at the midpoint of the longest edge.
  self-intersections  Sec. 3.7: a polygon that self-intersects is replaced by the largest connected component of its
                  hull (shapely make_valid), then vertices are removed or added as in Sec. 3.5 to keep NV.
  growth          Sec. 3.6 and 4.1.3: every vertex moves by g along its outward unit angle bisector; dynamic rate
                  g_l = (a_good_l / a_target) g_(l-1) (a_good before trimming), clipped to the unit box.
  phases          Sec. 4: n_exp exploration steps (sample, trim, grow), then up to n_con consolidation steps (sample,
                  trim) that stop early after three steps in a row without a bad point.
  parameters      Sec. 5, Problems 2 and 3: NV = 10, alpha = 10 degrees, a_target = 0.6, g0 = 0.05, NS = 100,
                  n_exp = n_con = 100, relocation every 10 steps. The design space is the normalized unit box.
Deviations, stated: the start design (a verified good point) is always among the anchors, so that a step whose
samples are all bad can still be trimmed (the paper builds the initial polytope around known good points); the start polytope is a regular NV-gon of radius 0.005 around the min-norm witness every method
receives (the paper takes a given initial polytope); g has a floor of 1e-3 g0 so that one step without good points
does not stop growth for good (the paper's rule would set g to zero for ever).
Scores at the snapshot times of the record (C_q against the record's reference sample and distance quantiles,
sampled bad fraction 500 points per snapshot, 2,000 at the end). The run follows the paper's schedule to its end; the
snapshot at the record's wall_ref gives the wall-budget comparison.
Reads results/e16_v2.json, writes results/e19.json (appended per setting). Run when nothing else loads the CPU.
"""
import os
os.environ.setdefault("E10_SMOKE", "1"); os.environ.setdefault("E10_NWIT", "10"); os.environ.setdefault("E10_GAMMAS", "2,4,8")
import json, math, pathlib, sys, time
import numpy as np
import shapely
from shapely.geometry import Polygon
import e10_union_reduced as E10
import e4_cover as C
from scipy.stats import qmc
import witness as W

HERE = pathlib.Path(__file__).parent; SRC = HERE / "results" / "e16_v2.json"; OUT = HERE / "results" / os.environ.get("E19_OUT", "e19.json")
SPRINGS = {"duffing": (2.0, 0.0), "dwell": (8.0, 12.0)}
NV, ALPHA, ATARGET, G0, NS, NEXP, RELOC = 10, math.radians(10), 0.6, 0.05, 100, 100, 10
NCON = int(os.environ.get("E19_NCON", "100"))         # paper: 100; extended runs (E19_NCON=1000) follow consolidation to validity
TMAX = float(os.environ.get("E19_TMAX", "1e12"))     # wall cap of one run in seconds
GMIN, R0, NSNAP = 1e-3 * G0, 0.005, 12


def start_witness(P, seed):
    """As e16_baselines.start_witness (copied to avoid its torch import): one min-norm witness from a Sobol start."""
    cols = P["cols"]; n = len(cols); lo, hi = P["lo"], P["hi"]; sob = qmc.Sobol(n, scramble=True, seed=seed); cnt = [0]

    def roll(Z):
        cnt[0] += len(Z); return P["roll"](Z)
    for _ in range(20):
        r = W.qp_search(roll, lo, hi, cols, P["base"], sob.random(1), P["r"], P["eps"], tau=0.5, maxit=30, target=0.4)
        if r["succ"][0]: return (r["z"][0][cols] - lo[cols]) / (hi - lo)[cols], cnt[0] * (1 + n)
    raise RuntimeError("no witness")


# ---------------------------------------------------------------- polygon geometry (vertices in order, any orientation)
def pip(Y, V):
    """Points Y (m x 2) inside polygon V (crossing number; equal to the winding test for a simple polygon)."""
    x, y = Y[:, 0:1], Y[:, 1:2]; a, b = V[None, :, :], np.roll(V, -1, 0)[None, :, :]
    ya, yb = a[..., 1], b[..., 1]; cond = (ya > y) != (yb > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = a[..., 0] + (y - ya) * (b[..., 0] - a[..., 0]) / (yb - ya)
    return ((cond & (x < xi)).sum(1) % 2) == 1


def pip_many(Y, Vs):
    """Y (m x 2) against many polygons Vs (c x NV x 2): c x m inside flags."""
    x, y = Y[None, :, None, 0], Y[None, :, None, 1]; a, b = Vs[:, None], np.roll(Vs, -1, 1)[:, None]
    ya, yb = a[..., 1], b[..., 1]; cond = (ya > y) != (yb > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = a[..., 0] + (y - ya) * (b[..., 0] - a[..., 0]) / (yb - ya)
    return ((cond & (x < xi)).sum(2) % 2) == 1


def signed_area(V):
    x, y = V[:, 0], V[:, 1]; return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def ccw(V):
    return V if signed_area(V) >= 0 else V[::-1].copy()


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def simple_many(Vs):
    """True for the polygons of Vs (c x NV x 2) with no two non-adjacent edges intersecting."""
    A, B = Vs, np.roll(Vs, -1, 1); n = Vs.shape[1]; i, j = np.triu_indices(n, 2)
    keep = ~((i == 0) & (j == n - 1)); i, j = i[keep], j[keep]
    p1, p2, q1, q2 = A[:, i], B[:, i], A[:, j], B[:, j]
    d1, d2, d3, d4 = _cross(q1, q2, p1), _cross(q1, q2, p2), _cross(p1, p2, q1), _cross(p1, p2, q2)
    hit = (((d1 > 0) & (d2 < 0)) | ((d1 < 0) & (d2 > 0))) & (((d3 > 0) & (d4 < 0)) | ((d3 < 0) & (d4 > 0)))
    return ~hit.any(1)


def angles_ok_many(Vs):
    """Number of vertex angles phi with alpha < phi < 2 pi - alpha (interior angle, counter-clockwise polygons)."""
    P, Nx = np.roll(Vs, 1, 1), np.roll(Vs, -1, 1); u, w = P - Vs, Nx - Vs
    ang = np.mod(np.arctan2(u[..., 1], u[..., 0]) - np.arctan2(w[..., 1], w[..., 0]), 2 * np.pi)   # interior angle for CCW
    return ((ang > ALPHA) & (ang < 2 * np.pi - ALPHA)).sum(1)


def to_nv(V):
    """Remove or add vertices as in Sec. 3.5 until the polygon has NV vertices."""
    V = [np.asarray(v, float) for v in V]
    while len(V) > NV:
        L = [np.linalg.norm(V[(k + 1) % len(V)] - V[k]) for k in range(len(V))]; k = int(np.argmin(L)); m = 0.5 * (V[k] + V[(k + 1) % len(V)])
        V[k] = m; del V[(k + 1) % len(V)]
    while len(V) < NV:
        L = [np.linalg.norm(V[(k + 1) % len(V)] - V[k]) for k in range(len(V))]; k = int(np.argmax(L))
        V.insert(k + 1, 0.5 * (V[k] + V[(k + 1) % len(V)]))
    return ccw(np.array(V))


def fix_self(V):
    """Sec. 3.7: largest connected component of the polygon's hull, back to NV vertices."""
    if simple_many(V[None])[0]: return V
    G = shapely.make_valid(Polygon(V)); polys = [g for g in getattr(G, "geoms", [G]) if g.geom_type == "Polygon" and g.area > 0]
    if not polys: return V
    P = max(polys, key=lambda g: g.area); E = np.array(P.exterior.coords)[:-1]
    return to_nv(E) if len(E) >= 3 else V


def remove_spikes(V):
    """Sec. 3.4: a vertex with a spike angle moves to the midpoint of its neighbours."""
    for _ in range(NV):
        P, Nx = np.roll(V, 1, 0), np.roll(V, -1, 0); u, w = P - V, Nx - V
        ang = np.mod(np.arctan2(u[:, 1], u[:, 0]) - np.arctan2(w[:, 1], w[:, 0]), 2 * np.pi)
        bad = np.where((ang <= ALPHA) | (ang >= 2 * np.pi - ALPHA))[0]
        if not len(bad): break
        k = bad[0]; V = V.copy(); V[k] = 0.5 * (P[k] + Nx[k])
    return V


def relocate(V):
    """Sec. 3.5: the shortest edge collapses to its midpoint, a vertex is added at the midpoint of the longest edge."""
    L = np.linalg.norm(np.roll(V, -1, 0) - V, axis=1); k = int(np.argmin(L)); W = list(V)
    W[k] = 0.5 * (V[k] + V[(k + 1) % NV]); del W[(k + 1) % NV]; return to_nv(W)


def grow(V, g):
    """Sec. 3.6: every vertex moves by g along its outward unit angle bisector (counter-clockwise polygon)."""
    P, Nx = np.roll(V, 1, 0), np.roll(V, -1, 0); e1, e2 = V - P, Nx - V
    n1 = np.stack([e1[:, 1], -e1[:, 0]], 1); n2 = np.stack([e2[:, 1], -e2[:, 0]], 1)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-300); n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-300)
    b = n1 + n2; b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-300)
    return fix_self(np.clip(V + g * b, 0, 1))


def sample_poly(V, m, rng):
    """Sec. 3.1: uniform points in the bounding box, kept when inside the polygon."""
    lo, hi = V.min(0), V.max(0); out = []; k = 0
    while k < m:
        Y = lo + (hi - lo) * rng.uniform(size=(max(2 * (m - k), 16), 2)); Y = Y[pip(Y, V)]; out.append(Y); k += len(Y)
    return np.vstack(out)[:m]


def dist2_poly(Y, V):
    A = V[None]; Bv = np.roll(V, -1, 0)[None]; D = Bv - A; R = Y[:, None, :] - A
    t = np.clip((R * D).sum(2) / np.maximum((D * D).sum(2), 1e-300), 0, 1)
    d = ((R - t[..., None] * D) ** 2).sum(2).min(1); d[pip(Y, V)] = 0.0; return d


# ---------------------------------------------------------------- the polytope
class Polytope:
    def __init__(self, pairs, x0):
        self.pairs = [np.array(p) for p in pairs]; th = 2 * np.pi * np.arange(NV) / NV; ring = R0 * np.stack([np.cos(th), np.sin(th)], 1)
        self.V = [np.clip(x0[p] + ring, 0, 1) for p in self.pairs]

    def sample(self, m, n, rng):
        X = np.empty((m, n))
        for p, V in zip(self.pairs, self.V): X[:, p] = sample_poly(V, m, rng)
        return X

    def inside(self, X):
        return np.stack([pip(X[:, p], V) for p, V in zip(self.pairs, self.V)])          # pairs x points

    def d2(self, X):
        return sum(dist2_poly(X[:, p], V) for p, V in zip(self.pairs, self.V))

    def log10_vol(self):
        return float(sum(math.log10(max(abs(signed_area(V)), 1e-300)) for V in self.V))

    def copy(self):
        c = Polytope.__new__(Polytope); c.pairs = self.pairs; c.V = [V.copy() for V in self.V]; return c


def trim(S, Xg, Xb, rng):
    """Algorithm 3 with Algorithms 1 and 2: remove the bad points one by one."""
    np_ = len(S.pairs)
    simple = simple_many(np.stack(S.V)); aok = angles_ok_many(np.stack(S.V))
    for b in Xb:
        INb = np.array([pip(b[None, p], V)[0] for p, V in zip(S.pairs, S.V)])
        if not INb.all(): continue                                                     # already outside
        IN = S.inside(Xg); nout = (~IN).sum(0); anchors = np.where(nout == 0)[0]
        if not len(anchors): continue
        best_key, best = None, []
        for q, (p, V) in enumerate(zip(S.pairs, S.V)):
            G = Xg[anchors][:, p]; bp = b[p]; V1, V2 = V, np.roll(V, -1, 0)             # edge k = (v_k, v_k+1)
            # bad point in triangle (anchor, v_k, v_k+1): barycentric signs, anchors x edges
            c1 = _cross(G[:, None], V1[None], bp[None, None]); c2 = _cross(V1[None], V2[None], bp[None, None]); c3 = _cross(V2[None], G[:, None], bp[None, None])
            tri = ((c1 >= 0) & (c2 >= 0) & (c3 >= 0)) | ((c1 <= 0) & (c2 <= 0) & (c3 <= 0))
            mi, ki = np.nonzero(tri)
            if not len(mi): continue
            cands, moved = [], []
            for first in (True, False):                                                # P1: move v_k; P2: move v_k+1
                kv = ki if first else (ki + 1) % NV; ko = (ki + 1) % NV if first else ki
                v1, v2, g = V[kv], V[ko], G[mi]; e1 = g - v1; e2 = bp - v2
                det = e1[:, 0] * (-e2[:, 1]) - (-e2[:, 0]) * e1[:, 1]; rhs = v2 - v1
                with np.errstate(divide="ignore", invalid="ignore"):
                    t1 = (rhs[:, 0] * (-e2[:, 1]) - (-e2[:, 0]) * rhs[:, 1]) / det
                ok = np.isfinite(t1) & (t1 > 0) & (t1 < 1)
                Vs = np.repeat(V[None], ok.sum(), 0); Vs[np.arange(ok.sum()), kv[ok]] = v1[ok] + (t1[ok] + 1e-9)[:, None] * e1[ok]
                cands.append(Vs)
            Vs = np.concatenate(cands)
            if not len(Vs): continue
            sim = simple_many(Vs); ao = angles_ok_many(Vs)
            others_ok = (nout - (~IN[q])) == 0                                             # good points inside every other polygon
            keep = (pip_many(Xg[:, p], Vs) & others_ok[None]).sum(1)
            bin_ = ~pip_many(bp[None], Vs)[:, 0]                                           # the bad point is removed
            k1 = simple.sum() - simple[q] + sim; k2 = aok.sum() - aok[q] + ao
            for c in np.nonzero(bin_)[0]:
                key = (int(k1[c]), int(k2[c]), int(keep[c]))
                if best_key is None or key > best_key: best_key, best = key, [(q, Vs[c])]
                elif key == best_key: best.append((q, Vs[c]))
        if not best: continue
        q, Vn = best[rng.integers(len(best))]; S.V[q] = Vn
        simple[q] = simple_many(Vn[None])[0]; aok[q] = angles_ok_many(Vn[None])[0]
    for q in range(np_):                                                               # reshape: spikes, self-intersections
        S.V[q] = fix_self(ccw(remove_spikes(S.V[q])))


def pairs_struct(N):
    """Variables of mass i: position i, velocity N + i, stiffness 2N + i, damping 3N + i (case C ordering)."""
    return [(i, N + i) for i in range(N)] + [(2 * N + i, 3 * N + i) for i in range(N)]


def polytope_opt(P, seed, snaps=(), tmax=1e12):
    rng = np.random.default_rng(seed); t0 = time.perf_counter(); x0, cost = start_witness(P, seed); n = len(x0)
    S = Polytope(pairs_struct(P["N"]), x0); mf = lambda X: P["mfun"](C.full(P, X)); g = G0; snaps = list(snaps); shots = []
    clean, step, hist = 0, 0, []
    for phase, nsteps in (("exp", NEXP), ("con", NCON)):
        for l in range(nsteps):
            if time.perf_counter() - t0 >= tmax: break
            X = S.sample(NS, n, rng); m = mf(X); cost += NS; step += 1; good = m >= 0; a = float(good.mean())
            Xg = np.vstack([X[good][np.argsort(m[good])], x0[None]]); Xb = X[~good][np.argsort(m[~good])]   # f = -m, highest first; start design kept as an anchor
            trim(S, Xg, Xb, rng)
            if phase == "exp":
                if (l + 1) % RELOC == 0: S.V = [fix_self(relocate(V)) for V in S.V]
                g = max(a / ATARGET * g, GMIN); S.V = [grow(V, g) for V in S.V]
            else:
                clean = clean + 1 if a == 1.0 else 0
            hist.append((step, phase, a, g, time.perf_counter() - t0))
            while snaps and time.perf_counter() - t0 >= snaps[0]:
                snaps.pop(0); shots.append({"t": time.perf_counter() - t0, "cost": cost, "S": S.copy()})
            if phase == "con" and clean >= 3: break
    walg = time.perf_counter() - t0; Xv = S.sample(2000, n, rng); bad = float((mf(Xv) < 0).mean())
    return {"S": S, "cost": cost, "wall": walg, "steps": step, "bad": bad, "log10_vol": S.log10_vol(), "hist": hist,
            "shots": shots + [{"t": walg, "cost": cost, "S": S.copy()}]}


def run(rec, seed=1):
    E10.AL, E10.K0 = SPRINGS[rec["spring"]]; E10.EPSF = rec["epsf"]; N = rec.get("N", 16)
    P = E10.problem(N, "C"); n = len(P["cols"]); Xtr = E10.truth(P, 1000 + seed); X = Xtr["X"]; assert len(X) == 6400, len(X)
    dls = {q: v ** 2 for q, v in rec["deltas"].items()}; dl2 = rec["delta"] ** 2
    score = lambda d: {"C_delta": float((d <= dl2).mean()), "C_0": float((d <= 1e-12).mean()), "C_q": {q: float((d <= v).mean()) for q, v in dls.items()}}
    grid = sorted(set(list(rec["horizon"] * np.geomspace(0.01, 1, NSNAP)) + [rec["wall_ref"]]))
    R = polytope_opt(P, seed, grid + ([float(t) for t in np.geomspace(rec["horizon"], TMAX, 6)[1:]] if TMAX < 1e11 else []), TMAX); vb = np.random.default_rng(9); cur = []
    for sh in R["shots"]:
        Xv = sh["S"].sample(500, n, vb)
        cur.append({"t": sh["t"], "cost": sh["cost"], "log10_vol": sh["S"].log10_vol(), "bad": float((P["mfun"](C.full(P, Xv)) < 0).mean())} | score(sh["S"].d2(X)))
    at_wall = [c for c in cur if c["t"] <= rec["wall_ref"] + 1e-9]
    out = {"spring": rec["spring"], "epsf": rec["epsf"], "N": N, "n": n, "name": rec["name"], "wall_ref": rec["wall_ref"], "horizon": rec["horizon"],
           "methods": {"poly": {k: v for k, v in R.items() if k not in ("S", "shots")} | score(R["S"].d2(X)),
                       "poly_wall": (at_wall[-1] if at_wall else None)},
           "curves": {"poly": cur}}
    m = out["methods"]["poly"]
    print(f"{rec['name']} poly: {R['steps']} steps, {R['wall']:.0f} s, cost {R['cost']:.0f}, bad {R['bad']:.3f}, log10vol {R['log10_vol']:.1f}, "
          f"C_q " + " ".join(f"{v:.3f}" for v in m["C_q"].values()), flush=True)
    print("  curve " + " ".join(f"{p['t']:.0f}s:{p['C_q']['0.5']:.2f}/bad{p['bad']:.2f}" for p in cur), flush=True)
    return out


if __name__ == "__main__":
    src = json.loads(SRC.read_text()); out = json.loads(OUT.read_text()) if OUT.exists() else []
    done = {(r["spring"], r["epsf"], r["N"]) for r in out}
    only = {(a.split(":")[0], float(a.split(":")[1]), int(a.split(":")[2])) for a in sys.argv[1:]}
    for rec in src:
        key = (rec["spring"], rec["epsf"], rec.get("N", 16))
        if key in done or (only and key not in only): continue
        out.append(run(rec)); OUT.write_text(json.dumps(out, default=float)); print(f"== saved {key}", flush=True)
