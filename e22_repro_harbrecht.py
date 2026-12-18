"""Run the E19 polygon implementation (experiments_minnorm/e19_polygon.py, its trim, reshape, relocate, growth and
self-intersection code unchanged) on Problems 1 and 2 of Harbrecht, Troendle and Zimmermann (2021) and compare the
mean volumes with their Table 1 (4.28) and Sec. 5.2 (16.4).
Usage: e22_repro_harbrecht.py <experiments dir> <problem 1 or 2> <runs> <out.json>
Results: results/e22_repro_p1.json and results/e22_repro_p2.json, 100 runs each, mean volumes 4.29 and 15.99
against the published 4.28 and 16.4.
"""
import sys, json, math, time
import numpy as np
sys.path.insert(0, sys.argv[1])
import e19_polygon as E

prob, runs, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]

if prob == 1:
    A = np.array([[1/8, 1/4], [4/17, 2/17], [-1/2, 1/2], [-1/2, -1/3], [-1/3, -2/3], [1, -3/2]])
    b = np.array([1, 1, 1, -1, -1, 1.0])
    f = lambda X: (X @ A.T - b).max(1)                     # f(x) = max(Ax - b) <= 0
    c, lo, hi, pairs = 0.0, np.zeros(2), 4 * np.ones(2), [(0, 1)]
    E.ALPHA, E.ATARGET = math.radians(20), 0.8
else:
    def f(X):
        return sum((1 - X[:, 2 * i]) ** 2 + 100 * (X[:, 2 * i + 1] - X[:, 2 * i] ** 2) ** 2 for i in range(2))
    c, lo, hi, pairs = 120.0, np.array([-2, -2, -2, -2.0]), np.array([2, 3, 2, 3.0]), [(0, 1), (2, 3)]
    E.ALPHA, E.ATARGET = math.radians(10), 0.6
E.NV, E.G0, E.NS, E.NEXP, E.NCON, E.RELOC = 10, 0.05, 100, 100, 100, 10
G0, GMIN = E.G0, 1e-3 * E.G0


def grow(V, g, p):
    """E.grow with the clip to this problem's 2d-space instead of the unit box."""
    P, Nx = np.roll(V, 1, 0), np.roll(V, -1, 0); e1, e2 = V - P, Nx - V
    n1 = np.stack([e1[:, 1], -e1[:, 0]], 1); n2 = np.stack([e2[:, 1], -e2[:, 0]], 1)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-300); n2 /= np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-300)
    bb = n1 + n2; bb /= np.maximum(np.linalg.norm(bb, axis=1, keepdims=True), 1e-300)
    return E.fix_self(np.clip(V + g * bb, lo[list(p)], hi[list(p)]))


def start_point(rng):
    while True:                                            # a good design drawn uniformly, as a given start
        x = lo + (hi - lo) * rng.uniform(size=len(lo))
        if f(x[None])[0] <= c: return x


def one(seed):
    rng = np.random.default_rng(seed); x0 = start_point(rng); n = len(x0)
    S = E.Polytope.__new__(E.Polytope); S.pairs = [np.array(p) for p in pairs]
    th = 2 * np.pi * np.arange(E.NV) / E.NV; ring = E.R0 * np.stack([np.cos(th), np.sin(th)], 1)
    S.V = [x0[p] + ring for p in S.pairs]
    g, clean, steps = G0, 0, 0
    for phase, nsteps in (("exp", E.NEXP), ("con", E.NCON)):
        for l in range(nsteps):
            X = S.sample(E.NS, n, rng); m = c - f(X); steps += 1; good = m >= 0; a = float(good.mean())
            Xg = np.vstack([X[good][np.argsort(m[good])], x0[None]]); Xb = X[~good][np.argsort(m[~good])]
            E.trim(S, Xg, Xb, rng)
            if phase == "exp":
                if (l + 1) % E.RELOC == 0: S.V = [E.fix_self(E.relocate(V)) for V in S.V]
                g = max(a / E.ATARGET * g, GMIN); S.V = [grow(V, g, p) for V, p in zip(S.V, pairs)]
            else:
                clean = clean + 1 if a == 1.0 else 0
                if clean >= 3: break
    vol = float(np.prod([abs(E.signed_area(V)) for V in S.V]))
    Xv = S.sample(20000, n, rng); bad = float((f(Xv) > c).mean())
    return {"seed": seed, "vol": vol, "bad": bad, "steps": steps}


res, t0 = [], time.time()
for s in range(runs):
    res.append(one(s)); r = res[-1]
    print(f"run {s} vol {r['vol']:.3f} bad {r['bad']:.4f} steps {r['steps']} t {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(out, "w"))
v = np.array([r["vol"] for r in res]); bd = np.array([r["bad"] for r in res])
print(f"problem {prob}: {runs} runs, mean vol {v.mean():.3f} (sd {v.std():.3f}, median {np.median(v):.3f}), "
      f"mean bad fraction {bd.mean():.4f}, total {time.time() - t0:.0f}s", flush=True)
