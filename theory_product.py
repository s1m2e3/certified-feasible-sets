"""Numerical checks of Proposition prop:product (product regions in a coupled band) on random instances.
(a) width additivity w_S(a) = sum_k w_{S_k}(a_k) for products of random convex polygons and intervals;
(a') a product scaled into the band {|a.z - c| <= eta} satisfies sum_k w_{S_k}(a_k) <= 2 eta;
(b) the longest segment of such a product along u (blocks u_k = sigma_k a_k, a.u = 0) is at most 2 eta |u| / max_k |sigma_k| |a_k|^2,
    while the band contains the whole line through its centre along u;
(c) a coupling inside one group: S_k' in the group band times arbitrary other factors lies in the band.
Prints one line per check and a final count; exits 1 on any failure."""
import sys
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(7); ok = fail = 0


def check(name, cond):
    global ok, fail
    ok += bool(cond); fail += (not cond); print(("PASS " if cond else "FAIL ") + name)


def rand_factor(dim):
    """A random convex factor given by vertices: an interval (dim 1) or a random convex polygon (dim 2)."""
    if dim == 1: return np.sort(rng.uniform(-1, 1, 2))[:, None]
    th = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(3, 9))); r = rng.uniform(0.3, 1.0)
    return rng.uniform(-0.5, 0.5, 2) + r * np.stack([np.cos(th), np.sin(th)], 1)


def width(V, b):
    p = V @ b; return p.max() - p.min()


for trial in range(20):
    dims = list(rng.choice([1, 2], size=rng.integers(2, 6))); F = [rand_factor(d) for d in dims]
    idx = np.cumsum([0] + dims); n = idx[-1]; a = rng.standard_normal(n); blocks = [a[idx[k]:idx[k + 1]] for k in range(len(dims))]
    # (a) additivity: the product of convex hulls has vertices = all combinations; check against sampled combinations
    ws = sum(width(V, b) for V, b in zip(F, blocks))
    combos = np.stack([np.concatenate([V[rng.integers(len(V))] for V in F]) for _ in range(4000)])
    extreme = np.concatenate([np.concatenate([V[np.argmax(V @ b)] for V, b in zip(F, blocks)])[None], np.concatenate([V[np.argmin(V @ b)] for V, b in zip(F, blocks)])[None]])
    p = np.concatenate([combos, extreme]) @ a
    check(f"(a) additivity trial {trial}", abs((p.max() - p.min()) - ws) < 1e-9 and p.max() - p.min() <= ws + 1e-12)
    # (a') scale the product into a band of half-width eta around its centre value
    eta = rng.uniform(0.05, 0.5); c0 = 0.5 * (p.max() + p.min()); lam = 2 * eta / ws
    Fs = [lam * V for V in F]; ps = np.concatenate([combos, extreme]) @ a * lam
    check(f"(a') sum of widths <= 2 eta trial {trial}", sum(width(V, b) for V, b in zip(Fs, blocks)) <= 2 * eta + 1e-12 and np.all(np.abs(ps - lam * c0) <= eta + 1e-12))
    # (b) a direction trading the first two groups: u_0 = a_0/|a_0|^2, u_1 = -a_1/|a_1|^2
    sig = np.zeros(len(dims)); sig[0] = 1 / (blocks[0] @ blocks[0]); sig[1] = -1 / (blocks[1] @ blocks[1])
    u = np.concatenate([sig[k] * blocks[k] for k in range(len(dims))]); check(f"(b) a.u = 0 trial {trial}", abs(a @ u) < 1e-12)
    # longest segment of the scaled product along u: max T s.t. z and z + T u in S; per factor an LP over convex weights
    Tmax = np.inf
    for k in range(len(dims)):
        if sig[k] == 0: continue
        V = Fs[k]; m = len(V); d = sig[k] * blocks[k]
        # variables: weights w (m), weights v (m), T; maximize T s.t. V^T v - V^T w = T d, sum w = sum v = 1
        A = np.zeros((dims[k] + 2, 2 * m + 1)); A[:dims[k], :m] = -V.T; A[:dims[k], m:2 * m] = V.T; A[:dims[k], -1] = -d
        A[dims[k], :m] = 1; A[dims[k] + 1, m:2 * m] = 1; bq = np.concatenate([np.zeros(dims[k]), [1, 1]])
        res = linprog(np.concatenate([np.zeros(2 * m), [-1]]), A_eq=A, b_eq=bq, bounds=[(0, None)] * (2 * m + 1))
        Tmax = min(Tmax, res.x[-1])
    bound = 2 * eta / max(abs(sig[k]) * (blocks[k] @ blocks[k]) for k in range(len(dims)) if sig[k] != 0)
    check(f"(b) segment bound trial {trial}: T={Tmax:.4g} <= {bound:.4g}", Tmax <= bound + 1e-9)
    # (c) coupling inside group 0 only: a' = (a_0, 0, ...); factor 0 inside its band, others arbitrary and large
    a0 = blocks[0]; c = 0.0; V0 = Fs[0] - (Fs[0] @ a0).mean() * a0 / (a0 @ a0); V0 = V0 * min(1, eta / max(np.abs(V0 @ a0).max(), 1e-12))
    big = [10 * rand_factor(d) for d in dims[1:]]
    pts = np.stack([np.concatenate([V0[rng.integers(len(V0))]] + [B[rng.integers(len(B))] for B in big]) for _ in range(500)])
    ap = np.concatenate([a0] + [np.zeros(d) for d in dims[1:]]); check(f"(c) in-group coupling trial {trial}", np.all(np.abs(pts @ ap - c) <= eta + 1e-12))

print(f"{ok} passed, {fail} failed"); sys.exit(1 if fail else 0)
