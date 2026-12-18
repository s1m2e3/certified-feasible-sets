"""Witness search over z = (x0, theta) for a tube requirement |Y_j - r_j| <= eps_j.

roll(Z) -> (Y, J): batched rollout, Y (B,K), J = dY/dz (B,K,D) from forward sensitivities.
Search runs in normalized coordinates zn in [0,1] over the free columns `cols`; other columns stay at `base`.

qp_search   : minimum-norm tube step (this work)
              min 0.5||d||^2 + M s  s.t. |Y - r + J D d| <= eps(1 - tau) + s, 0 <= zn + d <= 1, |d| <= Delta.
grad_ascent : ascent on the trajectory margin min_j (eps_j - |Y_j - r_j|)/eps_j with its (Danskin) gradient,
              the robustness-gradient search used in falsification (Yaghoubi and Fainekos 2019), run for satisfaction.
Both: one rollout with sensitivities per iteration, step kept only if the true margin increases, trust region
grows by 1.5 on success and halves on failure. A start succeeds when the true trajectory is inside the tube.
"""
import time
import numpy as np
import cvxpy as cp


def margin(Y, r, eps):
    return np.min((eps - np.abs(Y - r)) / eps, axis=-1)


class _Space:
    def __init__(self, lo, hi, cols, base):
        self.lo, self.hi, self.cols = np.asarray(lo, float), np.asarray(hi, float), np.asarray(cols)
        self.base = np.asarray(base, float); self.dw = self.hi - self.lo
        self.mask = np.isin(np.arange(len(self.lo)), self.cols)

    def full(self, zn):
        Z = np.tile(self.base, (len(zn), 1)); Z[:, self.cols] = self.lo[self.cols] + self.dw[self.cols] * zn
        return Z


def _loop(step_fn, roll, sp, zn, r, eps, maxit, n_paths, target=0.0):
    NS = len(zn); Delta = np.full(NS, 0.3)
    t0 = time.perf_counter()
    Y, J = roll(sp.full(zn)); m = margin(Y, r, eps)
    rolls = np.ones(NS, int); slack = np.zeros(NS, bool)
    paths = [[sp.full(zn[i:i + 1])[0].tolist()] for i in range(min(n_paths, NS))]
    for _ in range(maxit):
        act = np.nonzero((m < target) & (Delta > 1e-4))[0]
        if len(act) == 0: break
        cand = zn.copy(); ok = np.zeros(NS, bool)
        for i in act:
            d, used_slack = step_fn(Y[i], J[i][:, sp.cols] * sp.dw[sp.cols], zn[i], Delta[i])
            if d is None: Delta[i] *= 0.5; continue
            cand[i] = np.clip(zn[i] + d, 0, 1); ok[i] = True; slack[i] |= used_slack
        idx = np.nonzero(ok)[0]
        if len(idx) == 0: continue
        Yc, Jc = roll(sp.full(cand[idx])); mc = margin(Yc, r, eps); rolls[idx] += 1
        for a, i in enumerate(idx):
            if mc[a] > m[i]:
                zn[i], Y[i], J[i], m[i] = cand[i], Yc[a], Jc[a], mc[a]; Delta[i] = min(1.0, 1.5 * Delta[i])
                if i < len(paths): paths[i].append(sp.full(zn[i:i + 1])[0].tolist())
            else:
                Delta[i] *= 0.5
    wall = time.perf_counter() - t0
    return {"succ": m >= 0, "rolls": rolls, "m": m, "z": sp.full(zn), "Y": Y, "J": J, "slack": slack,
            "time_per_start_s": wall / NS, "paths": paths}


def qp_search(roll, lo, hi, cols, base, zn0, r, eps, tau=0.2, maxit=30, n_paths=8, M=1e3, target=0.0):
    sp = _Space(lo, hi, cols, base); n = len(sp.cols); K = len(r)
    eps_v = np.broadcast_to(np.asarray(eps, float), (K,)).copy()
    d = cp.Variable(n); s = cp.Variable(nonneg=True)
    Jp = cp.Parameter((K, n)); bp = cp.Parameter(K); zp = cp.Parameter(n); Dp = cp.Parameter(nonneg=True)
    lin = bp + Jp @ d; tol = eps_v * (1 - tau)
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(d) + M * s),
                      [lin <= tol + s, -lin <= tol + s, zp + d >= 0, zp + d <= 1, cp.abs(d) <= Dp])

    def step(Y, Jn, zn, Delta):
        Jp.value, bp.value, zp.value, Dp.value = Jn, Y - r, zn, Delta
        try:
            prob.solve(solver=cp.CLARABEL)
        except cp.SolverError:
            return None, False
        if d.value is None: return None, False
        return d.value.copy(), bool(s.value > 1e-6)

    return _loop(step, roll, sp, np.array(zn0, float), r, eps_v, maxit, n_paths, target)


def grad_ascent(roll, lo, hi, cols, base, zn0, r, eps, maxit=150, n_paths=8):
    sp = _Space(lo, hi, cols, base); K = len(r)
    eps_v = np.broadcast_to(np.asarray(eps, float), (K,)).copy()

    def step(Y, Jn, zn, Delta):
        e = Y - r; j = int(np.argmin((eps_v - np.abs(e)) / eps_v))
        g = -np.sign(e[j]) * Jn[j] / eps_v[j]              # gradient of the binding sample's slack
        gmax = np.abs(g).max()
        if gmax == 0: return None, False
        return Delta * g / gmax, False

    return _loop(step, roll, sp, np.array(zn0, float), r, eps_v, maxit, n_paths)


def softmin_ascent(roll, lo, hi, cols, base, zn0, r, eps, beta=20.0, maxit=150, n_paths=8):
    """Smooth-robustness ascent (Pant et al. 2017; Gilpin et al. 2020): gradient of the soft-min
    -1/beta log sum exp(-beta s_j) of the slacks s_j = (eps_j - |e_j|)/eps_j, i.e. a softmax-weighted blend of the
    sample gradients. Same normalized step, accept rule (true hard margin) and trust region as grad_ascent."""
    sp = _Space(lo, hi, cols, base); K = len(r)
    eps_v = np.broadcast_to(np.asarray(eps, float), (K,)).copy()

    def step(Y, Jn, zn, Delta):
        e = Y - r; s = (eps_v - np.abs(e)) / eps_v
        w = np.exp(-beta * (s - s.min())); w /= w.sum()
        g = ((-np.sign(e) * w / eps_v)[:, None] * Jn).sum(0)
        gmax = np.abs(g).max()
        if gmax == 0: return None, False
        return Delta * g / gmax, False

    return _loop(step, roll, sp, np.array(zn0, float), r, eps_v, maxit, n_paths)


def summarize(res, n_free):
    s = res["succ"]; rolls = res["rolls"][s]
    return {"success": float(s.mean()),
            "rolls_med": float(np.median(rolls)) if s.any() else None,
            "traj_equiv_med": float(np.median(rolls) * (1 + n_free)) if s.any() else None,
            "time_per_start_ms": 1e3 * res["time_per_start_s"],
            "final_m": res["m"].round(4).tolist(), "slack_frac": float(res["slack"].mean())}
