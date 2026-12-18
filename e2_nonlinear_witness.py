"""E2: nonlinear witnesses by minimum-norm tube correction, three cases, against dense-grid ground truth.

Model: q'' + c q' + g(q) = u(t), g = k q + alpha q^3 (Duffing, hardening) or k sin q (pendulum).
z = (q0, w0, k, c). Requirement: |q(t_j) - r_j| <= eps, j = 1..K.
Step (normalized coordinates, D = box widths):
    min 0.5 ||delta||^2 + M s   s.t.  |Y - r + J D delta| <= eps (1 - tau) + s,  0 <= zn + delta <= 1,  |delta| <= Delta,  s >= 0
J from forward sensitivity equations integrated with the trajectory. The step is the minimum-norm move onto the
linearized tube; when that is empty the slack makes it a Chebyshev step. Accepted when the true margin improves.
Cases: A x0 prescribed, search theta=(k,c); B theta fixed, search x0; C both free.
Writes results/e2.json.
"""
import json, time, pathlib
import numpy as np
import cvxpy as cp

OUT = pathlib.Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)
DT, K, SUB = 0.05, 40, 3
F_REQ, U_AMP, A_REQ, EPS_REL = 0.6, 4.5, 0.8, 0.15
OM = 2 * np.pi * F_REQ
TK = DT * np.arange(1, K + 1)
R = A_REQ * np.sin(OM * TK - np.pi / 3)
EPS = EPS_REL * A_REQ
LO = np.array([-1.5, -6.0, 0.5, 0.05]); HI = np.array([1.5, 6.0, 30.0, 3.0]); DW = HI - LO
X0_REQ = np.array([A_REQ * np.sin(-np.pi / 3), A_REQ * OM * np.cos(-np.pi / 3)])  # state the requirement starts from
SYSTEMS = [("duffing", 0.0), ("duffing", 2.0), ("duffing", 6.0), ("duffing", 12.0), ("duffing", 20.0), ("pendulum", 0.0)]
CASES = {"A": [2, 3], "B": [0, 1], "C": [0, 1, 2, 3]}
NS, MAXIT, TAU, MSLACK = 40, 30, 0.2, 1e3


def u(t):
    return U_AMP * np.sin(OM * t)


def restoring(q, k, kind, al):
    if kind == "duffing":
        return k * q + al * q ** 3, k + 3 * al * q * q, q
    return k * np.sin(q), k * np.cos(q), np.sin(q)


def margin_batch(q0, w0, k, c, kind, al):
    """True margin min_j (eps - |q_j - r_j|)/eps for a batch, no trajectory storage."""
    q, w = q0.astype(float).copy(), w0.astype(float).copy()
    m = np.full(q.shape, np.inf); h = DT / SUB
    f = lambda q, w, t: (w, u(t) - c * w - restoring(q, k, kind, al)[0])
    for j in range(K):
        for s in range(SUB):
            t = j * DT + s * h
            a1, b1 = f(q, w, t); a2, b2 = f(q + h / 2 * a1, w + h / 2 * b1, t + h / 2)
            a3, b3 = f(q + h / 2 * a2, w + h / 2 * b2, t + h / 2); a4, b4 = f(q + h * a3, w + h * b3, t + h)
            q = q + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4); w = w + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
        np.minimum(m, (EPS - np.abs(q - R[j])) / EPS, out=m)
    return m


def rollout(z, kind, al):
    """Batched trajectory plus forward sensitivities dq_j/dz. z: (B,4). Returns Y (B,K), J (B,K,4)."""
    z = np.atleast_2d(z).astype(float); B = len(z)
    q, w, k, c = (z[:, i].copy() for i in range(4))
    S = np.zeros((B, 2, 4)); S[:, 0, 0] = 1; S[:, 1, 1] = 1
    Y = np.zeros((B, K)); J = np.zeros((B, K, 4)); h = DT / SUB

    def F(q, w, S, t):
        g, gq, gk = restoring(q, k, kind, al)
        dS = np.empty_like(S)
        dS[:, 0, :] = S[:, 1, :]
        dS[:, 1, :] = -gq[:, None] * S[:, 0, :] - c[:, None] * S[:, 1, :]
        dS[:, 1, 2] -= gk; dS[:, 1, 3] -= w
        return w, u(t) - c * w - g, dS

    for j in range(K):
        for s in range(SUB):
            t = j * DT + s * h
            a1, b1, S1 = F(q, w, S, t)
            a2, b2, S2 = F(q + h / 2 * a1, w + h / 2 * b1, S + h / 2 * S1, t + h / 2)
            a3, b3, S3 = F(q + h / 2 * a2, w + h / 2 * b2, S + h / 2 * S2, t + h / 2)
            a4, b4, S4 = F(q + h * a3, w + h * b3, S + h * S3, t + h)
            q = q + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4); w = w + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
            S = S + h / 6 * (S1 + 2 * S2 + 2 * S3 + S4)
        Y[:, j] = q; J[:, j] = S[:, 0, :]
    return Y, J


def tube_margin(Y):
    return np.min((EPS - np.abs(Y - R)) / EPS, axis=-1)


def make_qp(n):
    d = cp.Variable(n); s = cp.Variable(nonneg=True)
    Jp = cp.Parameter((K, n)); bp = cp.Parameter(K); zp = cp.Parameter(n); Dp = cp.Parameter(nonneg=True)
    lin = bp + Jp @ d; tol = EPS * (1 - TAU)
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(d) + MSLACK * s),
                      [lin <= tol + s, -lin <= tol + s, zp + d >= 0, zp + d <= 1, cp.abs(d) <= Dp])
    return prob, d, s, Jp, bp, zp, Dp


def search(case, kind, al, theta_fixed, rng, n_paths=8):
    cols = CASES[case]; n = len(cols)
    base = np.zeros(4)
    if case == "A": base[:2] = X0_REQ
    if case == "B": base[2:] = theta_fixed
    full = lambda zn: np.where(np.isin(np.arange(4), cols)[None], LO + DW * _embed(zn, cols), base[None])
    prob, d, s, Jp, bp, zp, Dp = make_qp(n)
    zn = rng.uniform(0, 1, (NS, n)); Delta = np.full(NS, 0.3)
    t0 = time.perf_counter()
    Y, J = rollout(full(zn), kind, al); m = tube_margin(Y)
    rolls = np.ones(NS, int); iters = np.zeros(NS, int); slack_used = np.zeros(NS, int)
    paths = [[full(zn[i:i + 1])[0].tolist()] for i in range(n_paths)]
    for _ in range(MAXIT):
        act = np.nonzero((m < 0) & (Delta > 1e-3))[0]
        if len(act) == 0: break
        cand = zn.copy(); ok = np.zeros(NS, bool)
        for i in act:
            Jp.value = J[i][:, cols] * DW[cols]; bp.value = Y[i] - R; zp.value = zn[i]; Dp.value = Delta[i]
            try:
                prob.solve(solver=cp.CLARABEL)
            except cp.SolverError:
                Delta[i] *= 0.5; continue
            if d.value is None: Delta[i] *= 0.5; continue
            cand[i] = np.clip(zn[i] + d.value, 0, 1); ok[i] = True; iters[i] += 1
            slack_used[i] += s.value > 1e-6
        idx = np.nonzero(ok)[0]
        if len(idx) == 0: continue
        Yc, Jc = rollout(full(cand[idx]), kind, al); mc = tube_margin(Yc); rolls[idx] += 1
        for a, i in enumerate(idx):
            if mc[a] > m[i]:
                zn[i], Y[i], J[i], m[i] = cand[i], Yc[a], Jc[a], mc[a]; Delta[i] = min(1.0, 1.5 * Delta[i])
                if i < n_paths: paths[i].append(full(zn[i:i + 1])[0].tolist())
            else:
                Delta[i] *= 0.5
    wall = time.perf_counter() - t0
    succ = m >= 0
    wit = int(np.argmax(succ)) if succ.any() else None
    return {"success": float(succ.mean()), "iters_med": float(np.median(iters[succ])) if succ.any() else None,
            "rolls_med": float(np.median(rolls[succ])) if succ.any() else None,
            "traj_equiv_med": float(np.median(rolls[succ]) * (1 + n)) if succ.any() else None,
            "slack_frac": float((slack_used > 0).mean()), "time_per_start_ms": 1e3 * wall / NS,
            "final_m": m.round(4).tolist(), "paths": paths, "succ_paths": succ[:n_paths].tolist(),
            "witness": full(zn[wit:wit + 1])[0].tolist() if wit is not None else None,
            "witness_Y": Y[wit].tolist() if wit is not None else None,
            "witness_J": J[wit].tolist() if wit is not None else None}


def _embed(zn, cols):
    out = np.zeros((len(zn), 4)); out[:, cols] = zn; return out


def ground_truth(kind, al):
    gt = {}
    ka = np.linspace(LO[2], HI[2], 80); ca = np.linspace(LO[3], HI[3], 80)
    KK, CC = np.meshgrid(ka, ca)
    mA = margin_batch(np.full(KK.size, X0_REQ[0]), np.full(KK.size, X0_REQ[1]), KK.ravel(), CC.ravel(), kind, al)
    gt["A"] = {"k": ka.tolist(), "c": ca.tolist(), "m": mA.reshape(KK.shape).round(4).tolist(), "p": float((mA >= 0).mean())}
    kc = np.linspace(LO[2], HI[2], 40); cc = np.linspace(LO[3], HI[3], 40)
    qg = np.linspace(LO[0], HI[0], 31); wg = np.linspace(LO[1], HI[1], 31)
    Q, W = np.meshgrid(qg, wg); Q, W = Q.ravel(), W.ravel()
    mC = np.zeros((40, 40)); nfeas = 0
    for a, c in enumerate(cc):        # one damping row at a time keeps memory near 40*961 trajectories
        kk = np.repeat(kc, Q.size); mm = margin_batch(np.tile(Q, 40), np.tile(W, 40), kk, np.full(kk.size, c), kind, al)
        mm = mm.reshape(40, Q.size); mC[a] = mm.max(1); nfeas += int((mm >= 0).sum())
    gt["C"] = {"k": kc.tolist(), "c": cc.tolist(), "m": mC.round(4).tolist(), "p": nfeas / (40 * 40 * Q.size),
               "frac_designs": float((mC >= 0).mean())}
    i = np.unravel_index(np.argmax(mC), mC.shape); th = np.array([kc[i[1]], cc[i[0]]])
    qb = np.linspace(LO[0], HI[0], 121); wb = np.linspace(LO[1], HI[1], 121); QB, WB = np.meshgrid(qb, wb)
    mB = margin_batch(QB.ravel(), WB.ravel(), np.full(QB.size, th[0]), np.full(QB.size, th[1]), kind, al)
    gt["B"] = {"q0": qb.tolist(), "w0": wb.tolist(), "m": mB.reshape(QB.shape).round(4).tolist(),
               "p": float((mB >= 0).mean()), "theta": th.tolist()}
    return gt, th


def local_polytope(gtB, res):
    """Linearized X0 set at the case B witness, compared with the true set on the grid."""
    if res["witness"] is None: return None
    x0 = np.array(res["witness"][:2]); Y = np.array(res["witness_Y"]); Jx = np.array(res["witness_J"])[:, :2]
    QB, WB = np.meshgrid(gtB["q0"], gtB["w0"]); D = np.stack([QB.ravel() - x0[0], WB.ravel() - x0[1]], 1)
    lin = Y[None] + D @ Jx.T - R[None]
    poly = (np.abs(lin) <= EPS).all(1); true = (np.array(gtB["m"]).ravel() >= 0)
    inter = (poly & true).sum(); union = (poly | true).sum()
    return {"iou": float(inter / union), "precision": float(inter / max(poly.sum(), 1)),
            "recall": float(inter / max(true.sum(), 1)), "mask": poly.reshape(QB.shape).astype(int).tolist()}


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    rollout(np.array([[0.0, 0.0, 10.0, 1.0]]), "duffing", 0.0)   # warm up
    out = {"settings": {"dt": DT, "K": K, "sub": SUB, "f_req": F_REQ, "u_amp": U_AMP, "a_req": A_REQ,
                        "eps_rel": EPS_REL, "lo": LO.tolist(), "hi": HI.tolist(), "x0_req": X0_REQ.tolist(),
                        "ns": NS, "maxit": MAXIT, "tau": TAU}, "t": TK.tolist(), "r": R.tolist(), "eps": EPS, "systems": []}
    for kind, al in SYSTEMS:
        t0 = time.perf_counter(); gt, th = ground_truth(kind, al); tg = time.perf_counter() - t0
        rec = {"kind": kind, "alpha": al, "gt_time_s": tg, "gt": gt, "cases": {}}
        for case in "ABC":
            res = search(case, kind, al, th, rng)
            p = gt[case]["p"]
            res["mc_expected_rolls"] = 1 / p if p > 0 else None
            if case == "B": res["poly"] = local_polytope(gt["B"], res)
            rec["cases"][case] = res
            print(f"{kind:8s} a={al:5.1f} {case}: success {res['success']:.2f}  med rollouts {res['rolls_med']}  "
                  f"traj-equiv {res['traj_equiv_med']}  MC 1/p {res['mc_expected_rolls'] and round(res['mc_expected_rolls'], 1)}  "
                  f"{res['time_per_start_ms']:.0f} ms/start" + (f"  IoU {res['poly']['iou']:.2f} prec {res['poly']['precision']:.2f}" if case == 'B' and res['poly'] else ""), flush=True)
        print(f"   ground truth {tg:.1f} s, feasible designs {gt['C']['frac_designs']:.3f}", flush=True)
        out["systems"].append(rec)
        (OUT / "e2.json").write_text(json.dumps(out))
