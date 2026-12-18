"""E3: scaling with the number of parameters. Chain of N unit masses, wall-k1-m1-k2-m2-...-kN-mN.
Element i joins mass i-1 (the wall for i=1) and mass i: f_i = k_i D_i + alpha D_i^3 + c_i Dv_i, D_i = q_i - q_{i-1}.
Mass i: a_i = -f_i + f_{i+1} (+ u on mass 1). Output q_N at K samples. z = (q0[N], v0[N], k[N], c[N]), d = 4N.
Requirement: the output of a hidden nominal (theta0, x0_nom), so it is feasible by construction; eps = 0.15 max|r|.
Case A: x0 = x0_nom fixed, search theta (n = 2N). Case C: all free (n = 4N).
Per configuration: 20 random starts for min-norm (witness.qp_search) and gradient ascent (witness.grad_ascent),
Monte Carlo hit rate with up to 1e5 uniform samples, numerical rank of J D at the witnesses.
Writes results/e3.json.
"""
import json, time, pathlib
import numpy as np
import witness as W

OUT = pathlib.Path(__file__).parent / "results"
T_END, K, SUB = 8.0, 40, 8
DT = T_END / K; TK = DT * np.arange(1, K + 1)
U_AMP, F_U = 5.0, 0.4
NS, MC_MAX, MC_CHUNK = 20, 100_000, 5_000
NLIST, ALIST = [1, 2, 4, 8, 12, 16], [0.0, 2.0]


def u(t):
    return U_AMP * np.sin(2 * np.pi * F_U * t)


def shift_dn(x):  # x_{i-1}, zero for i = 1 (wall)
    y = np.zeros_like(x); y[:, 1:] = x[:, :-1]; return y


def shift_up(x):  # x_{i+1}, zero for i = N (free end)
    y = np.zeros_like(x); y[:, :-1] = x[:, 1:]; return y


def make_roll(N, al, sens=True):
    def accel(q, v, k, c, t):
        D = q - shift_dn(q); Dv = v - shift_dn(v)
        f = k * D + al * D ** 3 + c * Dv
        a = -f + shift_up(f); a[:, 0] += u(t)
        return a, D, Dv, f

    def roll(Z):
        Z = np.atleast_2d(Z); B = len(Z)
        q, v, k, c = (Z[:, i * N:(i + 1) * N].copy() for i in range(4))
        Y = np.zeros((B, K)); J = np.zeros((B, K, 4 * N)) if sens else None
        if sens:
            Sq = np.zeros((B, N, 4 * N)); Sv = np.zeros((B, N, 4 * N))
            ar = np.arange(N); Sq[:, ar, ar] = 1; Sv[:, ar, N + ar] = 1
        h = DT / SUB

        def F(q, v, Sq, Sv, t):
            a, D, Dv, _ = accel(q, v, k, c, t)
            if not sens: return v, a, None, None
            dD = Sq - shift_dn(Sq); dDv = Sv - shift_dn(Sv)
            df = (k + 3 * al * D * D)[:, :, None] * dD + c[:, :, None] * dDv
            df[:, ar, 2 * N + ar] += D; df[:, ar, 3 * N + ar] += Dv
            return v, a, Sv, -df + shift_up(df)

        for j in range(K):
            for s in range(SUB):
                t = j * DT + s * h
                k1 = F(q, v, Sq if sens else None, Sv if sens else None, t)
                if sens:
                    k2 = F(q + h / 2 * k1[0], v + h / 2 * k1[1], Sq + h / 2 * k1[2], Sv + h / 2 * k1[3], t + h / 2)
                    k3 = F(q + h / 2 * k2[0], v + h / 2 * k2[1], Sq + h / 2 * k2[2], Sv + h / 2 * k2[3], t + h / 2)
                    k4 = F(q + h * k3[0], v + h * k3[1], Sq + h * k3[2], Sv + h * k3[3], t + h)
                    Sq = Sq + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
                    Sv = Sv + h / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
                else:
                    k2 = F(q + h / 2 * k1[0], v + h / 2 * k1[1], None, None, t + h / 2)
                    k3 = F(q + h / 2 * k2[0], v + h / 2 * k2[1], None, None, t + h / 2)
                    k4 = F(q + h * k3[0], v + h * k3[1], None, None, t + h)
                q = q + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                v = v + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            Y[:, j] = q[:, -1]
            if sens: J[:, j] = Sq[:, -1]
        return Y, J
    return roll


def box(N):
    lo = np.concatenate([np.full(N, -0.5), np.full(N, -2.0), np.full(N, 2.0), np.full(N, 0.1)])
    hi = np.concatenate([np.full(N, 0.5), np.full(N, 2.0), np.full(N, 30.0), np.full(N, 2.0)])
    return lo, hi


def fd_check(N, al, rng):
    roll = make_roll(N, al); lo, hi = box(N); z = lo + (hi - lo) * rng.uniform(0.2, 0.8, 4 * N)
    Y, J = roll(z[None]); h = 1e-6; Jf = np.zeros_like(J[0])
    for i in range(4 * N):
        e = np.zeros(4 * N); e[i] = h
        Jf[:, i] = (roll((z + e)[None])[0][0] - roll((z - e)[None])[0][0]) / (2 * h)
    return float(np.abs(Jf - J[0]).max() / np.abs(Jf).max())


def mc(N, al, cols, base, lo, hi, r, eps, rng):
    roll = make_roll(N, al, sens=False); hits = 0; n = 0
    while n < MC_MAX:
        Z = np.tile(base, (MC_CHUNK, 1)); Z[:, cols] = lo[cols] + (hi - lo)[cols] * rng.uniform(0, 1, (MC_CHUNK, len(cols)))
        hits += int((W.margin(roll(Z)[0], r, eps) >= 0).sum()); n += MC_CHUNK
        if hits >= 50: break
    return hits, n


def rank_at(J, cols, lo, hi):
    out = []
    for Jw in J:
        s = np.linalg.svd(Jw[:, cols] * (hi - lo)[cols], compute_uv=False)
        out.append(int((s > 1e-3 * s[0]).sum()))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    print("FD check N=4 a=2:", fd_check(4, 2.0, rng), flush=True)
    res = []
    for N in NLIST:
        lo, hi = box(N)
        th0 = np.concatenate([rng.uniform(6, 14, N), rng.uniform(0.3, 0.8, N)])
        x0n = np.concatenate([rng.uniform(-0.3, 0.3, N), rng.uniform(-1, 1, N)])
        for al in ALIST:
            roll = make_roll(N, al); znom = np.concatenate([x0n, th0])
            r = roll(znom[None])[0][0]; eps = 0.15 * np.abs(r).max()
            rec = {"N": N, "alpha": al, "d": 4 * N, "r": r.tolist(), "eps": eps, "cases": {}}
            for case in "AC":
                cols = np.arange(2 * N, 4 * N) if case == "A" else np.arange(4 * N)
                n = len(cols); zn0 = rng.uniform(0, 1, (NS, n))
                c = {"n": n}
                for name, fn, it in [("qp", W.qp_search, 40), ("ga", W.grad_ascent, 200), ("sm", W.softmin_ascent, 200)]:
                    t0 = time.perf_counter(); out = fn(roll, lo, hi, cols, znom, zn0, r, eps, maxit=it)
                    sm = W.summarize(out, n); sm["wall_s"] = time.perf_counter() - t0
                    z0 = lo[cols] + (hi - lo)[cols] * zn0
                    dist = np.linalg.norm((out["z"][:, cols] - z0) / (hi - lo)[cols], axis=1)
                    sm["dist_med"] = float(np.median(dist[out["succ"]])) if out["succ"].any() else None
                    sm["rolls"] = out["rolls"].tolist(); sm["succ"] = out["succ"].tolist()
                    if name == "qp" and out["succ"].any():
                        sm["rank"] = rank_at(out["J"][out["succ"]], cols, lo, hi)
                        w = int(np.argmax(out["succ"])); sm["witness_Y"] = out["Y"][w].tolist()
                    c[name] = sm
                t0 = time.perf_counter(); hits, nmc = mc(N, al, cols, znom, lo, hi, r, eps, rng)
                c["mc"] = {"hits": hits, "n": nmc, "p": hits / nmc, "p_upper": 3 / nmc if hits == 0 else None,
                           "wall_s": time.perf_counter() - t0}
                rec["cases"][case] = c
                q, g = c["qp"], c["ga"]
                print(f"N={N:2d} a={al} {case} n={n:2d}: QP succ {q['success']:.2f} rolls {q['rolls_med']} "
                      f"rank {q.get('rank') and int(np.median(q['rank']))} {q['time_per_start_ms']:.0f} ms | "
                      f"GA succ {g['success']:.2f} rolls {g['rolls_med']} | SM succ {c['sm']['success']:.2f} rolls {c['sm']['rolls_med']} | "
                      f"MC {hits}/{nmc} ({c['mc']['wall_s']:.0f} s)", flush=True)
            res.append(rec)
            (OUT / "e3.json").write_text(json.dumps({"t": TK.tolist(), "runs": res}))
