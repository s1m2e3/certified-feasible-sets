"""Numba kernels for the E2 oscillator and the E3 chain: same RK4 schemes, constants and outputs as
e2_nonlinear_witness.rollout / margin_batch and e3_chain_scaling.make_roll, parallel over the batch.
install() swaps them into those modules (call before building problems)."""
import math
import numpy as np
from numba import njit, prange
import e2_nonlinear_witness as e2
import e3_chain_scaling as e3


# ------------------------------------------------------------------ E2: q'' + c q' + g(q) = u(t)
@njit(cache=True, inline="always")
def _e2_f(q, w, S, k, c, al, pend, t, om, ua, dS):
    if pend:
        g = k * math.sin(q); gq = k * math.cos(q); gk = math.sin(q)
    else:
        g = k * q + al * q ** 3; gq = k + 3 * al * q * q; gk = q
    for i in range(4):
        dS[0, i] = S[1, i]; dS[1, i] = -gq * S[0, i] - c * S[1, i]
    dS[1, 2] -= gk; dS[1, 3] -= w
    return w, ua * math.sin(om * t) - c * w - g


@njit(parallel=True, cache=True)
def e2_roll(Z, al, pend, DT, K, SUB, om, ua, sens):
    B = Z.shape[0]; Y = np.zeros((B, K)); J = np.zeros((B, K, 4)); h = DT / SUB
    for b in prange(B):
        q, w, k, c = Z[b, 0], Z[b, 1], Z[b, 2], Z[b, 3]
        S = np.zeros((2, 4)); S[0, 0] = 1.0; S[1, 1] = 1.0
        S1 = np.empty((2, 4)); S2 = np.empty((2, 4)); S3 = np.empty((2, 4)); S4 = np.empty((2, 4)); T = np.empty((2, 4))
        for j in range(K):
            for s in range(SUB):
                t = j * DT + s * h
                a1, b1 = _e2_f(q, w, S, k, c, al, pend, t, om, ua, S1)
                T[:] = S + h / 2 * S1
                a2, b2 = _e2_f(q + h / 2 * a1, w + h / 2 * b1, T, k, c, al, pend, t + h / 2, om, ua, S2)
                T[:] = S + h / 2 * S2
                a3, b3 = _e2_f(q + h / 2 * a2, w + h / 2 * b2, T, k, c, al, pend, t + h / 2, om, ua, S3)
                T[:] = S + h * S3
                a4, b4 = _e2_f(q + h * a3, w + h * b3, T, k, c, al, pend, t + h, om, ua, S4)
                q = q + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4); w = w + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
                if sens:
                    S += h / 6 * (S1 + 2 * S2 + 2 * S3 + S4)
            Y[b, j] = q
            for i in range(4):
                J[b, j, i] = S[0, i]
    return Y, J


def e2_rollout(z, kind, al):
    z = np.ascontiguousarray(np.atleast_2d(z), dtype=float)
    return e2_roll(z, float(al), kind != "duffing", e2.DT, e2.K, e2.SUB, e2.OM, e2.U_AMP, True)


def e2_margin_batch(q0, w0, k, c, kind, al):
    Z = np.ascontiguousarray(np.stack([q0, w0, k, c], 1), dtype=float)
    Y, _ = e2_roll(Z, float(al), kind != "duffing", e2.DT, e2.K, e2.SUB, e2.OM, e2.U_AMP, False)
    return ((e2.EPS - np.abs(Y - e2.R)) / e2.EPS).min(1)


# ------------------------------------------------------------------ E3 chain
@njit(cache=True, inline="always")
def _ch_f(q, v, Sq, Sv, k, c, al, t, ua, fu, sens, dq, dv, dSq, dSv, f, df):
    N = q.shape[0]; P = Sq.shape[1]
    for i in range(N):
        qm = q[i - 1] if i > 0 else 0.0
        vm = v[i - 1] if i > 0 else 0.0
        D = q[i] - qm; Dv = v[i] - vm
        f[i] = k[i] * D + al * D ** 3 + c[i] * Dv
        if sens:
            kk = k[i] + 3 * al * D * D
            for p in range(P):
                dD = Sq[i, p] - (Sq[i - 1, p] if i > 0 else 0.0)
                dDv = Sv[i, p] - (Sv[i - 1, p] if i > 0 else 0.0)
                df[i, p] = kk * dD + c[i] * dDv
            df[i, 2 * N + i] += D; df[i, 3 * N + i] += Dv
    for i in range(N):
        dq[i] = v[i]; dv[i] = -f[i] + (f[i + 1] if i < N - 1 else 0.0)
        if sens:
            for p in range(P):
                dSq[i, p] = Sv[i, p]; dSv[i, p] = -df[i, p] + (df[i + 1, p] if i < N - 1 else 0.0)
    dv[0] += ua * math.sin(2 * math.pi * fu * t)


@njit(parallel=True, cache=True)
def ch_roll(Z, N, al, DT, K, SUB, ua, fu, sens):
    B = Z.shape[0]; P = 4 * N; h = DT / SUB
    Y = np.zeros((B, K)); J = np.zeros((B, K, P if sens else 1))
    for b in prange(B):
        q = Z[b, :N].copy(); v = Z[b, N:2 * N].copy(); k = Z[b, 2 * N:3 * N].copy(); c = Z[b, 3 * N:].copy()
        Sq = np.zeros((N, P)); Sv = np.zeros((N, P))
        if sens:
            for i in range(N):
                Sq[i, i] = 1.0; Sv[i, N + i] = 1.0
        kq = np.empty((4, N)); kv = np.empty((4, N)); kS = np.empty((4, N, P)); kW = np.empty((4, N, P))
        f = np.empty(N); df = np.empty((N, P)); tq = np.empty(N); tv = np.empty(N)
        tS = np.zeros((N, P)); tW = np.zeros((N, P))
        for j in range(K):
            for s in range(SUB):
                t = j * DT + s * h
                _ch_f(q, v, Sq, Sv, k, c, al, t, ua, fu, sens, kq[0], kv[0], kS[0], kW[0], f, df)
                for r in range(1, 4):
                    fac = 0.5 if r < 3 else 1.0
                    tq[:] = q + fac * h * kq[r - 1]; tv[:] = v + fac * h * kv[r - 1]
                    if sens:
                        tS[:] = Sq + fac * h * kS[r - 1]; tW[:] = Sv + fac * h * kW[r - 1]
                    _ch_f(tq, tv, tS, tW, k, c, al, t + fac * h, ua, fu, sens, kq[r], kv[r], kS[r], kW[r], f, df)
                q += h / 6 * (kq[0] + 2 * kq[1] + 2 * kq[2] + kq[3])
                v += h / 6 * (kv[0] + 2 * kv[1] + 2 * kv[2] + kv[3])
                if sens:
                    Sq += h / 6 * (kS[0] + 2 * kS[1] + 2 * kS[2] + kS[3])
                    Sv += h / 6 * (kW[0] + 2 * kW[1] + 2 * kW[2] + kW[3])
            Y[b, j] = q[N - 1]
            if sens:
                for p in range(P):
                    J[b, j, p] = Sq[N - 1, p]
    return Y, J


def make_roll(N, al, sens=True):
    def roll(Z):
        Z = np.ascontiguousarray(np.atleast_2d(Z), dtype=float)
        Y, J = ch_roll(Z, N, float(al), e3.DT, e3.K, e3.SUB, e3.U_AMP, e3.F_U, sens)
        return Y, (J if sens else None)
    return roll


ORIG = {"e2_rollout": e2.rollout, "e2_margin": e2.margin_batch, "e3_make_roll": e3.make_roll}


def install():
    e2.rollout = e2_rollout; e2.margin_batch = e2_margin_batch; e3.make_roll = make_roll
