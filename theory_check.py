"""Checks of theory_gain.py.

Symbolic (exact): t_b solves its equation, is positive, decreases in leak and L_bb, increases in s.
Monte Carlo (the approximations): x ~ N(m, Sigma) anisotropic, set S = point in span(U) x ball t_b in the complement.
Exact dist^2 = ||Pi_U y||^2 + (||Pi_P y|| - t_b)_+^2, y = x - c. Compare
  g_hat = Phi(M / s_M), M = delta^2 - E A - (sqrt(E B) - t_b)^2,
  s_M^2 = Var A + k^2 Var B + 2 k Cov(A, B), k = 1 - t_b / sqrt(E B)   (delta method, Gaussian moments)
with the Monte Carlo P(dist <= delta); and the continuation fresh mass P(covered by S', not by S) with the
integral formula. Here pi is Gaussian, so this tests concentration and the delta method, not the shape of F.
"""
import numpy as np
import sympy as sp
from scipy.stats import norm
from scipy.integrate import quad

# symbolic -----------------------------------------------------------------------------------------------------
s, ell, L = sp.symbols("s ell L_bb", positive=True)
tb = (-ell + sp.sqrt(ell ** 2 + 2 * L * s)) / L
ok = [sp.simplify(ell * tb + L * tb ** 2 / 2 - s) == 0,
      sp.simplify(tb * L * (ell + sp.sqrt(ell ** 2 + 2 * L * s)) - 2 * L * s) == 0,     # tb = 2s/(ell + sqrt(.)) > 0
      sp.simplify(sp.diff(tb, ell) + tb / sp.sqrt(ell ** 2 + 2 * L * s)) == 0,           # d tb/d ell = -tb/sqrt(.) < 0
      sp.simplify(sp.diff(tb, s) - 1 / sp.sqrt(ell ** 2 + 2 * L * s)) == 0]              # d tb/d s = 1/sqrt(.) > 0
dL = sp.simplify(sp.diff(tb, L) * L ** 2 * sp.sqrt(ell ** 2 + 2 * L * s))                  # sign of d tb/d L
ok.append(sp.simplify(dL - (ell * sp.sqrt(ell ** 2 + 2 * L * s) - ell ** 2 - L * s)) == 0)
# ell*sqrt(ell^2+2Ls) < ell^2 + Ls  <=>  ell^2(ell^2+2Ls) < (ell^2+Ls)^2  <=>  0 < L^2 s^2
ok.append(sp.expand((ell ** 2 + L * s) ** 2 - ell ** 2 * (ell ** 2 + 2 * L * s)) == L ** 2 * s ** 2)
print("symbolic checks:", ok)

# Monte Carlo ---------------------------------------------------------------------------------------------------
rng = np.random.default_rng(0)


def moments(m, Sig, c, PU, PP):
    mu = m - c
    EA = np.trace(PU @ Sig) + mu @ PU @ mu; EB = np.trace(PP @ Sig) + mu @ PP @ mu
    VA = 2 * np.trace(PU @ Sig @ PU @ Sig) + 4 * mu @ PU @ Sig @ PU @ mu
    VB = 2 * np.trace(PP @ Sig @ PP @ Sig) + 4 * mu @ PP @ Sig @ PP @ mu
    CAB = 2 * np.trace(PU @ Sig @ PP @ Sig) + 4 * mu @ PU @ Sig @ PP @ mu
    return EA, EB, VA, VB, CAB


def margin(EA, EB, VA, VB, CAB, t, dl):
    k = 1 - t / np.sqrt(EB)
    return dl ** 2 - EA - (np.sqrt(EB) - t) ** 2, np.sqrt(max(VA + k * k * VB + 2 * k * CAB, 1e-30))


def dist2(X, c, U, t):
    Y = X - c; a = Y @ U; A = (a * a).sum(1); B = np.linalg.norm(Y - a @ U.T, axis=1)
    return A + np.maximum(B - t, 0) ** 2



def q_moments(EA, EB, VA, VB, CAB, t, second):
    """Mean and variance of Q = dist^2 ~ A + (sqrt(B) - t)^2 (delta method; second = 2nd-order mean of sqrt(B))."""
    k = 1 - t / np.sqrt(EB)
    EsB = np.sqrt(EB) - (VB / (8 * EB ** 1.5) if second else 0)
    mu = EA + EB - 2 * t * EsB + t * t if second else EA + (np.sqrt(EB) - t) ** 2
    return mu, max(VA + k * k * VB + 2 * k * CAB, 1e-30)


def cdf_Q(q, mu, var, wh):
    """P(Q <= q): normal, or Wilson-Hilferty (Q ~ a chi2_nu matched on mean and variance, cube-root normal)."""
    if not wh: return norm.cdf((q - mu) / np.sqrt(var))
    nu = 2 * mu * mu / var; a = var / (2 * mu)
    z = (np.cbrt(np.maximum(q, 0) / (a * nu)) - (1 - 2 / (9 * nu))) / np.sqrt(2 / (9 * nu))
    return norm.cdf(z)


VARS = [("normal", False, False, False), ("WH+2nd", True, True, False), ("norm+cor+kQ", False, False, True), ("WH2+cor+kQ", True, True, True)]
print(f"{'n':>4} {'q':>4} {'g MC':>7} " + " ".join(f"{v[0]:>9}" for v in VARS) + " | fresh MC " + " ".join(f"{v[0]:>9}" for v in VARS))
err = {v[0]: [] for v in VARS}; ferr = {v[0]: [] for v in VARS}
for n in (8, 16, 32, 64, 128):
    d = max(2, n // 10)
    sd = np.exp(rng.uniform(np.log(0.01), np.log(0.5), n))
    Q, _ = np.linalg.qr(rng.standard_normal((n, n))); Sig = (Q * sd ** 2) @ Q.T
    m = np.full(n, 0.5); X = rng.multivariate_normal(m, Sig, 200000)
    U, _ = np.linalg.qr(rng.standard_normal((n, d))); PU = U @ U.T; PP = np.eye(n) - PU
    for trial in range(2):
        c = m + rng.uniform(0.2, 0.8) * (X[trial] - m); t = rng.uniform(0.1, 0.5) * np.sqrt(np.trace(PP @ Sig))
        D0 = dist2(X[2:], c, U, t)
        u = PP @ rng.standard_normal(n); u /= np.linalg.norm(u); h = 2 * t
        D1 = dist2(X[2:], c + h * u, U, t)
        mo = moments(m, Sig, c, PU, PP); EA, EB, VA, VB, CAB = mo; k = 1 - t / np.sqrt(EB)
        ru, su = u @ (m - c), np.sqrt(u @ Sig @ u); muW, sW = k * (h * h - 2 * h * ru), 2 * h * k * su   # W = Q' - Q
        mu0 = m - c                                          # Cov(u.y, A) = 2 mu PU Sig u, Cov(u.y, B) = 2 mu PP Sig u
        cWQ = -2 * h * k * (2 * mu0 @ PU @ Sig @ u + k * 2 * mu0 @ PP @ Sig @ u)
        for q in (0.1, 0.5, 0.9):
            dl2 = np.quantile(D0, q); gmc = np.mean(D0 <= dl2); fmc = np.mean((D1 <= dl2) & (D0 > dl2))
            gs, fs = [], []
            for name, wh, sec, cor in VARS:
                mu, var = q_moments(*mo, t, sec); rho = np.clip(cWQ / (sW * np.sqrt(var)), -0.99, 0.99); gs.append(cdf_Q(dl2, mu, var, wh))
                # fresh = P(Q > dl2, Q + W <= dl2) = int f_W(w) [F_Q(dl2 - w) - F_Q(dl2)] over w < 0
                if not cor:
                    f = lambda w: norm.pdf(w, muW, sW) * max(cdf_Q(dl2 - w, mu, var, wh) - cdf_Q(dl2, mu, var, wh), 0)
                    fs.append(quad(f, muW - 10 * sW, 0, limit=200)[0] if muW - 10 * sW < 0 else 0.0)
                else:   # W | Q normal with correlation rho; Q through its normal score z (WH or plain)
                    nu = 2 * mu * mu / var; a = var / (2 * mu); s9 = np.sqrt(2 / (9 * nu))
                    Qz = (lambda z: a * nu * np.maximum(1 - 2 / (9 * nu) + z * s9, 0) ** 3) if wh else (lambda z: mu + z * np.sqrt(var))
                    z0 = norm.ppf(cdf_Q(dl2, mu, var, wh))
                    kq = lambda z: 1 - t / (t + np.sqrt(np.maximum(Qz(z) - EA, 1e-12)))        # local k given Q
                    def f(z):
                        r = kq(z) / k; mw, sw = muW * r, sW * r
                        return norm.pdf(z) * norm.cdf((dl2 - Qz(z) - mw - rho * sw * z) / (sw * np.sqrt(1 - rho ** 2)))
                    fs.append(quad(f, z0, 9, limit=200)[0])
                err[name].append(abs(gs[-1] - gmc)); ferr[name].append((fs[-1], fmc))
            print(f"{n:4d} {q:4.1f} {gmc:7.3f} " + " ".join(f"{x:9.3f}" for x in gs) + f" | {fmc:8.4f} " + " ".join(f"{x:9.4f}" for x in fs), flush=True)
print("max |g error|:", {k: round(max(v), 3) for k, v in err.items()}, " mean:", {k: round(float(np.mean(v)), 3) for k, v in err.items()})
for k, v in ferr.items():
    a = np.array(v); big = a[:, 1] > 1e-3
    print(f"fresh {k}: factor (hat/MC) on cases with MC > 1e-3: median {np.median(a[big,0]/a[big,1]):.2f}, range {np.min(a[big,0]/a[big,1]):.2f}..{np.max(a[big,0]/a[big,1]):.2f} ({big.sum()} cases)")
