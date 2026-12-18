"""E1: equality residual (current paper) against the tube margin (reframing), linear torsional pendulum.

Model: I q'' = u - c q' - k q, state (q, w), output q, exact zero-order-hold discretization.
Y(x0, theta) = O(theta) x0 + g(theta) is affine in x0, so
  residual  rho(theta) = || P_perp (r - g) || / ||r||          (x0 free, equality)
  margin    m(theta)   = max_{x0 in X0, t} t  s.t. |O x0 + g - r| <= eps (1 - t)   (LP)
Gradient of m from the LP multipliers (Danskin) is checked against finite differences of m.
Writes results/e1.json for the notebook page.
"""
import json, time, pathlib
import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog

OUT = pathlib.Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)

DT, K = 0.05, 40                      # 2 s horizon
F_REQ, U_AMP, A_REQ = 0.6, 1.0, 0.18  # input frequency (Hz), torque amplitude, required angle amplitude
EPS_REL = 0.15                        # tube half-width as a fraction of A_REQ
X0_BOX = np.array([0.5, 3.0])         # |q0| <= 0.5 rad, |w0| <= 3 rad/s
I_FIX = 1.0
tk = DT * np.arange(K + 1)
U = U_AMP * np.sin(2 * np.pi * F_REQ * tk[:-1])
R = A_REQ * np.sin(2 * np.pi * F_REQ * tk[1:] - np.pi / 3)   # required output y_1..y_K (stakeholder phase)
EPS = EPS_REL * A_REQ * np.ones(K)


def discretize(theta):
    I, k, c = theta
    Ac = np.array([[0.0, 1.0], [-k / I, -c / I]]); Bc = np.array([0.0, 1.0 / I])
    M = expm(np.block([[Ac, Bc[:, None]], [np.zeros((1, 3))]]) * DT)
    return M[:2, :2], M[:2, 2]


def rollout_affine(theta):
    """O (K x 2) and g (K,) with Y = O x0 + g."""
    A, B = discretize(theta)
    O = np.zeros((K, 2)); g = np.zeros(K)
    Phi = np.eye(2); xf = np.zeros(2)
    for j in range(K):
        Phi = A @ Phi; xf = A @ xf + B * U[j]
        O[j] = Phi[0]; g[j] = xf[0]
    return O, g


def residual(theta):
    O, g = rollout_affine(theta)
    b = R - g
    Q, _ = np.linalg.qr(O)
    return np.linalg.norm(b - Q @ (Q.T @ b)) / np.linalg.norm(R)


def margin(theta, return_all=False):
    O, g = rollout_affine(theta)
    # variables v = (q0, w0, t); minimize -t
    A_ub = np.vstack([np.hstack([O, EPS[:, None]]), np.hstack([-O, EPS[:, None]])])
    b_ub = np.concatenate([EPS - g + R, EPS + g - R])
    bounds = [(-X0_BOX[0], X0_BOX[0]), (-X0_BOX[1], X0_BOX[1]), (None, None)]
    res = linprog([0, 0, -1.0], A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    m = -res.fun
    if not return_all:
        return m
    mu = res.ineqlin.marginals            # <= 0, d(obj)/d(b_ub)
    return m, res.x[:2], mu[:K], mu[K:], O, g


def Y_at(x0, theta):
    O, g = rollout_affine(theta); return O @ x0 + g


def danskin_grad(theta):
    """dm/dtheta = sum_j (mu+_j - mu-_j) dY_j/dtheta at fixed x0* (one trajectory sensitivity)."""
    m, x0, mp, mn, _, _ = margin(theta, return_all=True)
    h = 1e-6; G = np.zeros(3)
    for i in range(3):   # dY/dtheta at fixed x0 (stands in for the forward sensitivity equations)
        e = np.zeros(3); e[i] = h
        dY = (Y_at(x0, theta + e) - Y_at(x0, theta - e)) / (2 * h)
        G[i] = (mp - mn) @ dY
    return m, G, x0


def fd_grad(theta, h=1e-5):
    return np.array([(margin(theta + h * e) - margin(theta - h * e)) / (2 * h) for e in np.eye(3)])


if __name__ == "__main__":
    ks = np.linspace(1.0, 30.0, 70); cs = np.linspace(0.05, 3.0, 60)
    RHO = np.zeros((len(cs), len(ks))); MAR = np.zeros_like(RHO)
    t0 = time.perf_counter()
    for a, c in enumerate(cs):
        for b, k in enumerate(ks):
            RHO[a, b] = residual((I_FIX, k, c))
    t_res = (time.perf_counter() - t0) / RHO.size
    t0 = time.perf_counter()
    for a, c in enumerate(cs):
        for b, k in enumerate(ks):
            MAR[a, b] = margin((I_FIX, k, c))
    t_mar = (time.perf_counter() - t0) / MAR.size

    # gradient check on designs spread over the grid, kept off exact kinks
    rng = np.random.default_rng(0)
    checks = []
    for _ in range(12):
        th = np.array([rng.uniform(0.6, 1.6), rng.uniform(3, 25), rng.uniform(0.1, 2.5)])
        m, gd, _ = danskin_grad(th); gf = fd_grad(th)
        checks.append({"theta": th.round(3).tolist(), "m": round(float(m), 4),
                       "danskin": gd.round(5).tolist(), "fd": gf.round(5).tolist(),
                       "rel_err": float(np.linalg.norm(gd - gf) / max(np.linalg.norm(gf), 1e-12))})

    # one feasible and one infeasible design: witness trajectory and binding samples
    i_best = np.unravel_index(np.argmax(MAR), MAR.shape)
    th_ok = (I_FIX, ks[i_best[1]], cs[i_best[0]])
    m_ok, x0_ok, mp, mn, O, g = margin(th_ok, return_all=True)
    th_bad = (I_FIX, 25.0, 2.5)
    m_bad, x0_bad, mpb, mnb, Ob, gb = margin(th_bad, return_all=True)
    bind_bad = np.nonzero(np.abs(mpb - mnb) > 1e-9)[0].tolist()

    frac_feas = float((MAR >= 0).mean())
    zero_res = float((RHO < 1e-6).mean())
    out = {
        "settings": {"dt": DT, "K": K, "f_req": F_REQ, "u_amp": U_AMP, "a_req": A_REQ, "eps_rel": EPS_REL,
                     "x0_box": X0_BOX.tolist(), "I": I_FIX},
        "k": ks.tolist(), "c": cs.tolist(), "residual": RHO.round(5).tolist(), "margin": MAR.round(5).tolist(),
        "time_residual_us": t_res * 1e6, "time_margin_us": t_mar * 1e6,
        "frac_feasible": frac_feas, "frac_zero_residual": zero_res,
        "min_residual": float(RHO.min()), "max_margin": float(MAR.max()),
        "grad_checks": checks,
        "t": tk[1:].tolist(), "r": R.tolist(), "eps": EPS.tolist(),
        "ok": {"theta": list(th_ok), "m": m_ok, "x0": x0_ok.tolist(), "y": (O @ x0_ok + g).tolist()},
        "bad": {"theta": list(th_bad), "m": m_bad, "x0": x0_bad.tolist(), "y": (Ob @ x0_bad + gb).tolist(),
                "binding": bind_bad},
    }
    (OUT / "e1.json").write_text(json.dumps(out))
    print(f"per design: residual {t_res*1e6:.0f} us, margin LP {t_mar*1e6:.0f} us")
    print(f"feasible fraction {frac_feas:.3f}; zero-residual fraction {zero_res:.3f}; min residual {RHO.min():.4f}; max margin {MAR.max():.3f}")
    print("gradient rel err (Danskin vs FD):", [round(c['rel_err'], 5) for c in checks])
    print("best design", np.round(th_ok, 3), "m", round(m_ok, 3), "| bad design m", round(m_bad, 3), "binding samples", bind_bad)
