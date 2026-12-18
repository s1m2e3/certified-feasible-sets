"""E5: analytic wall curvature for a weakly nonlinear model (Duffing, case B: initial state free).

Model: q'' + c q' + k q + alpha q^3 = u(t), z = xi = (q0, w0), theta = (k, c) fixed.
Claim: Y_j = x(t_j) has  Hess_xi Y_j = -6 alpha int_0^{t_j} h(t_j - s) x0(s) phi(s) phi(s)^T ds + O(alpha^2),
with x0 the linear (alpha = 0) response, h the impulse response and phi = (phi1, phi2) the free responses to q0 and w0.
Part 1 verifies every analytic step with sympy. Part 2 checks the formula against finite-difference Hessians of exact
rollouts and checks that the error scales as alpha^2. Writes results/e5_perturb_curv.json.
"""
import json, pathlib
import numpy as np
import sympy as sp
import e2_nonlinear_witness as e2

HERE = pathlib.Path(__file__).parent
res = {"sympy": {}, "numeric": []}


def ok(name, cond):
    res["sympy"][name] = bool(cond); print(("PASS " if cond else "FAIL ") + name, flush=True)


# ------------------------------------------------------------------ part 1: sympy
def sympy_checks():
    t, s, a, c, k, U, w = sp.symbols("t s alpha c k U omega", positive=True)
    q0, w0 = sp.symbols("q0 w0", real=True)
    X0, X1, g, p = (sp.Function(n) for n in ("x0", "x1", "g", "p"))
    uu = U * sp.sin(w * t)
    ode = lambda x: sp.diff(x, t, 2) + c * sp.diff(x, t) + k * x + a * x**3 - uu

    # (S1) order-alpha equation: x = x0 + alpha x1 gives x1'' + c x1' + k x1 = -x0^3 once x0 solves the linear equation
    r = sp.expand(ode(X0(t) + a * X1(t)))
    lin0 = sp.diff(X0(t), t, 2) + c * sp.diff(X0(t), t) + k * X0(t) - uu
    ok("S1 alpha^0 coefficient is the linear equation for x0", sp.simplify(r.coeff(a, 0) - lin0) == 0)
    ok("S1 alpha^1 coefficient is x1'' + c x1' + k x1 + x0^3",
       sp.simplify(r.coeff(a, 1) - (sp.diff(X1(t), t, 2) + c * sp.diff(X1(t), t) + k * X1(t) + X0(t)**3)) == 0)

    # (S2) impulse response and free responses of the underdamped oscillator, wd = sqrt(k - c^2/4)
    wd = sp.sqrt(k - c**2 / 4)
    h = lambda tt: sp.exp(-c * tt / 2) * sp.sin(wd * tt) / wd
    phi1 = lambda tt: sp.exp(-c * tt / 2) * (sp.cos(wd * tt) + c / (2 * wd) * sp.sin(wd * tt))
    hom = lambda f: sp.simplify(sp.diff(f(t), t, 2) + c * sp.diff(f(t), t) + k * f(t))
    ok("S2 h solves the homogeneous equation", hom(h) == 0)
    ok("S2 h(0) = 0, h'(0) = 1", h(0) == 0 and sp.simplify(sp.diff(h(t), t).subs(t, 0) - 1) == 0)
    ok("S2 phi1 solves it with phi1(0) = 1, phi1'(0) = 0",
       hom(phi1) == 0 and sp.simplify(phi1(0) - 1) == 0 and sp.simplify(sp.diff(phi1(t), t).subs(t, 0)) == 0)
    ok("S2 phi2 = h is the free response to w0 (h(0) = 0, h'(0) = 1)", h(0) == 0 and sp.simplify(sp.diff(h(t), t).subs(t, 0)) == 1)
    # variation of constants for a generic forcing g: x1(t) = -int_0^t h(t - s) g(s) ds solves x1'' + c x1' + k x1 = -g, x1(0)=x1'(0)=0
    x1 = -sp.Integral(h(t - s) * g(s), (s, 0, t))
    resid = sp.diff(x1, t, 2) + c * sp.diff(x1, t) + k * x1 + g(t)
    ints = list(resid.atoms(sp.Integral))
    boundary = sp.simplify(resid.subs({I: 0 for I in ints}))
    inside = sp.simplify((resid - resid.subs({I: 0 for I in ints})).replace(sp.Integral, lambda f, lim: f))
    ok("S2 variation of constants: boundary terms cancel", boundary == 0)
    ok("S2 variation of constants: integrand cancels", inside == 0)
    ok("S2 x1(0) = 0 and x1'(0) = 0", x1.subs(t, 0).doit() == 0 and sp.simplify(sp.diff(x1, t).subs(t, 0).doit()) == 0)

    # (S3) x0 is affine in xi: x0(s) = phi1(s) q0 + phi2(s) w0 + p(s), so Hess_xi x0^3 = 6 x0 phi phi^T
    f1, f2 = sp.Function("phi1")(s), sp.Function("phi2")(s)
    x0s = f1 * q0 + f2 * w0 + p(s); ph = sp.Matrix([f1, f2])
    ok("S3 Hess_xi x0^3 = 6 x0 phi phi^T", sp.simplify(sp.hessian(x0s**3, (q0, w0)) - 6 * x0s * ph * ph.T) == sp.zeros(2, 2))

    # (S4) differentiating under the integral (fixed limits in xi): Hess_xi x1(t) = -6 int h(t-s) x0 phi phi^T ds
    hs = sp.Function("h")(t - s)
    X1i = -sp.Integral(hs * x0s**3, (s, 0, t))
    H1 = sp.Matrix(2, 2, lambda i, j: sp.diff(X1i, (q0, w0)[i], (q0, w0)[j]))
    H1f = sp.Matrix(2, 2, lambda i, j: -sp.Integral(6 * hs * x0s * ph[i] * ph[j], (s, 0, t)))
    ok("S4 Hess_xi x1 = -6 int h x0 phi phi^T ds",
       all(sp.simplify((H1[i, j] - H1f[i, j]).replace(sp.Integral, lambda f, lim: f)) == 0 for i in range(2) for j in range(2)))

    # (S5) wall c_j = eps - sigma (Y_j - r_j), Y_j = x0(t_j) + alpha x1(t_j) + O(alpha^2): Hess c_j = -sigma alpha Hess x1(t_j)
    sig, eps_, rj = sp.symbols("sigma epsilon r_j")
    Yj = x0s.subs(s, t) + a * sp.Function("x1")(q0, w0)
    cw = eps_ - sig * (Yj - rj)
    ok("S5 Hess c_j = -sigma alpha Hess x1(t_j)",
       sp.simplify(sp.hessian(cw, (q0, w0)) + sig * a * sp.hessian(sp.Function("x1")(q0, w0), (q0, w0))) == sp.zeros(2, 2))
    # tangent curvature: v^T Hess Y v = -6 alpha int h x0 (phi^T v)^2 ds
    v1, v2 = sp.symbols("v1 v2", real=True); vv = sp.Matrix([v1, v2])
    ok("S5 v^T (phi phi^T) v = (phi^T v)^2", sp.expand((vv.T * ph * ph.T * vv)[0] - (ph.T * vv)[0]**2) == 0)



# ------------------------------------------------------------------ part 2: numeric check against exact rollouts
TK, Ue, OMe = e2.TK, e2.U_AMP, e2.OM


def rk4(xi, kk, cc, al, ns=8001):
    """Fixed-step RK4 on [0, t_K] with ns grid points (step 2.5e-4, local error about (omega h)^5 ~ 1e-15);
    returns q on the grid. scipy solve_ivp dense output crashes in this env (DLL 0xc06d007f) once cvxpy is loaded."""
    S = np.linspace(0, TK[-1], ns); hh = S[1] - S[0]; y = np.array(xi, float); Q = np.empty(ns); Q[0] = y[0]
    f = lambda tt, y: np.array([y[1], Ue * np.sin(OMe * tt) - cc * y[1] - kk * y[0] - al * y[0]**3])
    for i in range(ns - 1):
        tt = S[i]; k1 = f(tt, y); k2 = f(tt + hh / 2, y + hh / 2 * k1); k3 = f(tt + hh / 2, y + hh / 2 * k2)
        k4 = f(tt + hh, y + hh * k3); y = y + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4); Q[i + 1] = y[0]
    return S, Q


IDX = np.rint(TK / (TK[-1] / 8000)).astype(int)


def exact_Y(xi, kk, cc, al):
    return rk4(xi, kk, cc, al)[1][IDX]


def fd_hess(xi, kk, cc, al, hh=1e-3):
    H = np.zeros((len(TK), 2, 2)); E = np.eye(2) * hh
    for i in range(2):
        for j in range(2):
            H[:, i, j] = (exact_Y(xi + E[i] + E[j], kk, cc, al) - exact_Y(xi + E[i] - E[j], kk, cc, al)
                          - exact_Y(xi - E[i] + E[j], kk, cc, al) + exact_Y(xi - E[i] - E[j], kk, cc, al)) / (4 * hh * hh)
    return H


def formula_H1(xi, kk, cc, ns=8001):
    """-6 int_0^{t_j} h(t_j - s) x0(s) phi phi^T ds by the trapezoid rule, x0 from an exact linear rollout."""
    S, x0 = rk4(xi, kk, cc, 0.0, ns)
    wdn = np.sqrt(kk - cc**2 / 4); hn = lambda tt: np.exp(-cc * tt / 2) * np.sin(wdn * tt) / wdn
    P = np.stack([np.exp(-cc * S / 2) * (np.cos(wdn * S) + cc / (2 * wdn) * np.sin(wdn * S)), hn(S)])
    H = np.zeros((len(TK), 2, 2))
    for j, tj in enumerate(TK):
        m = S <= tj + 1e-12; ker = hn(tj - S[m]) * x0[m]
        for a_ in range(2):
            for b_ in range(2):
                H[j, a_, b_] = -6 * np.trapezoid(ker * P[a_, m] * P[b_, m], S[m])
    return H


if __name__ == "__main__":
    import sys
    if "--numeric-only" not in sys.argv: sympy_checks()
    kk, cc = 15.628205128205128, 1.2602564102564104      # theta of the duffing alpha = 2 system, case B
    rng = np.random.default_rng(5); pts = e2.LO[:2] + (e2.HI[:2] - e2.LO[:2]) * rng.uniform(0, 1, (4, 2))
    print("numeric: alpha, max rel err ||H_exact - alpha H1|| / ||H_exact||, err/alpha^2, eigen-sign agreement", flush=True)
    for xi in pts:
        H1 = formula_H1(xi, kk, cc)
        for al in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
            He = fd_hess(xi, kk, cc, al); Hp = al * H1
            err = np.linalg.norm(He - Hp, axis=(1, 2)); nrm = np.linalg.norm(He, axis=(1, 2))
            ee, ep = np.linalg.eigvalsh(He), np.linalg.eigvalsh(Hp)
            big = np.abs(ee) > 0.1 * np.abs(ee).max()     # sign agreement where the eigenvalue is not near zero
            agree = float((np.sign(ee[big]) == np.sign(ep[big])).mean())
            rec = {"xi": xi.tolist(), "alpha": al, "rel_err": float(err.max() / nrm.max()),
                   "abs_err": float(err.max()), "err_over_alpha2": float(err.max() / al**2), "sign_agree": agree}
            res["numeric"].append(rec)
            print(f"xi=({xi[0]:+.2f},{xi[1]:+.2f}) a={al:<5} rel {rec['rel_err']:.3e} err/a^2 {rec['err_over_alpha2']:.3e} "
                  f"sign {agree:.2f}", flush=True)
    (HERE / "results" / "e5_perturb_curv.json").write_text(json.dumps(res, indent=1))
