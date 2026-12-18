"""Gain per step in one currency: the probability mass of the feasible set within delta of the certified union.

pi = uniform on F (what hit-and-run samples). Score C_delta(U) = P_{x ~ pi}(dist(x, U) <= delta); delta = 0 gives the
volume share, which is about 0 for every set at high n. C_delta is a measure of the delta-inflated union, hence monotone
submodular, so cost-weighted greedy on expected gain per cost carries the adaptive submodular guarantee.

Set model (reduced certificate): pinned part a point (semi-axes about 0), free part a ball of radius tb in n - d
dimensions. In high n, ||Pi_U (x - c)||^2 and ||Pi_P (x - c)|| concentrate, so
  dist^2(x, S) ~ A + (sqrt(B) - tb)_+^2,  A = ||Pi_U(x - c)||^2,  B = ||Pi_P(x - c)||^2,
and the set's mass is g = Phi(M / sM) with margin M = delta^2 - a1 - (sqrt(b1) - tb)^2 (a1, b1 the means of A and B
under pi, sM the spread of the margin). The certificate controls tb; the choice of start controls a1 and b1.

Derived here (written to results/theory_gain.tex):
 1. tb in closed form from leak * t + Lbb t^2 / 2 = s, its limits and elasticities.
 2. g and its derivatives: value of a larger tb (certificate effort) and of a better centre (start choice).
 3. GP vs Sobol: break-even pick cost.
 4. Continuation vs global restart: fresh mass of a step h along a free direction, break-even.
 5. Certificate effort: marginal gain of more probes per rollout.
"""
import pathlib
import sympy as sp

HERE = pathlib.Path(__file__).parent
out = []


def show(name, expr):
    out.append(f"% {name}\n\\begin{{equation}}\n{sp.latex(expr)}\n\\end{{equation}}\n")
    print(f"{name}:\n  {expr}\n")


# 1. free radius --------------------------------------------------------------------------------------------------
s, ell, L, t = sp.symbols("s ell L_bb t", positive=True)
roots = sp.solve(sp.Eq(ell * t + L * t ** 2 / 2, s), t)
tb = [r for r in roots if r.subs({s: 1, ell: 1, L: 1}).is_positive][0]
show("t_b", sp.Eq(sp.Symbol("t_b"), tb))
show("t_b as L_bb -> 0 (leak limited)", sp.limit(tb, L, 0))
show("t_b as leak -> 0 (curvature limited)", sp.simplify(tb.subs(ell, 0)))
el_L = sp.simplify(sp.diff(tb, L) * L / tb)
el_l = sp.simplify(sp.diff(tb, ell) * ell / tb)
show("elasticity d log t_b / d log L_bb", el_L)
show("elasticity d log t_b / d log leak", el_l)
show("elasticities in s, leak, L_bb sum to 0 (scale invariance)", sp.simplify(el_L + el_l + sp.diff(tb, s) * s / tb))

# 2. mass of one set under pi ------------------------------------------------------------------------------------
x = sp.symbols("x", real=True)
Phi = lambda z: (1 + sp.erf(z / sp.sqrt(2))) / 2
phi = lambda z: sp.exp(-z ** 2 / 2) / sp.sqrt(2 * sp.pi)
dl, a1, b1, sM, T = sp.symbols("delta a_1 b_1 s_M t_b", positive=True)
M = dl ** 2 - a1 - (sp.sqrt(b1) - T) ** 2
g = Phi(M / sM)
show("set mass g, normal form", sp.Eq(sp.Symbol("g"), g))
show("value of radius dg/dt_b", sp.simplify(sp.diff(g, T)))
show("value of centre dg/da_1", sp.simplify(sp.diff(g, a1)))
show("value of centre dg/db_1", sp.simplify(sp.diff(g, b1)))
show("volume limit (delta = 0, t_b << sqrt(b_1)): margin", sp.expand(M.subs(dl, 0)))
# Q = dist^2 ~ A + (sqrt(B) - t_b)^2 with Gaussian moments of A, B (a_1 = E A, b_1 = E B, V_A, V_B, C_AB); delta method
VA, VB, CAB = sp.symbols("V_A V_B C_AB", positive=True)
k = 1 - T / sp.sqrt(b1)
muQ = a1 + b1 - 2 * T * (sp.sqrt(b1) - VB / (8 * b1 ** sp.Rational(3, 2))) + T ** 2     # second-order E sqrt(B)
varQ = VA + k ** 2 * VB + 2 * k * CAB
show("s_M^2 = Var Q", sp.Eq(sM ** 2, varQ))
show("E Q (second order)", sp.Eq(sp.Symbol("mu_Q"), muQ))
# Wilson-Hilferty: Q ~ a chi2_nu matched on mean and variance; checked by Monte Carlo (theory_check.py):
# mean |error| 0.008, max 0.032 over n = 8..128 (plain normal: 0.047, 0.113)
nu, aa = sp.symbols("nu a", positive=True)
gWH = Phi(((dl ** 2 / (aa * nu)) ** sp.Rational(1, 3) - (1 - sp.Rational(2, 9) / nu)) / sp.sqrt(sp.Rational(2, 9) / nu))
show("nu, a", [sp.Eq(nu, 2 * sp.Symbol("mu_Q") ** 2 / sM ** 2), sp.Eq(aa, sM ** 2 / (2 * sp.Symbol("mu_Q")))])
show("set mass g, Wilson-Hilferty form (used)", sp.Eq(sp.Symbol("g"), gWH))
gfull = gWH.subs({nu: 2 * muQ ** 2 / varQ, aa: varQ / (2 * muQ)})
dgdt = sp.diff(gfull, T)
vals = {a1: 0.3, b1: 1.2, VA: 0.02, VB: 0.1, CAB: 0.0, T: 0.4, dl: 1.0}
show("check: dg/dt_b > 0 at a typical point", sp.N(dgdt.subs(vals)))

# 3. GP vs Sobol --------------------------------------------------------------------------------------------------
qG, qS, gG, gS, cS, cpick = sp.symbols("q_G q_S gbar_G gbar_S c_S c_pick", positive=True)
be = sp.solve(sp.Eq(qG * gG / (cS + cpick), qS * gS / cS), cpick)[0]
show("GP worth its pick cost iff c_pick <", sp.Eq(sp.Symbol("c_pick^*"), sp.factor(be)))

# 4. continuation vs restart --------------------------------------------------------------------------------------
# step h along free unit u: B' = B + h^2 - 2 h u.(x - c). Margin change W = M' - M ~ N(muW, sW^2), about independent
# of M in high n (one direction of many). Fresh mass = P(M <= 0 < M + W).
h, mM, muW, sW, w = sp.symbols("h mu_M mu_W sigma_W w", real=True)
k = 1 - T / sp.sqrt(b1)                                  # d margin / d B at the mean, times -1
muW_e = -k * (h ** 2 - 2 * h * sp.Symbol("r_u"))          # r_u = u.(m - c): drift toward F's mean along u
sW_e = 2 * h * k * sp.Symbol("sigma_u")                   # sigma_u^2 = u^T Sigma_F u
show("mu_W", sp.Eq(muW, muW_e))
show("sigma_W", sp.Eq(sW, sW_e))
fresh = sp.Integral(phi((w - muW) / sW) / sW * (Phi(-mM / sM) - Phi((-w - mM) / sM)), (w, 0, sp.oo))
show("fresh mass of a continuation step", sp.Eq(sp.Symbol("f_cont"), fresh))
hs = sp.symbols("h_*", positive=True)
show("drift optimal step (max mu_W)", sp.Eq(hs, sp.solve(sp.diff(muW_e, h), h)[0]))
cc, cg, fc, qg_ = sp.symbols("c_cont c_glob f_cont qg", positive=True)
show("continuation preferred iff", sp.Gt(fc / cc, qg_ / cg))

# 5. certificate effort ------------------------------------------------------------------------------------------
p, n, d, kap = sp.symbols("p n d kappa", positive=True)
Lhat = L * (1 + kap / sp.sqrt(p))                         # Frobenius estimate overshoot, shrinking like 1/sqrt(p)
tbp = tb.subs(L, Lhat)
cost_p = 2 * (d + p) * (1 + n)
marg = sp.simplify(sp.diff(tbp, p) / sp.diff(cost_p, p))
show("d t_b per rollout from one more probe", marg)
show("marginal mass per rollout from probes", sp.Symbol("dg/dt_b") * marg)

(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "theory_gain.tex").write_text("\n".join(out), encoding="utf-8")
print("wrote results/theory_gain.tex")
