"""Symbolic derivations for the steering metric of the covering algorithm (Proposition steer in proofs_minnorm.tex).
Every line must print PASS. Run: python steering.py

Notation. nu: law of the minimum-norm witness Pi(x) of a uniform start x on Z. U: current union of certified regions,
covered = within delta of U. M = nu(not covered), the missing mass. A probe is a minimum-norm search from a fresh uniform
start, not certified: cost c_p, witness distributed as nu. Certification of a witness: cost c_c. s: expected new nu-mass
of a region certified at an uncovered witness; s0: the same for a covered witness (s0 <= s, typically near 0).
"""
import sympy as sp

ok = lambda name, cond: print(("PASS " if bool(cond) else "FAIL ") + name)

M, cp, cc, s, s0 = sp.symbols("M c_p c_c s s_0", positive=True)

# ---------------------------------------------------------------- (a) rejection on the witness against plain uniform starts
# Plain uniform start: always search and certify.            rate R_u = (M s + (1-M) s0) / (c_p + c_c)
# Rejection: search; certify only an uncovered witness.      rate R_r = M s / (c_p + M c_c)
R_u = (M * s + (1 - M) * s0) / (cp + cc)
R_r = M * s / (cp + M * cc)
diff = sp.factor(sp.together(R_r - R_u))
num, den = sp.fraction(diff)
ok("a  denominator of R_r - R_u is positive", sp.simplify(den - (cp + cc) * (cp + M * cc)) == 0)
# numerator is affine in s0; solve for the threshold below which rejection wins
s0_star = sp.solve(sp.Eq(num, 0), s0)[0]
ok("a  threshold s0* = s M c_c / (c_p + M c_c)", sp.simplify(s0_star - s * M * cc / (cp + M * cc)) == 0)
ok("a  numerator decreasing in s0 (rejection wins iff s0 < s0*)", sp.simplify(sp.diff(num, s0)) .is_negative
   or sp.simplify(-sp.diff(num, s0) - (1 - M) * (cp + M * cc)) == 0)
ok("a  s0 = 0: R_r - R_u = M s c_c (1-M) / ((c_p+c_c)(c_p+M c_c)) >= 0",
   sp.simplify(diff.subs(s0, 0) - M * s * cc * (1 - M) / ((cp + cc) * (cp + M * cc))) == 0)
gain_ratio = sp.simplify(R_r.subs(s0, 0) / R_u.subs(s0, 0))
ok("a  speed-up of rejection at s0=0 is (c_p+c_c)/(c_p+M c_c)", sp.simplify(gain_ratio - (cp + cc) / (cp + M * cc)) == 0)
ok("a  speed-up -> (c_p+c_c)/c_p as M -> 0", sp.limit(gain_ratio, M, 0) == (cp + cc) / cp)

# ---------------------------------------------------------------- (b) a stock of uncovered probes beats drawing new ones
# An uncovered probe already in hand is certified at cost c_c (its search is paid). A fresh probe is uncovered with
# probability M and then has the same law of gain (exchangeability), so best-of-stock >= mean-of-stock gain g_bar and
#   g_max / c_c >= g_bar / c_c >= M g_bar / (c_p + M c_c).
gbar, gmax = sp.symbols("gbar g_max", positive=True)
lhs, rhs = gbar / cc, M * gbar / (cp + M * cc)
ok("b  g_bar/c_c - M g_bar/(c_p+M c_c) = g_bar c_p / (c_c (c_p+M c_c)) > 0",
   sp.simplify(lhs - rhs - gbar * cp / (cc * (cp + M * cc))) == 0)

# ---------------------------------------------------------------- (c) approximate greedy per unit cost
# f* = value of the best policy of budget B*; f_k after k picks; pick k has cost c_k and expected gain
# Delta_k >= c_k (f* - f_k) / (alpha B*)   (adaptive submodularity + monotonicity, Golovin and Krause 2011, Lemma)
# => f* - f_{k+1} <= (1 - c_k/(alpha B*)) (f* - f_k) <= exp(-c_k/(alpha B*)) (f* - f_k).
x = sp.symbols("x", nonnegative=True)
h = sp.exp(-x) - (1 - x)
ok("c  1 - x <= exp(-x): h(0) = 0", h.subs(x, 0) == 0)
ok("c  1 - x <= exp(-x): h'(x) = 1 - exp(-x) >= 0", sp.simplify(sp.diff(h, x) - (1 - sp.exp(-x))) == 0
   and sp.solve(sp.Eq(1 - sp.exp(-x), 0), x) == [0])
fs, fk, ck, al, Bs = sp.symbols("f^* f_k c_k alpha B^*", positive=True)
fk1 = fk + ck * (fs - fk) / (al * Bs)
ok("c  one step: f* - f_{k+1} = (1 - c_k/(alpha B*)) (f* - f_k)",
   sp.simplify((fs - fk1) - (1 - ck / (al * Bs)) * (fs - fk)) == 0)
# product over steps with total cost B: prod exp(-c_k/(alpha B*)) = exp(-B/(alpha B*))
c1, c2, c3 = sp.symbols("c1 c2 c3", positive=True)
ok("c  telescoped product of exponentials is exp(-B/(alpha B*))",
   sp.simplify(sp.exp(-c1 / (al * Bs)) * sp.exp(-c2 / (al * Bs)) * sp.exp(-c3 / (al * Bs)) - sp.exp(-(c1 + c2 + c3) / (al * Bs))) == 0)

# alpha from an additive estimation error eps on every gain estimate (per unit cost, all costs >= c_min):
# true(pick) >= est(pick) - e >= est(best) - e >= true(best) - 2e, with e = eps / c_min; alpha = r*/(r* - 2e).
rs, e = sp.symbols("r^* e", positive=True)
alpha = rs / (rs - 2 * e)
ok("c  alpha = r*/(r* - 2e) satisfies r*/alpha = r* - 2e", sp.simplify(rs / alpha - (rs - 2 * e)) == 0)
ok("c  alpha -> 1 as e -> 0", sp.limit(alpha, e, 0) == 1)

# ---------------------------------------------------------------- (d) never far below the rejection rule (comparison)
# Unit of time: one unit of cost. Let the rejection rule gain s(1 - m) per unit at covered mass m (the share of new
# witnesses that are uncovered is 1 - m, each brings s, normalized per cost). The steered rule picks, at every state,
# an action whose expected gain per cost is at least that of the rejection rule at the same state minus e.
k = sp.symbols("k", integer=True, nonnegative=True)
m = sp.Function("m")
sv, ev = sp.symbols("s e", positive=True)
sol = sp.rsolve(m(k + 1) - (1 - sv) * m(k) - sv + ev, m(k), {m(0): 0})
closed = (1 - ev / sv) * (1 - (1 - sv) ** k)
ok("d  closed form m_k = (1 - e/s)(1 - (1-s)^k) for m_{k+1} = m_k + s(1-m_k) - e",
   sp.simplify(sol - closed) == 0)
ok("d  closed form at e=0 is the rejection rule 1 - (1-s)^k", sp.simplify(closed.subs(ev, 0) - (1 - (1 - sv) ** k)) == 0)
phi = lambda mm: mm + sv * (1 - mm) - ev
mm = sp.symbols("mm")
ok("d  map phi(m) = m + s(1-m) - e is nondecreasing for s <= 1 (phi' = 1 - s)", sp.simplify(sp.diff(phi(mm), mm) - (1 - sv)) == 0)
# induction: m'_{k+1} >= phi(m'_k) and m'_k >= m_k  =>  m'_{k+1} >= phi(m'_k) >= phi(m_k) = m_{k+1}
ok("d  ratio of the steered lower bound to the rejection curve is 1 - e/s",
   sp.simplify(closed / closed.subs(ev, 0) - (1 - ev / sv)) == 0)

# ---------------------------------------------------------------- (e) estimation from probes
# K probes iid nu; M_hat = share uncovered. E = M, Var = M(1-M)/K.
Kp = sp.symbols("K", positive=True, integer=True)
from sympy.stats import Binomial, E as Ex, variance
Ks = 7
Xb = Binomial("X", Ks, M)
ok("e  E[M_hat] = M (K = 7 instance)", sp.simplify(Ex(Xb) / Ks - M) == 0)
ok("e  Var[M_hat] = M(1-M)/K (K = 7 instance)", sp.simplify(variance(Xb) / Ks ** 2 - M * (1 - M) / Ks) == 0)
# Hoeffding + union bound over n_c candidates: 2 n_c exp(-2 K eps^2) = eta
nc, eta, eps = sp.symbols("n_c eta epsilon", positive=True)
eps_sol = [r for r in sp.solve(sp.Eq(2 * nc * sp.exp(-2 * Kp * eps ** 2), eta), eps) if r.is_positive is not False]
ok("e  eps_K = sqrt(ln(2 n_c/eta)/(2K))", any(sp.simplify(r - sp.sqrt(sp.log(2 * nc / eta) / (2 * Kp))) == 0 for r in eps_sol))
K_need = sp.solve(sp.Eq(eps, sp.sqrt(sp.log(2 * nc / eta) / (2 * Kp))), Kp)
ok("e  probes needed K = ln(2 n_c/eta)/(2 eps^2)", any(sp.simplify(r - sp.log(2 * nc / eta) / (2 * eps ** 2)) == 0 for r in K_need))
# Bernstein for a gain of size p: eps = sqrt(2 p L / K) + L/(3K), L = ln(2 n_c/eta); relative error eps/p
p, L = sp.symbols("p L", positive=True)
epsB = sp.sqrt(2 * p * L / Kp) + L / (3 * Kp)
ok("e  Bernstein relative error eps/p -> 0 as K -> oo", sp.limit(epsB / p, Kp, sp.oo) == 0)
num_ = {nc: 256, eta: sp.Rational(1, 20), Kp: 400}
print("   eps_K Hoeffding (n_c=256, eta=0.05, K=400) = %.3f" % float(sp.sqrt(sp.log(2 * nc / eta) / (2 * Kp)).subs(num_)))
print("   eps_K Bernstein at p=0.03                  = %.3f" % float(epsB.subs({**num_, L: sp.log(2 * 256 * 20), p: sp.Rational(3, 100)})))

# ---------------------------------------------------------------- (f) break-even of a guide in terms of the missing mass
# eq:breakeven with the global search as the rejection rule: q_S gbar_S = M s per probe. A guide G that is uncovered
# with probability q_G and brings gbar_G is worth a pick cost below c_S (q_G gbar_G - M s)/(M s).
qG, gG, cS = sp.symbols("q_G gbar_G c_S", positive=True)
cstar = cS * (qG * gG - M * s) / (M * s)
rate_G = qG * gG / (cS + cstar)
ok("f  at c_pick = c*, the guide's rate equals the rejection rate M s / c_S", sp.simplify(rate_G - M * s / cS) == 0)
ok("f  c* grows as M falls (d c*/dM < 0)", sp.simplify(sp.diff(cstar, M) + cS * qG * gG / (M ** 2 * s)) == 0)

# ---------------------------------------------------------------- (g) resolution-free objective: truncated mean distance
# f(U) = E_nu[D - min(d(z,U), D)]. Layer cake: E[min(d, D)] = int_0^D P(d > t) dt, so f(U) = int_0^D C_t(U) dt, the area
# under the coverage curve C_t = P(d <= t) over all resolutions t up to D.
t, lam, D = sp.symbols("t lambda D", positive=True)
dv = sp.symbols("d", positive=True)
lhs_e = sp.integrate(sp.Min(dv, D) * lam * sp.exp(-lam * dv), (dv, 0, sp.oo))
rhs_e = sp.integrate(sp.exp(-lam * t), (t, 0, D))
ok("g  layer cake, exponential law: E min(d,D) = int_0^D P(d>t) dt", sp.simplify(lhs_e - rhs_e) == 0)
Lu = sp.symbols("L", positive=True)                       # uniform law on [0, L], D < L
lhs_u = sp.integrate(sp.Piecewise((dv, dv < D), (D, True)) / Lu, (dv, 0, Lu))
rhs_u = sp.integrate(1 - t / Lu, (t, 0, D))
ok("g  layer cake, uniform law on [0,L], D<L", sp.simplify((lhs_u - rhs_u).subs(Lu, D + sp.Symbol("w", positive=True))) == 0)
# diminishing returns, pointwise: the drop h(a) = min(a,D) - min(a,c,D) from adding a region at distance c to a point
# at distance a from the union equals max(0, min(a,D) - c) and is nondecreasing in a; a larger union has smaller a.
a_, c_ = sp.symbols("a c", nonnegative=True)
hh = sp.Min(a_, D) - sp.Min(a_, c_, D)
alt = sp.Max(0, sp.Min(a_, D) - c_)
import itertools
grid = [sp.Rational(i, 4) for i in range(0, 13)]
ok("g  h(a) = max(0, min(a,D) - c) on a grid of (a, c, D)",
   all(hh.subs({a_: A, c_: Cc, D: Dd}) == alt.subs({a_: A, c_: Cc, D: Dd}) for A, Cc, Dd in itertools.product(grid, grid, grid[1:])))
ok("g  h nondecreasing in a on the grid (submodularity of facility location)",
   all(hh.subs({a_: A2, c_: Cc, D: Dd}) >= hh.subs({a_: A1, c_: Cc, D: Dd})
       for A1, A2, Cc, Dd in itertools.product(grid[::2], grid[::2], grid[::3], grid[1::3]) if A2 >= A1))
ok("g  h >= 0 (monotone)", all(hh.subs({a_: A, c_: Cc, D: Dd}) >= 0 for A, Cc, Dd in itertools.product(grid[::2], grid[::2], grid[1::2])))
