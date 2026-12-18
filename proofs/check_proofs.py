"""Symbolic checks of the algebraic steps in proofs_minnorm.tex. Each check reduces a step to a polynomial identity,
a closed-form solve, or a sign condition on a small generic instance (2 or 3 dimensions), so sympy never has to
simplify anything large. Run: python check_proofs.py  (every line must print PASS).
"""
import sympy as sp

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name)

# ------------------------------------------------------------------ Theorem 1: min-norm step against margin ascent
# Two binding samples with signed gradients g1, g2 (rows of J times -sign(e_j)), linearized slacks s_j + g_j.d.
a1, a2, b1, b2, D, c = sp.symbols("a1 a2 b1 b2 Delta c", real=True)
g1, g2 = sp.Matrix([a1, a2]), sp.Matrix([b1, b2])
n1 = sp.sqrt(a1**2 + a2**2)

# (1a) hard-min ascent from a tie: step D g1/|g1| changes slack 2 by D g1.g2/|g1|  (negative when g1.g2 < 0)
d = D * g1 / n1
ok("1a hard-min step changes slack 1 by +D|g1|", sp.simplify((g1.T * d)[0] - D * n1) == 0)
ok("1a hard-min step changes slack 2 by D g1.g2/|g1|", sp.simplify((g2.T * d)[0] - D * (g1.T * g2)[0] / n1) == 0)

# (1b) soft-min ascent from a tie: equal weights, direction g1 + g2; slack 1 changes by D(|g1|^2 + g1.g2)/|.|.
# Instance family g1 = (1, 0), g2 = c (cos t, sin t): slack 1 decreases iff 1 + c cos t < 0.
t = sp.symbols("t", real=True)
G1, G2 = sp.Matrix([1, 0]), c * sp.Matrix([sp.cos(t), sp.sin(t)])
ch1 = sp.expand((G1.T * (G1 + G2))[0])
ok("1b soft-min change of slack 1 is 1 + c cos t", sp.simplify(ch1 - (1 + c * sp.cos(t))) == 0)
inst = {c: 3, t: 2 * sp.pi / 3}           # obtuse and unequal norms: 1 + 3(-1/2) = -1/2 < 0
ok("1b explicit stall instance (c=3, t=2pi/3)", ch1.subs(inst) < 0 and (G1.T * G2)[0].subs(inst) < 0)
# a strict common ascent direction exists for the same instance (Gordan: 0 not in conv{g1, g2})
dd = sp.Matrix([sp.Symbol("x"), sp.Symbol("y")])
sol = {dd[0]: sp.Rational(1, 10), dd[1]: 1}
ok("1b common ascent direction exists for the stall instance",
   (G1.T * dd)[0].subs(sol).subs(inst) > 0 and (G2.T * dd)[0].subs(sol).subs(inst) > 0)

r1, r2 = sp.symbols("r1 r2", positive=True)
# (1d) row-scaling invariance: scaling sample 2 (gradient and requirement) by c>0 leaves the QP feasible set unchanged
# but rotates the soft-min direction. Feasible set: g2.d >= r2  <=>  (c g2).d >= c r2.
cp_ = sp.symbols("cp", positive=True)
ok("1d QP constraint invariant under row scaling", sp.simplify(((cp_ * g2).T * dd)[0] - cp_ * r2 - cp_ * ((g2.T * dd)[0] - r2)) == 0)
dir_soft = G1 + cp_ * G2.subs(c, 1)
ok("1d soft-min direction depends on the row scale", sp.simplify(dir_soft.subs(cp_, 1) - dir_soft.subs(cp_, 2)) != sp.zeros(2, 1))

# (1f) beyond first order, under Assumption 1 (|s_j(z+u) - s_j(z) - g_j.u| <= L_j |u|^2 / 2):
# a unit direction u with g_i.u = a < 0 at a tied slack s_i = m lowers the margin for every step length D in (0, -2a/L_i),
# because s_i(z + D u) <= m + a D + L_i D^2 / 2 and the right side is below m exactly on that interval.
aa, Li, mm = sp.symbols("a L_i m", real=True)
up = mm + aa * D + Li * D**2 / 2 - mm
ok("1(f) nonlinear: upper Taylor bound minus m factors as D (a + L D / 2)", sp.simplify(up - D * (aa + Li * D / 2)) == 0)
ok("1(f) nonlinear: its roots are D = 0 and D = -2a/L", set(sp.solve(sp.Eq(up, 0), D)) == {0, -2 * aa / Li})
ok("1(f) nonlinear: negative at the midpoint D = -a/L when a < 0, L > 0",
   sp.simplify(up.subs(D, -aa / Li)) == sp.simplify(-aa**2 / (2 * Li)) and (-aa**2 / (2 * Li)).subs({aa: -1, Li: 2}) < 0)
# correction: feasible unrelaxed program gives s_j + g_j.d >= tau_j, so s_j(z+d) >= tau_j - L_j |d|^2/2 > m
# whenever L_max |d|^2 / 2 < tau_min - m.
tj, Lj, nd = sp.symbols("tau_j L_j nd", real=True)
ok("1(f) nonlinear: correction: tau_j - L_j nd^2/2 - m > 0 is equivalent to L_j nd^2/2 < tau_j - m",
   sp.simplify((tj - Lj * nd**2 / 2 - mm) - ((tj - mm) - Lj * nd**2 / 2)) == 0)
# numerical test: random quadratic slacks with Hessian norm exactly L, a tie at z = 0, gradients at an obtuse angle
import numpy as _np
_rng = _np.random.default_rng(0); _bad = 0
for _ in range(2000):
    n_ = 4; L_ = _rng.uniform(0.5, 5.0, 2); m0 = -_rng.uniform(0.1, 1.0)
    H = []
    for Lk in L_:
        Q, _r = _np.linalg.qr(_rng.normal(size=(n_, n_))); ev = _rng.uniform(-1, 1, n_); ev[0] = _np.sign(ev[0] or 1); H.append(Q @ _np.diag(Lk * ev / abs(ev).max()) @ Q.T)
    ga = _rng.normal(size=n_); gb = -0.5 * ga + _rng.normal(size=n_) * 0.3
    if ga @ gb >= 0: continue
    sl = lambda k, x: m0 + (ga, gb)[k] @ x + 0.5 * x @ H[k] @ x
    u = ga / _np.linalg.norm(ga); a_ = gb @ u
    for D_ in _np.linspace(1e-6, -2 * a_ / L_[1], 50)[:-1]:
        if min(sl(0, D_ * u), sl(1, D_ * u)) >= m0: _bad += 1
    tau_ = 0.05; Gm = _np.stack([ga, gb]); rho = tau_ - _np.array([m0, m0])
    dstar = Gm.T @ _np.linalg.solve(Gm @ Gm.T, rho)
    if 0.5 * L_.max() * dstar @ dstar < tau_ - m0 and min(sl(0, dstar), sl(1, dstar)) <= m0: _bad += 1
ok("1(f) nonlinear: numerical: hard-min steps in (0, -2a/L) lower the margin; small corrections raise it (2000 instances)", _bad == 0)

# ------------------------------------------------------------------ Theorem 2: certified ellipsoid

s_, x0, x1, x2, x3, x4 = sp.symbols("s x0 x1 x2 x3 x4", real=True)
# (2c) ball radius: largest rho with G rho + L rho^2/2 <= s; limit L -> 0 is s/G; rho increases with s, decreases with L
G_, L_, S_ = sp.symbols("G L s", positive=True); rho = sp.symbols("rho", positive=True)
root = [q for q in sp.solve(sp.Eq(G_ * rho + L_ * rho**2 / 2, S_), rho) if q.subs({G_: 1, L_: 1, S_: 1}) > 0][0]
ok("2c radius rho = (-G + sqrt(G^2 + 2 L s))/L", sp.simplify(root - (-G_ + sp.sqrt(G_**2 + 2 * L_ * S_)) / L_) == 0)
ok("2c limit L->0 gives s/G", sp.limit(root, L_, 0) == S_ / G_)
ok("2c d rho/ds > 0", sp.simplify(sp.diff(root, S_) - 1 / sp.sqrt(G_**2 + 2 * L_ * S_)) == 0)
# (2d) extents along a pinned direction (|g.v| = G) and a null direction (g.v = 0) with directional curvature k:
#      pinned: G a + k a^2/2 = s; null: k b^2/2 = s.  Ratio b/a >= G sqrt(2/(k s)) (and -> infinity as k -> 0).
k_ = sp.symbols("k", positive=True)
a_ = (-G_ + sp.sqrt(G_**2 + 2 * k_ * S_)) / k_; b_ = sp.sqrt(2 * S_ / k_)
ratio = sp.simplify(b_ / a_)
ok("2d null/pinned ratio = (G + sqrt(G^2 + 2ks)) / sqrt(2ks)",
   sp.simplify(ratio - (G_ + sp.sqrt(G_**2 + 2 * k_ * S_)) / sp.sqrt(2 * k_ * S_)) == 0)
ok("2d ratio -> infinity as curvature -> 0", sp.limit(ratio, k_, 0) == sp.oo)
# (2e) directional curvature bound: |d^T H d| <= d^T M d with M PSD gives for d = A u: <= lambda_max(A M A); for the
#      isotropic bound M = L I this is L |A|^2 = L t^2 (A <= t I). Check u^T A (L I) A u <= L t^2 |u|^2 on the eigenbasis.
l1, l2, t_ = sp.symbols("l1 l2 t", positive=True)
Ad = sp.diag(l1, l2); uu = sp.Matrix(sp.symbols("w0:2", real=True))
gap = sp.expand(L_ * t_**2 * (uu.T * uu)[0] - L_ * (uu.T * Ad * Ad * uu)[0])
ok("2e L t^2 |u|^2 - u^T A L A u = L sum (t^2 - l_i^2) u_i^2", sp.expand(gap - L_ * ((t_**2 - l1**2) * uu[0]**2 + (t_**2 - l2**2) * uu[1]**2)) == 0)

# ------------------------------------------------------------------ Theorem 3: number of certified cells
# (3a) separation: z_i not in z_k + E with E symmetric convex  =>  (z_i + E/2) and (z_k + E/2) disjoint.
#      If x = z_i + p/2 = z_k + q/2 with p, q in E, then z_i - z_k = (q - p)/2 = (q + (-p))/2 in E. Check the algebra.
zi, zk, p_, q_ = sp.symbols("zi zk p q", real=True)
ok("3a z_i - z_k = (q + (-p))/2 when the half-cells meet", sp.simplify((zi - zk).subs(zi, zk + q_ / 2 - p_ / 2) - (q_ + (-p_)) / 2) == 0)
# (3b) coupon collector: uniform starts hitting M equally likely cells need M H_M expected draws; H_M ~ ln M.
M, j = sp.symbols("M j", positive=True, integer=True)
# stage j (j cells already hit) waits a geometric number of draws with success prob (M-j)/M, mean M/(M-j);
# reindex k = M - j: sum_{j=0}^{M-1} M/(M-j) = M sum_{k=1}^{M} 1/k. Checked exactly for M = 1..40.
# geometric mean: sum_w w q (1-q)^(w-1) = q d/dx [1/(1-x)] at x = 1-q = 1/q  (with q = (M-j)/M gives M/(M-j))
qq, xx = sp.symbols("q x", positive=True)
ok("3b geometric stage mean is 1/q", sp.simplify(qq * sp.diff(1 / (1 - xx), xx).subs(xx, 1 - qq) - 1 / qq) == 0)
ok("3b E[draws] = M * H_M (M = 1..40)", all(sum(sp.Rational(m, m - jj) for jj in range(m)) == m * sp.harmonic(m) for m in range(1, 41)))
ok("3b M H_M / M -> infinity (log factor)", sp.limit(sp.harmonic(M), M, sp.oo) == sp.oo)
# (3c) GP waste bound: sum_t sigma_{t-1}(x_t)^2 <= C1 gamma_T  =>  #{t : 2 sqrt(beta) sigma >= Delta} <= 4 beta C1 gamma_T / Delta^2
beta, C1, gam, Dl, Nw = sp.symbols("beta C1 gamma Delta N_w", positive=True)
bound = sp.solve(sp.Eq(Nw * (Dl / (2 * sp.sqrt(beta)))**2, C1 * gam), Nw)[0]
ok("3c wasted starts <= 4 beta C1 gamma_T / Delta^2", sp.simplify(bound - 4 * beta * C1 * gam / Dl**2) == 0)

# (2f) joint ellipsoid with r pinned and n - r null directions, isotropic curvature k, A = a P + b (I - P), b >= a:
#      constraint a G + k b^2 / 2 <= s. Put a = lam s / G, b^2 = 2 (1 - lam) s / k; max a^r b^(n-r) at lam = 2r/(n+r).
lm, nn, rr = sp.symbols("lam n r", positive=True)
logv = rr * sp.log(lm) + (nn - rr) / 2 * sp.log(1 - lm)
ok("2f optimal split lam* = 2r/(n+r)", sp.simplify(sp.solve(sp.diff(logv, lm), lm)[0] - 2 * rr / (nn + rr)) == 0)
ok("2f second derivative negative (maximum)", sp.simplify(sp.diff(logv, lm, 2).subs(lm, 2 * rr / (nn + rr))).subs({rr: 1, nn: 5}) < 0)
# volume ratio against the ball rho: log[(a/rho)^r (b/rho)^(n-r)] -> infinity as k -> 0 when n > r
a_s = 2 * rr / (nn + rr) * S_ / G_; b_s = sp.sqrt(2 * (nn - rr) / (nn + rr) * S_ / k_)
rho_k = (-G_ + sp.sqrt(G_**2 + 2 * k_ * S_)) / k_
lr = (rr * sp.log(a_s / rho_k) + (nn - rr) * sp.log(b_s / rho_k)).subs({rr: 1, nn: 3, G_: 1, S_: 1})
ok("2f ellipsoid/ball volume ratio -> infinity as k -> 0 (n=3, r=1)", sp.limit(lr, k_, 0, "+") == sp.oo)
# (1e) one-step certificate: s_j(z+d) >= s_j + g_j.d - L|d|^2/2 >= tau - L|d|^2/2 and |d*|^2 = r^T (GG^T)^-1 r <= |r|^2/sigma^2
#      2x2 check: r^T (GG^T)^-1 r <= |r|^2 / lambda_min(GG^T) on the eigenbasis (diagonal case)
m1, m2 = sp.symbols("mu1 mu2", positive=True)
gapq = sp.expand((r1**2 + r2**2) / m1 - (r1**2 / m1 + r2**2 / m2))     # mu1 = lambda_min <= mu2
ok("1e r^T (GG^T)^-1 r <= |r|^2/lambda_min", sp.simplify(gapq - r2**2 * (m2 - m1) / (m1 * m2)) == 0)

# ------------------------------------------------------------------ Edge witnesses (section 4)
# Walls c_i = eps - sigma (Y_j - r_j) >= 0, gradient a_i, curvature L_i. At an edge point c_i(z) = 0.
# (4a) tangent balls: a.d - L|d|^2/2 >= 0  <=>  |d - a/L|^2 <= |a|^2/L^2   (complete the square; n = 3)
aa = sp.Matrix(sp.symbols("a0:3", real=True)); dv = sp.Matrix(sp.symbols("d0:3", real=True)); Lp = sp.symbols("Lw", positive=True)
lhs4 = (aa.T * dv)[0] - Lp / 2 * (dv.T * dv)[0]
rhs4 = (Lp / 2) * ((aa.T * aa)[0] / Lp**2 - ((dv - aa / Lp).T * (dv - aa / Lp))[0])
ok("4a a.d - L|d|^2/2 = (L/2)(|a|^2/L^2 - |d - a/L|^2)  (inner tangent ball)", sp.expand(lhs4 - rhs4) == 0)
lhs4m = (aa.T * dv)[0] + Lp / 2 * (dv.T * dv)[0]
rhs4m = (Lp / 2) * (((dv + aa / Lp).T * (dv + aa / Lp))[0] - (aa.T * aa)[0] / Lp**2)
ok("4a a.d + L|d|^2/2 = (L/2)(|d + a/L|^2 - |a|^2/L^2)  (outer tangent ball)", sp.expand(lhs4m - rhs4m) == 0)
# (4b) directional reach from the edge: alpha a.v - L alpha^2/2 >= 0 for alpha <= 2 a.v / L
al_, av = sp.symbols("alpha av", positive=True)
ok("4b first-order reach 2 a.v / L", set(sp.solve(sp.Eq(al_ * av - Lp * al_**2 / 2, 0), al_)) == {2 * av / Lp})
# (4c) tangent directions (a.v = 0): third-order Taylor, remainder weight int_0^1 (1-s)^2/2 ds = 1/6;
#      h alpha^2/2 - L3 alpha^3/6 >= 0 for alpha <= 3h/L3
ok("4c third-order remainder weight 1/6", sp.integrate((1 - s_)**2 / 2, (s_, 0, 1)) == sp.Rational(1, 6))
hh, L3 = sp.symbols("h L3", positive=True)
ok("4c second-order reach 3h/L3", set(sp.solve(sp.Eq(hh * al_**2 / 2 - L3 * al_**3 / 6, 0), al_)) == {3 * hh / L3})
f3 = x0 + x1 * s_ + x2 * s_**2 + x3 * s_**3 + x4 * s_**4
rem3 = sp.integrate((1 - s_)**2 / 2 * sp.diff(f3, s_, 3), (s_, 0, 1))
ok("4c integral remainder identity to third order", sp.expand(f3.subs(s_, 1) - f3.subs(s_, 0) - sp.diff(f3, s_).subs(s_, 0)
                                                          - sp.diff(f3, s_, 2).subs(s_, 0) / 2 - rem3) == 0)
# (4d) centering: slack along v at least alpha phi - L alpha^2/2, best alpha = phi/L, slack phi^2/(2L)
ph = sp.symbols("phi", positive=True); sl = al_ * ph - Lp * al_**2 / 2
ast = sp.solve(sp.diff(sl, al_), al_)[0]
ok("4d best centering distance phi/L and slack phi^2/(2L)", ast == ph / Lp and sp.simplify(sl.subs(al_, ast) - ph**2 / (2 * Lp)) == 0)
# (4e) most interior direction: max_{|v|=1} min_i a_i.v = |p|, p = min-norm point of conv{a_i}. Instance = soft-min stall pair.
A1, A2 = sp.Matrix([1, 0]), 3 * sp.Matrix([sp.cos(2 * sp.pi / 3), sp.sin(2 * sp.pi / 3)])
mu = sp.symbols("mu", real=True); pm = mu * A1 + (1 - mu) * A2
mus = sp.solve(sp.diff((pm.T * pm)[0], mu), mu)[0]; P = sp.simplify(pm.subs(mu, mus)); gam = sp.sqrt((P.T * P)[0])
vstar = P / gam
ok("4e min-norm point is interior (0 < mu* < 1)", 0 < mus < 1)
ok("4e at v* = p/|p| both walls rise at rate |p| (equalised)", sp.simplify((A1.T * vstar)[0] - gam) == 0 and sp.simplify((A2.T * vstar)[0] - gam) == 0)
th_ = sp.symbols("th", real=True); vth = sp.Matrix([sp.cos(th_), sp.sin(th_)])
th_soft = sp.atan2(*(lambda w: (w[1], w[0]))(A1 + A2))
ok("4e soft-min direction rises slower than v* (min rate < gamma)", sp.N(min((A1.T * vth)[0].subs(th_, th_soft), (A2.T * vth)[0].subs(th_, th_soft))) < sp.N(gam))

# ------------------------------------------------------------------ Convex case (section 5)
# (5a) local convexity test at a boundary point: {c >= 0} is locally convex iff v^T Hess(c) v <= 0 on the tangent space.
#      Convex example c = 1 - |z|^2 (disk): tangent curvature -2 < 0. Nonconvex example c = |z|^2 - 1 (outside of disk): +2 > 0.
zz = sp.Matrix(sp.symbols("z0:2", real=True))
for name, cc, sign in (("disk (convex)", 1 - (zz.T * zz)[0], -1), ("outside of disk (nonconvex)", (zz.T * zz)[0] - 1, 1)):
    zb = {zz[0]: 1, zz[1]: 0}; a_ = sp.Matrix([sp.diff(cc, w) for w in zz]).subs(zb); tv = sp.Matrix([0, 1])  # tangent at (1, 0)
    hcur = (tv.T * sp.hessian(cc, zz).subs(zb) * tv)[0]
    ok(f"5a {name}: tangent orthogonal to gradient and curvature sign {sign:+d}", (a_.T * tv)[0] == 0 and sp.sign(hcur) == sign)
# (5b) concave walls give a convex set: c(l x + (1-l) y) >= l c(x) + (1-l) c(y) >= 0 (Jensen). Check the disk wall:
#      gap = c(lx+(1-l)y) - l c(x) - (1-l) c(y) = l (1-l) |x - y|^2 >= 0
xs, ys = sp.Matrix(sp.symbols("p0:2", real=True)), sp.Matrix(sp.symbols("q0:2", real=True)); ll = sp.symbols("l", real=True)
cdisk = lambda w: 1 - (w.T * w)[0]
gapj = sp.expand(cdisk(ll * xs + (1 - ll) * ys) - ll * cdisk(xs) - (1 - ll) * cdisk(ys))
ok("5b Jensen gap for the disk wall = l(1-l)|x-y|^2", sp.expand(gapj - ll * (1 - ll) * ((xs - ys).T * (xs - ys))[0]) == 0)

# ------------------------------------------------------------------ Structure of the dynamics (section 6)
# (6a) affine output Y = c + g.z: both walls are half-spaces, the slab {|c + g.z - r| <= eps} is convex (Jensen gap 0)
g0, g1, cY = sp.symbols("g0 g1 cY", real=True); gv = sp.Matrix([g0, g1]); Yaff = lambda w: cY + (gv.T * w)[0]
ok("6a affine Y: Y(l x + (1-l) y) = l Y(x) + (1-l) Y(y)", sp.expand(Yaff(ll * xs + (1 - ll) * ys) - ll * Yaff(xs) - (1 - ll) * Yaff(ys)) == 0)
# (6b) convex but not quasilinear output: Y = z^2 with |Y - 1| <= 1/2 is {z : 1/2 <= z^2 <= 3/2}, two disjoint pieces
zs_ = sp.symbols("z", real=True)
Fset = sp.solve_univariate_inequality(sp.Abs(zs_**2 - 1) <= sp.Rational(1, 2), zs_, relational=False)
ok("6b Y = z^2: feasible set is two disjoint intervals (not convex)", isinstance(Fset, sp.Union) and len(Fset.args) == 2
   and not Fset.contains(0))
# (6c) linear in state is not linear in parameters: x' = -th x, Y = x(t) = x0 exp(-th t). Points (x0, th) = (r e^{th t}, th)
#      lie on the level set Y = r; their midpoint has output r cosh(t (th1 - th2)/2) > r for th1 != th2. With r the upper
#      wall value r_j + eps both endpoints are feasible and the midpoint is not: F is not convex in (x0, th).
tt, rr = sp.symbols("t r", positive=True); t1, t2 = sp.symbols("theta1 theta2", real=True)
Ylin = lambda x0_, th: x0_ * sp.exp(-th * tt)
mid = Ylin((rr * sp.exp(t1 * tt) + rr * sp.exp(t2 * tt)) / 2, (t1 + t2) / 2)
ok("6c x' = -th x: midpoint output = r cosh(t (th1 - th2)/2) > r (chord leaves the upper wall)",
   sp.simplify(sp.expand(sp.powsimp(sp.expand(mid - rr * sp.cosh(tt * (t1 - t2) / 2).rewrite(sp.exp))))) == 0)
# (6d) composition: h convex nondecreasing, f convex -> h(f) convex. 1D second derivative h'' f'^2 + h' f'' >= 0.
uu = sp.symbols("u", real=True); fF = sp.Function("f")
#      instance h = exp (convex, increasing): (e^f)'' = e^f (f'^2 + f'') >= 0 whenever f'' >= 0
ok("6d decreasing outer map breaks convexity: (-u^2)'' = -2 < 0", sp.diff(-uu**2, uu, 2) == -2)
# (6e) convex scalar flow: x' = x^2 (f convex, 1D systems are cooperative) has flow x0/(1 - x0 t), convex in x0 on its
#      domain x0 t < 1: second derivative 2 t / (1 - x0 t)^3 > 0.
x0s = sp.symbols("x0", real=True); flow = x0s / (1 - x0s * tt)
ok("6e x' = x^2: flow solves the ODE and phi(0) = x0", sp.simplify(sp.diff(flow, tt) - flow**2) == 0 and flow.subs(tt, 0) == x0s)
ok("6e flow convex in x0: d2/dx0^2 = 2t/(1 - x0 t)^3", sp.simplify(sp.diff(flow, x0s, 2) - 2 * tt / (1 - x0s * tt)**3) == 0)
# (6f) cooperative linear system x' = M x, M Metzler (off-diagonals >= 0): e^{M t} >= 0 entrywise. 2x2 instance.
m11, m22 = sp.symbols("m11 m22", real=True); m12, m21 = sp.symbols("m12 m21", positive=True)
Mz = sp.Matrix([[m11, m12], [m21, m22]]); inst = {m11: -3, m22: -1, m12: 1, m21: 2}
eMt = sp.simplify((Mz.subs(inst) * tt).exp())
ok("6f Metzler M: e^{Mt} entrywise positive (instance, t > 0)", all(sp.N(e.subs(tt, sp.Rational(1, 2))) > 0 for e in eMt)
   and all(sp.N(e.subs(tt, 3)) > 0 for e in eMt))
# (6g) monotone Y (nondecreasing in every coordinate): if both corners lo, hi of a box are feasible, every point between is:
#      Y(lo) <= Y(z) <= Y(hi) and both ends lie in [r - eps, r + eps]. Instance: Y = z0 + z1^3 + exp(z0) on the box.
Ymon = lambda w: w[0] + w[1]**3 + sp.exp(w[0])
ok("6g monotone Y: gradient nonnegative (instance)", all(sp.simplify(sp.diff(Ymon(zz), w)) .is_nonnegative for w in zz))
loB, hiB = (sp.Rational(-1, 10), sp.Rational(-1, 10)), (sp.Rational(1, 10), sp.Rational(1, 10))
w0_, w1_ = sp.symbols("w0 w1", real=True)
ok("6g order interval: Y(lo) <= Y(z) <= Y(hi) at interior points", all(
    sp.N(Ymon(loB)) <= sp.N(Ymon((a_, b_))) <= sp.N(Ymon(hiB)) for a_ in (-0.1, -0.03, 0.05, 0.1) for b_ in (-0.1, 0.0, 0.07, 0.1)))

# ------------------------------------------------------------------ Theorem 1(e): walls inactive at z
# (1f) active-only step: wall 1 below target (deficit rho1 > 0), wall 2 satisfied with slack s2 above its target tau2.
#      d = rho1 g1/|g1|^2 changes s2 by rho1 g1.g2/|g1|^2: it violates wall 2 iff s2 - tau2 < -rho1 g1.g2/|g1|^2.
#      Instance g1 = (1,0), g2 = (-1,1), rho1 = 1, s2 - tau2 = 1/2: new linear slack of wall 2 is -1/2 below its target.
G1, G2 = sp.Matrix([1, 0]), sp.Matrix([-1, 1]); rho1, ex2 = 1, sp.Rational(1, 2)
d_act = rho1 * G1 / (G1.T * G1)[0]
ok("1f active-only step meets wall 1 exactly", (G1.T * d_act)[0] == rho1)
ok("1f active-only step pushes wall 2 below target by 1/2", ex2 + (G2.T * d_act)[0] == -sp.Rational(1, 2))
#      full QP over both walls: min |d|^2 s.t. g1.d >= 1, g2.d >= -1/2. Solution with both active: d = G^T (G G^T)^-1 rho
Gf = sp.Matrix([G1.T, G2.T]); rf = sp.Matrix([1, -ex2]); d_all = Gf.T * (Gf * Gf.T).inv() * rf
lam = (Gf * Gf.T).inv() * rf
ok("1f full QP: both walls met, multipliers >= 0 (KKT), wall 2 newly active", (Gf * d_all - rf) == sp.zeros(2, 1)
   and all(x >= 0 for x in lam) and lam[1] > 0)
ok("1f full QP step is longer than the active-only step (price of protecting wall 2)", (d_all.T * d_all)[0] > (d_act.T * d_act)[0])

# ------------------------------------------------------------------ multipliers and homomorphisms
# (1g) multipliers price the binding samples: d |d*|^2 / d rho = 2 (G G^T)^-1 rho = 2 lam
Gs = sp.Matrix(2, 3, sp.symbols("G0:6", real=True)); rh = sp.Matrix(sp.symbols("rho0:2", real=True))
lamg = (Gs * Gs.T).inv() * rh; val = (rh.T * (Gs * Gs.T).inv() * rh)[0]
ok("1g d|d*|^2/d rho = 2 lam", all(sp.simplify(sp.diff(val, rh[i]) - 2 * lamg[i]) == 0 for i in range(2)))
# (7a) linear homomorphism H = [I 0]: A' H = H A, C' H = C imply C A^k = C' A'^k H (k = 0..3)
Ap = sp.Matrix(2, 2, sp.symbols("ap0:4")); Cp = sp.Matrix(1, 2, sp.symbols("cq0:2"))
Hh = sp.Matrix([[1, 0, 0], [0, 1, 0]]); a31, a32, a33 = sp.symbols("a31 a32 a33")
Al = sp.Matrix([[Ap[0, 0], Ap[0, 1], 0], [Ap[1, 0], Ap[1, 1], 0], [a31, a32, a33]]); Cl = Cp * Hh
ok("7a construction satisfies A'H = HA and C'H = C", sp.simplify(Ap * Hh - Hh * Al) == sp.zeros(2, 3))
ok("7a C A^k = C' A'^k H for k = 0..3", all(sp.expand(Cl * Al**k - Cp * Ap**k * Hh) == sp.zeros(1, 3) for k in range(4)))
ok("7a lumped direction e3 = ker H is a null direction of every sampled output",
   all(sp.expand(Cl * Al**k * sp.Matrix([0, 0, 1])) == sp.zeros(1, 1) for k in range(4)))
# (7b) chain rule: grad (Y' o h) = Dh^T grad Y'(h) for a generic polynomial h: R^3 -> R^2 and Y'
xs = sp.symbols("x0:3"); ys = sp.symbols("y0:2")
hm = sp.Matrix([xs[0] * xs[1] + xs[2], xs[0] ** 2 - xs[2]]); Yp = ys[0] ** 2 * ys[1] + 3 * ys[1]
sub = {ys[0]: hm[0], ys[1]: hm[1]}
lhs7 = sp.Matrix([sp.diff(Yp.subs(sub), v) for v in xs])
rhs7 = hm.jacobian(xs).T * sp.Matrix([sp.diff(Yp, v) for v in ys]).subs(sub)
ok("7b grad(Y' o h) = Dh^T grad Y'(h)", sp.expand(lhs7 - rhs7) == sp.zeros(3, 1))
# (7c) springs in series k = k1 k2/(k1+k2): Hessian negative semidefinite on k1, k2 > 0 (det 0, trace < 0)
k1, k2 = sp.symbols("k1 k2", positive=True); Hk = sp.hessian(k1 * k2 / (k1 + k2), (k1, k2))
ok("7c series stiffness Hessian has det 0", sp.simplify(Hk.det()) == 0)
ok("7c series stiffness Hessian trace = -2(k1^2+k2^2)/(k1+k2)^3 < 0",
   sp.simplify(Hk.trace() + 2 * (k1**2 + k2**2) / (k1 + k2)**3) == 0)

# ------------------------------------------------------------------ certified regions (Proposition certreg)
z1_, z2_ = sp.symbols("z1 z2", real=True); Zc = sp.Matrix([z1_, z2_]); tt_ = sp.symbols("t", real=True)
d1_, d2_, be_ = sp.symbols("d1 d2 beta", real=True)
# (8a) Hessian drift: Hess c(z0 + d) - Hess c(z0) = int_0^1 D^3 c(z0 + t d)[d] dt, polynomial c of degree 4
cpol = z1_**4 / 3 - z1_ * z2_**3 + 2 * z1_**2 * z2_ - z2_**2
Hc = sp.hessian(cpol, Zc); dd = {z1_: z1_ + tt_ * d1_, z2_: z2_ + tt_ * d2_}
drift = sp.Matrix(2, 2, lambda i, j: sp.integrate(sum(sp.diff(Hc[i, j], Zc[m]).subs(dd, simultaneous=True) * (d1_, d2_)[m]
                                                      for m in range(2)), (tt_, 0, 1)))
ok("8a Hess c(z0+d) - Hess c(z0) = int_0^1 D^3c(z0+td)[d] dt",
   sp.expand(Hc.subs({z1_: z1_ + d1_, z2_: z2_ + d2_}, simultaneous=True) - Hc - drift) == sp.zeros(2, 2))
# (8b) concave ball, tight example: c = 1 - |z|^2 + beta z1^3 at 0: H0 = -2I (kappa = 2), D^3 c = 6 beta e1e1e1 (M = 6 beta),
#      certified radius kappa/M = 1/(3 beta); Hess c = diag(-2 + 6 beta z1, -2) loses concavity exactly at z1 = 1/(3 beta)
cb = 1 - z1_**2 - z2_**2 + be_ * z1_**3; Hb = sp.hessian(cb, Zc)
ok("8b H0 = -2I and D^3 c = 6 beta on e1e1e1 only", Hb.subs({z1_: 0, z2_: 0}) == -2 * sp.eye(2)
   and sp.diff(cb, z1_, 3) == 6 * be_ and all(sp.diff(cb, *c3) == 0 for c3 in [(z1_, z1_, z2_), (z1_, z2_, z2_), (z2_, z2_, z2_)]))
ok("8b radius kappa/M = 1/(3 beta) is tight: Hess c = diag(-2 + 6 beta z1, -2), singular at z1 = 1/(3 beta)",
   sp.simplify(Hb - sp.diag(-2 + 6 * be_ * z1_, -2)) == sp.zeros(2, 2) and sp.simplify(Hb[0, 0].subs(z1_, 1 / (3 * be_))) == 0)
# (8c) Finsler: tangent curvature negative, full Hessian indefinite. c = z2 - z1^2 + z2^2 at 0: a = e2, H = diag(-2, 2);
#      H - mu a a^T = diag(-2, 2 - mu) is negative definite for every mu > 2
cf = z2_ - z1_**2 + z2_**2; af = sp.Matrix([sp.diff(cf, w) for w in Zc]).subs({z1_: 0, z2_: 0}); Hf = sp.hessian(cf, Zc)
mu_ = sp.symbols("mu", positive=True)
ok("8c tangent curvature -2 < 0 while H0 has eigenvalue +2",
   (sp.Matrix([1, 0]).T * Hf * sp.Matrix([1, 0]))[0] == -2 and 2 in Hf.eigenvals())
ok("8c H0 - mu a a^T negative definite for mu = 3", all(e < 0 for e in (Hf - 3 * af * af.T).eigenvals()))
# (8c2) explicit mu: v = w + t n_hat with w in a^perp, |n_hat| = 1. If w^T H w <= -k|w|^2 and |H| <= L, then
#       v^T (H - mu a a^T) v <= Q(|w|, |t|) with Q = [[-k, L], [L, L - mu A^2]]; Q is negative definite iff mu > (L + L^2/k)/A^2
kk_, LL_, AA_ = sp.symbols("kappa_T Lambda A", positive=True); Qm = sp.Matrix([[-kk_, LL_], [LL_, LL_ - mu_ * AA_**2]])
mu_star = (LL_ + LL_**2 / kk_) / AA_**2
ok("8c2 det Q = kappa_T A^2 (mu - mu*) with mu* = (Lambda + Lambda^2/kappa_T)/A^2, and Q11 < 0",
   sp.simplify(Qm.det() - kk_ * AA_**2 * (mu_ - mu_star)) == 0 and Qm[0, 0] < 0)
# (8d) phi_mu(c) = (1 - exp(-mu c))/mu: phi(0) = 0, phi' > 0 (same superlevel set {c >= 0}), and
#      Hess (phi o c) = phi'(c) (Hess c - mu grad c grad c^T), for a generic smooth c(z1, z2)
cs_ = sp.symbols("c", real=True); phi_ = (1 - sp.exp(-mu_ * cs_)) / mu_
ok("8d phi(0) = 0 and phi'(c) = exp(-mu c) > 0",
   phi_.subs(cs_, 0) == 0 and sp.simplify(sp.diff(phi_, cs_) - sp.exp(-mu_ * cs_)) == 0)
Cg = sp.Function("cfun")(z1_, z2_); G_ = phi_.subs(cs_, Cg); grad_ = sp.Matrix([sp.diff(Cg, w) for w in Zc])
Hg_minus = sp.hessian(G_, Zc) - sp.exp(-mu_ * Cg) * (sp.hessian(Cg, Zc) - mu_ * grad_ * grad_.T)
ok("8d Hess(phi o c) = phi'(c)(Hess c - mu a a^T), so at c = 0 it is Hess c - mu a a^T", sp.simplify(Hg_minus) == sp.zeros(2, 2))
# (8e) third derivative of g = phi o c: g_ijk = phi''' a_i a_j a_k + phi''(a_i H_jk + a_j H_ik + a_k H_ij) + phi' c_ijk
P1, P2, P3 = (sp.diff(phi_, cs_, n).subs(cs_, Cg) for n in (1, 2, 3)); okk = True
a_ = lambda m: sp.diff(Cg, Zc[m]); H_ = lambda m, n: sp.diff(Cg, Zc[m], Zc[n])
for i in range(2):
    for j in range(2):
        for k in range(2):
            lhs = sp.diff(G_, Zc[i], Zc[j], Zc[k])
            rhs = (P3 * a_(i) * a_(j) * a_(k) + P2 * (a_(i) * H_(j, k) + a_(j) * H_(i, k) + a_(k) * H_(i, j))
                   + P1 * sp.diff(Cg, Zc[i], Zc[j], Zc[k]))
            okk = okk and sp.simplify(lhs - rhs) == 0
ok("8e third-derivative chain rule for phi o c (all 8 index triples)", okk)
ok("8e |phi^(n)(c)| = mu^(n-1) exp(-mu c) for n = 1, 2, 3",
   all(sp.simplify(sp.Abs(sp.diff(phi_, cs_, n)) - mu_**(n - 1) * sp.exp(-mu_ * cs_)) == 0 for n in (1, 2, 3)))
# (8f) dent certificate: p+- = z0 +- delta v - eta n, midpoint m = z0 - eta n; with eta = kappa delta^2/(4A) the
#      lower bound at p+- is kappa delta^2/4 + O(delta^3) and the upper bound at m is -kappa delta^2/4 + O(delta^4)
de_, ka_, A_, La_, M_ = sp.symbols("delta kappa A Lambda M", positive=True)
Zv = sp.Matrix(sp.symbols("w0:2", real=True)); Vv = sp.Matrix(sp.symbols("v0:2", real=True)); Nv = sp.Matrix(sp.symbols("n0:2", real=True))
eta_ = ka_ * de_**2 / (4 * A_)
ok("8f (p+ + p-)/2 = m", sp.simplify(((Zv + de_ * Vv - eta_ * Nv) + (Zv - de_ * Vv - eta_ * Nv)) / 2 - (Zv - eta_ * Nv)) == sp.zeros(2, 1))
# quadratic form along d = +-delta v - eta n with |v| = |n| = 1, v.n = 0: d^T H d = delta^2 v^T H v -+ 2 delta eta v^T H n + eta^2 n^T H n
Hs = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"H{min(i, j)}{max(i, j)}")); sgn = sp.symbols("sgn")
dvec = sgn * de_ * Vv - eta_ * Nv
ok("8f d^T H d = delta^2 v^T H v - 2 sgn delta eta v^T H n + eta^2 n^T H n",
   sp.expand((dvec.T * Hs * dvec)[0] - (de_**2 * sgn**2 * (Vv.T * Hs * Vv)[0] - 2 * sgn * de_ * eta_ * (Vv.T * Hs * Nv)[0]
                                        + eta_**2 * (Nv.T * Hs * Nv)[0])) == 0)
Lb = -eta_ * A_ + ka_ * de_**2 / 2 - de_ * eta_ * La_ - eta_**2 * La_ / 2 - M_ * (de_**2 + eta_**2)**sp.Rational(3, 2) / 6
Ub = -eta_ * A_ + La_ * eta_**2 / 2 + M_ * eta_**3 / 6
ok("8f lower bound at p+- = kappa delta^2/4 + O(delta^3)", sp.simplify(sp.series(Lb, de_, 0, 3).removeO() - ka_ * de_**2 / 4) == 0)
ok("8f upper bound at m = -kappa delta^2/4 + O(delta^4)", sp.simplify(sp.series(Ub, de_, 0, 4).removeO() + ka_ * de_**2 / 4) == 0)
# (8g) example: outside of the disk, c = |z|^2 - 1 at z0 = (1, 0), v = e2, n = -e1 (inward): kappa = 2, A = 2, Lambda = 2,
#      M = 0, delta = 1/5. Inward normal of {c >= 0} at (1, 0) is +e1, so the outward step -eta n moves to 1 - eta.
co = (Zc.T * Zc)[0] - 1; vals = {ka_: 2, A_: 2, La_: 2, M_: 0, de_: sp.Rational(1, 5)}; et = eta_.subs(vals)
pp, pm, mm = sp.Matrix([1 - et, sp.Rational(1, 5)]), sp.Matrix([1 - et, -sp.Rational(1, 5)]), sp.Matrix([1 - et, 0])
cz = lambda p: co.subs({z1_: p[0], z2_: p[1]})
ok("8g certificate bounds hold (L > 0, U < 0) and the true values agree: c(p+-) > 0 > c(m)",
   Lb.subs(vals) > 0 and Ub.subs(vals) < 0 and cz(pp) > 0 and cz(pm) > 0 and cz(mm) < 0)

# ------------------------------------------------------------------ weak nonlinearity (Proposition weaknl)
t9, s9, a9, c9, k9, U9, w9 = sp.symbols("t s alpha c k U omega", positive=True); q9, v9 = sp.symbols("q0 w0", real=True)
X0f, X1f, gf, pf = (sp.Function(n) for n in ("x0", "x1", "g", "p"))
ode9 = lambda x: sp.diff(x, t9, 2) + c9 * sp.diff(x, t9) + k9 * x + a9 * x**3 - U9 * sp.sin(w9 * t9)
r9 = sp.expand(ode9(X0f(t9) + a9 * X1f(t9)))
# (9a) order alpha: x = x0 + alpha x1 with x0 the linear response gives x1'' + c x1' + k x1 = -x0^3, x1 from rest
ok("9a alpha^0 coefficient is the linear equation",
   sp.simplify(r9.coeff(a9, 0) - (sp.diff(X0f(t9), t9, 2) + c9 * sp.diff(X0f(t9), t9) + k9 * X0f(t9) - U9 * sp.sin(w9 * t9))) == 0)
ok("9a alpha^1 coefficient is x1'' + c x1' + k x1 + x0^3",
   sp.simplify(r9.coeff(a9, 1) - (sp.diff(X1f(t9), t9, 2) + c9 * sp.diff(X1f(t9), t9) + k9 * X1f(t9) + X0f(t9)**3)) == 0)
# (9b) impulse and free responses, wd = sqrt(k - c^2/4)
wd9 = sp.sqrt(k9 - c9**2 / 4)
h9 = lambda u_: sp.exp(-c9 * u_ / 2) * sp.sin(wd9 * u_) / wd9
f9 = lambda u_: sp.exp(-c9 * u_ / 2) * (sp.cos(wd9 * u_) + c9 / (2 * wd9) * sp.sin(wd9 * u_))
hom9 = lambda f: sp.simplify(sp.diff(f(t9), t9, 2) + c9 * sp.diff(f(t9), t9) + k9 * f(t9))
ok("9b h solves the free equation, h(0) = 0, h'(0) = 1 (free response to w0)",
   hom9(h9) == 0 and h9(0) == 0 and sp.simplify(sp.diff(h9(t9), t9).subs(t9, 0)) == 1)
ok("9b phi1 solves it, phi1(0) = 1, phi1'(0) = 0 (free response to q0)",
   hom9(f9) == 0 and sp.simplify(f9(0)) == 1 and sp.simplify(sp.diff(f9(t9), t9).subs(t9, 0)) == 0)
# (9c) variation of constants: x1 = -int_0^t h(t-s) g(s) ds solves x1'' + c x1' + k x1 = -g from rest, g generic
x19 = -sp.Integral(h9(t9 - s9) * gf(s9), (s9, 0, t9)); res9 = sp.diff(x19, t9, 2) + c9 * sp.diff(x19, t9) + k9 * x19 + gf(t9)
I9 = list(res9.atoms(sp.Integral)); bd9 = res9.subs({I: 0 for I in I9})
ok("9c variation of constants: boundary terms and integrand cancel",
   sp.simplify(bd9) == 0 and sp.simplify((res9 - bd9).replace(sp.Integral, lambda f, lim: f)) == 0)
ok("9c x1(0) = 0 and x1'(0) = 0", x19.subs(t9, 0).doit() == 0 and sp.simplify(sp.diff(x19, t9).subs(t9, 0).doit()) == 0)
# (9d) x0 affine in xi: Hess x0^3 = 6 x0 phi phi^T and D^3 x0^3 = 6 phi_i phi_j phi_k, independent of xi
F1, F2 = sp.Function("phi1")(s9), sp.Function("phi2")(s9); x09 = F1 * q9 + F2 * v9 + pf(s9); ph9 = (F1, F2); xi9 = (q9, v9)
ok("9d Hess_xi x0^3 = 6 x0 phi phi^T",
   sp.simplify(sp.hessian(x09**3, xi9) - 6 * x09 * sp.Matrix(ph9) * sp.Matrix(ph9).T) == sp.zeros(2, 2))
ok("9d D^3_xi x0^3 = 6 phi_i phi_j phi_k (no xi left)",
   all(sp.simplify(sp.diff(x09**3, xi9[i], xi9[j], xi9[k]) - 6 * ph9[i] * ph9[j] * ph9[k]) == 0
       for i in range(2) for j in range(2) for k in range(2)))
# (9e) differentiating under the integral: Hess_xi x1(t) = -6 int h x0 phi phi^T ds
hs9 = sp.Function("h")(t9 - s9); X1i9 = -sp.Integral(hs9 * x09**3, (s9, 0, t9))
ok("9e Hess_xi x1 = -6 int h(t-s) x0 phi phi^T ds",
   all(sp.simplify((sp.diff(X1i9, xi9[i], xi9[j]) + sp.Integral(6 * hs9 * x09 * ph9[i] * ph9[j], (s9, 0, t9)))
                   .replace(sp.Integral, lambda f, lim: f)) == 0 for i in range(2) for j in range(2)))
