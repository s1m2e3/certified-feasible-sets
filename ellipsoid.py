"""Certified feasibility ellipsoid around a witness of the tube requirement |Y_j - r_j| <= eps_j.

Coordinates are normalized (delta_n = delta / DW over the free columns). At the witness: residuals e_j, Jacobian rows
g_j, curvature L_j = max |eig(H_j)| of each sample's Hessian. For delta = A u, ||u|| <= 1, A symmetric PSD, ||A|| <= t:

    |e_j + g_j delta + R_j| <= |e_j| + ||A g_j|| + 0.5 L_j t^2,

so the requirement holds on the whole ellipsoid when the right side is <= eps_j for every j. Maximizing log det A under
these constraints (and the box) is a convex MAXDET problem. The ball is the special case A = rho I. The ellipsoid is
short along the directions the tube pins (large ||A g_j||) and long along the null directions of the Jacobian, where
only curvature limits it (t <= sqrt(2 s_j / L_j)).
L_j is a point estimate at the witness, so the certificate is checked by exact rollouts, not proved.
"""
import numpy as np
import cvxpy as cp


def hessians(jac_fn, z, cols, dw, h_rel=1e-4):
    """Per-sample Hessians in normalized coordinates by central differences of the sensitivity Jacobian.
    jac_fn(Z) -> J (B,K,D). 2n points evaluated in one batch."""
    n = len(cols); h = h_rel
    Z = np.tile(z, (2 * n, 1))
    for a, c in enumerate(cols):
        Z[2 * a, c] += h * dw[c]; Z[2 * a + 1, c] -= h * dw[c]
    J = jac_fn(Z)[:, :, cols] * dw[cols]                      # (2n,K,n) normalized
    H = np.stack([(J[2 * a] - J[2 * a + 1]) / (2 * h) for a in range(n)], -1)   # (K,n,n)
    return 0.5 * (H + H.transpose(0, 2, 1))


def certify(e, G, L, eps, zn=None, box=False):
    """e (K,), G (K,n) normalized Jacobian, L (K,), eps (K,). zn: witness in [0,1]^n for the box constraint.
    box=False (default): the certified set is E(z, A) intersected with the design box, which is convex and contains z,
    so the Taylor argument holds on it unchanged; box=True forces E inside the box (degenerates when z is on a face).
    Returns dict with A (n,n), axes (semi-axis lengths, descending), rho (ball), log volume ratio ellipsoid/ball."""
    K, n = G.shape; s = eps - np.abs(e)
    if np.any(s < 0): raise ValueError("not a witness")
    # ball: largest rho with ||g_j|| rho + 0.5 L_j rho^2 <= s_j, and inside the box
    g = np.linalg.norm(G, axis=1)
    rj = np.where(L > 1e-12, (-g + np.sqrt(g ** 2 + 2 * L * s)) / np.maximum(L, 1e-12), s / np.maximum(g, 1e-12))
    rho = float(rj.min())
    if box and zn is not None: rho = min(rho, float(np.minimum(zn, 1 - zn).min()))
    A = cp.Variable((n, n), PSD=True); t = cp.Variable(nonneg=True)
    cons = [cp.norm(A @ G.T, 2, axis=0) + 0.5 * cp.multiply(L, cp.square(t)) <= s, A << t * np.eye(n)]
    if box and zn is not None:
        cons.append(cp.norm(A, 2, axis=0) <= np.minimum(zn, 1 - zn))
    prob = cp.Problem(cp.Maximize(cp.log_det(A)), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS, eps=1e-7, max_iters=20000)
    Av = 0.5 * (A.value + A.value.T)
    w, V = np.linalg.eigh(Av); o = np.argsort(w)[::-1]; w, V = np.maximum(w[o], 1e-14), V[:, o]
    # shrink by a hair so solver tolerance never puts the certificate over the edge
    sc = 1.0
    for _ in range(60):
        tt = sc * w.max(); lhs = np.abs(e) + np.linalg.norm(sc * Av @ G.T, axis=0) + 0.5 * L * tt ** 2
        if np.all(lhs <= eps * (1 + 1e-9)): break
        sc *= 0.99
    Av, w = sc * Av, sc * w
    return {"A": Av, "axes": w, "V": V, "rho": rho, "t": float(w.max()),
            "logvol_ratio": float(np.sum(np.log(w)) - n * np.log(max(rho, 1e-300))),
            "status": prob.status}


def sample_inside(A, m, rng, boundary_frac=0.5):
    """m points delta = A u: half on the boundary (||u|| = 1), half uniform in the unit ball."""
    n = A.shape[0]; u = rng.standard_normal((m, n)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    nb = int(boundary_frac * m); rad = np.ones(m); rad[nb:] = rng.uniform(0, 1, m - nb) ** (1 / n)
    return (u * rad[:, None]) @ A.T


def inside(A, Dn):
    """Dn (P,n) normalized offsets; True where Dn lies in {A u : ||u|| <= 1}."""
    x = np.linalg.solve(A, Dn.T).T
    return (x ** 2).sum(1) <= 1.0


SCALES = (1.0, 1.02, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)


def growth(mfun, z, cols, dw, A, rng, m=200, lo=None, hi=None):
    """Conservativeness: boundary points of the ellipsoid scaled by s; returns the largest s in SCALES at which every
    point still meets the requirement (exact rollouts). mfun(Z) -> margins."""
    n = A.shape[0]; u = rng.standard_normal((m, n)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    Db = u @ A.T; best = 0.0
    for s in SCALES:
        Z = np.tile(z, (m, 1)); Z[:, cols] += s * Db * dw[cols]
        if lo is not None:                     # certified set is E intersected with the box: drop points outside it
            Z = Z[np.all((Z >= lo - 1e-12) & (Z <= hi + 1e-12), axis=1)]
            if len(Z) == 0: break
        if np.any(mfun(Z) < 0): break
        best = s
    return best


# ---------------------------------------------------------------------------------------------------------------------
# Reduced certificate: pinned subspace U (n,d) times a null-space ball.
#
# Split delta = U a + b with b orthogonal to U. With leak_j = ||g_j (I - U U^T)|| and ||a|| <= ta, ||b|| <= tb:
#     |e_j + g_j delta + R_j| <= |e_j + g_j U a| + leak_j tb + 0.5 L_j (ta^2 + tb^2).
# Cylinder: a in {A_d v : ||v|| <= 1}, ||A_d|| <= ta, so the bound is |e_j| + ||A_d U^T g_j|| + leak_j tb + 0.5 L_j (ta^2+tb^2);
# for fixed tb this is certify() in d dimensions with eps_j reduced by leak_j tb + 0.5 L_j tb^2. tb is a 1D search
# maximizing log det A_d + (n - d) log tb. Polytope: same ta and tb, a in {|e_j + g_j U a| <= eps_j - leak_j tb
# - 0.5 L_j (ta^2 + tb^2), ||a|| <= ta}; it contains the cylinder's d-dimensional ellipsoid. When U spans the row
# space of G the leak is zero and the cylinder is the exact optimum of the full MAXDET (rotation symmetry in the null
# space), at the cost of a d-dimensional problem.
# ---------------------------------------------------------------------------------------------------------------------

def basis(Gs, energy=0.999):
    """Pinned subspace from one or several normalized Jacobians (each scaled to unit Frobenius norm). Returns U (n,d)."""
    C = sum(G.T @ G / max(np.sum(G * G), 1e-300) for G in Gs)
    w, V = np.linalg.eigh(C); w, V = w[::-1], V[:, ::-1]
    d = int(np.searchsorted(np.cumsum(w) / w.sum(), energy) + 1)
    return V[:, :d]


def certify_reduced(e, G, L, eps, U):
    """One convex problem: max log det A_d + (n - d) log tb s.t. |e_j| + ||A_d U^T g_j|| + leak_j tb
    + 0.5 L_j (ta^2 + tb^2) <= eps_j, A_d << ta I. d x d PSD variable, so the cost depends on d, not on n."""
    K, n = G.shape; d = U.shape[1]
    GU = G @ U; leak = np.sqrt(np.maximum((G * G).sum(1) - (GU * GU).sum(1), 0.0)); s = eps - np.abs(e)
    if np.any(s < 0): raise ValueError("not a witness")
    A = cp.Variable((d, d), PSD=True); ta = cp.Variable(nonneg=True); tb = cp.Variable(nonneg=True)
    cons = [cp.norm(A @ GU.T, 2, axis=0) + leak * tb + 0.5 * cp.multiply(L, cp.square(ta) + cp.square(tb)) <= s,
            A << ta * np.eye(d)]
    obj = cp.log_det(A) + ((n - d) * cp.log(tb) if n > d else 0)
    prob = cp.Problem(cp.Maximize(obj), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        prob.solve(solver=cp.SCS, eps=1e-7, max_iters=20000)
    Ad = 0.5 * (A.value + A.value.T); w = np.maximum(np.linalg.eigvalsh(Ad), 1e-14)
    tbv = float(tb.value) if n > d else 0.0
    sc = 1.0                                                       # shrink by a hair against solver tolerance
    for _ in range(80):
        tav = sc * w.max(); tbs = sc * tbv
        lhs = np.abs(e) + np.linalg.norm(sc * Ad @ GU.T, axis=0) + leak * tbs + 0.5 * L * (tav ** 2 + tbs ** 2)
        if np.all(lhs <= eps * (1 + 1e-9)): break
        sc *= 0.99
    Ad, w, tb_, ta_ = sc * Ad, sc * w, sc * tbv, sc * w.max()
    sp = eps - leak * tb_ - 0.5 * L * (ta_ ** 2 + tb_ ** 2)
    lv = float(np.sum(np.log(w)) + ((n - d) * np.log(tb_) if n > d else 0))
    return {"U": U, "Ad": Ad, "Adinv": np.linalg.inv(Ad), "ta": float(ta_), "tb": float(tb_), "d": d, "e": e, "GU": GU,
            "sp": sp, "logvol": lv, "leak_max": float(leak.max()), "tbmax": float("nan"), "status": prob.status}


def extent(R, Dhat, kind):
    """Radial extent along unit directions Dhat (P,n) of a reduced set: the largest s with s*Dhat inside.
    kind 'cyl' or 'poly'."""
    A = Dhat @ R["U"]; Bn = np.linalg.norm(Dhat - A @ R["U"].T, axis=1)
    s = np.where(Bn > 1e-15, R["tb"] / np.maximum(Bn, 1e-300), np.inf)
    if kind == "cyl":
        q = np.linalg.norm(A @ R["Adinv"].T, axis=1)
        return np.minimum(s, np.where(q > 1e-15, 1 / np.maximum(q, 1e-300), np.inf))
    an = np.linalg.norm(A, axis=1); s = np.minimum(s, np.where(an > 1e-15, R["ta"] / np.maximum(an, 1e-300), np.inf))
    Cj = A @ R["GU"].T                                             # (P,K) rate of change of e_j along the direction
    e, sp = R["e"], R["sp"]
    lim = np.where(Cj > 1e-15, (sp - e) / np.maximum(Cj, 1e-300), np.where(Cj < -1e-15, (-sp - e) / np.minimum(Cj, -1e-300), np.inf))
    return np.minimum(s, lim.min(1))


def extent_ell(A, Dhat):
    return 1 / np.linalg.norm(np.linalg.solve(A, Dhat.T).T, axis=1)


def extent_box(zn, Dhat):
    """Largest s with zn + s*Dhat in [0,1]^n."""
    up = np.where(Dhat > 1e-15, (1 - zn) / np.maximum(Dhat, 1e-300), np.inf)
    dn = np.where(Dhat < -1e-15, -zn / np.minimum(Dhat, -1e-300), np.inf)
    return np.minimum(up, dn).min(1)


# ---------------------------------------------------------------------------------------------------------------------
# Reduced certificate with curvature split by subspace. With delta = U a + b (b orthogonal to U), the second-order term
#     |0.5 delta^T H_j delta| <= 0.5 [ta tb] M_j [ta tb]^T,  M_j = [[Laa, Lab], [Lab, Lbb]],
# Laa = ||U^T H_j U||, Lbb = ||P H_j P||, Lab = ||U^T H_j P|| (P = I - U U^T). The null-space curvature Lbb is typically
# a few percent of L_j = ||H_j||, so the ball on the complement is no longer limited by the steepest pinned direction.
# Both this bound and the isotropic one 0.5 L_j (ta^2 + tb^2) are valid; per sample the smaller one at the current
# solution is kept and the problem re-solved (each solve is certified on its own, so any choice is sound).
# M_j is lifted to PSD (diagonal + c) so the constraint is convex; lifting only loosens the bound.
# ---------------------------------------------------------------------------------------------------------------------

def split_curvature(H, U):
    n = H.shape[1]; Pb = np.eye(n) - U @ U.T
    Laa = np.linalg.norm(U.T @ H @ U, 2, axis=(1, 2))
    Lbb = np.linalg.norm(Pb @ H @ Pb, 2, axis=(1, 2)) if U.shape[1] < n else np.zeros(len(H))
    Lab = np.linalg.norm(U.T @ H @ Pb, 2, axis=(1, 2)) if U.shape[1] < n else np.zeros(len(H))
    return Laa, Lbb, Lab


def certify_reduced_split(e, G, H, eps, U, rounds=3):
    K, n = G.shape; d = U.shape[1]
    GU = G @ U; leak = np.sqrt(np.maximum((G * G).sum(1) - (GU * GU).sum(1), 0.0)); s = eps - np.abs(e)
    if np.any(s < 0): raise ValueError("not a witness")
    L = np.abs(np.linalg.eigvalsh(H)).max(1); Laa, Lbb, Lab = split_curvature(H, U)
    M = np.stack([np.stack([Laa, Lab], 1), np.stack([Lab, Lbb], 1)], 1)          # (K,2,2)
    lmin = np.linalg.eigvalsh(M)[:, 0]; M = M + np.maximum(0, -lmin)[:, None, None] * np.eye(2)
    Ms = np.stack([L[:, None, None] * np.eye(2), M])                               # option 0 isotropic, 1 split
    use = np.zeros(K, int); best = None
    for _ in range(rounds):
        Mc = Ms[use, np.arange(K)]; w_, V_ = np.linalg.eigh(Mc)
        R = np.sqrt(np.maximum(w_, 0))[:, :, None] * V_.transpose(0, 2, 1)          # M = R^T R
        A = cp.Variable((d, d), PSD=True); v = cp.Variable(2, nonneg=True)
        quad = cp.sum(cp.square(cp.reshape(R.reshape(2 * K, 2) @ v, (K, 2), order="C")), axis=1)
        cons = [cp.norm(A @ GU.T, 2, axis=0) + leak * v[1] + 0.5 * quad <= s, A << v[0] * np.eye(d)]
        obj = cp.log_det(A) + ((n - d) * cp.log(v[1]) if n > d else 0)
        prob = cp.Problem(cp.Maximize(obj), cons)
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            prob.solve(solver=cp.SCS, eps=1e-7, max_iters=20000)
        if A.value is None: break
        Ad = 0.5 * (A.value + A.value.T); w = np.maximum(np.linalg.eigvalsh(Ad), 1e-14); tbv = float(v.value[1]) if n > d else 0.0
        sc = 1.0
        for _ in range(80):
            ta_, tb_ = sc * w.max(), sc * tbv; t2 = np.array([ta_, tb_])
            q = np.einsum("i,kij,j->k", t2, Mc, t2)
            lhs = np.abs(e) + np.linalg.norm(sc * Ad @ GU.T, axis=0) + leak * tb_ + 0.5 * q
            if np.all(lhs <= eps * (1 + 1e-9)): break
            sc *= 0.99
        Ad_, w_s = sc * Ad, sc * w; tb_ = sc * tbv
        lv = float(np.sum(np.log(w_s)) + ((n - d) * np.log(tb_) if n > d and tb_ > 0 else 0))
        cur = {"U": U, "Ad": Ad_, "Adinv": np.linalg.inv(Ad_), "ta": float(w_s.max()), "tb": float(tb_), "d": d, "e": e,
               "GU": GU, "logvol": lv, "leak_max": float(leak.max()), "n_split": int(use.sum()), "status": prob.status}
        if best is None or lv > best["logvol"]: best = cur
        t2 = np.array([cur["ta"], cur["tb"]]); qq = np.einsum("i,mkij,j->mk", t2, Ms, t2)
        new = np.argmin(qq, 0)
        if np.array_equal(new, use) and _ > 0: break
        use = new
    return best


# ---- curvatures given (E12, E10 projected Hessian)
def certify_reduced_curv(e, G, U, eps, Ms_in, rounds=3):
    """Reduced split certificate with given curvature options Ms_in (2, K, 2, 2): 0 isotropic, 1 split.
    Returns the set and the per-output curvature matrix Mc actually used."""
    K, n = G.shape; d = U.shape[1]
    GU = G @ U; leak = np.sqrt(np.maximum((G * G).sum(1) - (GU * GU).sum(1), 0.0)); s = eps - np.abs(e)
    Ms = np.asarray(Ms_in, float).copy(); use = np.zeros(K, int); best = None
    for it in range(rounds):
        Mc = Ms[use, np.arange(K)]; w_, V_ = np.linalg.eigh(Mc)
        R = np.sqrt(np.maximum(w_, 0))[:, :, None] * V_.transpose(0, 2, 1)
        A = cp.Variable((d, d), PSD=True); v = cp.Variable(2, nonneg=True)
        quad = cp.sum(cp.square(cp.reshape(R.reshape(2 * K, 2) @ v, (K, 2), order="C")), axis=1)
        cons = [cp.norm(A @ GU.T, 2, axis=0) + leak * v[1] + 0.5 * quad <= s, A << v[0] * np.eye(d), v[1] <= 1]
        prob = cp.Problem(cp.Maximize(cp.log_det(A) + (n - d) * cp.log(v[1])), cons)
        try:
            prob.solve(solver=cp.CLARABEL)
        except Exception:
            try:
                prob.solve(solver=cp.SCS, eps=1e-7, max_iters=20000)
            except Exception:
                break
        if A.value is None or v.value is None: break
        Ad = 0.5 * (A.value + A.value.T); w = np.maximum(np.linalg.eigvalsh(Ad), 1e-14); tbv = float(v.value[1]); sc = 1.0
        for _ in range(120):
            t2 = np.array([sc * w.max(), sc * tbv]); q = np.einsum("i,kij,j->k", t2, Mc, t2)
            if np.all(np.abs(e) + np.linalg.norm(sc * Ad @ GU.T, axis=0) + leak * sc * tbv + 0.5 * q <= eps * (1 + 1e-9)): break
            sc *= 0.99
        lv = float(np.sum(np.log(sc * w)) + (n - d) * np.log(max(sc * tbv, 1e-300)))
        cur = {"Ad": sc * Ad, "ta": float(sc * w.max()), "tb": float(sc * tbv), "logvol": lv, "Mc": Mc.copy()}
        if best is None or lv > best["logvol"]: best = cur
        t2 = np.array([cur["ta"], cur["tb"]]); new = np.argmin(np.einsum("i,mkij,j->mk", t2, Ms, t2), 0)
        if np.array_equal(new, use) and it > 0: break
        use = new
    return best


def curvature_options(Laa, Lab, Lbb, L):
    M = np.stack([np.stack([Laa, Lab], 1), np.stack([Lab, Lbb], 1)], 1)
    lmin = np.linalg.eigvalsh(M)[:, 0]; M = M + np.maximum(0, -lmin)[:, None, None] * np.eye(2)
    return np.stack([L[:, None, None] * np.eye(2), M])
