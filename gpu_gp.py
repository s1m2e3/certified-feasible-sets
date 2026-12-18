"""GPU prediction for a fitted sklearn GaussianProcessRegressor with kernel Constant * Matern(nu 2.5) + White
(e4_cover.gp_fit), normalize_y=True. Same formulas as sklearn's predict; float64 on CUDA, CPU fallback."""
import numpy as np
try:
    import torch
    DEV = torch.device("cuda") if torch.cuda.is_available() else None
except Exception:
    torch, DEV = None, None


class GPU:
    def __init__(self, g):
        self.g = g
        if DEV is None: return
        k = g.kernel_; t = lambda a: torch.as_tensor(np.asarray(a, float), device=DEV)
        self.c = float(k.k1.k1.constant_value); self.ell = t(np.atleast_1d(k.k1.k2.length_scale))
        self.white = float(k.k2.noise_level); self.Xs = t(g.X_train_) / self.ell
        self.alpha = t(g.alpha_).reshape(-1); self.L = t(g.L_)
        self.ym, self.ys = float(np.ravel(g._y_train_mean)[0]), float(np.ravel(g._y_train_std)[0])

    def _k(self, Q):
        d = torch.cdist(Q / self.ell, self.Xs); s5 = 5 ** 0.5 * d
        return self.c * (1 + s5 + s5 ** 2 / 3) * torch.exp(-s5)

    def mean(self, Q, chunk=20000):
        if DEV is None: return self.g.predict(Q)
        out = []
        for i in range(0, len(Q), chunk):
            q = torch.as_tensor(Q[i:i + chunk], dtype=torch.float64, device=DEV); out.append((self._k(q) @ self.alpha).cpu().numpy())
        return np.concatenate(out) * self.ys + self.ym if out else np.zeros(0)

    def mean_std(self, Q, chunk=5000):
        if DEV is None: return self.g.predict(Q, return_std=True)
        mu, sd = [], []
        for i in range(0, len(Q), chunk):
            q = torch.as_tensor(Q[i:i + chunk], dtype=torch.float64, device=DEV); Ks = self._k(q)
            V = torch.linalg.solve_triangular(self.L, Ks.T, upper=False)
            var = torch.clamp(self.c + self.white - (V ** 2).sum(0), min=0)
            mu.append((Ks @ self.alpha).cpu().numpy()); sd.append(torch.sqrt(var).cpu().numpy())
        if not mu: return np.zeros(0), np.zeros(0)
        return np.concatenate(mu) * self.ys + self.ym, np.concatenate(sd) * self.ys
