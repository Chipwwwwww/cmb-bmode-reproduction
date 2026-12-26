"""Path 7: how far linear cleaning methods are from the best test.

An internal linear combination (ILC) replaces the data of a bin by the power of one map with weights w_b, w_b'e = 1.  With weights that are fixed before the analysis, the largest power on sky 0
is w'A_b w and the smallest on sky 1 is w'(N'_b + r T_b e e')w.  The Lemma in one dimension gives the best test that uses these maps: the same as in the optimal test with
    1 + t_b = max{1, (w'N'_b w + r T_b) / w'A_b w}.
Weights: minimum of the variance w'A_b w on the hardest sky 0 under w'e = 1 and w'v = 0 for none, the mean dust and synchrotron spectra (constrained ILC), and in addition their derivatives with
respect to the spectral parameters (cMILC).  "check": the weights of the optimal test.  "emphasis": (1+t_b)/t_b in the most
informative bin; the best weights minimise w'[(1+t_b)/t_b U_b + N'_b]w, so they count the foreground that many times more than an ILC does.
usage: python verify/path7_linear.py    -> results/path7_linear.json"""
import json, pathlib, sys
import numpy as np
from scipy.optimize import brentq
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "verify")]
import path7_exact as ex
import path7_moments as pm
import path7_scans as ps

NAMES = ("litebird2022", "litebird2026", "so_goal_opt", "so_base_pess", "s4_sat")
WIDE = dict(s_beta=0.3, s_temp=2.0, s_beta_s=0.21)
STEPS = ("none", "mean spectra", "+ dust index", "+ dust temperature", "+ synchrotron index", "+ second order, dust")


class Fixed(ex.Bins):
    """The problem of the optimal test with given weights (bins x bands)."""
    def __init__(self, p, weights):
        super().__init__(p.Z, p.noise, p.T, p.lens, p.modes)
        supplied = np.asarray(weights, float)
        if supplied.shape != p.noise.shape or not np.isfinite(supplied).all() or np.any(supplied.sum(axis=1) == 0):
            raise ValueError("need one finite map per bin with nonzero CMB response")
        self.weights = supplied / np.sum(supplied, axis=1, keepdims=True)
        self.foreground = np.sum(np.einsum("bij,bi->bj", self.Z, self.weights)**2, axis=1)
        self.rest = np.sum(self.noise * self.weights**2, axis=1) + self.lens

    def best_all(self, t):
        """Constrained minima on a singleton. Never refit supplied weights."""
        t = np.asarray(t, float)
        if t.shape != (self.size,) or np.any(t < 0) or not np.isfinite(t).all():
            raise ValueError("one finite, nonnegative t per bin is required")
        slope = self.rest+self.foreground
        return self.weights.copy(), self.foreground+t*slope, slope

    def best(self, b, t):
        if not np.isfinite(t) or t < 0:
            raise ValueError("expected a finite nonnegative t")
        return self.weights[b].copy(), self.foreground[b]+t*(self.foreground[b]+self.rest[b])

    def pick(self, b):
        return Fixed(super().pick(b), self.weights[b:b+1])

    def skies(self, r, *, full=False):
        """Extremizers of the *projected* experiment, lifted to band space."""
        self.t_all(r)  # validate the target
        out = []
        for k, (z, f, w) in enumerate(zip(self.Z, self.foreground, self.weights)):
            base = np.diag(self.noise[k])+self.lens[k]
            x = z @ ((z.T@w)/np.sqrt(f)) if f > 0 else np.zeros(self.n)
            F0 = z@z.T if full else np.outer(x, x)
            F1 = np.full_like(F0, max(0., f-r*self.T[k]))
            out.append((F0, F1, base+F0, base+r*self.T[k]+F1))
        return out

    def t_all(self, r):
        if not np.isfinite(r) or r < 0:
            raise ValueError("expected a finite nonnegative tensor amplitude")
        return np.maximum(0, (r * self.T - self.foreground) / (self.rest + self.foreground))

    def limit(self, kappa, xtol=1e-10):
        if kappa == 0 and self.T.any():
            on = self.T > 0
            return float(np.min(self.foreground[on] / self.T[on]))
        return super().limit(kappa, xtol)


def weights(p, V):
    """Minimum variance on sky 0 under w'e = 1, w'V = 0."""
    out = []
    for b in range(p.size):
        e = np.ones(p.n)
        A = p.Z[b] @ p.Z[b].T + np.diag(p.noise[b]) + p.lens[b] * np.outer(e, e)
        s = np.sqrt(np.diag(A))                                                             # scaled, because the powers of the bands differ by many orders of magnitude
        B = np.column_stack([e / s] + [v / s / np.linalg.norm(v / s) for v in V])
        root = np.linalg.cholesky(A / np.outer(s, s))
        Q, R = np.linalg.qr(np.linalg.solve(root, B))
        y = Q @ np.linalg.solve(R.T, np.eye(B.shape[1])[0])
        out.append(np.linalg.solve(root.T, y) / s)
    return np.array(out)


def methods(name, **model):
    from bmode_hide import foregrounds as fg
    p, b = ps.problem(name, **model)
    m, s = fg.ForegroundModel(**model), b.survey
    r = p.detectable()
    t = p.t_all(r)
    groups = pm.columns(s.nu, m.beta_d, m.temp_d, m.beta_s, s.sync_ref_ghz)
    top = np.argmax(p.modes * ex.g(t))                                                          # the bin that contributes most to d^2
    out = dict(best=r, emphasis=float((1 + t[top]) / t[top]), check=Fixed(p, p.best_all(t)[0]).detectable(), rows={})
    for k, label in enumerate(STEPS):
        V = [v for g in groups[:k] for v in g]
        if len(V) + 1 <= p.n:
            q = Fixed(p, weights(p, V))
            x = q.detectable()
            u = q.t_all(x)
            share = q.modes * ex.g(u)
            out["rows"][label] = dict(r95=x, foreground=float(share @ (q.foreground / (x * q.T)) / share.sum()), constraints=len(V))
    return out


def simulate(name, steps=2, draws=20000, seed=3):
    """False alarms (F = U) and detections (F = 0) at the threshold, from simulated sample covariances of all bands (Bartlett's decomposition)."""
    from bmode_hide import foregrounds as fg
    rng, (p, b), m = np.random.default_rng(seed), ps.problem(name), fg.ForegroundModel()
    groups = pm.columns(b.survey.nu, m.beta_d, m.temp_d, m.beta_s, b.survey.sync_ref_ghz)
    q = Fixed(p, weights(p, [v for g in groups[:steps] for v in g]))
    r = q.detectable()
    t = q.t_all(r)
    on, e, S = np.where(t > 0)[0], np.ones(p.n), np.zeros((2, draws))
    c = t[on] / (1 + t[on])
    cut = brentq(lambda v: ex.tail(v, c, p.modes[on]) - 0.05, *ex.bracket(c, p.modes[on]))
    for k in on:
        base, w = np.diag(p.noise[k]) + p.lens[k] * np.outer(e, e), q.weights[k]
        for sky, C in enumerate((base + p.Z[k] @ p.Z[k].T, base + r * p.T[k] * np.outer(e, e))):
            B = np.zeros((draws, p.n, p.n))
            for i in range(p.n):
                B[:, i, i] = np.sqrt(rng.chisquare(p.modes[k] - i, draws))
                B[:, i, :i] = rng.standard_normal((draws, i))
            S[sky] += t[k] / (1 + t[k]) / (q.rest[k] + q.foreground[k]) * np.sum((B.swapaxes(1, 2) @ (np.linalg.cholesky(C).T @ w))**2, axis=1)
    return dict(instrument=name, nulled=STEPS[steps], r=r, draws=draws, false_alarm=float(np.mean(S[0] > cut)), detection=float(np.mean(S[1] > cut)))


def main():
    res = {}
    for name in NAMES:
        for label, model in (("baseline", {}), ("wide", WIDE)):
            x = res[f"{name} {label}"] = methods(name, **model)
            print(f"{name:13s} {label:9s} best {1e3 * x['best']:6.2f} ({x['check'] / x['best'] - 1:+.1e})  " + "  ".join(f"{k}: {1e3 * v['r95']:.2f} ({v['r95'] / x['best']:.2f})" for k, v in x["rows"].items()), flush=True)
    res["simulation"] = [simulate(n) for n in ("litebird2022", "so_goal_opt")]
    print(res["simulation"])
    (ROOT / "results" / "path7_linear.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
