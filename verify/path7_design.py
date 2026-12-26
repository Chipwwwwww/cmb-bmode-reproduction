import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import path7_exact as ex
import numpy as np
from scipy.optimize import brentq, minimize
KAPPA = 3.29                                                                          # close to 95 per cent power at 5 per cent false alarms


def moved(p, factor):
    """The same survey with the noise power of band i multiplied by factor[i]."""
    return ex.Bins(p.Z, p.noise * factor, p.T, p.lens, p.modes)


def pull(p, r):
    """Weights w_b and importance W_b of all bins at this r, and sum_b n_b g'(t_b) T_b / x_b'(t_b)."""
    t = p.t_all(r)
    w, _, slope = p.best_all(np.maximum(t, 1e-14))
    weight = p.modes * t / ((1 + t / 2) * (1 + t)) / slope                              # n_b g'(t_b) / x_b'(t_b)
    return w, weight * t, np.sum(weight * p.T)


def threshold(p, start, kappa=KAPPA):
    """r with d = kappa and d ln r / d ln N_i."""
    f = lambda x: 0.5 * np.log(p.distance2(np.exp(x))) - np.log(kappa)
    lo, hi = np.log(start) - 0.05, np.log(start) + 0.05
    while f(lo) > 0:
        lo -= 0.5
    while f(hi) < 0:
        hi += 0.5
    r = np.exp(brentq(f, lo, hi, xtol=1e-9))
    w, W, scale = pull(p, r)
    return r, W @ (w ** 2 * p.noise) / (r * scale)


def descend(ps, x0, x, kappa=KAPPA, groups=None):
    """Best shares y (sum 1) for the mean of ln r over the problems ps, whose noise belongs to the shares x0.  groups: list of (mask of bands, total share of these bands)."""
    last = [p.limit(kappa, 1e-6) for p in ps]
    groups = [g for g in groups or [(np.ones(len(x0), bool), 1.0)] if g[1] > 0]

    def split(z):
        y = np.zeros(len(z))
        for m, total in groups:
            e = np.exp(z[m] - z[m].max())
            y[m] = total * e / e.sum()
        return y

    def f(z):
        y = np.maximum(split(z), 1e-9)
        value, grad = 0.0, 0.0
        for k, p in enumerate(ps):
            last[k], slope = threshold(moved(p, x0 / y), last[k], kappa)
            value, grad = value + np.log(last[k]) / len(ps), grad - slope / len(ps)               # d ln r / d ln y_i
        out = np.zeros(len(z))
        for m, total in groups:
            out[m] = grad[m] - y[m] / total * grad[m].sum()
        return value, out

    res = minimize(f, np.log(np.maximum(x, 1e-6)), jac=True, method="L-BFGS-B", bounds=[(-16, 4)] * len(x0), options=dict(maxiter=200, ftol=1e-10, gtol=1e-6))
    return split(res.x), float(np.exp(res.fun))


def one_bin(seed):
    """One-bin comparison: the division found by descent against the L1 problem solved as a cone program."""
    import cvxpy as cp
    p = ex.toy(400 + seed, n=6, size=1)
    x0 = np.random.default_rng(seed).dirichlet(np.ones(6))
    y, r = descend([p], x0, np.full(6, 1 / 6), 2.0)
    t = float(moved(p, x0 / y).t_all(r)[0])
    root = np.sqrt(p.noise[0] * x0)                                                     # sqrt(beta_i c_i / S)
    w = cp.Variable(6)
    problem = cp.Problem(cp.Minimize((1 + t) * cp.sum_squares(np.asarray(p.Z[0]).T @ w) + t * cp.square(cp.norm1(cp.multiply(root, w)))), [cp.sum(w) == 1])
    value = problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12) + t * p.lens[0]
    part = root * abs(w.value); part /= part.sum()
    return dict(seed=seed, r=r, r_cone=float(value / p.T[0]), largest_share_difference=float(np.max(abs(part - y))), bands_used=int(np.sum(part > 1e-4)))


def check():
    with ProcessPoolExecutor(ex.WORKERS) as pool:
        rows = list(pool.map(one_bin, range(12)))
    (ex.ROOT / "results" / "path7_design_check.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(json.dumps(r))

if __name__ == "__main__":
    check()
