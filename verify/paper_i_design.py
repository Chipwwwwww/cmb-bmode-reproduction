"""Direct fixed-alpha power optimization, distinct from path7_design's distance.

Continuous inverse map variances at fixed total, with beam and knee unchanged.
The lower sensitivity bound uses an outer relaxation (one budget per bin),
evaluated numerically. The feasible end is checked by the independent reader.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import quad_vec
import path7_exact as ex
import path7_scans as ps
import paper_i_reference as ref

OUT = ex.ROOT/"results/paper_i_design.json"
MIN_SHARE = 1.e-6
STARTS = 4


def power(t, n):
    """Exact ROC expression at alpha=.05, evaluated in floating point."""
    if not np.any(t):
        return .05
    return ex.tail(ex.quantile(.05, t/(1+t), n), t, n)


def gradient(t, n):
    """Derivative of power wrt t, including motion of the size threshold.

    d beta / d t_i = n_i c_i density_alt,plus2i(q). The threshold term
    cancels 1/(1+t_i) of the derivative with fixed q.
    """
    on = t > 0
    if not on.any():
        return .05, np.zeros_like(t)
    a, m = t[on], n[on]
    c = a/(1+a)
    q = ex.quantile(.05, c, m)
    beta = ex.tail(q, a, m)
    sd = np.sqrt(2*(a*a) @ m)
    d = a/sd
    def integrand(u):
        z = 1-2j*u*d
        phi = np.exp(-.5*np.log(z) @ m - 1j*u*q/sd)
        return (phi/z).real/np.pi
    # Adaptive quadrature, with absolute central-modulus tail check.
    end = 4.
    while True:
        v = (2*end*d)**2
        decay = (.5*v/(1+v)) @ m
        if decay > 1 and end*np.exp(-.25*np.log1p(v) @ m)/(np.pi*(decay-1)) < 1.e-13:
            break
        end *= 2
        if end > 2**16:
            raise ArithmeticError("slow density tail for design gradient")
    dens, err = quad_vec(integrand, 0., end, epsrel=3e-10, epsabs=1e-11)
    if err > 1.e-8 or dens.min() < -1.e-9:
        raise ArithmeticError((err, dens.min()))
    g = np.zeros_like(t)
    g[on] = m*c*dens/sd
    return beta, g


def allocate(p, x0, x):
    """Original powers multiplied by old/new shares of the inverse variance."""
    return ex.Bins(p.Z, p.noise*x0/x, p.T, p.lens, p.modes)


def slopes(p, x, r):
    t = p.t_all(r)
    w, _, a = p.best_all(t)
    dt_dx = t[:, None] * p.noise * w**2/(a[:, None]*x)
    return t, dt_dx, r*p.T/a


def trial(p, x0, arg):
    x, r = np.array(arg[:-1]), np.exp(arg[-1])
    t, dt, dr = slopes(allocate(p, x0, x), x, r)
    beta, g = gradient(t, p.modes)
    return beta, np.r_[g@dt, g@dr]


def feasible_shares(y):
    """Keep the simplex floor after normalization, even at rounded vertices."""
    x = np.maximum(y/y.sum(), MIN_SHARE)
    x[np.argmax(x)] += 1.-x.sum()
    if x.min() < MIN_SHARE or abs(x.sum()-1.) > 5.e-16:
        raise ArithmeticError("failed to normalize shares")
    return x


def optimize(p, x0, x):
    """Joint problem in shares and log r. Return recomputed feasible sensitivity."""
    x = np.maximum(x, MIN_SHARE*2)
    x /= x.sum()
    initial = allocate(p, x0, x).detectable()
    @lru_cache(maxsize=8)
    def evaluate(z):
        return trial(p, x0, z)
    objective = np.r_[np.zeros(len(x)), 1.]
    total = np.r_[np.ones(len(x)), 0.]
    cons = [dict(type="eq", fun=lambda z: z@total-1, jac=lambda z: total),
            dict(type="ineq", fun=lambda z: evaluate(tuple(z))[0]-.95,
                 jac=lambda z: evaluate(tuple(z))[1])]
    fit = minimize(lambda z: (z[-1], objective), np.r_[x, np.log(initial)], jac=True,
                   constraints=cons, method="SLSQP", bounds=[(MIN_SHARE, 1.)]*len(x)+[(-14., 0.)],
                   options=dict(ftol=1.e-10, maxiter=180))
    y = fit.x[:-1]
    if abs(y.sum()-1) > 2.e-7 or np.min(y) < MIN_SHARE*.99:
        raise ValueError("infeasible shares")
    y = feasible_shares(y)
    r = allocate(p, x0, y).detectable()
    _, g = trial(p, x0, np.r_[y, np.log(r)])
    # Log-sensitivity improvement at the best vertex of the allowed simplex.
    gap = ((1-len(y)*MIN_SHARE)*g[:-1].max() + MIN_SHARE*g[:-1].sum() - y@g[:-1])/g[-1]
    return dict(r95=r, shares=y.tolist(), initial=initial, nit=int(fit.nit), status=fit.message,
                success=bool(fit.success), slope_gap=float(gap), threshold_residual=float(fit.x[-1]-np.log(r)))


def independent(data, x0, x, label="baseline"):
    nu, ref_freq, base, T, dust, sync, n = data
    i = np.arange(x0.size)
    lens = base[:, 0, 1]
    base = base.copy()
    base[:, i, i] = (base[:, i, i]-lens[:, None])*x0/x + lens[:, None]
    return ref.Reference((nu, ref_freq, base, T, dust, sync, n), ref.SCENARIOS[label])


def log_threshold(p, x0, x):
    """Implicit derivative of the actual log(r95), evaluated at a feasible ROC."""
    q = allocate(p, x0, x)
    r = q.detectable()
    beta, g = trial(p, x0, np.r_[x, np.log(r)])
    if abs(beta-.95) > 2.e-8 or g[-1] <= 0:
        raise ArithmeticError((beta, g[-1]))
    return np.log(r), -g[:-1]/g[-1]


def balanced(problems, x0, x, normalizer):
    """Minimize the larger r95 ratio relative to the original allocation.

    The constraints use implicit roots, avoiding flat power far from .95.
    """
    @lru_cache(maxsize=8)
    def ratios(z):
        values, jac = zip(*(log_threshold(p, x0, np.array(z)) for p in problems))
        return np.array(values)-np.log(normalizer), np.array(jac)
    x = np.maximum(x, 2*MIN_SHARE)
    x /= x.sum()
    unit = np.r_[np.zeros(len(x)), 1.]
    total = np.r_[np.ones(len(x)), 0.]
    def constraints(z):
        return z[-1]-ratios(tuple(z[:-1]))[0]
    def gradient_constraints(z):
        return np.column_stack([-ratios(tuple(z[:-1]))[1], np.ones(len(problems))])
    cons = [dict(type="eq", fun=lambda z: z@total-1, jac=lambda z: total),
            dict(type="ineq", fun=constraints, jac=gradient_constraints)]
    z0 = np.r_[x, max(ratios(tuple(x))[0])]
    fit = minimize(lambda z: (z[-1], unit), z0, jac=True, constraints=cons,
                   method="SLSQP", bounds=[(MIN_SHARE, 1.)]*len(x)+[(-15., 15.)],
                   options=dict(ftol=2.e-9, maxiter=140))
    y = fit.x[:-1]
    if abs(y.sum()-1.) > 1.e-7 or min(y) < .99*MIN_SHARE:
        raise ValueError("infeasible allocation")
    y = feasible_shares(y)
    ratio = np.exp(ratios(tuple(y))[0])
    return dict(shares=y.tolist(), r95=(ratio*normalizer).tolist(), ratio=ratio.tolist(),
                worst=max(ratio), status=fit.message, success=bool(fit.success), nit=int(fit.nit))


def relax(p, x0, r, start, cycles):
    """Upper tangent for t_b on every simplex, including its boundary."""
    y, top = start.copy(), np.full(p.size, np.inf)
    for _ in range(cycles):
        y = np.maximum(y, 1e-11)
        y /= y.sum(axis=1, keepdims=True)
        t, g, _ = slopes(allocate(p, x0, y), y, r)
        top = np.minimum(top, t + g.max(axis=1) - np.sum(g*y, axis=1))
        z = y*np.sqrt(np.maximum(g, 1e-300))
        y = z/z.sum(axis=1, keepdims=True)
    return top, y


def lower(p, x0, candidate):
    """Search for a nearby r with relaxed power strictly below .95.

    Any iterate supplies a numerical bound. Report a strictly subcritical
    point with a safety margin in power instead of a root rounded to .95.
    """
    y = np.tile(.7*np.array(candidate["shares"])+.3/p.n, (p.size, 1))
    r = candidate["r95"]*.97
    accepted = []
    for k in range(8):
        top, y = relax(p, x0, r, y, 170 if k == 0 else 45)
        beta, deriv = gradient(top, p.modes)
        if beta < .95-1e-5:
            check = ref.Sum(top, p.modes).sf(ref.Sum(top/(1+top), p.modes).isf(.05))
            if abs(check-beta) > 1e-8:
                raise ArithmeticError("relaxed ROC disagreement")
            accepted.append(dict(r=r, power=beta, independent=check, t_bound=top.tolist()))
            if beta > .94985:
                break
        q = allocate(p, x0, np.maximum(y, 1.e-12))
        _, _, dr = slopes(q, np.maximum(y, 1.e-12), r)
        r *= np.exp(np.clip((.94992-beta)/max(deriv @ dr, .06), -.1, .1))
    if not accepted:
        raise ArithmeticError("no subcritical relaxation point")
    return max(accepted, key=lambda d: d["r"])


def survey(name):
    p, b = ps.problem(name)
    x0 = b.survey.noise**-2
    x0 /= x0.sum()
    starts = [x0, np.ones(p.n)/p.n]+[np.random.default_rng(i).dirichlet(np.ones(p.n))
                                      for i in range(2, STARTS)]
    runs = [optimize(p, x0, x) for x in starts]
    # Retain failed starts. Saturation in the joint formulation can eliminate
    # the power gradient. Re-solve those starts with an implicit constraint.
    for i, run in enumerate(tuple(runs)):
        if not run["success"]:
            retry = balanced([p], x0, starts[i], np.array([runs[0]["initial"]]))
            r = retry["r95"][0]
            y = np.array(retry["shares"])
            _, d = log_threshold(p, x0, y)
            gap = y@d-(1-p.n*MIN_SHARE)*d.min()-MIN_SHARE*d.sum()
            runs.append(dict(r95=r, initial=run["initial"], slope_gap=gap,
                             retry_of=i, shares=y.tolist(), status=retry["status"],
                             success=retry["success"], nit=retry["nit"]))
    best = min((row for row in runs if row["success"]), key=lambda row: row["r95"])
    lo = lower(p, x0, best)
    x, r = np.array(best["shares"]), best["r95"]
    actual = independent(ref.inputs(name), x0, x).power(r)
    if abs(actual-.95) > 3e-8 or lo["r"] >= r:
        raise ArithmeticError((name, actual, lo["r"], r))
    wide = ps.problem(name, s_beta=.30, s_temp=2., s_beta_s=.21)[0]
    baseline, wide0 = p.detectable(), wide.detectable()
    both = [balanced([p, wide], x0, z, np.array([baseline, wide0])) for z in starts]
    compromise = min((row for row in both if row["success"]), key=lambda row: row["worst"])
    verify = [independent(ref.inputs(name), x0, np.array(compromise["shares"]), label).power(test_r)
              for label, test_r in zip(("baseline", "wide"), compromise["r95"])]
    if max(abs(x-.95) for x in verify) > 3e-8:
        raise ArithmeticError(verify)
    out = dict(name=name, frequencies=b.survey.nu.tolist(), initial=x0.tolist(), baseline=baseline,
               wide=wide0, balanced=compromise, balanced_check=verify,
               balanced_starts=[{k: v for k, v in s.items() if k != "shares"} for s in both],
               candidate=best, upper_check=actual, relaxed=lo,
               wide_given_design=allocate(wide, x0, x).detectable(),
               all_starts=[{k: v for k, v in s.items() if k != "shares"} for s in runs])
    print(name, "limits", lo["r"], r, "slope gap", best["slope_gap"], "success", [s["success"] for s in runs],
          "shares", x.round(4), flush=True)
    return out


def main(names):
    out = {}
    with ProcessPoolExecutor(ex.WORKERS) as pool:
        for res in pool.map(survey, names or ex.NAMES):
            out[res["name"]] = res
    if not names:
        OUT.write_text(json.dumps(out, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main(sys.argv[1:])
