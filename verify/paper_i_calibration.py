"""Calibration stress tests and conservative tests for bounded errors.

Independent Gaussian draws are constant across bins and modes. Within
each draw the probability calculation conditions on the entire error.
The separate deterministic analysis requires a hard componentwise bound.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import path7_exact as ex
import path7_scans as ps
import paper_i_reference as ref
from bmode_hide import foregrounds as fg

OUT = ex.ROOT / "results/paper_i_calibration.json"
EPS, SEED, TRIALS = .001, 5, 4096
GRID = [0., 1., 10., 100., 1000.]


def node_bounds(b, eps):
    """Componentwise bound on |Z(nu')-Z(nu)| for fractional center errors.

    Use the monotonicity of x coth(x/2) and x/(1-exp(-x)) separately.
    Keep the individual columns in their original order (before any QR).
    """
    if not 0 <= eps < 1:
        raise ValueError("require 0 <= eps < 1")
    nu = b.survey.nu
    m = fg.ForegroundModel()
    D, wd = fg.dust_nodes(nu, m.beta_d, m.temp_d, m.s_beta, m.s_temp)
    S, ws = fg.sync_nodes(nu, m.beta_s, m.s_beta_s, b.survey.sync_ref_ghz)
    Z = np.concatenate([np.sqrt(m.lam2*b.dust[:, None, None]*wd)*D,
                        np.sqrt(m.lam2*b.sync[:, None, None]*ws)*S], axis=2)
    index, temp = fg.hermite(17)[0], fg.hermite(9)[0]
    beta = m.beta_d + m.s_beta*np.repeat(index, 9)
    temperature = m.temp_d + m.s_temp*np.tile(temp, 17)
    ss = m.beta_s+m.s_beta_s*index
    low, high = [ref.PER_GHZ*nu[:, None]*v for v in (1-eps, 1+eps)]
    thermo = lambda y: (y/2.7255)/np.tanh(y/(2*2.7255))-2
    dust = lambda y: (y/temperature)/(-np.expm1(-y/temperature))
    derivative = lambda y, z: np.column_stack(
        (beta+1+thermo(y)-dust(z), ss+thermo(y)))
    bound = np.maximum(abs(derivative(low, high)), abs(derivative(high, low)))
    return Z, Z*np.expm1(-np.log1p(-eps)*bound)


def vertices(n, eps):
    """Maxima of convex functions on a box occur at vertices."""
    return 1+eps*(2*((np.arange(1 << n)[:, None] >> np.arange(n)) & 1)-1)


def hard_variances(p, w, Z, delta, kind, eps):
    """Conservative null ceiling and foreground-free signal floor for each map."""
    noise = np.sum(p.noise*w*w, axis=1)
    if kind == "gain":
        D = vertices(p.n, eps)
        # Compute each vertex from the factor, avoiding cancellation in tiny powers.
        def cap(i):
            dw = D*w[i]
            return np.max(np.sum((dw@p.Z[i])**2, axis=1) + p.lens[i]*dw.sum(axis=1)**2)
        extra = np.array([cap(i) for i in range(p.size)])
        response = np.maximum(1.-eps*abs(w).sum(axis=1), 0.)**2
    elif kind == "centre":
        left = abs(np.einsum("bi,bij->bj", w, Z))
        loss = np.einsum("bi,bij->bj", abs(w), delta)
        extra = p.lens + np.sum((left+loss)**2, axis=1)
        response = np.ones(p.size)
    else:
        raise ValueError(kind)
    return noise+extra, noise+response*p.lens, response*p.T


def conservative(p, b, kind, eps=EPS):
    Z, delta = node_bounds(b, eps)
    penalty = (eps**2*(np.sum(p.Z**2, axis=2)+p.lens[:, None]) if kind == "gain"
               else np.sum(delta**2, axis=2))
    rows = []
    for k in GRID:
        # The diagonal term only chooses a map. The bounds below set its size.
        guide = ex.Bins(p.Z, p.noise+k*penalty, p.T, p.lens, p.modes)
        r = guide.detectable()
        w = guide.best_all(guide.t_all(r))[0]
        a, base, T = hard_variances(p, w, Z, delta, kind, eps)
        envelope = np.maximum(0., a-base)
        test = ex.Bins(np.sqrt(envelope)[:, None, None], base[:, None], T, 0*p.lens, p.modes)
        threshold = test.detectable()
        t = np.maximum(0., (base+threshold*T)/a-1)
        c = t/(1+t)
        check = ref.Sum(t, p.modes).sf(ref.Sum(c, p.modes).isf(.05))
        if abs(check-.95) > 2e-8:
            raise ArithmeticError(check)
        rows.append(dict(k=k, guide=r, threshold=threshold, power_check=check,
                         min_response=float(np.sqrt(min(T/p.T)))))
    return dict(best=min(rows, key=lambda row: row["threshold"]), grid=rows)


def random_errors(p, b, kind, previous, draws=TRIALS, eps=EPS):
    """Evaluate conditional rates from kernels built separately from the SED code."""
    r = p.detectable()
    t = p.t_all(r)
    w, _, scale = p.best_all(t)
    c = t/(1+t)
    critical = ex.quantile(.05, c, p.modes)
    rng = np.random.default_rng(SEED)
    noise = np.sum(p.noise*w*w, axis=1)
    kernel = lambda nu: ref.kernel(nu, b.survey.sync_ref_ghz, ref.SCENARIOS["baseline"])
    J, K = kernel(b.survey.nu)
    form = lambda y, M: np.sum((y@M)*y, axis=1)
    values, check = [], []
    for i in range(draws):
        d = 1+eps*rng.standard_normal(p.n)
        if np.any(d <= 0):
            raise ArithmeticError("nonpositive perturbed center or gain")
        if kind == "centre":
            J, K = kernel(b.survey.nu*d)
            y = w
        else:
            y = w*d
        actual = noise + p.lens*y.sum(axis=1)**2 + 2*(b.dust*form(y, J)+b.sync*form(y, K))
        coeff = c*actual/scale
        value = ex.tail(critical, coeff, p.modes)
        if i < 8:
            check.append(abs(value-ref.Sum(coeff, p.modes).sf(critical)))
        values.append(value)
    prefix_error = abs(np.mean(values[:previous["draws"]])-previous["mean"])
    if prefix_error > 2e-7 or max(check) > 2e-7:
        raise ArithmeticError((kind, prefix_error, max(check)))
    return dict(average=float(np.mean(values)), se=float(np.std(values, ddof=1)/np.sqrt(draws)),
                p95=float(np.quantile(values, .95)), trials=draws, seed=SEED, eps=eps,
                prefix_error=prefix_error, max_independent_tail_difference=max(check))


def survey(name):
    p, b = ps.problem(name)
    prev = json.loads((OUT.parent/"paper_i_replay.json").read_text())["reach"]["gain"][name]
    out = {}
    for kind in ("gain", "centre"):
        row = out[kind] = dict(hard=conservative(p, b, kind),
                                rms=random_errors(p, b, kind, prev[f"{kind} {EPS}"]["ignored"]))
        print(name, kind, row["rms"], row["hard"]["best"], flush=True)
    return name, out


if __name__ == "__main__":
    with ProcessPoolExecutor(ex.WORKERS) as pool:
        results = dict(pool.map(survey, ex.NAMES))
    OUT.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
