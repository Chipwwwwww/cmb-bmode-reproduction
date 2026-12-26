"""Rebuild the primary tables and compare to the independent matrix calculation.

Run paper_i_reference.py first. The recorded discrepancies include every
combination of the five surveys and three foreground environments.
"""
import json
import numpy as np
import path7_exact as ex
import path7_fixed as fixed
import path7_scans as ps

OUT = ex.ROOT / "results"
SCENARIOS = {"none": dict(foreground=False), "baseline": {}, "wide": fixed.WIDE}
COMPARE = {"r95": (3.e-8, 1.e-14), "upper50": (3.e-8, 1.e-14), "power001": (0., 2.e-8),
           "fixed_size": (0., 2.e-8), "q_high": (3.e-8, 1.e-12)}


def rates(p):
    r = p.detectable()
    t = p.t_all(r)
    n = p.modes
    c = t/(1+t)
    q, size, _ = fixed.rates(p, r)
    upper = p.excludable()
    frozen = ex.FrozenUpper(p, upper)
    s = p.t_all(upper)
    median_check = ex.tail(frozen.critical(upper), s/(1+s), n)
    if abs(median_check-.5) > 2.e-8 or abs(p.test(r)-.95) > 2.e-8:
        raise ArithmeticError("failed size or median cross-check")
    i = int(np.argmax(n*ex.g(t)))
    weights = p.best(i, t[i])[0]
    obs = dict(r95=r, upper50=upper, power001=p.test(.001), fixed_size=size, q_high=q,
               median_check=median_check, fixed_edge=float(n@c+4*c.max()), n_min=float(n[t > 0].min()),
               kappa=float(np.sqrt(n @ ex.g(t))), active=int((t>0).sum()), peak=i, peak_weights=weights.tolist(),
               low_fraction=float(sum((n*ex.g(t))[:28])/(n @ ex.g(t))) if p.size > 28 else 0.)
    assert obs["fixed_edge"] < q and obs["n_min"] >= 2.
    return obs


def comparison(current, reference):
    delta = {}
    for k, (rel, abs_tol) in COMPARE.items():
        x, y = current[k], reference[k]
        if not np.isclose(x, y, rtol=rel, atol=abs_tol):
            raise ArithmeticError((k, x, y))
        delta[k] = abs(x-y)
    return delta


def main():
    out, errors = {}, []
    ref = json.loads((OUT/"paper_i_reference.json").read_text())
    for name in ex.NAMES:
        row = out[name] = {}
        for label, model in SCENARIOS.items():
            p, b = ps.problem(name, **model)
            obs = row[label] = rates(p)
            obs["peak_bin"] = list(b.bins[obs["peak"]])
            errors.append(comparison(obs, ref[name][label]))
            if label == "baseline":
                integer = ex.Bins(p.Z, p.noise, p.T, p.lens, np.maximum(1., np.rint(p.modes)))
                obs["rounded"] = rates(integer)
                keep = [i for i, (a, _) in enumerate(b.bins) if a >= 30]
                high = ex.Bins(*(v[keep] for v in (p.Z, p.noise, p.T, p.lens, p.modes)))
                obs["no_low_ell"] = high.detectable()
            print(name, label, "r95 %.12g  excluded %.12g  power %.8g  fixed %.8g" %
                  (obs["r95"], obs["upper50"], obs["power001"], obs["fixed_size"]), flush=True)
    out["max_abs_reference_difference"] = {k: max(d[k] for d in errors) for k in COMPARE}
    print(out["max_abs_reference_difference"])
    (OUT/"paper_i_forecast.json").write_text(json.dumps(out, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
