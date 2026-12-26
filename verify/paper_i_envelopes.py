"""Sensitivity to spectral tails, marginal constraints and instrument choices.

No fitted foreground parameters. 'alarm' evaluates the unchanged baseline
test under a Gaussian null at a different upper endpoint. The r95 column
redesigns the test with that endpoint. Fractional mode forecasts only.
"""
from dataclasses import replace
import json
import numpy as np

import path7_exact as ex
import path7_fixed as fixed
import path7_reach as reach
import path7_scans as ps
import paper_i_reference as ref
from bmode_hide import foregrounds as fg, surveys, templates


def atoms(radius, sigma=.1):
    if not (radius >= sigma > 0):
        raise ValueError("the support must permit the variance")
    p = (sigma / radius)**2
    return np.array([-radius, 0., radius]), np.array([p/2, 1.-p, p/2])


def symmetric(b, radius, m=fg.ForegroundModel()):
    """Three-point dust index. Other marginals are held at their base values."""
    offset, mass = atoms(radius, m.s_beta)
    parts = [fg.dust_nodes(b.survey.nu, m.beta_d+shift, m.temp_d, 0., m.s_temp)
             for shift in offset]
    d = np.hstack([D * np.sqrt(q*v) for q, (D, v) in zip(mass, parts)])
    Y, q = fg.sync_nodes(b.survey.nu, m.beta_s, m.s_beta_s, b.survey.sync_ref_ghz)
    s = Y*np.sqrt(q)
    factors = [np.sqrt(m.lam2)*np.hstack([np.sqrt(a)*d, np.sqrt(h)*s])
               for a, h in zip(b.dust, b.sync)]
    z = np.linalg.qr(np.transpose(factors, (0, 2, 1)), mode="r").transpose(0, 2, 1)
    return ex.Bins(z, b.noise, b.T, b.survey.A_L*b.L, b.n)


def fitted_correlation(s_beta, s_temp):
    """2x2 dust covariance only. Construct the attaining F and a counterexample."""
    m = fg.ForegroundModel()
    D, q = fg.dust_nodes(np.array([217., 353.]), m.beta_d, m.temp_d, s_beta, s_temp)
    J = (D*q)@D.T
    U = m.lam2*J
    lower = reach.correlation(s_beta, s_temp, m.lam2)
    r = J[0, 1]/np.sqrt(J[0, 0]*J[1, 1])
    F = np.sqrt(J.diagonal()[:, None]*J.diagonal()[None, :])*[[1., lower], [lower, 1.]]
    assert np.linalg.eigvalsh(F).min() >= -1.e-14
    assert abs(np.linalg.eigvalsh(U-F).min()) < 1.e-14
    v = np.array([1., -1.])
    eps = .5/(v @ np.linalg.solve(U, v))
    anti = eps*np.outer(v, v)
    assert eps > 0 and np.linalg.eigvalsh(U-anti).min() > 0.
    return dict(r_kernel=r, r_min_matched=lower, kernel=J.tolist(), matched=F.tolist(),
                anti_amplitude=eps)


def beam_cases(name):
    s = surveys.load(name)
    models = dict(zero_width=replace(s, fwhm=np.zeros_like(s.fwhm)),
                  ten_percent_wider=replace(s, fwhm=s.fwhm*1.1),
                  ten_percent_narrower=replace(s, fwhm=s.fwhm*.9))
    total = (s.noise**-2).sum()**-.5
    if name == "litebird2026":
        models["depth_2.5"] = replace(s, noise=s.noise*(2.5/total))
    out = {"combined_depth": float(total)}
    for key, survey in models.items():
        b = surveys.bin_survey(survey, templates.load("nt0"))
        out[key] = ps.bins(b, fg.ForegroundModel()).detectable()
    return out


def direct_tail(name, target, radius=.5):
    """Independent null-law projection. Use the cosh moment, with no factor QR."""
    nu, refnu, base, T, dust, sync, n = data = ref.inputs(name)
    k = ref.Reference(data, ref.SCENARIOS["baseline"])
    lam, eig = np.linalg.eigh(target*k.signal-k.contaminant)
    t = np.maximum(0., lam[:, -1])
    c = t/(1.+t)
    q = ref.Sum(c, n).isf(.05)
    d, y = ref.kernel(nu, refnu, (0., 1.4, .13))
    z = np.log(nu/353.)
    f = (.1/radius)**2
    J = d*(1.-f+f*np.cosh(radius*np.add.outer(z,z)))
    nominal = ref.kernel(nu, refnu, ref.SCENARIOS["baseline"])[0]
    A = base+2.*(dust[:, None, None]*nominal + sync[:, None, None]*y)
    w = np.linalg.solve(np.linalg.cholesky(A).transpose(0, 2, 1), eig[:, :, -1:])
    actual = dust[:, None, None]*J + sync[:, None, None]*y
    def rate(scale):
        sig = (w.transpose(0, 2, 1)@(base+scale*actual)@w)[:, 0, 0]
        return ref.Sum(c*sig, n).sf(q)
    return dict(full_margin=rate(2.), uninflated=rate(1.))


def run(name):
    base, b = ps.problem(name)
    target = base.detectable()

    def sensitivity(p):
        return dict(r95=p.detectable(), alarm=reach.alarm(base, target, p.Z))

    tails = {f"{a:.1f}": sensitivity(symmetric(b, a)) for a in (.1, .3, .5, .8, 1.)}
    scatter = {f"{s:.2f}": sensitivity(ps.problem(name, s_beta=s)[0])
               for s in (0., .05, .1, .15, .2, .25, .3, .4)}
    margin = {f"{l:.1f}": sensitivity(ps.problem(name, lam2=l)[0]) for l in (1., 2., 4.)}
    check = direct_tail(name, target)
    if abs(check["full_margin"]-tails["0.5"]["alarm"]) > 1.e-8:
        raise ArithmeticError((name, check, tails["0.5"]))
    return dict(tails=tails, independent_check=check, scatter=scatter, margin=margin, beams=beam_cases(name),
                wide=sensitivity(ps.problem(name, **fixed.WIDE)[0]),
                laws=surveys.foreground_law(b.survey))


if __name__ == "__main__":
    rows = dict(correlation=dict(baseline=fitted_correlation(.1, 1.4), wide=fitted_correlation(.3, 2.)))
    for name in ex.NAMES:
        d = rows[name] = run(name)
        print(name, *[(k, round(v["r95"], 7), round(v["alarm"], 6)) for k, v in d["tails"].items()],
              d["beams"], flush=True)
    (ex.ROOT/"results/paper_i_envelopes.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
