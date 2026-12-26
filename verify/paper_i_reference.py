"""Independent Paper I forecasts, no production/project imports.

Read the CSV inputs and CAMB text. Use direct (B-A,A) eigenvalues, an
independent dust kernel and adaptive quadrature of the centered characteristic
function. No stored survey outputs, fitted thresholds or map weights enter.
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_hermitenorm, gammaincc, gammainccinv

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {"none": None, "baseline": (.10, 1.4, .13), "wide": (.30, 2., .21)}
NAMES = ("litebird2022", "litebird2026", "so_goal_opt", "so_base_pess", "s4_sat")
PER_GHZ = 6.62607015e-25 / 1.380649e-23
QUAD_STATS = []


def rows(file, **where):
    with (ROOT/"data"/file).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]


def amplitudes(region):
    if region == "SO":
        return [(28., -.16), (1.6, -.93)]
    if region == "BK":
        return [(4.4, -.42), (1.4, -.6)]
    table = rows("foregrounds/planck2018_xi_bb.csv", region=region)
    coeffs = []
    for component in ("A_d_353_uk2", "A_s_30_uk2"):
        x, y = [], []
        for item in table:
            if float(item[component]) <= 0:
                break
            x.append(np.log((float(item["ell_hi"])+float(item["ell_lo"]))/160))
            y.append(np.log(float(item[component])))
        slope = np.cov(x, y, ddof=0)[0, 1]/np.var(x)
        coeffs.append((np.exp(np.mean(y)-slope*np.mean(x)), slope))
    return coeffs


def kernel(nu, ref, widths, gaussian_index=False):
    """Nine discrete temperatures. Either 17 discrete index nodes or the
    analytic Gaussian index moment for a separate quadrature check.
    """
    if widths is None:
        empty = np.zeros((len(nu), len(nu)))
        return empty, empty
    sd, st, ss = widths
    def convert(freq):
        h = PER_GHZ*freq/(2*2.7255)
        return (np.sinh(h)/h)**2
    def corr(x, sigma):
        a = sigma*np.add.outer(np.log(x), np.log(x))
        if gaussian_index:
            return np.exp(.5*a*a)
        z, w = roots_hermitenorm(17)
        return np.exp(a[:, :, None]*z) @ (w/np.sqrt(2*np.pi))
    d = (nu/353)**2.53*convert(nu)/convert(353.)
    s = (nu/ref)**(-3.1)*convert(nu)/convert(ref)
    J = 0.
    z, w = roots_hermitenorm(9)
    for temp, mass in zip(19.6+st*z, w/np.sqrt(2*np.pi)):
        f = d*np.expm1(PER_GHZ*353/temp)/np.expm1(PER_GHZ*nu/temp)
        J += mass*np.outer(f, f)
    return J*corr(nu/353, sd), np.outer(s, s)*corr(nu/ref, ss)


def inputs(name):
    survey, = rows("instruments/surveys.csv", instrument=name)
    items = rows("instruments/bands.csv", instrument=name)
    nu, beam, depth, knee, alpha = [[float(row[k]) for row in items] for k in
                                    ("nu_ghz", "fwhm_arcmin", "noise_uk_arcmin", "ell_knee", "alpha_knee")]
    first, last = int(survey["ell_min"]), int(survey["ell_max"])
    ell, tensor, lens = np.loadtxt(ROOT/"data/derived/bb_nt0.txt").T[:, first:last+1]
    assert ell[0] == first and ell[-1] == last
    # Build the binning operator by grouping consecutive mode labels.
    group = np.where(ell < 30, ell, np.floor((ell-30)/15)+30)
    P = (group[None, :] == np.unique(group)[:, None])*(2*ell+1)
    counts = P.sum(axis=1)
    P = P/counts[:, None]
    noise = []
    for f, q, k, slope in zip(beam, depth, knee, alpha):
        red = (ell/k)**slope if k else 0
        deconv = np.exp(ell*(ell+1)*np.deg2rad(f/60)**2/(8*np.log(2)))
        noise.append(P @ (np.deg2rad(q/60)**2*(1+red)*deconv))
    D, S = [P @ (2*np.pi*amp*(ell/80)**tilt/(ell*(ell+1)))
            for amp, tilt in amplitudes(survey["fg_region"])]
    base = np.array([np.diag(v)+a*float(survey["A_L"]) for v, a in zip(np.array(noise).T, P @ lens)])
    return (np.array(nu), float(survey["sync_ref_ghz"]), base, P @ tensor, D, S,
            counts*float(survey["f_sky"]))


class Sum:
    """Independent adaptive inversion of a weighted chi-square law.

    Bound the omitted tail by the modulus at cutoff divided by the
    magnitude of its logarithmic slope in log frequency. The central
    modulus suffices as an upper bound even for noncentral terms.
    """
    def __init__(self, coeff, n, noncentral=None):
        pos = coeff > 0
        a, m = coeff[pos], n[pos]
        self.a, self.m = a, m
        lam = self.lam = np.zeros_like(m) if noncentral is None else noncentral[pos]
        self.mu = a @ (m + lam)
        self.sd = np.sqrt(2*a**2 @ (m+2*lam))
        self.b = a/self.sd
        lim = 4.
        while True:
            u = (2*lim*self.b)**2
            slope = .5*(u/(1+u)) @ m
            rem = np.exp(-.25*np.log1p(u) @ m) / (np.pi*slope)
            if rem < 1.e-14:
                break
            lim *= 2
            if lim > 2**20:
                raise ArithmeticError("slow decay")
        self.limit, self.rem = lim, rem

    def sf(self, q):
        if q <= 0:
            return 1.
        if len(self.a) == 1 and not self.lam.any():
            return float(gammaincc(self.m[0]/2, q/(2*self.a[0])))
        z = (q-self.mu)/self.sd
        def integrand(t):
            y = 2j*t*self.b
            log_phi = -.5*((np.log1p(-y)+y) @ self.m - (y*y/(1-y)) @ self.lam)
            return np.exp(log_phi-1j*t*z).imag/(np.pi*t)
        integral, estimate = quad(integrand, 0., self.limit, limit=350, epsabs=3e-12, epsrel=3e-12)
        QUAD_STATS.append((estimate, self.rem))
        if estimate > 3e-10:
            raise ArithmeticError(("integration error estimate", estimate))
        return .5+integral

    def isf(self, p):
        if len(self.a) == 1 and not self.lam.any():
            return float(2*self.a[0]*gammainccinv(self.m[0]/2, p))
        lo, hi = max(-self.mu/self.sd, -5.), 6.
        return self.mu+self.sd*brentq(lambda x: self.sf(self.mu+x*self.sd)-p, lo, hi, xtol=2e-12)


class Reference:
    def __init__(self, data, widths):
        nu, ref, base, T, dust, sync, self.n = data
        J, K = kernel(nu, ref, widths)
        J2, K2 = kernel(nu, ref, widths, True)
        self.kernel_difference = float(max(np.max(abs(x-y)/np.maximum(abs(y), 1e-200))
                                           for x, y in ((J, J2), (K, K2))))
        U = 2*(dust[:, None, None]*J + sync[:, None, None]*K)
        A = base+U
        inverse = np.linalg.inv(np.linalg.cholesky(A))
        v = inverse.sum(axis=2)
        self.signal = T[:, None, None]*v[:, :, None]*v[:, None, :]
        self.contaminant = inverse @ U @ inverse.transpose(0, 2, 1)
        self.contaminant = .5*(self.contaminant+self.contaminant.transpose(0, 2, 1))

    def values(self, r):
        return np.maximum(0., np.linalg.eigvalsh(r*self.signal-self.contaminant)[:, -1])

    def power(self, r, exclude=False):
        t = self.values(r)
        if not t.any():
            return 0. if exclude else .05
        null, alt = Sum(t/(1+t), self.n), Sum(t, self.n)
        if exclude:
            return 1-null.sf(alt.isf(.95))
        return alt.sf(null.isf(.05))

    def evaluate(self):
        def root(exclude, target):
            f = lambda r: self.power(r, exclude)-target
            hi = 1.e-3
            while f(hi) < 0:
                hi *= 2
            return brentq(f, 0., hi, xtol=2.e-15)
        r = root(False, .95)
        upper = root(True, .5)
        val, vec = np.linalg.eigh(r*self.signal-self.contaminant)
        v = vec[:, :, -1]
        t = np.maximum(0., val[:, -1])
        c = t/(1+t)
        rho = np.maximum(0., np.einsum("bi,bij,bj->b", v, self.contaminant, v))
        high = Sum(c, self.n).isf(.05)
        worst = Sum(c*(1-rho), self.n, self.n*rho/(1-rho)).sf(high)
        return dict(r95=r, upper50=upper, power001=self.power(.001), fixed_size=worst,
                    q_high=high, beta_integral_diff=self.kernel_difference)


def main():
    out = {}
    for name in NAMES:
        data = inputs(name)
        out[name] = {}
        for label, widths in SCENARIOS.items():
            result = Reference(data, widths).evaluate()
            out[name][label] = result
            print(name, label, result, flush=True)
    error, bound = np.max(QUAD_STATS, axis=0)
    out["integration"] = dict(calls=len(QUAD_STATS), max_quad_error_estimate=error, max_tail_bound=bound)
    (ROOT/"results/paper_i_reference.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
