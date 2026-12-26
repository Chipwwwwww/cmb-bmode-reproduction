"""Arb enclosures of the conditional scalar-gamma forecasts for Paper I.

Input decimals, including raw CAMB table entries, are interpreted as given.
This does not certify cosmology, sky coverage, the mission models, CAMB or
the correspondence of nonintegral mode counts to any map-level experiment.
Floating-point estimates only propose separation cuts and root locations.
"""
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from functools import lru_cache
import json
from math import factorial
from pathlib import Path

from flint import acb, arb, arb_mat, ctx
import mpmath as mp
import numpy as np
import path7_exact as ex

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"results"
WIDTHS = {"baseline": (".10", "1.4", ".13"), "wide": (".30", "2", ".21")}
MATRIX_BITS, INTEGRAL_BITS = 420, 100
INPUTS = ("instruments/bands.csv", "instruments/surveys.csv", "foregrounds/planck2018_xi_bb.csv",
          "derived/bb_nt0.txt")


def require(ok, msg):
    if not ok:
        raise ArithmeticError(str(msg))


def probability(q, a, n, above, tol="1e-12", *, signed=False, noncentral=None):
    """Bound P(sum a*chi2_n > q) or its complement by tilted inversion.

    For z = delta+i t, delta > 0, integrate over the positive half-line
    the real part of E exp(z*sign*(S-q)/sd)/z, divided by pi. The complex
    logarithm uses the analytic option for every complex neighborhood.
    The rational pole at zero automatically produces a nonfinite ball.
    For a noncentral term add (lambda/2) [(1-hz)^(-1)-1] to log M.
    Its real part decreases with |t|, so the central tail slope suffices.
    """
    q = arb(q)
    a, n = [arb(x) for x in a], [arb(x) for x in n]
    # Signed likelihood ratios are used only for specified simple pairs.
    # Reject a ball that cannot be distinguished from zero.
    require(len(a) == len(n) > 0 and all(x > 0 or x.is_zero() or (signed and x < 0) for x in a)
            and any(not x.is_zero() for x in a) and all(v > 0 for v in n), "invalid chi-square law")
    lam = [arb(0)]*len(a) if noncentral is None else [arb(x) for x in noncentral]
    require(len(lam) == len(a) and all(x >= 0 for x in lam), "invalid noncentrality")
    with ctx.workprec(INTEGRAL_BITS):
        target = arb(tol)
        sign = 1 if above else -1
        delta = arb(1)/4
        sd = (2*sum((v+2*w)*x*x for x, v, w in zip(a, n, lam))).sqrt()
        b = [(2*sign*x/sd, v/2) for x, v in zip(a, n) if not x.is_zero()]
        nc = [(2*sign*x/sd, w/2) for x, w in zip(a, lam) if not x.is_zero() and not w.is_zero()]
        require(all(1-delta*h > 0 for h, _ in b), "invalid tilt")
        offset = -sign*q/sd
        end = 4
        while True:
            # At t >= end, |M(delta+i t)| falls at least as fast as
            # (t/end)^(-slope). Also |delta+i t| >= t.
            log_abs, slope = offset*delta, arb(0)
            for h, shape in b:
                u = (end*h)**2
                v = (1-delta*h)**2 + u
                log_abs -= shape*v.log()/2
                slope += shape*u/v
            for h, half in nc:
                d = 1-delta*h
                log_abs += half*(d/(d*d+(h*end)**2)-1)
            remainder = log_abs.exp()/(slope*arb.pi())
            if remainder < target/4:
                break
            end *= 2
            require(end <= 2**19, "too slow for this inversion")

        def integrand(t, analytic):
            z = acb(delta)+acb(0, 1)*t
            value = z*offset
            for h, shape in b:
                value -= (1-z*h).log(analytic=analytic)*shape
            for h, half in nc:
                value += half*(1/(1-z*h)-1)
            return value.exp()/z

        integral = acb.integral(integrand, 0, end, rel_tol=target/16, abs_tol=target/16,
                                eval_limit=150000, depth_limit=250, use_heap=True)
        prob = integral.real/arb.pi()+arb(0, remainder.upper())
        require(prob.is_finite() and prob.rad() < 2*target, ("wide integral", prob, end))
        return prob, end, remainder


def interior_points(ball):
    """Two representable points proved to belong to the proposed ball.

    Arb lower() and upper() round outward. A sign change there need
    not bracket a root inside the ball later used in the calculation.
    Use inner points and verify set inclusion before testing signs.
    """
    delta = ball.rad()/2
    left, right = (ball.mid()-delta).mid(), (ball.mid()+delta).mid()
    require(left < right and ball.contains(left) and ball.contains(right),
            "could not resolve two internal sign witnesses")
    return left, right


def hermite_pair(n, x):
    a, b = arb(1), x
    for j in range(1, n):
        a, b = b, x*b-j*a
    return a, b


@lru_cache(None)
def nodes(n, bits):
    # Propose abscissae with mpmath, then isolate all roots of probabilists'
    # He_n by strict opposite signs on n disjoint intervals.
    with mp.workdps(120):
        roots = mp.gauss_quadrature(n, "hermite")[0]
        guess = [mp.nstr(x*mp.sqrt(2), 108) for x in roots]
    out = []
    for item in guess:
        x = arb(item)+arb(0, arb("1e-100"))
        require(not out or out[-1][0] < x, "overlapping nodes")
        left, right = interior_points(x)
        require(hermite_pair(n, left)[1]*hermite_pair(n, right)[1] < 0, "Hermite brackets")
        weight = factorial(n-1)/(n*hermite_pair(n, x)[0]**2)
        require(weight > 0, "nonpositive mass")
        out.append((x, weight))
    require(sum(w for _, w in out).contains(1), "weights")
    return out


def kernels(freq, synchrotron, model):
    if model == "none":
        return (arb_mat(len(freq), len(freq)), arb_mat(len(freq), len(freq)))
    sd, st, ss = map(arb, WIDTHS[model])
    k = arb("6.62607015e-25")/arb("1.380649e-23")
    def cmb(nu):
        x = k*nu/arb("2.7255")
        return (x.expm1()/x)**2/ x.exp()
    def second(rows):
        X = arb_mat([[w.sqrt()*v for v in row] for w, row in rows])
        return X.transpose()*X
    def index(width, ref):
        return second([(w, [(v/ref)**(width*z) for v in freq]) for z,w in nodes(17, ctx.prec)])
    ref = arb(353)
    temps = [(arb("19.6")+st*z,w) for z,w in nodes(9, ctx.prec)]
    require(all(x > 0 for x,_ in temps), "temperature support")
    d = second([(w, [(v/ref)**arb("2.53") * (k*ref/T).expm1()/(k*v/T).expm1()
                      * cmb(v)/cmb(ref) for v in freq]) for T,w in temps])
    s = second([(arb(1), [(v/synchrotron)**arb("-3.1")*cmb(v)/cmb(synchrotron) for v in freq])])
    def product(A,B):
        return arb_mat([[A[i,j]*B[i,j] for j in range(len(freq))] for i in range(len(freq))])
    return product(d,index(sd,ref)), product(s,index(ss,synchrotron))


def rows(item):
    with (ROOT/"data"/item).open() as stream:
        return list(csv.DictReader(stream))


def reference_powers(region):
    if region == "SO":
        return [(arb(28), arb("-.16")), (arb("1.6"), arb("-.93"))]
    if region == "BK":
        return [(arb("4.4"), arb("-.42")), (arb("1.4"), arb("-.6"))]
    out = []
    for key in ("A_d_353_uk2", "A_s_30_uk2"):
        pts = []
        for row in rows(INPUTS[2]):
            if row["region"] != region:
                continue
            if arb(row[key]) <= 0:
                break
            pts.append((((arb(row["ell_lo"])+arb(row["ell_hi"]))/160).log(), arb(row[key]).log()))
        N = len(pts)
        sx,sy = (sum(z) for z in zip(*pts))
        a = (N*sum(x*y for x,y in pts)-sx*sy)/(N*sum(x*x for x,y in pts)-sx*sx)
        out.append((((sy-a*sx)/N).exp(), a))
    return out


class Bin:
    def __init__(self, lo, hi, U, N, lens, T, m, empty):
        self.lo, self.hi, self.U, self.N, self.lens, self.T, self.m = lo, hi, U, N, lens, T, m
        self.ones = arb_mat([[1]]*U.nrows())
        self.floor = arb(0) if empty else self.value(arb(0))[0]
        require(T > 0 and (empty or self.floor > 0), "nonpositive signal or unresolved overlap")

    def value(self, t):
        M = self.U*(1+t)+self.N*t
        v = M.solve(self.ones)
        a = 1/(self.ones.transpose()*v)[0,0]
        w = v*a
        slope = (w.transpose()*(self.U+self.N)*w)[0,0]+self.lens
        return a+t*self.lens, slope, w

    def enclose(self, r, guess):
        goal = r*self.T
        if goal <= self.floor:
            return arb(0)
        require(goal > self.floor, "ambiguous activation")
        u = arb(float(guess)) if guess > 0 else arb("1e-20")
        for _ in range(5):
            x, slope, _ = self.value(u)
            u = (u+(goal-x)/slope).mid()
            require(u > 0 and u.is_finite(), "root proposal left the active domain")
        trial = u+arb(0, u*arb("1e-32"))
        left, right = interior_points(trial)
        require(self.value(left)[0] < goal < self.value(right)[0],
                ("root not isolated", self.lo, trial, goal))
        return trial


def problem(name, model):
    s, = [r for r in rows(INPUTS[1]) if r["instrument"] == name]
    bands = [r for r in rows(INPUTS[0]) if r["instrument"] == name]
    lows = int(s["ell_min"])
    high = int(s["ell_max"])
    freq = [arb(r["nu_ghz"]) for r in bands]
    J,K = kernels(freq, arb(s["sync_ref_ghz"]), model)
    law = reference_powers(s["fg_region"])
    cmb = {}
    for line in (ROOT/"data"/INPUTS[3]).read_text().splitlines():
        if line.startswith("#"):
            continue
        l, a, b = line.split()
        cmb[int(l)] = (arb(a), arb(b))
    out = []
    for lo in range(lows, high+1):
        if lo >= 30 and (lo-30)%15:
            continue
        hi = lo if lo < 30 else min(lo+14, high)
        ells = range(lo, hi+1)
        dof = (hi+1)**2-lo**2
        mean = lambda func: sum((2*l+1)*func(l) for l in ells)/dof
        T = mean(lambda l: cmb[l][0])
        lens = mean(lambda l: cmb[l][1])*arb(s["A_L"])
        D, S = [mean(lambda l: 2*arb.pi()*a*(arb(l)/80)**b/(l*(l+1))) for a,b in law]
        U = J*(2*D)+K*(2*S)
        N = arb_mat(len(freq), len(freq))
        for i, row in enumerate(bands):
            depth, beam, knee, alpha = [arb(row[k]) for k in
                    ("noise_uk_arcmin", "fwhm_arcmin", "ell_knee", "alpha_knee")]
            white = (depth*arb.pi()/10800)**2
            sig2 = (beam*arb.pi()/10800)**2/(8*arb(2).log())
            red = lambda l: 1+(arb(l)/knee)**alpha if knee > 0 else arb(1)
            N[i,i] = white*mean(lambda l: red(l)*(sig2*l*(l+1)).exp())
        out.append(Bin(lo,hi,U,N,lens,T,arb(s["f_sky"])*dof, model == "none"))
    return out


def laws(p, bins, r):
    seeds = p.t_all(float(r))
    require(len(seeds)==len(bins), "wrong binning")
    t = [b.enclose(arb(r), v) for b,v in zip(bins,seeds)]
    return t, [b.m for b in bins]


def decimal_point(x):
    return format(float(x), ".17g")


def cut_test(t, n, bottom, median=False, q=None, *, signed=False):
    """Separate two quantiles by one number. No numerical CDF root is assumed."""
    if signed:
        require(q is not None and all(1+u > 0 for u in t), "signed check needs a cut and positive variances")
    c = [u/(1+u) for u in t]
    a0 = arb(".5" if median else ".05")
    a1 = arb(".05")
    if q is None:
        y, m = np.array(t, float), np.array(n, float)
        left = ex.quantile(float(a0), y/(1+y), m)
        right = ex.quantile(.95, y, m)
        q = decimal_point((left+right)*.5)
    f0, R0, _ = probability(arb(q),c,n,True,signed=signed)
    f1, R1, _ = probability(arb(q),t,n,False,signed=signed)
    if bottom:
        require(f0 > a0 and f1 > a1, ("lower separator",q,f0,f1))
    else:
        require(f0 < a0 and f1 < a1, ("upper separator",q,f0,f1))
    return dict(q=q, null_above=f0.str(18), alt_below=f1.str(18), cutoff=[R0,R1])


def bracket(p, bins, seed, median=False):
    result = []
    for lower in (True, False):
        r = str(Decimal(str(seed))*Decimal("0.99999999" if lower else "1.00000001"))
        t, n = laws(p, bins, r)
        row = cut_test(t, n, lower, median)
        row.update(r=r, active=sum(int(u>0) for u in t))
        if not median:
            # Direct checks on the sufficient fixed-pattern tail condition.
            c = [u/(1+u) for u in t]
            edge = sum(m*v for v,m in zip(c,n))+4*max(v.upper() for v in c)
            require(all(m >= 2 for m in n), "some count below two")
            row["mode_edge"] = edge.str(15)
        result.append(row)
    if not median:
        # Both t and the null critical value are increasing. The lower
        # separator bounds the latter from below throughout the bracket.
        require(arb(result[0]["q"]) > arb(result[1]["mode_edge"]), "unresolved fixed-pattern condition")
    return result


def power_at(p, bins, r):
    t,n = laws(p,bins,r)
    if not any(u > 0 for u in t):
        return dict(overlap=True, power=".05")
    c = [u/(1+u) for u in t]
    q0 = ex.quantile(.05, np.array(c, float), np.array(n, float))
    cuts, null, bounds = [], [], []
    for s in (-1,1):
        q = decimal_point(q0*(1+s*1.e-10))
        f,_,_ = probability(arb(q), c,n,True)
        require(s*(f-arb(".05")) < 0, ("power separator", q, f))
        cuts.append(q)
        null.append(f.str(18))
        bounds.append(probability(arb(q), t,n,True)[0])
    return dict(overlap=False, q=cuts, null=null, power=bounds[0].union(bounds[1]).str(16))


def certify(pair):
    import path7_scans as ps
    import path7_fixed as fx
    ctx.prec = MATRIX_BITS
    name, scene = pair
    seed = json.loads((RESULTS/"paper_i_forecast.json").read_text())[name][scene]
    spec = {"none": {"foreground": False}, "baseline": {}, "wide": fx.WIDE}
    p = ps.problem(name, **spec[scene])[0]
    b = problem(name, scene)
    values = [bin_.floor/bin_.T for bin_ in b]
    k = min(range(len(b)), key=lambda i: values[i])
    require(all(values[k] <= v for v in values if v is not values[k]), "overlap ambiguity")
    result = dict(overlap=values[k].str(18), limiting_bin=[b[k].lo,b[k].hi] if scene != "none" else None,
                  r95=bracket(p,b,seed["r95"]), upper50=bracket(p,b,seed["upper50"],median=True),
                  power001=power_at(p,b,".001"))
    print(name, scene, "overlap",result["overlap"], "power",result["power001"]["power"],flush=True)
    return name, scene, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--survey", choices=ex.NAMES)
    args = parser.parse_args()
    cases = [(name, scene) for name in ex.NAMES if not args.survey or args.survey == name
             for scene in ("none", "baseline", "wide")]
    result = dict(matrix_bits=MATRIX_BITS, integration_bits=INTEGRAL_BITS,
                  sha256={f:hashlib.sha256((ROOT/"data"/f).read_bytes()).hexdigest() for f in INPUTS},
                  forecasts={})
    with ProcessPoolExecutor(args.workers) as pool:
        for name, scene, row in pool.map(certify,cases):
            result["forecasts"].setdefault(name,{})[scene] = row
    if not args.survey:
        (RESULTS/"paper_i_interval.json").write_text(json.dumps(result,indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
