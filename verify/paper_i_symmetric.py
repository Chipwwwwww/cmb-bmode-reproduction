"""Bound r95 if the same *covariance* ceiling also holds on the signal side.

Use integer independent modes only. The lower endpoint comes from a
particular simple pair with a signed likelihood ratio. It is not a claim
that the pair is least favorable. The upper endpoint uses the original
test. Only verified strict inequalities are used to assert bounds.
"""
from decimal import Decimal
import hashlib
import json

import numpy as np
from scipy.optimize import brentq
from flint import arb, ctx

import paper_i_interval as ci
from paper_i_interval import require, ex
import path7_scans as ps


def counts(name, bins):
    survey, = [row for row in ci.rows(ci.INPUTS[1]) if row["instrument"] == name]
    f = Decimal(survey["f_sky"])
    return [max(1,round(f*((b.hi+1)**2-b.lo**2))) for b in bins]


class Proposal:
    """Floating estimates, used only to find feasible trial parameters."""

    def __init__(self, p, n):
        self.p = p
        self.n = n
        A = p.Z @ p.Z.transpose(0,2,1) + p.lens[:,None,None]+p.noise[:,:,None]*np.eye(p.n)
        L = np.linalg.cholesky(A)
        u = np.linalg.solve(L,np.ones((len(L),p.n,1)))
        Z = np.linalg.solve(L,p.Z)
        g,R = np.linalg.eigh(Z @ Z.transpose(0,2,1))
        self.a = ((R.transpose(0,2,1) @ u)[:,:,0])**2
        self.g = np.maximum(g,0.)
        self.floors = np.array([p.best(i,0.)[1] for i in range(len(L))])

    def laws(self,r):
        vals, ns, rhos = [], [], []
        for P,a,g,f,m in zip(self.p.T*r,self.a,self.g,self.floors,self.n,strict=True):
            if P <= f:
                rhos.append(None)
                continue

            # A stationary direction for the Frobenius norm in whitened
            # coordinates is a useful guess. No optimality is assumed.
            def fit(lr):
                rho = np.exp(lr)
                h = g/(g+rho)
                return P*(a@h)*(a@(h/(g+rho)))-a@h**2

            rho = np.exp(brentq(fit,-50,30))
            h = g/(rho+g)
            den = a@(h/(g+rho))
            E, X, D2 = P*a.sum(), a@h**2/den, P*(a@h)**2/den
            d = np.sqrt(max(0.,(E+X)**2-4*D2))
            vals.extend([(E-X+d)/2,(E-X-d)/2])
            ns.extend([m,m])
            rhos.append(ci.decimal_point(rho))
        return np.asarray(vals), np.asarray(ns), rhos

    def objective(self,r):
        t,n,params = self.laws(r)
        a,b = quantile(t/(1+t),n,.95), quantile(t,n,.05)
        return a-b, (a+b)/2, params


def quantile(a,n,p):
    """Quick real-axis inversion for the proposal cut only, both signs."""
    sd = np.sqrt(2*n@a**2)
    grid = np.arange(.0125,16,.025)
    y = 2j*grid[:,None]*a/sd
    phi = np.exp(-.5*(np.log1p(-y)+y)@n)

    def cdf(z):
        return .5-np.sum(np.imag(phi*np.exp(-1j*grid*z))/grid)*.025/np.pi

    q = brentq(lambda z: cdf(z)-p,-4,4)
    return n@a+sd*q


def shifts(b, power, rho):
    """Eigenvalue changes for A versus A + P ee' - zz' with zz' <= U."""
    if rho is None:
        require(power <= b.floor,"invalid overlap")
        return []
    e,U = b.ones, b.U
    A = U+b.N+(e*e.transpose())*b.lens
    require(rho > 0, "rho must be positive")
    y = (U+A*rho).solve(e)
    den = (y.transpose()*U*y)[0,0]
    require(den > 0,"rank-one normalization")
    z = U*y*(1/den.sqrt())
    ae,az = A.solve(e),A.solve(z)
    E,X = power*(e.transpose()*ae)[0,0], (z.transpose()*az)[0,0]
    D2 = power*(e.transpose()*az)[0,0]**2
    rad = ((E+X)**2-4*D2).sqrt()
    up,down = (E-X+rad)/2,(E-X-rad)/2
    # Strict signs for the base cases in this paper. The unused degenerate
    # case would need explicit treatment of a zero eigenvalue.
    require(up > 0 and -1 < down < 0, "unresolved signed shifts")
    return [up,down]


def verify_lower(bins, n, r, rho, cut):
    t, m = [], []
    for b,v,s in zip(bins,n,rho,strict=True):
        diff = shifts(b,b.T*arb(r),None if s is None else arb(s))
        t.extend(diff)
        m.extend([v]*len(diff))
    return dict(r=r, rho=rho, **ci.cut_test(t,m,True,q=cut,signed=True))


def certify(name, guess):
    p,_ = ps.problem(name)
    bins = ci.problem(name,"baseline")
    n = counts(name,bins)
    require(n == np.maximum(np.rint(p.modes),1).astype(int).tolist(),"rounded counts")
    prop = Proposal(p,n)
    target = brentq(lambda r: prop.objective(r)[0],.2*guess,1.01*guess,xtol=1e-14)
    left = ci.decimal_point(target*(1-1.e-6))
    _,cut,rhos = prop.objective(float(left))
    lower = verify_lower(bins,n,left,rhos,ci.decimal_point(cut))
    right = ci.decimal_point(guess*(1+1.e-8))
    t,_ = ci.laws(p,bins,right)
    upper = dict(r=right, **ci.cut_test(t,n,False))
    print(name,"lower",left,"upper",right,"max improvement",float(1-arb(left)/arb(right)),flush=True)
    return dict(counts=n,lower=lower,upper=upper)


def main():
    seeds = json.loads((ci.RESULTS/"paper_i_forecast.json").read_text())
    with ctx.workprec(ci.MATRIX_BITS):
        result = dict(matrix_bits=ci.MATRIX_BITS, integration_bits=ci.INTEGRAL_BITS,
                      sha256={k:hashlib.sha256((ci.ROOT/"data"/k).read_bytes()).hexdigest()
                              for k in ci.INPUTS}, designs={})
        for name in ex.NAMES:
            result["designs"][name] = certify(name,seeds[name]["baseline"]["rounded"]["r95"])
    (ci.RESULTS/"paper_i_symmetric.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
