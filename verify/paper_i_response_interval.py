"""Check additive uncertainties and bounded-response designs with Arb.

The shared Gaussian rms-error experiments are separate Monte Carlo summaries.
Here the foreground and instrument parameters are interpreted as in the base
table. Map coefficients are stored as explicit integers in units of 1e-15.
"""
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from functools import lru_cache
import json
from itertools import combinations

from flint import arb, arb_mat, ctx
import numpy as np

import paper_i_interval as ci
from paper_i_interval import require
import paper_i_calibration as plan
import path7_scans as ps

OUT = ci.RESULTS/"paper_i_response_interval.json"
UNITS = 10**15
CASES = {"noise 1%":(".01","0"), "lensing 5%":("0",".05"), "noise 1%, lensing 5%":(".01",".05")}


def background(bins, noise, lens):
    for b in bins:
        J = b.ones*b.ones.transpose()
        U = b.U+b.N*(2*noise)+J*(2*b.lens*lens)
        yield ci.Bin(b.lo,b.hi,U,b.N*(1-noise),b.lens*(1-lens),b.T,b.m,False)


def proposed(p,b,kind,row):
    Z,delta = plan.node_bounds(b,plan.EPS)
    cost = (plan.EPS**2*(np.sum(p.Z**2,axis=2)+p.lens[:,None]) if kind=="gain"
            else np.sum(delta**2,axis=2))
    guide = plan.ex.Bins(p.Z,p.noise+row["k"]*cost,p.T,p.lens,p.modes)
    w = guide.best_all(guide.t_all(row["guide"]))[0]
    result = []
    for v in w:
        num = [round(float(y)*UNITS) for y in v]
        num[int(np.argmax(abs(v)))] += UNITS-sum(num)
        result.append(num)
    return result


@lru_cache(None)
def basis(p):
    rows = np.arange(1<<p,dtype=np.int64)
    signs = [2*((rows>>i)&1)-1 for i in range(p)]
    return np.column_stack(signs+[signs[i]*signs[j] for i,j in combinations(range(p),2)])


def box(V,w,eps):
    """Enclose the exact maximum of w' D V D w by all vertex monomials.

    Each nonconstant coefficient has a signed integer approximation.
    The l1 residual covers *all* vertices, even an unresolved tie.
    """
    p = V.nrows()
    y = V*w
    s0 = (w.transpose()*y)[0,0]+eps**2*sum(w[i,0]**2*V[i,i] for i in range(p))
    coeff = [2*eps*w[i,0]*y[i,0] for i in range(p)]
    coeff += [2*eps**2*V[i,j]*w[i,0]*w[j,0] for i,j in combinations(range(p),2)]
    total = sum(abs(x) for x in coeff)
    if total.is_zero():
        return s0
    scale = max(1,round(2**56/float(total)))
    integers = [round(float(v*scale)) for v in coeff]
    require(sum(abs(c) for c in integers)<2**62,"unsafe vertex sum")
    best = int((basis(p)@np.array(integers,dtype=np.int64)).max())
    error = sum(abs(x-arb(u)/scale) for x,u in zip(coeff,integers,strict=True))
    return s0+arb(best)/scale+arb(0,error.upper())


def center_factors(name,eps):
    """Uncompressed SED columns with analytic frequency derivative bounds."""
    nu = [arb(r["nu_ghz"]) for r in ci.rows(ci.INPUTS[0]) if r["instrument"]==name]
    info, = [r for r in ci.rows(ci.INPUTS[1]) if r["instrument"]==name]
    ref = arb(info["sync_ref_ghz"])
    C = arb("6.62607015e-25")/arb("1.380649e-23")
    H = lambda x: x/(x/2).tanh()-2
    J = lambda x: x/(-(-x).expm1())
    def therm(n):
        x = C*n/arb("2.7255")
        return (x.expm1()/x)**2/x.exp()
    def columns(dust):
        pairs = []
        for u,a in ci.nodes(17,ctx.prec):
            temps = ci.nodes(9,ctx.prec) if dust else [(arb(0),arb(1))]
            for v,c in temps:
                T = arb("19.6")+arb("1.4")*v
                beta = (arb("2.53")+arb(".1")*u if dust else arb("-3.1")+arb(".13")*u)
                f = arb(353) if dust else ref
                zrow,erow = [],[]
                for n in nu:
                    z = (2*a*c).sqrt()*therm(n)/therm(f)*(n/f)**beta
                    if dust:
                        z *= (C*f/T).expm1()/(C*n/T).expm1()
                    lower,upper = C*n*(1-eps),C*n*(1+eps)
                    d1 = beta+H(lower/arb("2.7255"))-(J(upper/T) if dust else 0)
                    d2 = beta+H(upper/arb("2.7255"))-(J(lower/T) if dust else 0)
                    bound = (abs(d1)+abs(d2)+abs(abs(d1)-abs(d2)))/2
                    zrow.append(z)
                    erow.append(z*((1-eps)**(-bound)-1))
                pairs.append((zrow,erow))
        return tuple(arb_mat(list(q)) for q in zip(*pairs))
    kernels = [columns(d) for d in (True,False)]
    power = ci.reference_powers(info["fg_region"])
    return kernels,power


def center(b,kernels,power,w):
    p = w.nrows()
    wabs = arb_mat([[abs(w[i,0])] for i in range(p)])
    U = arb_mat(p,p)
    cap = b.lens
    for (Z,E),(a,h) in zip(kernels,power,strict=True):
        # The columns are stored transposed with the amplitude pulled out.
        f = lambda l: (2*l+1)*2*arb.pi()*a*(arb(l)/80)**h/(l*(l+1))
        C = sum(f(l) for l in range(b.lo,b.hi+1))/((b.hi+1)**2-b.lo**2)
        U += Z.transpose()*Z*C
        v,e = Z*w, E*wabs
        cap += C*sum((abs(v[i,0])+e[i,0])**2 for i in range(v.nrows()))
    require(all(U[i,j].overlaps(b.U[i,j]) for i in range(p) for j in range(p)),
            "uncompressed columns do not reproduce the ceiling")
    return cap


def response_laws(name,bins,kind,weights):
    eps = arb(".001")
    require(kind in ("gain","centre"),"unknown error model")
    if kind=="centre":
        Z,laws = center_factors(name,eps)
    coeff = []
    for b,v in zip(bins,weights,strict=True):
        require(len(v)==b.U.nrows() and all(type(i)==int for i in v) and sum(v)==UNITS,
                "unit response not exact")
        w = arb_mat([[arb(y)/UNITS] for y in v])
        noise = (w.transpose()*b.N*w)[0,0]
        if kind=="gain":
            cap = box(b.U+(b.ones*b.ones.transpose())*b.lens,w,eps)
            resp = 1-eps*arb(sum(abs(y) for y in v))/UNITS
            require(resp>0,"gain could cancel the CMB")
        else:
            cap = center(b,Z,laws,w)
            resp = arb(1)
        require(cap > 0 and noise > 0, "unresolved variance")
        coeff.append((noise+cap,noise+resp**2*b.lens,resp**2*b.T))
    return coeff


def verify_endpoint(bins,coeff,r,lower,q=None):
    t = []
    for a,x,y in coeff:
        u = (x+y*arb(r))/a-1
        require(u>0 or u<=0,"ambiguous response sign")
        t.append(u if u>0 else arb(0))
    row = ci.cut_test(t,[b.m for b in bins],lower,q=q)
    score = [ci.decimal_point(b.m*u/((1+u)*a)) for b,u,(a,_,_) in zip(bins,t,coeff,strict=True)]
    return dict(r=r,active=sum(x>0 for x in t),score=score,**row)


def certify(name):
    ctx.prec = ci.MATRIX_BITS
    reference = json.loads(plan.OUT.read_text())[name]
    replay = json.loads((ci.RESULTS/"paper_i_replay.json").read_text())
    seeds, = [z for z in replay["scans_known"] if z["instrument"]==name]
    p,b = ps.problem(name)
    bins = ci.problem(name,"baseline")
    out = {}
    for key,(noise,lens) in CASES.items():
        alt = list(background(bins,arb(noise),arb(lens)))
        model = ps.uncertain(p,float(noise),float(lens))
        out[key] = ci.bracket(model,alt,seeds[key])
    for kind in ("gain","centre"):
        best = reference[kind]["hard"]["best"]
        w = proposed(p,b,kind,best)
        coeff = response_laws(name,bins,kind,w)
        ends = []
        for low in (True,False):
            r = str(Decimal(str(best["threshold"]))*Decimal("0.99999999" if low else "1.00000001"))
            ends.append(verify_endpoint(bins,coeff,r,low))
        out[kind] = dict(k=best["k"],weights=w,bracket=ends)
        print(name,kind,ends[-1]["r"],flush=True)
    return name,out


if __name__=="__main__":
    with ProcessPoolExecutor(min(4,ci.ex.WORKERS)) as pool:
        result = dict(pool.map(certify,ci.ex.NAMES))
    OUT.write_text(json.dumps(dict(units=UNITS,designs=result),indent=1,allow_nan=False)+"\n")
