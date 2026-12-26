"""A continuous-design lower bound and feasible upper bounds with Arb.

For a test r, each bin may spend the entire inverse-variance budget
independently. Bound its scalar t by a dual Cauchy--Schwarz witness.
No optimizer status, concavity or iteration convergence is trusted.
"""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np
from flint import arb, arb_mat, ctx
import paper_i_interval as ci
import paper_i_design as solver
import path7_scans as ps

UNITS = 10**14
OUT = ci.RESULTS/"paper_i_design_interval.json"


def original(name):
    d = [arb(row["noise_uk_arcmin"])**-2 for row in ci.rows(ci.INPUTS[0]) if row["instrument"] == name]
    return [x/sum(d) for x in d]


def quantize(shares):
    w = [max(int(round(float(x)*UNITS)), UNITS//10**6) for x in shares]
    w[int(np.argmax(w))] += UNITS-sum(w)
    ci.require(min(w) >= UNITS//10**6 and sum(w) == UNITS, "not a feasible design")
    return w


def candidate(name, model, shares, seed):
    spec = {} if model == "baseline" else dict(s_beta=.3, s_temp=2., s_beta_s=.21)
    p,_ = ps.problem(name, **spec)
    bins, old = ci.problem(name, model), original(name)
    new = [arb(v)/UNITS for v in shares]
    ci.require(sum(shares) == UNITS and min(shares) >= UNITS//10**6, "invalid share counts")
    for b in bins:
        for i,(s0,s) in enumerate(zip(old,new,strict=True)):
            b.N[i,i] *= s0/s
    p = solver.allocate(p,np.array(old,float),np.array(new,float))
    return ci.bracket(p,bins,seed)


def multipliers(p, orig, t, guide, steps=600):
    """Propose positive shares for each bin by reweighting. They need
    not be feasible, because the dual certificate uses any vector."""
    y = np.tile(.7*np.array(guide)+.3/p.n, (p.size,1))
    weights = np.sqrt(p.noise*orig)
    for _ in range(steps):
        w = solver.allocate(p,orig,y).best_all(t)[0]
        y = np.maximum(weights*np.abs(w),1.e-17)
        y /= y.sum(axis=1,keepdims=True)
    return y


def dual(b, old, upper, y, initial):
    """Certify x_b(upper) >= L*upper+1/D for every allocation.

    D = lambda'Q lambda + max_i (1-(Q lambda)_i)^2/(upper*eta_i).
    """
    # Hold Q lambda fixed as upper changes. This makes the bound monotone.
    Q = b.U*(1+initial)
    eta = [b.N[i,i]*x for i,x in enumerate(old)]
    M = arb_mat(Q)
    for j,a in enumerate(eta):
        M[j,j] += initial*a/arb(y[j])
    v = M.solve(b.ones)
    w = b.ones-Q*v
    residual = max((w[j,0]**2/(upper*a)).upper() for j,a in enumerate(eta))
    D = (v.transpose()*Q*v)[0,0]*(1+initial)/(1+upper)+residual
    ci.require(D > 0, "nonpositive dual cost")
    return upper*b.lens+1/D


def lower(name, row):
    bins, old = ci.problem(name,"baseline"), original(name)
    seed = row["relaxed"]
    p,_ = ps.problem(name)
    t = np.array(seed["t_bound"])
    y = multipliers(p, np.array(old,float), t, row["candidate"]["shares"])
    r = arb(str(seed["r"]))
    witnesses, top = [], []
    for b, trial, allocation in zip(bins,t,y,strict=True):
        a = [ci.decimal_point(v) for v in allocation]
        initial = ci.decimal_point(trial)
        # Production t values are trial points only. Record exactly the
        # decimal proposals for which the inequalities have passed.
        for margin in (1.e-8, 1.e-7, 1.e-6, 1.e-5, 1.e-4, 1.e-3, .01, .1):
            z = ci.decimal_point(trial*(1.+margin))
            gap = dual(b,old,arb(z),a,arb(initial))/(r*b.T)-1
            if gap > 0:
                break
        ci.require(gap > 0, ("failed dual witness",name,b.lo,gap))
        witnesses.append(dict(bin=[b.lo,b.hi], u=z, y=a, initial=initial, gap=gap.str(12)))
        top.append(arb(z))
    proof = ci.cut_test(top,[b.m for b in bins],True)
    return dict(r=str(seed["r"]), proof=proof, witnesses=witnesses)


def check(name, data):
    """Fresh verification from the decimal witnesses alone, without SLSQP."""
    ctx.prec = ci.MATRIX_BITS
    bins, old = ci.problem(name,"baseline"), original(name)
    low = data["lower"]
    r = arb(low["r"])
    top = []
    for b, item in zip(bins,low["witnesses"],strict=True):
        ci.require([b.lo,b.hi] == item["bin"], "bin mismatch")
        u = arb(item["u"])
        ci.require(u > 0 and len(item["y"]) == len(old), "malformed proposal")
        gap = dual(b,old,u,item["y"],arb(item["initial"]))/(r*b.T)-1
        ci.require(gap > 0 and arb(item["gap"]).contains(gap), ("invalid dual", name,b.lo,gap))
        top.append(u)
    ci.cut_test(top,[b.m for b in bins],True,q=low["proof"]["q"])
    for key in ("candidate","balanced"):
        x = data[key]["shares"]
        ci.require(len(x) == len(old) and all(type(v) is int for v in x)
                   and sum(x)==UNITS and min(x) >= UNITS//10**6, "infeasible shares")
        for choice in ("baseline", "wide"):
            endpoints = data[key][choice]
            ci.require(len(endpoints)==2 and arb(endpoints[0]["r"]) < arb(endpoints[1]["r"]), "unordered")
            model = ci.problem(name,choice)
            for b in model:
                for i,d in enumerate(x):
                    b.N[i,i] *= old[i]*UNITS/d
            # Any positive starting points suffice for the interval sign checks.
            spec = {} if choice == "baseline" else dict(s_beta=.30, s_temp=2., s_beta_s=.21)
            p,_ = ps.problem(name, **spec)
            p = solver.allocate(p, np.array(old,float), np.array(x,float)/UNITS)
            for j, d in enumerate(endpoints):
                t,n = ci.laws(p,model,d["r"])
                ci.cut_test(t,n,j==0,q=d["q"])
    ci.require(r < arb(data["candidate"]["baseline"][0]["r"]), "lower and feasible conflict")
    return True


def survey(name):
    ctx.prec = ci.MATRIX_BITS
    row = json.loads(solver.OUT.read_text())[name]
    low = lower(name,row)
    data = dict(lower=low)
    for k in ("candidate","balanced"):
        x = quantize(row[k]["shares"])
        targets = [row[k]["r95"],row["wide_given_design"]] if k=="candidate" else row[k]["r95"]
        data[k] = dict(shares=x, baseline=candidate(name,"baseline",x,targets[0]),
                       wide=candidate(name,"wide",x,targets[1]))
    check(name,data)
    print(name,low["r"],data["candidate"]["baseline"][1]["r"],low["proof"],flush=True)
    return name,data


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        out = dict(pool.map(survey, ci.ex.NAMES))
    OUT.write_text(json.dumps(dict(share_denominator=UNITS, designs=out),indent=1,allow_nan=False)+"\n")
