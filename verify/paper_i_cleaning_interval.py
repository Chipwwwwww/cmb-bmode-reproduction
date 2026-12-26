"""Enclose the Table II cleaning comparisons and the fixed-pattern tail.

All endpoints are rechecked from the decimal inputs. Point estimates are
used only as proposals. The fixed-pattern check covers the true Gaussian
threshold and critical value throughout the entire certified bracket.
"""
from decimal import Decimal
import json

from flint import arb, arb_mat, ctx

import paper_i_interval as ci
from paper_i_interval import require
from paper_i_symmetric import counts
import path7_scans as ps

OUT = ci.RESULTS / "paper_i_cleaning_interval.json"
METHODS = {"ilc": ("none", 0), "two": ("mean spectra", 2), "three": ("+ dust index", 3)}


def template_columns(name):
    """Unit CMB, dust, synchrotron, and the dust-index derivative."""
    nu = [arb(r["nu_ghz"]) for r in ci.rows(ci.INPUTS[0]) if r["instrument"] == name]
    survey, = [r for r in ci.rows(ci.INPUTS[1]) if r["instrument"] == name]
    ref = arb(survey["sync_ref_ghz"])
    h = arb("6.62607015e-25") / arb("1.380649e-23")
    d0, T = arb(353), arb("19.6")

    def g(v):
        x = h*v/arb("2.7255")
        return x.expm1()**2/(x*x*x.exp())

    rows = []
    for v in nu:
        dust = (v/d0)**arb("2.53") * (h*d0/T).expm1()/(h*v/T).expm1() * g(v)/g(d0)
        sync = (v/ref)**arb("-3.1") * g(v)/g(ref)
        rows.append([1, dust, sync, dust*(v/d0).log()])
    return rows


def constrained(b, F):
    """KKT solution of min w' A w with F' w = (1,0,...,0)'."""
    target = arb_mat([[1]]+[[0]]*(F.ncols()-1))
    # The omitted lens term is constant on the response constraint.
    V = b.N+b.U
    # Solve the augmented equations together. Separately multiplying
    # interval enclosures of V^-1 F and the multipliers loses precision.
    p, k = F.nrows(), F.ncols()
    matrix = arb_mat([[V[i,j] for j in range(p)]+[-F[i,j] for j in range(k)] for i in range(p)]
                     +[[F[i,j] for i in range(p)]+[0]*k for j in range(k)])
    sol = matrix.solve(arb_mat([[0]]*p+target.tolist()))
    w = arb_mat(sol.tolist()[:p])
    y = arb_mat(sol.tolist()[p:])
    primal, dual = F.transpose()*w-target, V*w-F*y
    require(all(abs(z) < arb("1e-65") for z in primal.entries()+dual.entries()), "KKT residual")
    u = (w.transpose()*b.U*w)[0, 0]
    total = (w.transpose()*V*w)[0, 0]+b.lens
    require(total > u > 0, "fixed map variance")
    return u, total, w


def positively(x):
    if x <= 0:
        return arb(0)
    require(x > 0, "undecided bin activation")
    return x


def bracket(seed, law):
    records = []
    for lower in (True, False):
        r = str(Decimal(str(seed))*Decimal("0.99999999" if lower else "1.00000001"))
        t, n = law(arb(r))
        stats = ci.cut_test(t, n, lower)
        records.append({"r": r, **stats})
    return records


def fixed_tail(bins, p, interval):
    """Noncentrality and scale enclosure using concavity in t.

    s(t) = x'(t) is nonincreasing. The numerator u(t)=x(t)-t*s(t)
    is nondecreasing for t>=0, hence rho(t)=u(t)/s(t) is nondecreasing.
    Bound c and (1-rho) separately for positive scale coefficients.
    Poisson coupling orders noncentrality. Bound q by two verified cuts.
    """
    states = []
    for i, rec in enumerate(interval):
        t, n = ci.laws(p, bins, rec["r"])
        ci.cut_test(t, n, i == 0, q=rec["q"])
        rhos = []
        for x, b in zip(t, bins, strict=True):
            if x.is_zero():
                # If the upper endpoint first activates this bin, zero
                # is a conservative lower bound for its noncentrality.
                rhos.append(arb(0))
                continue
            # Evaluate at points outside the enclosed root. Concavity
            # orders the true ratio even when a solve on the full interval
            # would lose all precision at very low multipoles.
            _, slope, w = b.value(x.lower() if i == 0 else x.upper())
            rho = (w.transpose()*b.U*w)[0, 0]/slope
            require(0 <= rho < 1, "bad foreground fraction")
            rhos.append(rho)
        states.append(([x/(1+x) for x in t], rhos))
    bounds = []
    for i, (c, rho) in enumerate(states):
        opposite_rho = states[1-i][1]
        q = interval[1-i]["q"]
        # Parameter combinations need not describe the same physical bin.
        scale = [y*(1-z) for y, z in zip(c, opposite_rho, strict=True)]
        lam = [m*r/(1-r) for m, r in zip(n, rho, strict=True)]
        size, R, tail = ci.probability(q, scale, n, True, noncentral=lam)
        bounds.append(dict(q=q, size=size.str(17), cutoff=R, tail_bound=tail.str(8)))
    require(arb(bounds[0]["size"]) < arb(bounds[1]["size"]) < arb(".05"), "tail order")
    return bounds


def compute(name, forecast, linear, interval):
    p, _ = ps.problem(name)
    bins = ci.problem(name, "baseline")
    cols = template_columns(name)
    out = {}
    for key, (tag, nnull) in METHODS.items():
        F = arb_mat([v[:nnull+1] for v in cols])
        maps = [constrained(b, F) for b in bins]

        def law(r):
            return ([positively((r*b.T-u)/v) for b,(u,v,_) in zip(bins,maps,strict=True)],
                    [b.m for b in bins])

        out[key] = bracket(linear["rows"][tag]["r95"], law)
    for what in ("no_low_ell", "rounded"):
        n = counts(name, bins) if what=="rounded" else [b.m for b in bins]
        keep = [j for j, b in enumerate(bins) if what=="rounded" or b.lo >= 30]

        def law(r):
            t, _ = ci.laws(p, bins, r)
            return [t[j] for j in keep], [n[j] for j in keep]

        seed = forecast[what]["r95"] if what=="rounded" else forecast[what]
        out[what] = bracket(seed, law)
    out["fixed"] = fixed_tail(bins, p, interval["r95"])
    for i, endpoint in enumerate(out["fixed"]):
        # Prove that the *whole interval* rounds to the printed percentage.
        v = arb(endpoint["size"])*100
        printed = arb(f'{forecast["fixed_size"]*100:.3f}')
        require(abs(v-printed) < arb(".0005"), (name, "printed size", i, v))
    return out


def main():
    ctx.prec = ci.MATRIX_BITS
    load = lambda key: json.loads((ci.RESULTS/f"paper_i_{key}.json").read_text())
    base = load("forecast")
    linear = load("replay")["linear"]
    interval = load("interval")["forecasts"]
    result = {}
    for name in ci.ex.NAMES:
        result[name] = compute(name, base[name]["baseline"], linear[name+" baseline"], interval[name]["baseline"])
        print(name, [r["size"] for r in result[name]["fixed"]], flush=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
