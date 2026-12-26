"""Compute both panels of the power/separation figure, including independent checks."""
import json
import numpy as np
from scipy.stats import chi2

import path7_exact as ex
import path7_scans as ps
import paper_i_reference as ref
from paper_i_forecast import SCENARIOS

OUT = ex.ROOT/"results"
SERIES = (("litebird2022","none"), ("litebird2022","baseline"),
          ("litebird2022","wide"), ("s4_sat","baseline"))


def geometry():
    n, d1, d2, size = 18, 2.5, .36, .05
    t = d1-1
    c = t/d1
    q = c*chi2.isf(size,n)
    return dict(n=n, eigen=[d1,d2], size=size, threshold=q, power=chi2.sf(q/t,n))


def main():
    source = json.loads((OUT/"paper_i_forecast.json").read_text())
    data = dict(example=geometry(), curves=[])
    for name, model in SERIES:
        table = source[name][model]
        p,b = ps.problem(name, **SCENARIOS[model])
        check = ref.Reference(ref.inputs(name),ref.SCENARIOS[model])
        r = table["r95"]
        t = p.t_all(r)
        x = p.modes*ex.g(t)
        end = [int(hi) for lo,hi in b.bins]
        y = np.cumsum(x)/x.sum()
        grid = np.unique(np.r_[np.geomspace(.00005,.06,97),r,.001])
        beta = np.array([p.test(a) for a in grid])
        external = np.array([check.power(a) for a in grid])
        err = abs(beta-external).max()
        if (err > 2.e-8 or np.diff(beta).min() < -1.e-10 or
                abs(np.sqrt(sum(x))-table["kappa"]) > 1.e-10 or
                abs(sum(x[np.array(end)<30])/sum(x)-table["low_fraction"]) > 1.e-10):
            raise ArithmeticError((name,model,err,np.diff(beta).min()))
        data["curves"].append(dict(name=name, model=model, r=grid.tolist(), power=beta.tolist(),
                                   r95=r, last_ell=end, cumulative=y.tolist(), max_error=float(err)))
        print(name,model,len(grid),err,flush=True)
    (OUT/"paper_i_curves.json").write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
