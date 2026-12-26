"""Independent application of the delivered map weights for Table I.

Run with Python 3.12 and NumPy 2.5.5, no project imports, TeX, or network.
After rendering the tables, from the work/export directory run
    python evidence/verify_projections.py > /tmp/projection-check.csv

Inputs are Tables I and VI plus weights.csv. This checks the effective-Gamma
experiment at the unrounded r95 in each row group. The supplied binned
tensor, residual lensing and Galactic reference powers are taken as given.
No map generation, fit of Galactic spectra or solution of the optimization
problem enters this check. Frequencies are in GHz, C_ell in microkelvin^2.
"""
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 2026122619
DRAWS = 400_000
BLOCK = 10_000
WIDTHS = {"none": None, "baseline": (.10, 1.4, .13), "wide": (.30, 2., .21)}
PER_GHZ = 6.62607015e-25 / 1.380649e-23
ARCMIN = np.pi / 10800


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tex_rows(name):
    for line in (HERE.parent/"tables"/(name+".tex")).read_text().splitlines():
        if "&" in line and not line.startswith(("Design", " & &")):
            yield [x.strip().strip("$") for x in line.removesuffix(r"\\").split("&")]


def instruments():
    bands = {}
    for name, key, *values in tex_rows("inputs"):
        if name:
            design = name
        bands.setdefault(design, {}).setdefault(key, []).extend(float(v) for v in values if v)
    for design, p, sky, ells, *other in tex_rows("thresholds"):
        spec = (bands["SO"] if design.startswith("SO-") else {}) | bands[design]
        freq, beam, depth = [np.array(spec[k]) for k in (r"\nu",r"\theta",r"\Delta")]
        knee = np.array(spec.get(r"\ell_k", np.zeros(int(p))))
        alpha = np.array(spec.get("a", np.zeros(int(p))))
        require(all(len(v)==int(p) for v in (freq,beam,depth,knee,alpha)), "Table VI")
        lo, hi = map(int,ells.split("--"))
        yield design, (freq,beam,depth,knee,alpha), float(sky), (lo,hi)


def normal(order):
    # The Jacobi matrix for the normalized probabilists' Hermite basis.
    off = np.diag(np.sqrt(np.arange(1,order)),1)
    roots, vectors = np.linalg.eigh(off + off.T)
    return roots, vectors[0]**2


def spectra(nu, reference, widths):
    """Rows are SED vectors with the square root of their probability mass."""
    if widths is None:
        return (np.zeros((1,len(nu))),)*2
    db, dt, ds = widths
    x, a = normal(17)
    y, b = normal(9)

    def thermodynamic(v):
        z = v*PER_GHZ/2.7255
        return (np.expm1(z)/z)**2 * np.exp(-z)

    g = thermodynamic(nu)
    radio = [(nu/reference)**(-3.1+ds*z)*np.sqrt(p) for z,p in zip(x,a,strict=True)]
    dust = []
    for z,p in zip(x,a,strict=True):
        for u,q in zip(y,b,strict=True):
            h = PER_GHZ / (19.6+dt*u)
            grey = np.expm1(353*h)/np.expm1(nu*h)
            dust.append((nu/353)**(2.53+db*z)*grey*np.sqrt(p*q))
    return np.array(dust)*g/thermodynamic(353), np.array(radio)*g/thermodynamic(reference)


def noise(ell, spec):
    _,beam,depth,knee,alpha = spec
    ell = ell[:,None]
    window = np.exp(ell*(ell+1)*(beam*ARCMIN)**2/(8*np.log(2)))
    red = np.zeros_like(window) if not knee.any() else (ell/knee)**alpha
    return np.average(window*(1+red),axis=0,weights=2*ell[:,0]+1)*(depth*ARCMIN)**2


def projected(rows, spec, sky, limits, bound):
    """Apply the exported weights to A and B, without constructing a new filter."""
    nu = spec[0]
    dust, radio = spectra(nu,30 if limits[0]==2 else 23,WIDTHS[bound])
    lo, hi = limits
    variances = []
    err = np.zeros(3)
    for row in rows:
        last = lo if lo < 30 else min(lo+14, hi)
        require((int(row["ell_lo"]),int(row["ell_hi"]))==(lo,last), "multipole range")
        ell = np.arange(lo,last+1)
        lo = last+1
        n = sky*np.sum(2*ell+1)
        require(abs(n-float(row["n"])) < 1.e-10, "mode count")
        w = np.array([float(row["w"+str(i+1)]) for i in range(len(nu))])
        gain = w.sum()
        require(abs(gain-1) < 1.e-11, "map response")
        diag = noise(ell,spec)
        lens = float(row["lens_Cl"])  # already includes the lensing residual fraction
        signal = float(row["r95"])*float(row["tensor_Cl"])
        factors = np.vstack((dust*np.sqrt(2*float(row["dust_Cl"])),
                             radio*np.sqrt(2*float(row["sync_Cl"]))))
        background = diag @ (w*w) + lens*gain**2
        a = background + np.sum((factors @ w)**2)
        b = background + signal*gain**2
        t, s = float(row["t"]), float(row["s"])
        require(t>0 and 0<a<b, "inactive or invalid bin")
        # Componentwise projections and a normwise backward-error check
        # of [(1+t)U+tN'-Pee^T]w=0. Use the factors above for variance,
        # avoiding subtractive cancellation in a dense quadratic form.
        u = factors.T @ factors
        m = t*(np.diag(diag)+lens)
        residual = ((1+t)*u + m - signal) @ w
        scale = ((1+t)*np.linalg.norm(u,np.inf)+np.linalg.norm(m,np.inf)
                 + len(w)*signal)*np.max(abs(w))
        err = np.maximum(err, [abs(a/s-1),abs(b/(s*(1+t))-1),np.max(abs(residual))/scale])
        coeff = float(row["score_coefficient"])
        require(abs(coeff*s*(1+t)/(n*t)-1)<5.e-12, "score coefficient")
        variances.append([n,coeff*a/n,coeff*b/n])
    require(lo==hi+1, "missing high multipoles")
    require(max(err[:2])<5.e-10 and err[2]<5.e-11, f"projection residuals {err}")
    return np.array(variances).T, err


def hits(shapes, scales, cut, group, side):
    """Independent draws for each hypothesis and design, fixed stream per cell."""
    rng = np.random.Generator(np.random.PCG64DXSM([SEED,group,side]))
    total = 0
    for start in range(0,DRAWS,BLOCK):
        y = rng.gamma(shapes,2.,size=(min(BLOCK,DRAWS-start),len(shapes)))
        total += np.count_nonzero(np.sum(y*scales,axis=1)>cut)
    return int(total)


def main():
    with (HERE/"weights.csv").open() as f:
        weights = list(csv.DictReader(f))
    output = csv.writer(sys.stdout,lineterminator="\n")
    output.writerow(("design","bound","stream","r95","bins","max_null_rel","max_alt_rel",
                     "max_backward","draws_per_side","null_hits","alt_hits","size","power",
                     "nominal_se","size_z","power_z"))
    seen = group = 0
    se = np.sqrt(.05*.95/DRAWS)
    for design, spec, sky, bounds in instruments():
        for label in WIDTHS:
            rows = [r for r in weights if r["design"]==design and r["bound"]==label]
            seen += len(rows)
            require(len({(r["r95"],r["critical"]) for r in rows})==1, "inconsistent test")
            q = float(rows[0]["critical"])
            (n, a, b), err = projected(rows,spec,sky,bounds,label)
            null = hits(n/2,a,q,group,0)
            alt = hits(n/2,b,q,group,1)
            z = [(null/DRAWS-.05)/se, (alt/DRAWS-.95)/se]
            output.writerow((design,label,group,rows[0]["r95"],len(n),
                             *(f"{v:.6e}" for v in err),DRAWS,null,alt,null/DRAWS,alt/DRAWS,
                             f"{se:.9f}",*(f"{v:.4f}" for v in z)))
            require(max(map(abs,z))<5, f"inspect Monte Carlo tails for {design}, {label}: {z}")
            group += 1
    require(seen==len(weights) and group==15, "unmatched cases")


if __name__=="__main__":
    main()
