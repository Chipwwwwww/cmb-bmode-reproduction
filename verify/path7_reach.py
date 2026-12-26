import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import brentq
import path7_exact as ex
import path7_scans as ps
NAMES = ex.NAMES
OUT = ex.ROOT / "results" / "path7_reach.json"


def subset(p, keep):
    return ex.Bins(p.Z[keep], p.noise[keep], p.T[keep], p.lens[keep], p.modes[keep])


def one_spectrum(b, shift=0.0):
    """Factors Z_b (F_b = Z_b Z_b') of a foreground with one dust spectrum, index shifted by `shift`, and one synchrotron spectrum, at the measured amplitudes."""
    from bmode_hide import foregrounds as fg
    m, s = fg.ForegroundModel(), b.survey
    d = fg.dust_nodes(s.nu, m.beta_d + shift, m.temp_d, 0.0, 0.0)[0][:, :1]
    y = fg.sync_nodes(s.nu, m.beta_s, 0.0, s.sync_ref_ghz, m.s_curv)[0][:, :1]
    return np.array([np.hstack([np.sqrt(b.dust[k]) * d, np.sqrt(b.sync[k]) * y]) for k in range(len(b.T))])


def weights(p, r, Z):
    """t_b, and the variance of the best map of every bin for r = 0 and the foreground Z_b Z_b' in units of its variance for the foreground U_b."""
    t = p.t_all(r)
    w = p.best_all(t)[0]
    known = np.sum(p.noise * w ** 2, axis=1) + p.lens
    left = lambda q: np.sum(np.einsum("bij,bi->bj", q, w) ** 2, axis=1)
    return t, (known + left(Z)) / (known + left(p.Z))


def alarm(p, r, Z, level=0.05):
    """Probability that the test of r rejects r = 0 on the sky with r = 0 and foreground Z_b Z_b'; equal to `level` for Z_b Z_b' = U_b."""
    t, rho = weights(p, r, Z)
    if not t.any():
        return level
    c = t / (1 + t) / t.max()
    q = ex.quantile(level, c, p.modes)
    return ex.tail(q, c * rho, p.modes)


def peak(name):
    out = {}
    for label, foreground in (("baseline", True), ("no_foreground", False)):
        p, b = ps.problem(name, foreground=foreground)
        out[label] = {k: subset(p, keep).detectable() if keep.any() else None for k, keep in (("below 30", b.ell < 30), ("above 30", b.ell >= 30), ("all", b.ell > 0))}
    return out


def excess(name):
    p = ps.problem(name)[0]
    r = p.detectable()
    return {f"{a:.2f}": brentq(lambda f: alarm(p, r, np.sqrt(f) * p.Z) - a, 1.0, 100.0, xtol=1e-6) for a in (0.1, 0.5)}


def offset(name):
    p, b = ps.problem(name)
    r = p.detectable()
    rate = lambda x: alarm(p, r, one_spectrum(b, x))
    steps = [round(0.05 * k, 2) for k in range(-8, 9)]
    lo, hi = [brentq(lambda x: rate(x) - 0.05, 0.0, s * 1.2, xtol=1e-6) if rate(s * 1.2) > 0.05 else None for s in (-1, 1)]
    return dict(rate={str(x): rate(x) for x in steps}, harmless=[lo, hi])


def look(name, draws=40000, seed=11):
    """Scan of 24 values of r from r95/6 to 5 r95 on the least favourable sky r = 0, F = U."""
    p = ps.problem(name)[0]
    p.modes = np.maximum(1, np.rint(p.modes))  # calibrate cuts and simulate with the same integer counts
    rng, r95 = np.random.default_rng(seed), p.detectable()
    grid = np.append(np.geomspace(r95 / 6, 5 * r95, 24), r95)
    stat, cut, adjusted = np.zeros((draws, grid.size)), [], []
    T = np.array([p.t_all(r) for r in grid])
    W = np.array([p.best_all(t)[0] for t in T])                                      # (r, bin, band)
    for t in T:
        c = t / (1 + t)
        cut.append(ex.quantile(.05, c, p.modes))
        adjusted.append(ex.quantile(.05/(len(grid)-1), c, p.modes))
    for k in range(p.size):
        A = p.Z[k] @ p.Z[k].T + np.diag(p.noise[k]) + p.lens[k]
        var = np.einsum("ri,ij,rj->r", W[:, k], A, W[:, k])
        M = np.linalg.cholesky(A).T @ W[:, k].T / np.sqrt(var)                                          # unit variance maps, one column per r
        q, R = np.linalg.qr(M)                                                                             # only their correlations matter
        n = max(int(round(p.modes[k])), 1)
        if n >= R.shape[0]:                                                                                # Bartlett factor of a Wishart matrix; for few modes, the modes themselves
            m = R.shape[0]
            G = np.tril(rng.standard_normal((draws, m, m)), -1)
            G[:, range(m), range(m)] = np.sqrt(rng.chisquare(n - np.arange(m), size=(draws, m)))
            x = np.einsum("dij,ir->djr", G, R)
        else:
            x = np.einsum("dnj,jr->dnr", rng.standard_normal((draws, n, R.shape[0])), R)
        stat += T[:, k] / (1 + T[:, k]) * np.sum(x ** 2, axis=1)
    hit = stat > np.array(cut)
    return dict(fixed_r=float(hit[:, -1].mean()), any_r=float(hit[:, :-1].any(axis=1).mean()), draws=draws,
                bonferroni=float((stat[:, :-1] > adjusted[:-1]).any(axis=1).mean()),
                seed=seed, integer_r95=r95, search_grid=grid[:-1].tolist())


def correlation(s_beta, s_temp=1.4, lam2=2.0):
    """Smallest BB correlation between 217 and 353 GHz of dust with both auto-powers fixed to A times the diagonal of J that lies below Lambda^2 A J: 1 - Lambda^2 (1 - R_J), exact for two bands."""
    from bmode_hide import foregrounds as fg
    m = fg.ForegroundModel()
    F, w = fg.dust_nodes(np.array([217.0, 353.0]), m.beta_d, m.temp_d, s_beta, s_temp)
    J = (F * w) @ F.T
    if lam2 < 1:
        raise ValueError("matched auto-powers require lam2 >= 1")
    return max(-1.0, 1 - lam2 * (1 - J[0, 1] / np.sqrt(J[0, 0] * J[1, 1])))
WIDTH = 0.3                                                                                # full width / centre


def spectra(b, m, nu, width=None):
    """Factors sqrt(2 P w) a of the envelope at the frequencies nu; width: full widths of flat passbands (response to intensity, calibrated on the CMB)."""
    from bmode_hide import foregrounds as fg
    s = b.survey
    x, h = np.polynomial.legendre.leggauss(24)
    grid = nu[:, None] + (0 if width is None else width[:, None] / 2 * x[None])
    grid = np.broadcast_to(grid, (nu.size, 24))
    y = 6.62607015e-34 * grid * 1e9 / (1.380649e-23 * 2.7255)
    unit = h * grid**4 * np.exp(y) / np.expm1(y)**2                                        # dB/dT: weight of the CMB temperature
    unit = unit / unit.sum(1, keepdims=True)
    mean = lambda F: np.einsum("ij,ijk->ik", unit, F.reshape(nu.size, 24, -1))
    Fd, wd = fg.dust_nodes(grid.ravel(), m.beta_d, m.temp_d, m.s_beta, m.s_temp)
    Fs, ws = fg.sync_nodes(grid.ravel(), m.beta_s, m.s_beta_s, s.sync_ref_ghz, m.s_curv)
    return np.sqrt(m.lam2 * wd) * mean(Fd), np.sqrt(m.lam2 * ws) * mean(Fs)


def envelope_at(b, m, nu, width=None):
    D, S = spectra(b, m, nu, width)
    return [np.hstack([np.sqrt(b.dust[k]) * D, np.sqrt(b.sync[k]) * S]) for k in range(len(b.T))]


def passbands(name):
    from bmode_hide import foregrounds as fg
    from path7_products import LITEBIRD                                                    # published widths
    p, b = ps.problem(name)
    m, nu = fg.ForegroundModel(), b.survey.nu
    make = lambda width: ex.Bins([np.linalg.qr(z.T, mode="r").T for z in envelope_at(b, m, nu, width)], p.noise, p.T, p.lens, p.modes).detectable()
    out = {"single frequencies": make(None), f"width {WIDTH}": make(WIDTH * nu)}
    if name == "litebird2022":
        out["published widths"] = make(np.array([LITEBIRD[int(round(v))] for v in nu], float))
    return out


def gain(name, draws=300, seed=5):
    """Independent relative errors of the calibration (all emission) or of the centre (foreground only) of the bands, common to all modes: mean and 95th percentile of the false-alarm rate."""
    from bmode_hide import foregrounds as fg
    p, b = ps.problem(name)
    m, nu = fg.ForegroundModel(), b.survey.nu
    e, U = np.ones((nu.size, nu.size)), [z @ z.T for z in p.Z]
    up, down = envelope_at(b, m, nu * 1.0005), envelope_at(b, m, nu / 1.0005)
    slope = [((x - y)**2).sum(1) / (2 * np.log(1.0005))**2 for x, y in zip(up, down)]        # <(da/dln nu)^2>, times the power

    def rates(q, kind, size):
        """False-alarm rates of the test of problem q at its own r95."""
        rng, r = np.random.default_rng(seed), q.detectable()
        t = q.t_all(r)
        use = np.flatnonzero(t > 0)
        w = q.best_all(t)[0]
        c, n = t[use] / (1 + t[use]), q.modes[use]
        base = np.array([w[k] @ (np.diag(q.noise[k]) + q.lens[k] * e + q.Z[k] @ q.Z[k].T) @ w[k] for k in use])
        limit = ex.quantile(.05, c, n)
        x = []
        for _ in range(draws):
            d = 1 + size * rng.standard_normal(nu.size)
            Z = envelope_at(b, m, nu * d) if kind == "centre" else None
            var = [w[k] @ (np.diag(p.noise[j]) + (p.lens[j] * e + Z[j] @ Z[j].T if kind == "centre" else np.outer(d, d) * (p.lens[j] * e + U[j]))) @ w[k] for k, j in zip(use, use + p.size - q.size)]
            x.append(ex.tail(limit, c * np.array(var) / base, n))
        return dict(r95=r, mean=float(np.mean(x)), high=float(np.percentile(x, 95)),
                    se=float(np.std(x, ddof=1) / np.sqrt(draws)), draws=draws, seed=seed)

    out = {}
    for size in (0.0003, 0.001, 0.003, 0.01):
        for kind in ("gain", "centre"):
            extra = [size**2 * (np.diag(U[k]) + p.lens[k] if kind == "gain" else slope[k]) for k in range(p.size)]
            wide = ex.Bins([np.linalg.cholesky(U[k] + np.diag(extra[k] + 1e-13 * np.diag(U[k]))) for k in range(p.size)], p.noise, p.T, p.lens, p.modes)
            out[f"{kind} {size}"] = dict(ignored=rates(p, kind, size), included=rates(wide, kind, size))
            if name.startswith("litebird"):
                out[f"{kind} {size}"]["high"] = rates(subset(p, b.ell >= 30), kind, size)
    return out
PARTS = dict(peak=peak, excess=excess, offset=offset, look=look, bands=passbands, gain=gain)


def job(x):
    t0 = time.time()
    return x, PARTS[x[0]](x[1]), time.time() - t0


def main(parts):
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    with ProcessPoolExecutor(ex.WORKERS) as pool:
        for (part, name), value, seconds in pool.map(job, [(a, n) for a in parts or PARTS for n in NAMES]):
            out.setdefault(part, {})[name] = value
            print(f"{part:7s} {name:14s} {seconds:5.0f} s ", json.dumps(value, default=float)[:900], flush=True)
            OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
