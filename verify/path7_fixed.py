import json, pathlib, sys
import numpy as np
from scipy.optimize import brentq
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "verify")]
import path7_exact as ex
import path7_scans as ps
NAMES = ("litebird2022", "litebird2026", "so_goal_opt", "so_base_pess", "s4_sat")
WIDE = dict(s_beta=0.3, s_temp=2.0, s_beta_s=0.21)
OUT = ROOT / "results" / "path7_fixed.json"


def tail(q, c, n, lam):
    """P(sum_b c_b chi2_{n_b}(lam_b) > q), Imhof's formula with noncentralities."""
    c, n, lam = (np.asarray(x, float) for x in (c, n, lam))
    if c.shape != n.shape or c.shape != lam.shape or np.any(c < 0) or np.any(n <= 0) or np.any(lam < 0):
        raise ValueError("invalid chi-square parameters")
    c, n, lam = c[c > 0], n[c > 0], lam[c > 0]
    if not np.any(lam):
        return ex.tail(q, c, n)
    if q <= 0:
        return 1.0
    if np.all(c == c[0]):
        from scipy.stats import ncx2
        return float(ncx2.sf(q / c[0], n.sum(), lam.sum()))
    scale = np.sqrt(2 * np.sum(c**2 * (n + 2 * lam)))
    c, q = c / scale, q / scale
    x = lambda u: np.outer(u, c)
    log_size = lambda u: -np.sum(0.25 * n * np.log1p(x(u)**2) + 0.5 * lam * x(u)**2 / (1 + x(u)**2), axis=1)
    ladder = np.geomspace(1, 1e6, 121)
    end = ladder[min(np.searchsorted(-log_size(ladder), 34.0), 120)]
    if end >= 400:
        return ex.slow_tail(q, c, n, lam)
    u = np.linspace(0, end, 20001)
    phase = 0.5 * np.sum(n * np.arctan(x(u)) + lam * x(u) / (1 + x(u)**2), axis=1) - 0.5 * q * u
    val = np.empty_like(u)
    val[1:] = np.sin(phase[1:]) / u[1:] * np.exp(log_size(u[1:]))
    val[0] = 0.5 * np.sum((n + lam) * c) - 0.5 * q
    return float(np.clip(0.5 + np.trapezoid(val, u) / np.pi, 0, 1))


def statistic(p, r):
    """c_b, n_b, rho_b of the bins with t_b > 0."""
    t = p.t_all(r)
    on = np.where(t > 0)[0]
    rho = []
    for b in on:
        w = p.best(b, t[b])[0]
        u, s = np.sum((w @ p.Z[b])**2), w**2 @ p.noise[b] + p.lens[b] * w.sum()**2
        rho.append(u / (u + s))
    return t[on], p.modes[on], np.array(rho)


def rates(p, r, level=0.05):
    """Gaussian critical value and the false-alarm rate of the worst fixed pattern below the envelope."""
    t, n, rho = statistic(p, r)
    if not t.size:
        return 0.0, level, 0.0  # randomized test, no statistic
    c = t / (1 + t)
    q = brentq(lambda v: ex.tail(v, c, n) - level, *ex.bracket(c, n), xtol=1e-12 * np.sum(c * n))
    return q, tail(q, c * (1 - rho), n, n * rho / (1 - rho)), (c * n) @ rho / (c @ n)


def power(p, r, level=0.05):
    """Guaranteed power for fixed patterns if the critical value is the upper quantile of the worst fixed pattern."""
    t, n, rho = statistic(p, r)
    if not t.size:
        return level
    c, lam = t / (1 + t), n * rho / (1 - rho)
    q = brentq(lambda v: tail(v, c * (1 - rho), n, lam) - level, *ex.bracket(c, n), xtol=1e-9 * np.sum(c * n))
    return ex.tail(q, t, n)


def designs():
    out = {}
    for name in NAMES:
        for label, model in (("baseline", {}), ("wide", WIDE)):
            p = ps.problem(name, **model)[0]
            r = p.detectable()
            q, rate, share = rates(p, r)
            t, n, _ = statistic(p, r)
            c = t / (1 + t)
            edge = c @ n + 4 * c.max()                                                                       # the condition holds for all nominal levels below P(sum c_b chi2_{n_b} > edge)
            new = float(np.exp(brentq(lambda x: power(p, np.exp(x)) - 0.95, np.log(r * 0.6), np.log(r * 1.05), xtol=1e-5)))
            out[f"{name} {label}"] = dict(r95=r, critical=q, fixed=rate, share=float(share), r95_fixed=new, proved_below=ex.tail(edge, c, n), fewest_modes=float(n.min()))
            print(f"{name:13s} {label:9s} r95 {1e3 * r:6.2f}  worst fixed pattern {100 * rate:.2f}%  (proved for nominal rates below {100 * out[f"{name} {label}"]["proved_below"]:.0f}%)  foreground share {share:.2f}  r95 with its own critical value {1e3 * new:6.2f} ({100 * (new / r - 1):+.1f}%)", flush=True)
    return out


def levels():
    out = {}
    for name in NAMES:
        p = ps.problem(name)[0]
        r = p.detectable()
        out[name] = {f"{a:g}": rates(p, r, a)[1] for a in (0.4, 0.3, 0.2, 0.1, 0.05, 0.01, 0.00135)}
        print(name, {k: round(v / float(k), 3) for k, v in out[name].items()}, flush=True)
    return out


def simulation(draws=40000):
    """Vectors of all modes and bands are drawn and the statistic is computed from them.  Patterns with w'F_b w = w'U_b w: the whole power in one mode, equal squares, squares with an
    exponential distribution; for the power also no foreground and a bright random pattern."""
    out = []
    for seed in range(4):
        p = ex.toy(seed)
        r = p.limit(2.5)
        q, rate, _ = rates(p, r)
        t, rng = p.t_all(r), np.random.default_rng(100 + seed)
        S = {k: np.zeros(draws) for k in ("one mode", "even", "exponential", "no foreground, r", "one mode, r", "bright, r")}
        for b in np.where(t > 0)[0]:
            n, w, U = int(p.modes[b]), p.best(b, t[b])[0], p.Z[b] @ p.Z[b].T
            x, base = U @ w / np.sqrt(w @ U @ w), np.diag(p.noise[b]) + p.lens[b] * np.ones((p.n, p.n))
            shape = {"one mode": np.sqrt(n) * (np.arange(n) == 0), "even": np.where(np.arange(n) % 2, 1.0, -1.0), "exponential": np.sqrt(rng.exponential(size=n))}
            shape["exponential"] *= np.sqrt(n / np.sum(shape["exponential"]**2))
            phi = {k: np.outer(v, x) for k, v in shape.items()} | {"no foreground, r": np.zeros((n, p.n)), "bright, r": 3 * rng.standard_normal((n, p.n)) @ p.Z[b].T}
            phi["one mode, r"] = phi["one mode"]
            root, factor = np.linalg.cholesky(base), n * t[b] / (1 + t[b]) / (w @ (base + U) @ w)
            for i in range(0, draws, 2000):
                z, c = rng.standard_normal((2000, n, p.n)) @ root.T, np.sqrt(r * p.T[b]) * rng.standard_normal((2000, n, 1))
                for k in S:
                    y = z + phi[k] + (c if k.endswith(", r") else 0)
                    S[k][i:i + 2000] += factor * np.mean((y @ w)**2, axis=1)
        row = dict(seed=seed, modes=[int(v) for v in p.modes], predicted=rate, guaranteed=p.test(r), **{k: float(np.mean(v > q)) for k, v in S.items()})
        out.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    return out

if __name__ == "__main__":
    OUT.write_text(json.dumps(dict(designs=designs(), levels=levels(), simulation=simulation()), indent=1))
