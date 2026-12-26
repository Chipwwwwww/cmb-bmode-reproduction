"""Covariance-envelope test and finite-sample diagnostics."""
import json, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import brentq, minimize
ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKERS = int(os.environ.get("WORKERS", 8))                                             # processes used by the programs of path 7
NAMES = ("litebird2022", "litebird2026", "so_goal_opt", "so_base_pess", "s4_sat")                       # surveys of the paper (data/instruments)
sys.path.insert(0, str(ROOT / "src"))


def g(t):
    """Contribution of an eigenvalue 1 + t to the squared distance, per mode."""
    t = np.asarray(t, float)
    return 2 * np.log1p((t / (1 + t)) * (t / 4))


class Bins:
    """Envelope factors Z_b (U_b = Z_b Z_b'), diagonal noise N_b, templates T_b and A_L L_b, numbers of modes n_b."""
    def __init__(self, Z, noise, T, lens, modes):
        self.Z, self.noise, self.T, self.lens, self.modes = [np.asarray(q, float) for q in (Z, noise, T, lens, modes)]
        self.size, self.n = self.noise.shape
        if self.Z.ndim != 3 or self.Z.shape[:2] != self.noise.shape or any(
                x.shape != (self.size,) for x in (self.T, self.lens, self.modes)):
            raise ValueError("inconsistent bin or channel dimensions")
        if not all(np.isfinite(x).all() for x in (self.Z, self.noise, self.T, self.lens, self.modes)):
            raise ValueError("nonfinite bin inputs")
        if np.any(self.noise <= 0) or np.any(self.modes <= 0) or np.any(self.T < 0) or np.any(self.lens < 0):
            raise ValueError("QR requires positive diagonal noise and mode counts, nonnegative templates")
        self._floors = {}

    def _zero(self, b):
        """Solve Uw = x e, e'w = 1, then minimize noise among the solutions.

        Rational elimination on the supplied binary floats avoids a numerical
        rank cutoff. This is not an interval certificate for a physical sky.
        """
        if b in self._floors:
            return self._floors[b]
        from flint import fmpq, fmpq_mat
        n = self.n
        rat = lambda y: fmpq(*float(y).as_integer_ratio())
        z = fmpq_mat([[rat(x) for x in row] for row in self.Z[b]])
        if z.ncols() == n and z.rank() == n:
            v = z.solve(fmpq_mat([[1]] * n))
            norm = (v.transpose() * v)[0, 0]
            w = [float(x / norm) for x in z.transpose().solve(v).entries()]
            self._floors[b] = (np.array(w), 1 / norm)
            return self._floors[b]
        U = z * z.transpose()
        K = fmpq_mat([row + [-1, 0] for row in U.tolist()] + [[1] * n + [0, 1]])
        reduced, rank = K.rref()
        rows = reduced.tolist()[:rank]
        if rank == n + 1:
            sol = [row[-1] for row in rows]
        else:
            # M(w,x) = h with independent rows. All solutions have the
            # same x, so a positive penalty on x changes nothing.
            M = fmpq_mat([row[:-1] for row in rows])
            h = fmpq_mat([[row[-1]] for row in rows])
            gain = [1 / rat(y) for y in self.noise[b]] + [1]
            DMT = fmpq_mat([[gain[i] * y for y in row] for i, row in enumerate(M.transpose().tolist())])
            sol = (DMT * (M * DMT).solve(h)).entries()
        w = np.array([float(y) for y in sol[:-1]])
        self._floors[b] = (w, sol[-1])
        return self._floors[b]

    def _edge_t(self, b, target):
        """Resolve a possibly inactive bin without deleting small positive roots."""
        if target == 0:
            return 0.0
        from flint import fmpq
        _, x0 = self._zero(b)
        if fmpq(*float(target).as_integer_ratio()) <= x0:
            return 0.0
        import mpmath as mp
        # Work with the excess directly, avoiding a subtraction from 1.
        for precision in (65, 130, 260):
            with mp.workdps(precision):
                z = mp.matrix(self.Z[b].tolist())
                U = z * z.T
                J = mp.ones(self.n, self.n)
                L = mp.cholesky(U + mp.diag(self.noise[b].tolist()) + float(self.lens[b]) * J)
                W = L**-1
                t = mp.eigsy(W * (float(target) * J - U) * W.T, eigvals_only=True)[self.n - 1]
                if t > mp.sqrt(mp.eps) and float(t) > 0:
                    return float(t)
        raise ArithmeticError("positive t is unresolved near the boundary")

    def best_all(self, t):
        """Minimizers, constrained minima and right derivatives of x(t)."""
        t = np.asarray(t, float)
        if t.shape != (self.size,) or np.any(t < 0) or not np.isfinite(t).all():
            raise ValueError("one finite, nonnegative t per bin is required")
        zeros = np.flatnonzero(t == 0)
        if zeros.size:
            t = t.copy()
            t[zeros] = 1.0  # dummy QR rows replaced by constrained solutions below
        root = np.concatenate([np.sqrt(1 + t)[:, None, None] * np.swapaxes(self.Z, 1, 2),
                               np.sqrt(t[:, None] * self.noise)[:, :, None] * np.eye(self.n)], axis=1)
        scale = np.linalg.norm(root, axis=1)
        R = np.linalg.qr(root / scale[:, None, :], mode="r")
        v = np.linalg.solve(np.swapaxes(R, 1, 2), 1 / scale[:, :, None])
        s = np.sum(v ** 2, axis=(1, 2))
        w = np.linalg.solve(R, v)[:, :, 0] / scale / s[:, None]
        value = 1 / s + t * self.lens
        for b in zeros:
            w[b], floor = self._zero(b)
            value[b] = float(floor)
        slope = np.sum(np.einsum("bij,bi->bj", self.Z, w) ** 2, axis=1) + np.sum(self.noise * w ** 2, axis=1) + self.lens
        return w, value, slope

    def best(self, b, t):
        if t == 0:
            w, floor = self._zero(b)
            return w.copy(), float(floor)
        w, value, _ = self.pick(b).best_all([t])
        return w[0], value[0]

    def pick(self, b):
        return Bins(self.Z[b:b + 1], self.noise[b:b + 1], self.T[b:b + 1], self.lens[b:b + 1], self.modes[b:b + 1])

    def t_all(self, r):
        """Invert x in log t by safeguarded Newton steps, resolving small roots separately."""
        if not np.isfinite(r) or r < 0:
            raise ValueError("the tensor amplitude must be finite and nonnegative")
        if r == 0:
            return np.zeros(self.size)
        goal = r * self.T
        lo = np.full(self.size, np.log(1e-13))
        hi = np.log(np.maximum(1e12, 2 * goal / (1 / np.sum(1 / self.noise, axis=1) + self.lens)))
        exact = self.best_all(np.exp(lo))[1] >= goal
        edges = np.zeros(self.size)
        for b in np.flatnonzero(exact):
            edges[b] = self._edge_t(b, goal[b])
        if exact.all():
            return edges
        goal = np.where(exact, 1.0, goal)
        x = np.clip(np.log(goal / self.best_all(np.ones(self.size))[1]), lo + 1, hi - 1)
        for _ in range(200):
            _, value, slope = self.best_all(np.exp(x))
            f = np.log(value / goal)
            lo, hi = np.where(f < 0, x, lo), np.where(f < 0, hi, x)
            step = x - f * value / (slope * np.exp(x))
            new = np.where((step > lo) & (step < hi), step, (lo + hi) / 2)
            if np.all((abs(new - x) < 1e-13 * np.maximum(1, abs(x))) | exact):
                break
            x = new
        else:
            raise ArithmeticError("t inversion did not converge")
        return np.where(exact, edges, np.exp(new))

    def distance2(self, r):
        return float(np.sum(self.modes * g(self.t_all(r))))

    def limit(self, kappa, xtol=1e-10):
        """Largest r whose two closest skies are at most kappa apart."""
        if kappa < 0 or not np.isfinite(kappa):
            raise ValueError("kappa must be finite and nonnegative")
        if not self.T.any():
            return np.inf
        if kappa == 0:
            return min(self.best(b, 0.0)[1] / self.T[b] for b in np.flatnonzero(self.T))
        f = lambda x: self.distance2(np.exp(x)) - kappa ** 2
        lo, hi = np.log(1e-3), np.log(1.0)
        while f(lo) > 0:
            lo -= 2
        while f(hi) < 0:
            hi += 2
        return float(np.exp(brentq(f, lo, hi, xtol=xtol)))

    def skies(self, r, *, full=False):
        """Return (F0,F1,C0,C1) per bin. full=True gives spectral clipping
        with F0=U. Default: a least favorable null of rank at most one.
        The two constructions need not agree in bins with t=0.
        """
        e, out = np.ones(self.n), []
        for b, t in enumerate(self.t_all(r)):
            P = r * self.T[b]
            base = np.diag(self.noise[b]) + self.lens[b] * np.outer(e, e)
            U = self.Z[b] @ self.Z[b].T
            signal = P * np.outer(e, e)
            if t == 0:
                F0 = U if full else signal
                F1 = F0 - signal
            else:
                w, _ = self.best(b, t)
                v = self.Z[b].T @ w
                alpha = np.linalg.norm(v)
                x = self.Z[b] @ (v / alpha) if alpha > 0 else np.zeros(self.n)
                C0w = base @ w + alpha * x
                s0 = w @ C0w
                y, beta = np.sqrt(t / s0) * C0w, np.sqrt(t * s0)
                F0 = np.outer(x, x)
                z = (beta * x - alpha * y) / np.hypot(alpha, beta)
                F1 = np.outer(z, z)
                if full:
                    F1 += U - F0
                    F0 = U
            out.append((F0, F1, base + F0, base + signal + F1))
        return out

    def test(self, r, level=0.05):
        """Guaranteed power of the best test of r = 0 against r at the given level: sum_b c_b chi2(n_b) with c_b = t_b/(1+t_b) under sky 0 and t_b under sky 1."""
        if not 0 < level < 1:
            raise ValueError("expected 0 < level < 1")
        t = self.t_all(r)
        on = t > 0
        if not on.any():
            return level
        c0, c1, n = t[on] / (1 + t[on]), t[on], self.modes[on]
        q = quantile(level, c0, n)
        return max(level, tail(q, c1, n))  # a randomized test attains level even at overlap

    def exclusion(self, r, level=0.05):
        """Power at (0,U) of the pointwise test of r against smaller amplitudes.
        Optimizing anew for every candidate does not imply nested rejection regions.
        """
        if not 0 < level < 1:
            raise ValueError("expected 0 < level < 1")
        t = self.t_all(r)
        on = t > 0
        if not on.any():
            return 0.0  # conservative inversion keeps every fully hidden candidate
        c0, c1, n = t[on] / (1 + t[on]), t[on], self.modes[on]
        q = quantile(1 - level, c1, n)
        return 1 - tail(q, c0, n)

    def excludable(self, level=0.05, power=0.5):
        """Pointwise exclusion reaches this probability at (0,U)."""
        return self._sensitivity(self.exclusion, level, power)

    def detectable(self, level=0.05, power=0.95):
        """Smallest r that some test can tell from r = 0 with the given guaranteed level and power."""
        return self._sensitivity(self.test, level, power)

    def _sensitivity(self, rate, level, power):
        if not 0 < level < power < 1:
            raise ValueError("expected 0 < level < power < 1")
        if not self.T.any():
            return np.inf
        f = lambda x: rate(np.exp(x), level) - power
        lo, hi = np.log(self.limit(0.3, 0.01)), np.log(self.limit(12.0, 0.01))
        while f(lo) > 0:
            lo -= 2
        while f(hi) < 0:
            hi += 2
        return float(np.exp(brentq(f, lo, hi, xtol=1e-9)))


class FrozenUpper:
    """One nested, conservative upper confidence bound.

    Freeze the maps AND bin coefficients at design_r, before using any
    observed covariance. Use the zero-foreground lower quantile for each
    candidate. No nesting is assumed for the candidate-wise optimizer.
    """
    def __init__(self, p, design_r, level=0.05):
        t = p.t_all(design_r)
        if not np.any(t) or not 0 < level < 1:
            raise ValueError("need an informative design and 0 < level < 1")
        self.level, self.modes = level, p.modes.copy()
        self.weights, _, a = p.best_all(t)
        noise = np.sum(self.weights ** 2 * p.noise, axis=1) + p.lens
        self.coeff = t / (1 + t) / a
        self.intercept = self.coeff * noise
        self.slope = self.coeff * p.T

    def score(self, sample):
        """Use uncentered second moments, one matrix per bin."""
        powers = np.einsum("bi,bij,bj->b", self.weights, sample, self.weights)
        return float((self.modes * self.coeff) @ powers)

    def critical(self, r):
        if r < 0 or not np.isfinite(r):
            raise ValueError("expected a finite, nonnegative candidate")
        return quantile(1 - self.level, self.intercept + r * self.slope, self.modes)

    def upper(self, sample):
        score = self.score(sample)
        if not np.isfinite(score):
            raise ValueError("nonfinite statistic")
        if score <= self.critical(0):
            return 0.0
        hi = 1.0
        while self.critical(hi) < score:
            hi *= 2
        return brentq(lambda r: self.critical(r) - score, 0, hi, xtol=1e-14)


def bracket(c, n):
    m, s = np.sum(c * n), np.sqrt(2 * np.sum(c ** 2 * n))
    return max(m - 12 * s, 1e-12 * m), m + 60 * s


def quantile(survival, c, n):
    """Upper-tail quantile of a nonconstant positive sum, in its own units."""
    from scipy.special import gammainccinv
    c, n = np.asarray(c, float), np.asarray(n, float)
    if c.shape != n.shape or np.any(n <= 0) or np.any(c < 0) or not np.any(c) or not 0 < survival < 1:
        raise ValueError("invalid scales, degrees of freedom or probability")
    c, n = c[c > 0], n[c > 0]
    if np.all(c == c[0]):
        return float(2 * c[0] * gammainccinv(n.sum()/2, survival))
    scale = c.max()
    c = c / scale
    lo, hi = bracket(c, n)
    f = lambda v: tail(v, c, n) - survival
    if f(lo) < 0:
        lo = 0
    while f(hi) > 0:
        hi *= 2
    return float(scale * brentq(f, lo, hi, xtol=1e-12))


def tail(q, c, n):
    """P(sum_b c_b chi2(n_b) > q) by Imhof's formula (n_b need not be integers)."""
    c, n = np.asarray(c, float), np.asarray(n, float)
    if c.shape != n.shape or np.any(n <= 0):
        raise ValueError("expected matching scales and positive mode counts")
    c, n = c[c != 0], n[c != 0]
    if not len(c) or (q <= 0 and c.min() >= 0):
        return float(q < 0 or (q == 0 and len(c) > 0))
    if np.all(c <= 0):
        return 1 - tail(-q, -c, n)
    if np.all(c == c[0]):
        from scipy.special import gammaincc
        return float(gammaincc(n.sum() / 2, q / (2 * c[0])))
    unit = np.max(abs(c))
    c, q = c / unit, q / unit
    # A Chernoff bound cuts off unresolved fast oscillations far in the tails.
    # For nonnegative scales each clipped probability is below exp(-36).
    if c.min() >= 0:
        m, a = c @ n, 12 * np.sqrt((c * c) @ n)
        if q >= m + a + 72 * c.max():
            return 0.0
        if q <= m - a:
            return 1.0
    scale = np.sqrt(2 * np.sum(c ** 2 * n))
    c, q = c / scale, q / scale
    log_size = lambda u: -0.25 * np.sum(n * np.log1p(np.outer(u, c) ** 2), axis=1)
    ladder = np.geomspace(1, 1e6, 61)
    end = ladder[min(np.searchsorted(-log_size(ladder), 32.0), 60)]                        # the integrand is below 1e-14 beyond this point
    if end >= 200:
        return slow_tail(q, c, n, np.zeros_like(c))
    u = np.linspace(0, end, int(np.clip(40 * end, 400, 8000)) + 1)
    phase = 0.5 * np.sum(n * np.arctan(np.outer(u, c)), axis=1) - 0.5 * q * u
    val = np.empty_like(u)
    val[1:] = np.sin(phase[1:]) / u[1:] * np.exp(log_size(u[1:]))
    val[0] = 0.5 * np.sum(n * c) - 0.5 * q
    return float(np.clip(0.5 + np.trapezoid(val, u) / np.pi, 0, 1))


def slow_tail(q, c, n, lam):
    """Integrate oscillatory terms to infinity when few modes give slow decay."""
    from scipy.integrate import quad
    def phi(u):
        x = 1j * u * c
        return np.exp(0.5 * np.sum(lam * x / (1 - x) - n * np.log1p(-x)))
    head = quad(lambda u: (phi(u) * np.exp(-0.5j * q * u)).imag / u, 0, 1,
                epsabs=1e-11, limit=300)[0]
    def part(func, weight):
        return quad(lambda u: func(phi(u)) / u, 1, np.inf, weight=weight, wvar=q/2,
                    epsabs=1e-10, limlst=200, limit=300)[0]
    z = 0.5 + (head + part(np.imag, "cos") - part(np.real, "sin")) / np.pi
    return float(np.clip(z, 0, 1))


def distance2(C0, C1, modes):
    """Exact -8 ln BC of two sets of Wishart distributions, from the eigenvalues of C0^-1 C1."""
    tot = 0.0
    for a, c, n in zip(C0, C1, modes):
        L = np.linalg.cholesky(a)
        v = np.linalg.eigvalsh(np.linalg.solve(L, np.linalg.solve(L, c).T))
        tot += n * np.sum(4 * np.log((1 + v) / 2) - 2 * np.log(v))
    return tot


def toy(seed, n=3, size=2):
    """A random small problem."""
    rng = np.random.default_rng(seed)
    Z = np.array([rng.normal(size=(n, n)) * 10.0 ** rng.uniform(-1.5, 0.5, n) for _ in range(size)])
    return Bins(Z, 10.0 ** rng.uniform(-2, 0, (size, n)), 10.0 ** rng.uniform(-1, 0.5, size), 10.0 ** rng.uniform(-2, 0, size), rng.integers(3, 200, size))


def search(seed, starts=8):
    """Direct numerical search for the largest r between any two skies of a toy problem at distance <= 1, without using the theorem.  Every trial is a valid pair: from any sky 1
    one goes back along the straight line to sky 0, (r, F1) -> (s r, s F1 + (1-s) F0), until the distance is 1."""
    p = toy(seed)
    rng, n, m = np.random.default_rng(1000 + seed), p.n, p.size
    il, lower, e = np.tril_indices(n), np.tril_indices(n, -1), np.ones((n, n))
    k, turn = len(il[0]), len(lower[0])
    base = np.array([np.diag(q) + a * e for q, a in zip(p.noise, p.lens)])

    def skies(v):
        A, B, a = np.zeros((m, n, n)), np.zeros((m, n, n)), v[1:1 + k * m].reshape(m, k)
        A[:, lower[0], lower[1]], B[:, il[0], il[1]] = a[:, :turn], v[1 + k * m:].reshape(m, k)
        A -= np.swapaxes(A, 1, 2)
        V = np.linalg.solve(np.eye(n) + A, np.eye(n) - A)                                                   # rotations and eigenvalues sin^2: every 0 <= H <= 1
        H = V @ (np.sin(a[:, turn:])[:, :, None] ** 2 * np.swapaxes(V, 1, 2))
        C0 = base + p.Z @ H @ np.swapaxes(p.Z, 1, 2)
        return C0, base + np.exp(v[0]) * p.T[:, None, None] * e + B @ np.swapaxes(B, 1, 2)

    def reach(v):
        C0, C1 = skies(v)
        L = np.linalg.inv(np.linalg.cholesky(C0))
        d = np.linalg.eigvalsh(L @ (C1 - C0) @ np.swapaxes(L, 1, 2))
        f = lambda s: np.sum(p.modes[:, None] * g(np.maximum(s * d, -1 + 1e-15))) - 1.0
        return np.exp(v[0]) * (1.0 if f(1.0) <= 0 else brentq(f, 0, 1, xtol=1e-14))
    found, r_star = 0.0, p.limit(1.0)
    for _ in range(starts):
        v = np.concatenate([[np.log(r_star)], rng.normal(size=2 * k * m) * 0.7])
        for _ in range(4):
            v = minimize(lambda z: -np.log(reach(z)), v, method="BFGS", options=dict(maxiter=400, gtol=1e-8)).x
        found = max(found, reach(v))
    F = p.skies(r_star)
    inside = min(np.linalg.eigvalsh(p.Z[b] @ p.Z[b].T - F[b][0])[0] / np.trace(p.Z[b] @ p.Z[b].T) for b in range(m))
    return dict(seed=seed, theorem=r_star, search=float(found), ratio=float(found / r_star), distance2_of_pair=float(distance2([q[2] for q in F], [q[3] for q in F], p.modes)), margin_below_envelope=float(inside))


def composite(seed, draws=200000):
    """Size and power of the test at other skies of a toy problem: never above the level under sky 0, never below the guaranteed power under sky 1."""
    p = toy(seed)
    rng, r = np.random.default_rng(5000 + seed), p.limit(2.5)
    t = p.t_all(r)
    on = [b for b in range(p.size) if t[b] > 0]
    F = p.skies(r)
    w = {b: p.best(b, t[b])[0] for b in on}
    s0 = {b: w[b] @ F[b][2] @ w[b] for b in on}
    c0 = np.array([t[b] / (1 + t[b]) for b in on]); n = p.modes[on]
    q = brentq(lambda v: tail(v, c0, n) - 0.05, *bracket(c0, n))
    stat = lambda C: sum(c * (w[b] @ C[b] @ w[b]) / s0[b] * rng.chisquare(p.modes[b], draws) for c, b in zip(c0, on))
    e = np.ones((p.n, p.n))
    size, power = [], []
    for _ in range(12):
        C0, C1 = [], []
        for b in range(p.size):
            h = np.linalg.qr(rng.normal(size=(p.n, p.n)))[0]
            C0.append(np.diag(p.noise[b]) + p.lens[b] * e + p.Z[b] @ (h * rng.uniform(0, 1, p.n)) @ h.T @ p.Z[b].T)
            f = rng.normal(size=(p.n, p.n)) * 10.0 ** rng.uniform(-3, 0)
            C1.append(np.diag(p.noise[b]) + (p.lens[b] + r * p.T[b]) * e + f @ f.T)
        size.append(np.mean(stat(C0) > q)); power.append(np.mean(stat(C1) > q))
    pair = [np.mean(stat([z[k] for z in F]) > q) for k in (2, 3)]
    return dict(seed=seed, r=r, guaranteed_power=p.test(r), simulated_level_of_pair=float(pair[0]), simulated_power_of_pair=float(pair[1]), largest_size=float(max(size)), smallest_power=float(min(power)))


def eigen(seed):
    """1 + t_b is the largest generalised eigenvalue of N' + r T ee' relative to N' + U, and no pair C0 <= N' + U, C1 >= N' + r T ee' has smaller ordered eigenvalues."""
    p = toy(seed, n=5, size=3)
    rng, r, e = np.random.default_rng(9000 + seed), p.limit(1.0), np.ones((5, 5))
    ratio = lambda c0, c1: np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(c0), np.linalg.solve(np.linalg.cholesky(c0), c1).T))
    worst, least = 0.0, np.inf
    for b, t in enumerate(p.t_all(r)):
        base = np.diag(p.noise[b]) + p.lens[b] * e
        top, low = base + p.Z[b] @ p.Z[b].T, base + r * p.T[b] * e
        mu = ratio(top, low)
        worst = max(worst, abs(max(mu[-1] - 1, 0) - t) / max(t, 1e-3))
        for _ in range(50):
            h, f = np.linalg.qr(rng.normal(size=(5, 5)))[0], rng.normal(size=(5, 5)) * 10.0 ** rng.uniform(-3, 0)
            least = min(least, np.min(ratio(base + p.Z[b] @ (h * rng.uniform(0, 1, 5)) @ h.T @ p.Z[b].T, low + f @ f.T) / mu))
    return dict(seed=seed, t_error=float(worst), smallest_eigenvalue_ratio=float(least))


def order(seed):
    """The lemma for two arbitrary positive definite matrices: with S = A^-1/2 B A^-1/2 and C* = A^1/2 max(S,1) A^1/2 the log likelihood ratio of N(0,A) and N(0,C*) is |G'x|^2/2 + const, and
    the ordered eigenvalues of G'CG (they fix the distribution of |G'x|^2) are never larger than at A for C <= A and never smaller than at C* for C >= B."""
    rng, n = np.random.default_rng(7000 + seed), 5
    root = lambda M: (lambda v, Q: (Q * np.sqrt(np.maximum(v, 0))) @ Q.T)(*np.linalg.eigh((M + M.T) / 2))
    rand = lambda: (lambda x: x @ x.T)(rng.normal(size=(n, n)) * 10.0 ** rng.uniform(-1, 0.5, n))
    A, B = rand() + 1e-3 * np.eye(n), rand() + 1e-3 * np.eye(n)
    h = root(A)
    hi = np.linalg.inv(h)
    s, Q = np.linalg.eigh(hi @ B @ hi)
    star = h @ (Q * np.maximum(s, 1)) @ Q.T @ h
    G = hi @ Q * np.sqrt(1 - 1 / np.maximum(s, 1))
    ratio = np.linalg.inv(A) - np.linalg.inv(star) - G @ G.T
    val = lambda C: np.linalg.eigvalsh(G.T @ C @ G)
    low = high = -np.inf
    for _ in range(200):
        q = np.linalg.qr(rng.normal(size=(n, n)))[0]
        low = max(low, np.max(val(h @ (q * rng.uniform(0, 1, n)) @ q.T @ h) - val(A)))
        f = rng.normal(size=(n, n)) * 10.0 ** rng.uniform(-3, 0)
        high = max(high, np.max(val(star) - val(B + f @ f.T)))
    return dict(seed=seed, eigenvalues_above_one=int(np.sum(s > 1)), identity_error=float(np.abs(ratio).max() / np.abs(np.linalg.inv(A)).max()), sky0_excess=float(low / val(A)[-1]) if s[-1] > 1 else 0.0,
                sky1_excess=float(high / val(star)[-1]) if s[-1] > 1 else 0.0)

if __name__ == "__main__":
    function, trials = {"eigen": (eigen, 40), "order": (order, 40),
                        "search": (search, 8), "composite": (composite, 8)}[sys.argv[1]]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(function, range(trials)))
    (ROOT/"results"/f"path7_exact_{sys.argv[1]}.json").write_text(json.dumps(rows, indent=1))
