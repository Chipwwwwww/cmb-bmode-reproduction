"""Small-matrix implementation of the singular-background appendix.

Input matrices are exactly symmetric and are interpreted as binary rationals.
The rank and overlap decisions are exact for those numbers. We evaluate positive
eigenvalues on a full-rank principal block with mpmath, then use floating-point
chi-square probabilities. Use factor QR for the production survey forecasts.
The perfect test assumes exact observation of a noise-free direction.
"""
from dataclasses import dataclass

import mpmath as mp
import numpy as np
from flint import fmpq, fmpq_mat
import path7_exact as ex


def rational(x):
    return fmpq(*float(x).as_integer_ratio())


def psd(q):
    # For real symmetric q, a negative eigenvalue would give a positive
    # root of det(x I + q). Nonnegative eigenvalues suffice in reverse.
    return all(c >= 0 for c in (-q).charpoly().coeffs())


def matrix(x):
    v = np.asarray(x, float)
    if v.ndim != 2 or not v.size or not np.array_equal(v, v.T) or not np.isfinite(v).all():
        raise ValueError("expected finite symmetric matrix")
    q = fmpq_mat([[rational(vij) for vij in row] for row in v])
    if not psd(q):
        raise ValueError("expected positive semidefinite matrix")
    return q


@dataclass
class Block:
    modes: int
    t: float
    weight: np.ndarray
    variance: float
    # Rational contrast for the ideal perfect-detection case only.
    contrast: tuple = ()


def block(background, envelope, tensor_power, modes):
    n, u = matrix(background), matrix(envelope)
    d = u.ncols()
    if d != n.ncols() or not np.isfinite(tensor_power) or tensor_power < 0:
        raise ValueError("incompatible dimensions or power")
    if int(modes) != modes or modes < 1:
        raise ValueError("use positive integer counts for the exact experiment")
    signal = fmpq_mat([[rational(tensor_power)]*d for _ in range(d)])
    if psd(u-signal):
        return Block(modes, 0., np.zeros(d), 0.)  # no map used in this bin
    a = n+u
    R, rank = a.rref()
    piv = [next(i for i in range(d) if R[j, i]) for j in range(rank)]
    for i in range(d):
        if i in piv:
            continue
        v = [fmpq(0)]*d
        v[i] = fmpq(1)
        for j, k in enumerate(piv):
            v[k] = -R[j, i]
        norm = sum(v)
        if norm:
            contrast = tuple(x/norm for x in v)
            return Block(modes, np.inf, np.array(contrast, float), 0., contrast)
    # Both A and B are supported on ran(A). Reading the pivot entries
    # is a one-to-one map on that subspace and leaves a positive A block.
    def reduced(M):
        cast = lambda x: mp.mpf(int(x.p))/int(x.q)
        return mp.matrix([[cast(M[i, j]) for j in piv] for i in piv])

    for digits in (55, 110, 220, 440):
        with mp.workdps(digits):
            A, H = reduced(a), reduced(signal-u)
            try:
                W = mp.cholesky(A)**-1
            except ValueError:
                continue
            E, V = mp.eigsy(W*H*W.T)
            value = E[rank-1]
            v = W.T*V[:, rank-1]
            if value <= mp.sqrt(mp.eps)*max(1, mp.norm(E)) or not sum(v):
                continue
            v = v/sum(v)
            s = (v.T*A*v)[0]
            if s <= 0 or mp.norm(H*v-value*A*v) > mp.sqrt(mp.eps)*mp.norm(H*v):
                continue
            w = np.zeros(d)
            w[piv] = np.array(list(v), float)
            out = Block(modes, float(value), w, float(s))
            if (0 < out.t < np.inf and 0 < out.variance < np.inf and
                    np.isfinite(w).all() and abs(w.sum()-1.) < 1.e-11):
                return out
    raise ArithmeticError("insufficient resolution for this input")


def evaluate(blocks, sample, level=.05):
    """Return test characteristics and rejection probability for the observations.

    One exact uncentered empirical second moment per bin. A measured covariance
    rounded outside the exact noise-free subspace cannot justify a perfect test.
    """
    if not 0 < level < 1 or not blocks or len(blocks) != len(sample):
        raise ValueError("invalid level or sample")
    if any(np.shape(x) != (len(b.weight),)*2 or not np.isfinite(x).all()
           for b, x in zip(blocks, sample)):
        raise ValueError("invalid sample shape or value")
    if any(b.contrast for b in blocks):
        for b, x in zip(blocks, sample):
            if b.contrast:
                v = fmpq_mat([list(b.contrast)])
                if (v*matrix(x)*v.transpose())[0, 0] > 0:
                    return dict(power=1., size=0., reject=1.)
        return dict(power=1., size=0., reject=0.)
    on = [(b, x) for b, x in zip(blocks, sample) if b.t > 0]
    if not on:
        return dict(power=level, size=level, reject=level)
    t, n, obs = np.array([(b.t, b.modes, b.modes*(b.weight@x @ b.weight)/b.variance)
                           for b, x in on]).T
    c = t/(1.+t)
    high = ex.quantile(level, c, n)
    return dict(power=ex.tail(high, t, n), size=level, score=float(c@obs),
                high=high, reject=float(c@obs > high))
