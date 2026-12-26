"""Stress-test the spectral clipping lemma and the pair-specific Gaussian channel.

This program does not import the main solver. Include singular observations,
noncommuting blocks, an exact tie, and a genuinely nonconvex envelope example.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
SEED = 2026122603


def order_case(rng, k):
    dim = int(rng.integers(3, 10))
    # Use coordinates where the endpoints are I and diag(d). Impose no
    # commutativity on other null and alternative covariances.
    d = np.exp(rng.uniform(-2, 2, dim))
    d[:3] = [0., 1., 1.05]
    if k % 8 == 0:
        d = np.minimum(d, 1.)
    L = rng.normal(size=(dim, dim))
    X = L[:, :dim-1] if k % 3 else L
    null = X @ X.T
    null /= np.linalg.norm(null, 2)
    Y = rng.normal(size=(dim, int(rng.integers(0, dim+1))))
    signal = np.diag(d)+Y @ Y.T
    on = np.flatnonzero(d > 1)
    if not on.size:
        return dict(active=0, error=0., noise_margin=1., order_margin=0.)
    P = np.eye(dim)[on]
    C, B = P@null@P.T, P@signal@P.T
    H = np.diag(np.sqrt(d[on]-1))
    # A triangular inverse also whitens B-C but generally loses the
    # contraction MM^T <= I. This step needs the symmetric inverse root.
    val, V = np.linalg.eigh(B-C)
    M = H @ ((V/np.sqrt(val))@V.T)
    added = np.eye(len(on))-M@C@M.T
    # Restore all ignored axes with independent standard normals, then
    # undo a general, nonsymmetric congruence.
    Q, _ = np.linalg.qr(L)
    A = Q @ np.diag(np.geomspace(.5, 4., dim))@Q.T
    transform = A@P.T@M@P
    noise = A@(np.eye(dim)-P.T@P+P.T@added@P)@A.T
    err = max(np.linalg.norm(transform@cov@transform.T+noise-A@expected@A.T, 2)
              for cov, expected in ((null, np.eye(dim)), (signal, np.diag(np.maximum(1., d)))))
    J = np.diag(np.sqrt(1.-1./d[on]))
    margins = [np.linalg.eigvalsh(J@z@J).min() for z in (np.eye(len(on))-C, B-np.diag(d[on]))]
    return dict(active=len(on), error=err, noise_margin=float(np.linalg.eigvalsh(noise).min()),
                order_margin=float(min(margins)))


def nonconvex(n=1500, P=.20):
    """Either coordinate envelope, versus their convex hull. Test both powers."""
    q = chi2.isf(.05, n)
    floor = 1-2*chi2.cdf(q/(1+P), n)
    # Convexification admits U=I/2, hence F0=P ee' <= U.
    assert np.linalg.eigvalsh(.5*np.eye(2)-P).min() >= 0
    return dict(n=n, P=P, level=.05, union_power_lower=floor, hull_power=.05)


def main():
    rng = np.random.default_rng(SEED)
    trials = [order_case(rng, k) for k in range(1200)]
    result = dict(seed=SEED, trials=len(trials), inactive=sum(r["active"] == 0 for r in trials),
                  max_congruence_error=max(t["error"] for t in trials),
                  min_added_eigenvalue=min(t["noise_margin"] for t in trials),
                  min_order_margin=min(t["order_margin"] for t in trials),
                  nonconvex=nonconvex())
    print(result)
    assert result["max_congruence_error"] < 1.e-10
    assert result["min_added_eigenvalue"] > -1.e-11 and result["min_order_margin"] > -1.e-11
    (ROOT/"results/paper_i_geometry.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
