"""Independent two-channel calculation. Uses no project imports or stored answers.

Three bins, the last below its floor. Compute clipped matrices by generalized
diagonalization, integrate ordinary convolutions and sample full mode vectors.
Writing a result requires passing the predeclared probability checks.
"""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2

ROOT = Path(__file__).resolve().parents[1]
DRAWS, BLOCK, SEED, TOLERANCE_SE = 400000, 4000, 2026122601, 5.
R = .7
N = np.array([8, 12, 1])
NOISE = np.array([[.35, .54], [.83, .31], [.5, .5]])
LENS = np.array([.08, .05, .1])
TEMP = np.array([1.1, .8, .5])
FACTORS = np.array([[[1., .12], [.26, .35]], [[.18, -.04], [.71, .23]], [[1., 0.], [0., 1.]]])


def construction():
    rows = []
    for n, d, l, T, z in zip(N, NOISE, LENS, TEMP, FACTORS):
        U = z @ z.T
        base = np.diag(d) + l
        A, B = base + U, base + R*T
        value, V = eigh(B, A)
        # Inverse congruence, with columns of V orthonormal in A.
        C = np.linalg.inv(V.T) @ np.diag(np.maximum(value, 1.)) @ np.linalg.inv(V)
        Q = np.linalg.inv(A) - np.linalg.inv(C)
        v = V[:, -1]
        t = max(0., value[-1]-1)
        rho = v @ U @ v
        assert np.linalg.eigvalsh(C-B).min() >= -3e-15
        assert np.allclose(Q, np.outer(v, v)*t/(1+t), rtol=2e-13, atol=3e-15)
        # Put the entire allowed projected energy into one mode.
        pattern = np.zeros((n, len(v)))
        pattern[0] = np.sqrt(n/rho)*(U @ v)
        assert np.linalg.eigvalsh(U-pattern.T @ pattern/n).min() >= -1e-14
        rows.append(dict(t=t, rho=rho, A=A, B=B, C=C, Q=Q, pattern=pattern, base=base))
    assert [j["t"] > 0 for j in rows] == [True, True, False]
    return rows


def cdf(x, scales, noncentral=None):
    """CDF of a two-term sum by conditioning on its first term."""
    if x <= 0:
        return 0.
    a, b = scales
    if noncentral is None:
        f, g = [chi2(k) for k in N[:2]]
    else:
        f, g = [ncx2(k, l) for k, l in zip(N[:2], noncentral)]
    integral, error = quad(lambda u: f.pdf(u)*g.cdf((x-a*u)/b), 0., x/a,
                           epsabs=2e-12, epsrel=2e-12)
    assert error < 2e-11
    return integral


def evaluate():
    rows = construction()
    t, rho = [np.array([j[key] for j in rows[:2]]) for key in ("t", "rho")]
    c = t/(1+t)
    q = brentq(lambda x: cdf(x, c)-.95, .01, float(4*(N[:2] @ c)))
    h = brentq(lambda x: cdf(x, t)-.05, .01, float(N[:2] @ t))
    lam = N[:2]*rho/(1-rho)
    theory = dict(size=1-cdf(q, c), power=1-cdf(q, t), power_zero=1-cdf(q, t),
                  false_exclusion=cdf(h, t), exclusion=cdf(h, c),
                  fixed_size=1-cdf(q, c*(1-rho), lam))
    counts = dict.fromkeys(theory, 0)
    rng = np.random.default_rng(SEED)
    for start in range(0, DRAWS, BLOCK):
        m = min(DRAWS-start, BLOCK)
        scores = {key: np.zeros(m) for key in ("A", "C", "B", "base")}
        for row, n in zip(rows, N):
            # Common random normals across skies, independent bins and trials.
            normal = rng.standard_normal((m, n, 2))
            for sky in scores:
                sample = normal @ np.linalg.cholesky(row[sky]).T
                if sky == "base":
                    sample += row["pattern"]
                gram = sample.transpose(0, 2, 1) @ sample
                scores[sky] += np.sum(gram * row["Q"], axis=(1, 2))
        flags = dict(size=scores["A"] > q, power=scores["C"] > q,
                     power_zero=scores["B"] > q, false_exclusion=scores["C"] < h,
                     exclusion=scores["A"] < h, fixed_size=scores["base"] > q)
        for key, value in flags.items():
            counts[key] += int(value.sum())
    rates = {}
    for key, expected in theory.items():
        rate = counts[key] / DRAWS
        se = np.sqrt(expected*(1-expected)/DRAWS)
        rates[key] = dict(expected=expected, count=counts[key], observed=rate,
                          standard_error=se, difference_se=(rate-expected)/se)
        assert abs(rate-expected) <= TOLERANCE_SE*se + 2e-11, key
    return dict(seed=SEED, trials=DRAWS, chunk=BLOCK, tolerance_se=TOLERANCE_SE,
                r=R, n=N.tolist(), noise=NOISE.tolist(), lens=LENS.tolist(),
                T=TEMP.tolist(), Z=FACTORS.tolist(), t=[j["t"] for j in rows],
                q_high=q, q_low=h, rates=rates)


if __name__ == "__main__":
    result = json.dumps(evaluate(), indent=2, allow_nan=False)
    print(result)
    (ROOT / "results/paper_i_small.json").write_text(result+"\n")
