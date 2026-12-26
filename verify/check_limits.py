"""Small checks with analytical answers for overlap and singular covariance."""
import numpy as np
from numpy.testing import assert_allclose as close
from scipy.stats import chi2

import path7_exact as ex
from paper_i_singular import block, evaluate


def main():
    # Strict overlap. In the canonical pair the signal foreground need not
    # annihilate the unit-response weight when the separation is zero.
    p = ex.Bins([[[1.]]], [[1.]], [1.], [0.], [4])
    t, = p.t_all(.5)
    w, x = p.best(0, t)
    _, fg, c0, c1 = p.skies(.5, full=True)[0]
    close([t, w[0], x, c0[0, 0], c1[0, 0], (fg @ w)[0]],
          [0., 1., 1., 2., 2., .5], atol=0, rtol=0)
    close([p.test(.5), p.test(1.)], [.05, .05], atol=0, rtol=0)
    r = np.nextafter(1., 2.)
    close(p.t_all(r), [(r-1.)/2.], atol=0, rtol=0)
    # The second bin alone is informative. The third has no tensor power.
    q = ex.Bins([[[1]], [[0]], [[0]]], [[1], [1], [2]],
                [1, 1, 0], [0]*3, [20, 8, 1])
    close(q.t_all(.5), [0., .5, 0.], atol=1e-14, rtol=0)
    close(q.test(.5), chi2.sf(chi2.isf(.05, 8)/1.5, 8), atol=1e-13, rtol=0)
    # The all-ones matrix has rank one. A common nullspace can be discarded.
    j = np.ones((3, 3))
    b = block(j, 2*j, 3., 2)
    close(b.t, 1/3, atol=1e-14, rtol=0)
    close(evaluate([b], [j])["power"], chi2.sf(chi2.isf(.05, 2)*.75, 2),
          atol=1e-13, rtol=0)
    # A noise-free direction with nonzero signal response permits perfect
    # detection only in the exact idealization of the measured second moment.
    a = np.array([[1., -1.], [-1., 1.]])
    z = np.zeros_like(a)
    b = block(a, z, 1e-80, 1)
    close([evaluate([b], [a])["reject"], evaluate([b], [a+1.])["reject"]],
          [0., 1.], atol=0, rtol=0)
    print("Strict overlap, boundary, mixed bins and both singular cases passed.")


if __name__ == "__main__":
    main()
