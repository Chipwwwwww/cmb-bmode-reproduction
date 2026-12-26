import numpy as np
from bmode_hide import foregrounds as fg


def mean_sed(d, k, l, nu):
    """(beta_d, T_d, beta_s) closest to the power-weighted mean SEDs f(nu) = C(nu, ref) / C(ref, ref) at the bands above 70 GHz (dust) or all bands (synchrotron)."""
    from scipy.optimize import least_squares
    w, near = 2 * l + 1.0, lambda f: int(np.argmin(abs(d["freq"] - f)))
    curve = lambda c, ref, nus: np.array([w @ c[k, l, near(f), near(ref)] for f in nus]) / (w @ c[k, l, near(ref), near(ref)])
    hi = np.unique(np.r_[nu[nu > 70], 353.0])
    fd, fs = curve(d["dd"], 353.0, hi), curve(d["ss"], 30.0, nu)
    q = least_squares(lambda q: fg.dust_sed(hi, q[0], q[1], 353.0) / fd - 1, [1.53, 19.6], x_scale=[0.01, 0.3], bounds=([0.5, 5], [3, 60])).x
    b = least_squares(lambda q: fg.sync_sed_curved(nu, q[0], 0.0, 30.0) / fs - 1, [-3.1]).x
    return [float(q[0]), float(q[1]), float(b[0])], float(np.max(abs(fg.dust_sed(hi, *q, 353.0) / fd - 1)))
