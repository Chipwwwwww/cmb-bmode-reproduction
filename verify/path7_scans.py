import json, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor
import path7_exact as ex
import numpy as np
from scipy.optimize import minimize_scalar
ROOT = ex.ROOT
NAMES = ex.NAMES
SIMPLE = dict(s_beta=0.0, s_temp=0.0, s_beta_s=0.0, lam2=1.0)


def bins(b, m, foreground=True):
    """ex.Bins of binned data b (bmode_hide.surveys.Binned) with the Gaussian envelope U_b = Lambda^2 (A_d J_d + A_s J_s), built from the spectral nodes so that U may be singular."""
    from bmode_hide import foregrounds as fg
    s = b.survey
    Fd, wd = fg.dust_nodes(s.nu, m.beta_d, m.temp_d, m.s_beta, m.s_temp)
    Fs, ws = fg.sync_nodes(s.nu, m.beta_s, m.s_beta_s, s.sync_ref_ghz, m.s_curv)
    Z = [np.sqrt(m.lam2) * foreground * np.hstack([np.sqrt(b.dust[k] * wd) * Fd, np.sqrt(b.sync[k] * ws) * Fs]) for k in range(len(b.T))]
    if Z[0].shape[1] > s.nu.size:                                                      # the same U_b from a square factor
        Z = [np.linalg.qr(z.T, mode="r").T for z in Z]
    return ex.Bins(Z, b.noise, b.T, s.A_L * b.L, b.n)


def problem(name, noise=1.0, foreground=True, **model):
    """noise: factor of the noise POWER (map depth scales as its square root)."""
    from bmode_hide import surveys, templates, foregrounds as fg
    s = surveys.load(name)
    b = surveys.bin_survey(s.with_(noise=s.noise * np.sqrt(noise)), templates.load("nt0"))
    return bins(b, fg.ForegroundModel(**model), foreground), b


def uncertain(p, noise, lensing):
    """Noise power and A_L known within the relative half widths given: sky 0 may use the upper ends and sky 1 the lower ends, so the widths join the envelope."""
    e = np.ones((p.n, 1))
    Z = [np.hstack([p.Z[k], np.diag(np.sqrt(2 * noise * p.noise[k])), np.sqrt(2 * lensing * p.lens[k]) * e]) for k in range(p.size)]
    return ex.Bins([np.linalg.qr(z.T, mode="r").T for z in Z], (1 - noise) * p.noise, p.T, (1 - lensing) * p.lens, p.modes)


def known(name):
    p = problem(name)[0]
    out = dict(instrument=name, r95=p.detectable(), three_sigma_half=p.detectable(level=0.0013499, power=0.5))
    for label, noise, lensing in (("noise 1%", 0.01, 0.0), ("noise 3%", 0.03, 0.0), ("lensing 5%", 0.0, 0.05), ("noise 1%, lensing 5%", 0.01, 0.05)):
        out[label] = uncertain(p, noise, lensing).detectable()
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor(ex.WORKERS) as pool:
        rows = list(pool.map(known, NAMES))
    (ROOT/"results/path7_scans_known.json").write_text(json.dumps(rows, indent=1))
