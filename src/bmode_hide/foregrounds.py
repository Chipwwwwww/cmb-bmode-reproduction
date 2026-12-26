from dataclasses import dataclass, replace
import numpy as np
from .sed import dust_sed, rj_to_cmb
DUST_REF_GHZ = 353.0


def sync_sed_curved(nu_ghz, beta_rj, curvature, ref_ghz):
    """Rayleigh-Jeans power law with running index, (nu/ref)^(beta + curvature ln(nu/ref)), in CMB units and equal to 1 at ref_ghz."""
    nu = np.asarray(nu_ghz, float)
    y = np.log(nu / ref_ghz)
    return np.exp(beta_rj * y + curvature * y ** 2) * rj_to_cmb(nu) / rj_to_cmb(ref_ghz)


def hermite(n):
    """Nodes and weights of the unit Gaussian."""
    z, w = np.polynomial.hermite_e.hermegauss(n)
    return z, w / w.sum()


def dust_nodes(nu, beta, temp, s_beta, s_temp=0.0, n_beta=17, n_temp=9):
    """SED vectors (nu, node) and Gaussian weights of the dust mixture."""
    zb, wb = hermite(n_beta) if s_beta > 0 else (np.zeros(1), np.ones(1))
    zt, wt = hermite(n_temp) if s_temp > 0 else (np.zeros(1), np.ones(1))
    F = np.array([dust_sed(nu, beta + s_beta * a, temp + s_temp * c, DUST_REF_GHZ) for a in zb for c in zt]).T
    return F, np.outer(wb, wt).ravel()


def sync_nodes(nu, beta, s_beta, ref_ghz, s_curv=0.0, n_beta=17, n_curv=7):
    zb, wb = hermite(n_beta) if s_beta > 0 else (np.zeros(1), np.ones(1))
    zc, wc = hermite(n_curv) if s_curv > 0 else (np.zeros(1), np.ones(1))
    F = np.array([sync_sed_curved(nu, beta + s_beta * a, s_curv * c, ref_ghz) for a in zb for c in zc]).T
    return F, np.outer(wb, wc).ravel()


@dataclass(frozen=True)
class ForegroundModel:
    """Parameters of the set (and of the reference foreground, which is the mixture itself with Lambda = 1)."""
    s_beta: float = 0.10
    s_temp: float = 1.4          # K
    s_beta_s: float = 0.13
    s_curv: float = 0.0
    lam2: float = 2.0            # Lambda^2
    beta_d: float = 1.53
    temp_d: float = 19.6
    beta_s: float = -3.1
