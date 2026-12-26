import numpy as np
from .constants import PLANCK_J_S, BOLTZMANN_J_K, T_CMB_K, HZ_PER_GHZ


def rj_to_cmb(nu_ghz):
    """dT_CMB / dT_RJ = (e^x - 1)^2 / (x^2 e^x)."""
    x = PLANCK_J_S * np.asarray(nu_ghz, float) * HZ_PER_GHZ / (BOLTZMANN_J_K * T_CMB_K)
    return np.expm1(x) ** 2 / (x ** 2 * np.exp(x))


def dust_sed(nu_ghz, beta, temp_k=19.6, ref_ghz=353.0):
    """Modified blackbody, equal to 1 at ref_ghz."""
    nu = np.asarray(nu_ghz, float)
    per_ghz = PLANCK_J_S * HZ_PER_GHZ / (BOLTZMANN_J_K * temp_k)
    rj = (nu / ref_ghz) ** (beta + 1.0) * np.expm1(per_ghz * ref_ghz) / np.expm1(per_ghz * nu)
    return rj * rj_to_cmb(nu) / rj_to_cmb(ref_ghz)
