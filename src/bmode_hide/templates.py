"""CAMB BB templates (C_ell in muK^2), cached as text so that runs do not depend on CAMB being present."""
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "derived"
COSMO = dict(H0=67.4, ombh2=0.02237, omch2=0.12, tau=0.054)
POWER = dict(As=2.1e-9, ns=0.965)


def run_camb(lmax=300, tensor_tilt=None, lens_potential_accuracy=2, accuracy=1.0):
    """tensor_tilt=None keeps CAMB's default: inflation consistency at r=1, i.e. n_t=-0.11375 AND running +0.01125."""
    import camb
    pars = camb.CAMBparams()
    pars.set_cosmology(**COSMO)
    kw = dict(POWER, r=1.0)
    if tensor_tilt is not None:
        kw["nt"] = tensor_tilt
    pars.InitPower.set_params(**kw)
    pars.WantTensors = True
    pars.set_for_lmax(max(lmax + 1700, 2000), lens_potential_accuracy=lens_potential_accuracy)
    pars.max_l_tensor = lmax + 300
    pars.max_eta_k_tensor = 6.0 * (lmax + 300)
    pars.set_accuracy(AccuracyBoost=accuracy)
    res = camb.get_results(pars)
    cls = res.get_cmb_power_spectra(pars, CMB_unit="muK", raw_cl=True)
    ell = np.arange(lmax + 1)
    meta = dict(camb=camb.__version__, nt=float(pars.InitPower.nt), ntrun=float(pars.InitPower.ntrun), pivot_tensor=float(pars.InitPower.pivot_tensor),
                pivot_scalar=float(pars.InitPower.pivot_scalar), lens_potential_accuracy=lens_potential_accuracy,
                accuracy=accuracy, **COSMO, **POWER)
    return ell, cls["tensor"][: lmax + 1, 2], cls["lensed_scalar"][: lmax + 1, 2], meta


def load(name="default"):
    ell, tens, lens = np.loadtxt(CACHE / f"bb_{name}.txt", unpack=True)
    return ell.astype(int), tens, lens


def save(name, ell, tens, lens, meta):
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savetxt(CACHE / f"bb_{name}.txt", np.c_[ell, tens, lens], fmt=["%d", "%.10e", "%.10e"],
               header="ell  C_ell^BB(tensor, r=1)  C_ell^BB(lensing, A_L=1)   [muK^2]\n" + json.dumps(meta))
