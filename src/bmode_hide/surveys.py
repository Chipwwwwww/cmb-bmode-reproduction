import csv
from dataclasses import dataclass, replace
import numpy as np
from .constants import RAD_PER_ARCMIN, FWHM_PER_SIGMA
from .model import make_bins
from .templates import ROOT
INSTRUMENTS = ("litebird2022", "litebird2026", "so_goal_opt", "so_base_pess", "s4_sat")


def _rows(path):
    with open(ROOT / "data" / path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def parameter(key):
    return float(next(r["value"] for r in _rows("foregrounds/parameters.csv") if r["key"] == key))


@dataclass(frozen=True)
class Survey:
    name: str
    label: str
    nu: np.ndarray
    fwhm: np.ndarray             # arcmin
    noise: np.ndarray            # muK arcmin, polarisation
    ell_knee: np.ndarray
    alpha_knee: np.ndarray
    f_sky: float
    ell_min: int
    ell_max: int
    A_L: float
    fg_region: str
    sync_ref_ghz: float
    sync_scale: float = 1.0      # multiplies the synchrotron power
    dust_scale: float = 1.0
    fg_shape: str = "power law"  # "table": straight lines through the bins of the Planck table (robustness test, Planck regions only)

    def keep(self, mask):
        mask = np.asarray(mask, bool)
        return replace(self, nu=self.nu[mask], fwhm=self.fwhm[mask], noise=self.noise[mask], ell_knee=self.ell_knee[mask], alpha_knee=self.alpha_knee[mask])

    def with_(self, **kw):
        return replace(self, **kw)


def load(name):
    s = next(r for r in _rows("instruments/surveys.csv") if r["instrument"] == name)
    b = [r for r in _rows("instruments/bands.csv") if r["instrument"] == name]
    col = lambda k: np.array([float(r[k]) for r in b])
    return Survey(name, s["label"], col("nu_ghz"), col("fwhm_arcmin"), col("noise_uk_arcmin"), col("ell_knee"), col("alpha_knee"), float(s["f_sky"]),
                  int(s["ell_min"]), int(s["ell_max"]), float(s["A_L"]), s["fg_region"], float(s["sync_ref_ghz"]))


def _planck_bins(region, column):
    """Bin centres and values up to the first zero; later entries of the synchrotron column are compatible with noise."""
    rows = [r for r in _rows("foregrounds/planck2018_xi_bb.csv") if r["region"] == region]
    lc = np.array([(float(r["ell_lo"]) + float(r["ell_hi"])) / 2 for r in rows])
    a = np.array([float(r[column]) for r in rows])
    k = int(np.argmin(a > 0)) if (a <= 0).any() else a.size
    return lc[:k], a[:k]


def foreground_law(survey):
    """((A_d, alpha_d), (A_s, alpha_s)): D_ell = A (ell/80)^alpha for dust at 353 GHz and synchrotron at survey.sync_ref_ghz, in muK^2.
    Planck regions: least-squares power law through the bins of the table; others: values quoted by the source."""
    if survey.fg_region.startswith("LR"):
        out = []
        for column in ("A_d_353_uk2", "A_s_30_uk2"):
            lc, a = _planck_bins(survey.fg_region, column)
            slope, icpt = np.polyfit(np.log(lc / 80), np.log(a), 1)
            out.append((float(np.exp(icpt)), float(slope)))
    elif survey.fg_region == "SO":
        out = [(parameter("A_d_so"), -0.16), (parameter("A_s_so"), -0.93)]
    elif survey.fg_region == "BK":
        out = [(parameter("A_d_bk"), -0.42), (parameter("A_s_bk18_limit"), -0.6)]
    else:
        raise KeyError(survey.fg_region)
    return (survey.dust_scale * out[0][0], out[0][1]), (survey.sync_scale * out[1][0], out[1][1])


def foreground_dl(survey, ell):
    """(dust at 353 GHz, synchrotron at survey.sync_ref_ghz) as D_ell in muK^2."""
    ell, out = np.asarray(ell, float), []
    for (amp, slope), column, scale in zip(foreground_law(survey), ("A_d_353_uk2", "A_s_30_uk2"), (survey.dust_scale, survey.sync_scale)):
        if survey.fg_shape == "table" and survey.fg_region.startswith("LR"):
            lc, a = _planck_bins(survey.fg_region, column)
            x, y, le = np.log(lc), np.log(a), np.log(np.maximum(ell, lc[0]))
            out.append(scale * np.exp(np.where(le <= x[-1], np.interp(le, x, y), y[-1] + slope * (le - x[-1]))))
        else:
            out.append(amp * (ell / 80) ** slope)
    return out[0], out[1]


@dataclass(frozen=True)
class Binned:
    """Everything the bounds need, per multipole bin (C_ell in muK^2)."""
    survey: Survey
    bins: list
    ell: np.ndarray              # mode-weighted mean multipole
    n: np.ndarray                # number of modes
    T: np.ndarray                # tensor template at r = 1
    L: np.ndarray                # lensing template
    noise: np.ndarray            # (bin, nu), beam-deconvolved
    dust: np.ndarray             # power at 353 GHz
    sync: np.ndarray             # power at the synchrotron reference frequency

    @property
    def A_L(self):
        return self.survey.A_L


def bin_survey(survey, templates):
    ell_all, tens, lens = templates
    bins = make_bins(survey.ell_min, survey.ell_max)
    out = {k: [] for k in ("ell", "n", "T", "L", "noise", "dust", "sync")}
    white = (survey.noise * RAD_PER_ARCMIN) ** 2
    sig2 = (survey.fwhm * RAD_PER_ARCMIN / FWHM_PER_SIGMA) ** 2
    for lo, hi in bins:
        l = np.arange(lo, hi + 1, dtype=float)
        w = (2 * l + 1) / np.sum(2 * l + 1)
        dd, ds = foreground_dl(survey, l)
        cl = 2 * np.pi / (l * (l + 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            red = np.where(survey.ell_knee > 0, (l[:, None] / survey.ell_knee) ** survey.alpha_knee, 0.0)
        out["noise"].append(w @ (white * (1 + red) * np.exp(l[:, None] * (l[:, None] + 1) * sig2)))
        for k, v in (("ell", w @ l), ("n", survey.f_sky * np.sum(2 * l + 1)), ("T", w @ tens[lo:hi + 1]), ("L", w @ lens[lo:hi + 1]), ("dust", w @ (dd * cl)), ("sync", w @ (ds * cl))):
            out[k].append(v)
    return Binned(survey, bins, **{k: np.array(v) for k, v in out.items()})
