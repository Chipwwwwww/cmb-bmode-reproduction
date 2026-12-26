import os, pathlib, re, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, healpy as hp
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from bmode_hide import surveys, templates, foregrounds as fg
from bmode_hide.constants import RAD_PER_ARCMIN, FWHM_PER_SIGMA
from pysm_spectra import regions, windows, multipoles, HIGH_PASS
CACHE, OUT = ROOT / "data" / "cache" / "pysm", ROOT / "data" / "cache" / "maps"
REGION = {"litebird2022": "LR52", "litebird2026": "LR52", "so_goal_opt": "SO", "so_base_pess": "SO", "s4_sat": "BK"}


def layout(name):
    """(nside, lmax of the simulation, all bins, slice of the bins that are analysed)."""
    if name.startswith("litebird"):
        bins = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 12), (13, 15), (16, 18), (19, 21), (22, 25), (26, 29)] + [(k, k + 14) for k in range(30, 180, 15)] + [(180, 191), (192, 210), (211, 240)]
        return 128, 240, bins, slice(0, -2)
    bins = [(2, 9), (10, 19), (20, 29)] + [(k, k + 14) for k in range(30, 300, 15)] + [(300, 320)]
    return 256, 320, bins, slice(3, -1)


class Setup:
    def __init__(self, name):
        self.name, self.s = name, surveys.load(name)
        s, m = self.s, fg.ForegroundModel()
        self.nside, self.lmax, self.bins, self.use = layout(name)
        mask = self.region = regions(str(CACHE))[REGION[name]]
        self.mask = hp.ud_grade(mask, self.nside)
        l = self.l = np.arange(self.lmax + 1)
        w2, w4 = np.mean(self.mask ** 2), np.mean(self.mask ** 4)
        self.f_eff = w2 ** 2 / w4
        self.average, self.window = windows(self.mask, self.bins, self.lmax)
        self.low = HIGH_PASS[REGION[name]]
        _, tens, lens = templates.load("nt0_l600")
        self.tens, self.lens = [np.where(l >= self.low, x[:self.lmax + 1], 0.0) for x in (tens, lens)]
        sig2 = (s.fwhm * RAD_PER_ARCMIN / FWHM_PER_SIGMA) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            red = np.where(s.ell_knee > 0, (l[:, None] / s.ell_knee) ** s.alpha_knee, 0.0)
        self.noise = np.where(l[:, None] >= self.low, (s.noise * RAD_PER_ARCMIN) ** 2 * (1 + red) * np.exp(l[:, None] * (l[:, None] + 1) * sig2), 0.0)    # (l, nu), beam-deconvolved
        d, y = surveys.foreground_dl(s, np.maximum(l, 2))
        cl = np.where(l >= self.low, 2 * np.pi / np.maximum(l * (l + 1.0), 1), 0.0)
        self.dust, self.sync = d * cl, y * cl
        self.fd, self.fs = fg.dust_sed(s.nu, m.beta_d, m.temp_d, 353.0), fg.sync_sed_curved(s.nu, m.beta_s, 0.0, s.sync_ref_ghz)
        self.modes = self.f_eff * np.array([np.sum(2 * np.arange(a, z + 1) + 1) for a, z in self.bins])
        self.size = hp.Alm.getsize(self.lmax)
        ll, mm = hp.Alm.getlm(self.lmax)
        self.fold = (np.where(mm == 0, 1.0, 2.0) / (2 * ll + 1), ll)

    def alm(self, maps):
        return np.array([hp.map2alm(x * self.mask, lmax=self.lmax, iter=1) for x in maps])

    def spectra(self, A, B=None):
        """Bandpowers (bin, i, j) of the masked multipoles A (and B)."""
        wt, ll = self.fold
        B = A if B is None else B
        out = np.zeros((self.lmax + 1, len(A), len(B)))
        for i in range(len(A)):
            for j in range(len(B)):
                if B is A and j < i:
                    out[:, i, j] = out[:, j, i]
                else:
                    out[:, i, j] = np.bincount(ll, weights=wt * (A[i].real * B[j].real + A[i].imag * B[j].imag), minlength=self.lmax + 1)
        return np.einsum("bl,lij->bij", self.average[self.use], out)


def pysm(st, dust):
    """PySM multipoles rescaled to the measured amplitudes of the survey region, (nu, lm) in uK_CMB."""
    d = np.load(CACHE / f"spectra_{dust}_s1.npz")
    k, l = list(d["regions"]).index(REGION[st.name]), np.arange(max(st.s.ell_min, 10), min(st.s.ell_max, 300) + 1)
    fit = lambda c, f: np.exp(np.polyfit(np.log(l / 80), np.log(c[k, l, f, f] * l * (l + 1) / 2 / np.pi), 1, w=np.sqrt(2 * l + 1.0))[1])
    near = lambda f: int(np.argmin(abs(d["freq"] - f)))
    (Ad, _), (As, _) = surveys.foreground_law(st.s)
    if st.s.sync_ref_ghz != 30:
        As = As * float(fg.sync_sed_curved(np.array([30.0]), fg.ForegroundModel().beta_s, 0.0, st.s.sync_ref_ghz)[0]) ** 2
    a, c = (Ad / fit(d["dd"], near(353.0))) ** 0.5, (As / fit(d["ss"], near(30.0))) ** 0.5
    ll, mm = hp.Alm.getlm(st.lmax)
    big = hp.Alm.getidx(320, ll, mm)
    D, Y = [multipoles(str(CACHE), m, [round(10 * f) for f in st.s.nu], REGION[st.name], st.region) for m in (dust, "s1")]
    return np.array([(ll >= st.low) * (a * x + c * y)[big] for x, y in zip(D, Y)])
STATE = {}
