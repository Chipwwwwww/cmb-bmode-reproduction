"""Multi-frequency B-mode power matrices of PySM skies inside three sky regions (Linux; needs healpy).
B-mode multipoles are turned into scalar B maps before masking, so there is no E-to-B leakage (the real one is an instrumental problem outside this work).
Ground-based surveys see only their own patch and filter the largest scales.  The B field of the full sky is not local (nor is the removal of low
multipoles), so the Galactic plane would leak into the clean patches with its own SED.  For the SO and BK regions the sky is therefore cut in the local
field sum_l sqrt((l+2)!/(l-2)!) a_lm Y_lm (second derivatives of Q and U, as in pure-B estimators) 10 degrees outside the patch before anything else is
done; multipoles below 20 are removed afterwards.
usage: python scripts/pysm_spectra.py CACHE DUST[,DUST...] SYNC      -> CACHE/spectra_DUST_SYNC.npz
with C_l^dd, C_l^ss and C_l^ds (region, l, i, j) in uK_CMB^2, so that both components can be rescaled to the measured amplitudes."""
import glob, os, re, sys
from multiprocessing import get_context
import numpy as np, healpy as hp
from scipy.special import gammaln

NSIDE, LMAX = 256, 300
HIGH_PASS = {"LR52": 2, "SO": 20, "BK": 20}                    # lowest multipole kept in the maps


def regions(cache):
    """LR52-like: the 52 per cent of the sky with the lowest dust polarisation smoothed to 5 deg; SO: 37 deg disc at RA 0, Dec -40 (10 per cent);
    BK: 20 deg disc at RA 0, Dec -57.5 (3 per cent).  All apodised."""
    out = {}
    pol = np.load(f"{cache}/polarised_dust_353.npy")
    order = np.argsort(pol)
    m = np.zeros(pol.size)
    m[order[:int(0.52 * pol.size)]] = 1
    out["LR52"] = m
    rot = hp.Rotator(coord=["C", "G"])
    v = np.array(hp.pix2vec(NSIDE, np.arange(hp.nside2npix(NSIDE))))
    for name, dec, rad in (("SO", -40.0, 37.0), ("BK", -57.5, 20.0)):
        c = rot(hp.ang2vec(np.radians(90 - dec), 0.0))
        out[name] = (v.T @ c > np.cos(np.radians(rad))).astype(float)
    for k, fwhm in (("LR52", 4.0), ("SO", 4.0), ("BK", 3.0)):                 # apodise inwards: smooth, then remove the outer half
        s = hp.smoothing(out[k], fwhm=np.radians(fwhm))
        out[k] = np.clip((s - 0.5) / 0.45, 0, 1) * out[k]
    return out


def surroundings(mask, margin=10.0):
    """1 where the mask is not zero, falling to 0 within `margin` degrees."""
    from scipy.spatial import cKDTree
    v = np.array(hp.pix2vec(hp.npix2nside(mask.size), np.arange(mask.size))).T
    dist = cKDTree(v[mask > 0]).query(v, distance_upper_bound=np.radians(margin) * 1.01)[0]
    ang = np.degrees(2 * np.arcsin(np.minimum(dist, 2) / 2))
    return np.where(ang < margin, np.cos(np.pi / 2 * np.minimum(ang / margin, 1)) ** 2, 0.0)


def _localise(job):
    source, target, around = job
    l = hp.Alm.getlm(320)[0]
    to_local = np.sqrt((l + 2.0) * (l + 1.0) * l * np.maximum(l - 1.0, 0.0))
    x = hp.alm2map(np.load(source).astype(complex) * to_local, NSIDE, lmax=320) * around
    np.save(target, np.where(l >= 2, hp.map2alm(x, lmax=320, iter=3) / np.maximum(to_local, 1.0), 0).astype(np.complex128 if os.environ.get("PAPER_I_COMPLEX128") == "1" else np.complex64))


def multipoles(cache, model, files, region, mask):
    """B multipoles (l <= 320) of a sky model for every frequency label, as a survey of this region sees them."""
    if HIGH_PASS[region] <= 2:
        return [np.load(f"{cache}/{model}_{x:04d}.npy").astype(complex) for x in files]
    os.makedirs(f"{cache}/local_{region}", exist_ok=True)
    path = lambda x: f"{cache}/local_{region}/{model}_{x:04d}.npy"
    todo = [x for x in files if not os.path.exists(path(x))]
    if todo:
        around = surroundings(mask)
        with get_context("spawn").Pool(min(6, len(todo))) as pool:                                               # fork hangs once healpy has started its threads
            pool.map(_localise, [(f"{cache}/{model}_{x:04d}.npy", path(x), around) for x in todo])
    return [np.load(path(x)).astype(complex) for x in files]


def coupling(w, lmax):
    """MASTER matrix of a scalar field: <pseudo C_l> = sum_l' M_ll' C_l', from the power spectrum w of the mask (Hivon et al. 2002)."""
    l = np.arange(lmax + 1)
    fac = gammaln(np.arange(4 * lmax + 3) + 1.0)
    M = np.zeros((lmax + 1, lmax + 1))
    for a in l:
        l3 = np.arange(w.size)[:, None]
        g2 = a + l[None] + l3
        ok = (g2 % 2 == 0) & (l3 >= abs(a - l[None])) & (l3 <= a + l[None])
        g = g2 // 2
        i, j = np.nonzero(ok)
        G, b, c = g[i, j], l[j], i
        lw = fac[2 * G - 2 * a] + fac[2 * G - 2 * b] + fac[2 * G - 2 * c] - fac[2 * G + 1] + 2 * (fac[G] - fac[G - a] - fac[G - b] - fac[G - c])
        M[a] = np.bincount(j, weights=(2 * c + 1) * w[c] * np.exp(lw), minlength=lmax + 1)
    return M * (2 * l + 1) / (4 * np.pi)


def windows(mask, bins, lmax):
    """(P, window): P C_l(masked field) = bandpowers, window C_l = their expectation for an isotropic field; normalised by the mean of mask^2.
    The bandpowers are not decoupled: a decoupled spectrum of one fixed sky can be negative, this one is a positive matrix by construction."""
    l, w2 = np.arange(lmax + 1), np.mean(mask ** 2)
    P = np.array([np.where((l >= a) & (l <= z), 2 * l + 1.0, 0.0) for a, z in bins])
    P /= P.sum(axis=1, keepdims=True) * w2
    return P, P @ coupling(hp.anafast(mask, lmax=min(3 * hp.npix2nside(mask.size) - 1, 2 * lmax), iter=3), lmax)


def main(cache, dusts, sync):
    f = sorted(int(re.search(r"_(\d{4})\.npy", x).group(1)) for x in glob.glob(f"{cache}/{sync}_[0-9]*.npy"))
    if not os.path.exists(f"{cache}/polarised_dust_353.npy"):
        import pysm3, pysm3.units as u
        m = pysm3.Sky(nside=NSIDE, preset_strings=["d1"]).get_emission(353 * u.GHz).value
        q, w = [hp.smoothing(x, fwhm=np.radians(5.0)) for x in m[1:]]
        np.save(f"{cache}/polarised_dust_353.npy", np.hypot(q, w))
    masks = regions(cache)
    ell = hp.Alm.getlm(320)[0]

    def masked(model):
        """Multipoles of the masked maps of every region."""
        return {name: [hp.map2alm(hp.alm2map(a * (ell >= HIGH_PASS[name]), NSIDE, lmax=320) * m, lmax=LMAX, iter=1) for a in multipoles(cache, model, f, name, m)] for name, m in masks.items()}

    n, w2 = len(f), {name: np.mean(m ** 2) for name, m in masks.items()}

    def cross(A, B, same):
        out = np.zeros((len(masks), LMAX + 1, n, n))
        for k, name in enumerate(masks):
            for i in range(n):
                for j in range(i if same else 0, n):
                    out[k, :, i, j] = hp.alm2cl(A[name][i], B[name][j], lmax=LMAX) / w2[name]
                    if same:
                        out[k, :, j, i] = out[k, :, i, j]
        return out

    S = masked(sync)
    ss = cross(S, S, True)
    for dust in dusts:
        D = masked(dust)
        dd = cross(D, D, True)
        np.savez_compressed(f"{cache}/spectra_{dust}_{sync}.npz", freq=np.array(f) / 10, regions=list(masks), fsky=[np.mean(m) for m in masks.values()], w2=list(w2.values()), dd=dd, ss=ss, ds=cross(D, S, False))
        l80 = lambda c, k, i: 80 * 81 / 2 / np.pi * c[k, 75:86, i, i].mean()
        print(dust, "D_80 at 353 GHz:", {m: float(l80(dd, k, f.index(3530)).round(2)) for k, m in enumerate(masks)}, sync, "at 30 GHz:", {m: float(l80(ss, k, f.index(300)).round(4)) for k, m in enumerate(masks)}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3])
