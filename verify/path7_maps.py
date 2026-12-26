"""Paper I. Empirical stress test on simulated, coupled, cut-sky scalar B maps.

For every survey, sky and envelope the band weights w_b, the bin weights, the detection threshold r95 and both critical values are fixed beforehand.  Then CMB + noise + foreground maps
are masked, transformed, and turned into one number. The inequalities below
are predictions of the independent-mode model, not guarantees on these maps.
Even in 'fixed', the amplitudes use the noiseless simulated foreground.
  false_alarm   r = 0 rejected although r = 0            theorem: <= 0.05 if the foreground lies below the envelope
  detection     r = 0 rejected if r = r95                 theorem: >= 0.95 for any foreground
  exclusion     r95 excluded if r = 0                     theorem: >= 0.95 if the foreground lies below the envelope
  false_exclusion   r95 excluded although r = r95         theorem: <= 0.05 for any foreground
Skies: the PySM models d1, d4, d7, d10, d12 with s1 (fixed, not Gaussian; scaled to the measured amplitudes of the region), "envelope" (Gaussian field with covariance U_l) and "closest"
(the least favourable foreground of sky 1, constant within each bin; both are the cases in which the theorem predicts equality).  Mask, window functions, bins and the numbers of modes n_b = f_eff sum (2l+1)
are those of scripts/map_sims.py; the maps are scalar B maps, so there is no E-to-B leakage.
usage (healpy): PYSM_CACHE=<data/cache/pysm> python verify/path7_maps.py NSIM WORKERS [SURVEY ...]   -> results/path7_maps_<survey>.json
                       python verify/path7_maps.py NSIM WORKERS pair [SURVEY ...]   only "envelope" and "closest", no PySM maps -> results/path7_maps_pair_<survey>.json
                       python verify/path7_maps.py NSIM WORKERS planned [SURVEY ...]  fixed means AND survey power laws, no foreground fits in the test
                       python verify/path7_maps.py NSIM WORKERS centre [SURVEY ...]  PySM maps only; "fixed", "fixed wide": envelopes that keep their own mean spectra (dust index 1.53, 19.6 K,
                       synchrotron index -3.1) instead of those of the sky; "0.15" to "0.25": scatter of the dust index between baseline and wide -> results/path7_maps_centre_<survey>.json
                       python verify/path7_maps.py 0 0 leak [SURVEY ...]   no simulation: r95 of this test if the mask carries the power of both foregrounds, of one of them or of none
                       from one multipole to another -> results/path7_maps_leak.json"""
import json, os, pathlib, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from dataclasses import replace
from multiprocessing import Pool
import healpy as hp
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
for d in ("src", "scripts", "verify"):
    sys.path.insert(0, str(ROOT / d))
import map_sims, path7_exact as ex, path7_scans as scans
from bmode_hide import surveys, foregrounds as fg

map_sims.REGION["litebird2026"] = "LR52"
map_sims.CACHE = pathlib.Path(os.environ.get("PYSM_CACHE", ROOT / "data" / "cache" / "pysm"))
SEED, LEVEL = 7071, 0.05
PLANNED_SEED = 2026122602
DUSTS = ("d1", "d4", "d7", "d10", "d12")
ENVELOPES = dict(baseline={}, wide=dict(s_beta=0.3, s_temp=2.0, s_beta_s=0.21))
CENTRE = {"fixed": {}, "fixed wide": ENVELOPES["wide"], "0.15": dict(s_beta=0.15), "0.20": dict(s_beta=0.20), "0.25": dict(s_beta=0.25)}
STATE = {}


def factor(a):
    """Square factor Z with Z Z' = a a'."""
    return np.linalg.qr(a.T, mode="r").T


def draw(rng, roots, st):
    """Multipoles (nu, lm) with covariance roots[l] roots[l]'."""
    ll, mm = hp.Alm.getlm(st.lmax)
    z = (rng.standard_normal((roots.shape[2], st.size)) + 1j * rng.standard_normal((roots.shape[2], st.size))) / 2 ** 0.5
    z[:, mm == 0] = z[:, mm == 0].real * 2 ** 0.5
    return np.einsum("aij,ja->ia", roots[ll], z)


def masked(alms, st):
    return st.alm([hp.alm2map(x, st.nside, lmax=st.lmax) for x in alms])


def measured(b, F, m):
    """Dust and synchrotron power per bin from the power in the band closest to 353 GHz and in the lowest band, for the mean spectra of m."""
    nu, hi, lo = b.survey.nu, int(np.argmin(abs(b.survey.nu - 353))), int(np.argmin(b.survey.nu))
    fd, fs = fg.dust_sed(nu, m.beta_d, m.temp_d, fg.DUST_REF_GHZ), fg.sync_sed_curved(nu, m.beta_s, 0.0, b.survey.sync_ref_ghz)
    a = np.linalg.solve(np.array([[fd[hi] ** 2, fs[hi] ** 2], [fd[lo] ** 2, fs[lo] ** 2]]), np.array([F[:, hi, hi], F[:, lo, lo]]))
    return np.maximum(a, 1e-3 * np.array([b.dust, b.sync]))


def pair(st, b, m, r):
    """Factors of the envelope U_l at every l and of the least favourable foreground of sky 1 of every bin (multipoles outside the bins take the nearest one)."""
    s, n = st.s, st.s.nu.size
    use = np.arange(max(st.low, 2), st.lmax + 1)
    one = surveys.Binned(s, None, use.astype(float), np.ones(use.size), st.tens[use], st.lens[use], st.noise[use], st.dust[use], st.sync[use])
    U, F1 = np.zeros((st.lmax + 1, n, n)), np.zeros((st.lmax + 1, n, n))
    U[use] = scans.bins(one, m).Z
    sky = scans.bins(b, m).skies(r)
    edges = st.bins[st.use]
    for l in range(2, st.lmax + 1):
        k = int(np.argmin([max(a - l, l - z, 0) for a, z in edges]))
        v, V = np.linalg.eigh(sky[k][1])
        F1[l] = V * np.sqrt(np.maximum(v, 0))
    return U, F1


def plan(b, m):
    """Everything about the test that is fixed before the data are seen."""
    p = scans.bins(b, m)
    r = p.detectable(LEVEL, 0.95)
    t = p.t_all(r)
    w, _, _ = p.best_all(t)
    total = np.einsum("bi,bij->bj", w, p.Z)
    foreground = np.sum(total ** 2, axis=1)
    # For diagnostics retain the original (uncompressed) SED columns. A
    # near-null projection can lose accuracy in a band-power quadratic form.
    D, wd = fg.dust_nodes(b.survey.nu, m.beta_d, m.temp_d, m.s_beta, m.s_temp)
    Y, ws = fg.sync_nodes(b.survey.nu, m.beta_s, m.s_beta_s, b.survey.sync_ref_ghz)
    direct = m.lam2*(b.dust*((w@D)**2@wd) + b.sync*((w@Y)**2@ws))
    power = foreground + np.sum(p.noise * w ** 2, axis=1) + p.lens                       # w'Aw
    on = t > 0
    c0, c1, n = t[on] / (1 + t[on]), t[on], p.modes[on]
    high = ex.quantile(LEVEL, c0, n)
    low = ex.quantile(1 - LEVEL, c1, n)
    return dict(r=r, w=w, scale=np.where(on, p.modes * t / (1 + t) / power, 0.0), high=high, low=low,
                envelope=direct, U=p.Z @ p.Z.transpose(0, 2, 1), share=p.modes * ex.g(t) / np.sum(p.modes * ex.g(t)))


def _init_worker(state):
    """A spawned worker does not inherit globals (macOS and Python 3.14+)."""
    STATE.clear()
    STATE.update(state)


def simulate(k):
    st, tests, roots, fixed = (STATE[x] for x in ("st", "tests", "roots", "fixed"))
    rng = np.random.default_rng([STATE["seed"], k])
    root = lambda cl: np.sqrt(cl)[:, None, None]
    lensing, tensor = masked(np.array([draw(rng, root(cl), st)[0] for cl in (st.s.A_L * st.lens, st.tens)]), st)
    noise = masked(np.array([draw(rng, root(st.noise[:, i]), st)[0] for i in range(st.s.nu.size)]), st)
    skies = dict(fixed, **{x: masked(draw(rng, roots[x], st), st) for x in roots})
    out = {}
    for key, q in tests.items():
        F = skies[key[0]]
        for truth in (0.0, q["r"]):
            total = 0.0
            for (i, weight), w, scale in zip(STATE["bins"], q["w"], q["scale"]):
                x = lensing[i] + truth ** 0.5 * tensor[i] + w @ (noise[:, i] + F[:, i])
                total += scale * np.sum(weight * (x.real ** 2 + x.imag ** 2))
            out[key + (truth > 0,)] = total
    return out


def binned(st, dust=None, sync=None):
    """The survey in the bins of the map test.  dust, sync: window functions for the two foregrounds; default: those of the mask."""
    u, W = st.use, st.window[st.use]
    ell = np.array([np.average(np.arange(a, z + 1), weights=2 * np.arange(a, z + 1) + 1) for a, z in st.bins[u]])
    return surveys.Binned(st.s, st.bins[u], ell, st.modes[u], W @ st.tens, W @ st.lens, W @ st.noise, (W if dust is None else dust) @ st.dust, (W if sync is None else sync) @ st.sync)


def leakage(names):
    rows = []
    for name in names:
        st = map_sims.Setup(name)
        own = np.zeros_like(st.window[st.use])                                                                 # power of the multipoles of the bin only
        for k, (a, z) in enumerate(st.bins[st.use]):
            l = np.arange(int(a), int(z) + 1)
            own[k, l] = (2 * l + 1) / np.sum(2 * l + 1)
        r = lambda *w: scans.bins(binned(st, *w), fg.ForegroundModel()).detectable(LEVEL, 0.95)
        rows.append(dict(instrument=name, both=r(), dust_only=r(None, own), sync_only=r(own, None), none=r(own, own)))
        print(rows[-1], flush=True)
    (ROOT / "results" / "path7_maps_leak.json").write_text(json.dumps(rows, indent=1))


def survey(name, nsim, workers, mode=""):
    t0 = time.time()
    st = map_sims.Setup(name)
    u, default = st.use, fg.ForegroundModel()
    ll, mm = hp.Alm.getlm(st.lmax)
    fold = np.where(mm == 0, 1.0, 2.0) / (2 * ll + 1)
    where = [np.nonzero((ll >= a) & (ll <= z))[0] for a, z in st.bins[u]]
    bins = [(i, fold[i] * st.average[u][k][ll[i]]) for k, i in enumerate(where)]
    b, tests, fixed, ratio = binned(st), {}, {}, {}
    diagnostics = {}
    seed = PLANNED_SEED if mode == "planned" else SEED
    plans = {label: plan(b, replace(default, **change)) for label, change in ENVELOPES.items()} if mode == "planned" else {}
    for d in DUSTS if mode != "pair" else ():
        fixed[d] = masked(map_sims.pysm(st, d), st)
        F = st.spectra(fixed[d])
        if mode != "planned":
            from pysm_check import mean_sed
            with np.load(map_sims.CACHE / f"spectra_{d}_s1.npz") as sky:
                i = list(sky["regions"]).index(map_sims.REGION[name])
                ell = np.arange(max(st.s.ell_min, 10), min(st.s.ell_max, 300) + 1)
                centre, _ = mean_sed(sky, i, ell, st.s.nu)
        for label, change in (CENTRE if mode == "centre" else ENVELOPES).items():
            if mode == "planned":
                m = replace(default, **change)
                q = tests[d, label] = plans[label]
            else:
                m = replace(default, **change) if label.startswith("fixed") else replace(default, beta_d=centre[0], temp_d=centre[1], beta_s=centre[2], **change)
                dust, sync = measured(b, F, m)
                q = tests[d, label] = plan(replace(b, dust=dust, sync=sync), m)
            projected = [weight @ np.abs(w@fixed[d][:, i])**2 for (i, weight), w in zip(bins, q["w"])]
            ratio[d, label] = np.array(projected) / q["envelope"]
            unit = np.sqrt(np.diagonal(q["U"], axis1=1, axis2=2))
            diff = (F - q["U"]) / unit[:, :, None] / unit[:, None, :]
            excess = np.linalg.eigvalsh(diff)[:, -1]
            peak = int(np.argmax(ratio[d, label]))
            diagnostics[d, label] = dict(centre=[m.beta_d, m.temp_d, m.beta_s],
                                         ratio_mean=float(q["share"] @ ratio[d, label]),
                                         ratio_max=float(np.max(ratio[d, label][q["share"] > .01])),
                                         ratio_max_all=float(ratio[d, label][peak]),
                                         peak_bin=list(b.bins[peak]), peak_share=float(q["share"][peak]),
                                         scaled_excess=float(excess.max()), f_eff=float(st.f_eff))
    if nsim == 0:
        # Recompute all deterministic fields without resampling CMB/noise.
        return {key: dict(r95=tests[key]["r"], **rec) for key, rec in diagnostics.items()}
    roots = {}
    if mode == "planned":
        fixed["none"] = np.zeros_like(fixed[DUSTS[0]])
        for label, q in plans.items():
            tests["none", label] = q
    if mode not in ("centre", "planned"):
        q = tests["envelope", "baseline"] = tests["closest", "baseline"] = plan(b, default)
        roots = dict(zip(("envelope", "closest"), pair(st, b, default, q["r"])))
    STATE.update(st=st, tests=tests, roots=roots, fixed=fixed, seed=seed, bins=bins)
    print(name, f"setup {time.time() - t0:.0f} s", flush=True)
    with Pool(workers, initializer=_init_worker, initargs=(STATE.copy(),)) as pool:
        res = pool.map(simulate, range(nsim), chunksize=2)
    rows = []
    for key, q in tests.items():
        x0, x1 = (np.array([r[key + (truth,)] for r in res]) for truth in (False, True))
        row = dict(instrument=name, sky=key[0], envelope=key[1], nsim=nsim, seed=seed, r95=q["r"], false_alarm=float(np.mean(x0 > q["high"])), detection=float(np.mean(x1 > q["high"])),
                   exclusion=float(np.mean(x0 < q["low"])), false_exclusion=float(np.mean(x1 < q["low"])))
        if key in ratio:
            row.update(diagnostics[key])
        rows.append(row)
        print("  ".join(f"{k} {v * 1e4:.1f}" if k == "r95" else f"{k} {v:.3f}" if isinstance(v, float) else f"{v}" for k, v in row.items()), flush=True)
    (ROOT / "results" / f"path7_maps_{mode and mode + '_'}{name}.json").write_text(json.dumps(rows, indent=1))
    print(name, f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    modes = [x for x in sys.argv[3:] if x in ("pair", "centre", "leak", "planned")]
    names = [x for x in sys.argv[3:] if x not in modes]
    if "leak" in modes:
        sys.exit(leakage(names or scans.NAMES))
    for name in names or scans.NAMES:
        survey(name, int(sys.argv[1]), int(sys.argv[2]), *modes)
