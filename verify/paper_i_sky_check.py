"""Re-project each planned mask violation directly in harmonic space.

Use the map environment after scripts/rebuild_paper_i_maps.py. Compare
against the uncompressed foreground factors, without subtracting nearby
eigenvalues of ill-conditioned covariance ratios. This is a floating-point
check of the supplied maps, not an interval certificate or a sky inference.
"""
from dataclasses import replace
import json
import sys
import numpy as np
import healpy as hp
import path7_maps as maps
from path7_fixed import tail
from paper_i_reference import Sum
from bmode_hide import foregrounds as fg


def check(name, compare_storage=False):
    if compare_storage:
        for model in (*maps.DUSTS, "s1"):
            files = list(maps.map_sims.CACHE.glob(f"{model}_[0-9]*.npy"))
            if not files or any(np.load(f, mmap_mode="r").dtype != np.complex128 for f in files):
                raise ValueError("use fresh complex128 inputs")
    st = maps.map_sims.Setup(name)
    b = maps.binned(st)
    folder = maps.ROOT/"results"
    rows = json.loads((folder/"paper_i_maps_planned.json").read_text())[name]
    measured = {(r["sky"], r["envelope"]): r for r in rows}
    skies = {d: maps.masked(maps.map_sims.pysm(st, d), st) for d in maps.DUSTS}
    out = []
    for label, options in maps.ENVELOPES.items():
        m = replace(fg.ForegroundModel(), **options)
        q = maps.plan(b, m)
        fd, wd = fg.dust_nodes(st.s.nu, m.beta_d, m.temp_d, m.s_beta, m.s_temp)
        fs, ws = fg.sync_nodes(st.s.nu, m.beta_s, m.s_beta_s, st.s.sync_ref_ghz)
        factors = np.concatenate([fd*np.sqrt(m.lam2*wd*b.dust[:, None, None]),
                                  fs*np.sqrt(m.lam2*ws*b.sync[:, None, None])], axis=2)
        unit = np.sqrt(np.sum(factors**2, axis=2))
        def harmonic(alm, w, i):
            projected = np.ascontiguousarray(w@alm)
            return st.average[st.use][i] @ hp.alm2cl(projected, lmax=st.lmax)
        for d, sky in skies.items():
            stored = measured[d, label]
            F = st.spectra(sky)
            U = factors @ factors.transpose(0, 2, 1)
            ev, vec = np.linalg.eigh((F-U)/unit[:, :, None]/unit[:, None, :])
            k = int(np.argmax(ev[:, -1]))
            w = vec[k, :, -1]/unit[k]
            obs = harmonic(sky, w, k)
            cap = np.sum((w@factors[k])**2)
            diff = obs-cap
            u = np.sum(np.einsum("bi,bij->bj", q["w"], factors)**2, axis=1)
            fg_power = np.array([harmonic(sky, v, i) for i, v in enumerate(q["w"])])
            ratio = fg_power/u
            v = b.noise*(q["w"]**2)
            a = v.sum(axis=1)+b.L*b.survey.A_L
            mean_excess = q["scale"] @ (fg_power-u)
            null_sd = np.sqrt(2*np.sum((q["scale"]*(a+u))**2/b.n))
            if not compare_storage and (abs(diff-stored["scaled_excess"]) > 2.e-11 or
                abs(ratio.max()-stored["ratio_max_all"]) > 1.e-7 or
                abs((ratio @ q["share"])-stored["ratio_mean"]) > 1.e-7 or
                abs(ratio[q["share"]>.01].max()-stored["ratio_max"]) > 1.e-7):
                raise ValueError((name, label, d, diff, stored["scaled_excess"], ratio.max(), stored["ratio_max_all"], ratio @ q["share"], stored["ratio_mean"], ratio[q["share"]>.01].max(), stored["ratio_max"]))
            weights = q["scale"]*a/b.n
            nc = b.n*fg_power/a
            proxy = tail(q["high"], weights, b.n, nc)
            alt = Sum(weights, b.n, nc).sf(q["high"])
            if abs(proxy-alt) > 2.e-8:
                raise ArithmeticError((name, label, d, proxy, alt))
            out.append(dict(sky=d, envelope=label, bin=list(b.bins[k]),
                            proxy=proxy, proxy_difference=proxy-alt,
                            projected_powers=fg_power.tolist(), projected_limits=u.tolist(),
                            shares=q["share"].tolist(),
                            observed=obs, ceiling=cap, excess=diff, difference=diff-stored["scaled_excess"],
                            max_ratio_error=float(abs(ratio.max()-stored["ratio_max_all"])),
                            contrast_sd=float(mean_excess/null_sd),
                            vector=(w*unit[k]).tolist()))
    return out


if __name__ == "__main__":
    compare = sys.argv[1:] == ["--double"]
    if sys.argv[1:] and not compare:
        raise ValueError("unexpected mode")
    out = maps.ROOT/"results"
    if compare:
        base = json.loads((out/"paper_i_sky_check.json").read_text())
    result = {}
    for name in maps.ex.NAMES:
        data = check(name, compare)
        if compare:
            result[name] = []
            for x,y in zip(data, base[name], strict=True):
                assert x["sky"] == y["sky"] and x["envelope"] == y["envelope"]
                assert (x["excess"]>1.e-8) == (y["excess"]>1.e-8)
                result[name].append(dict(sky=x["sky"], envelope=x["envelope"],
                                         excess=x["excess"], difference=x["difference"],
                                         ratio_change=x["max_ratio_error"],
                                         size_change=x["proxy"]-y["proxy"],
                                         contrast_change=x["contrast_sd"]-y["contrast_sd"]))
        else:
            result[name] = data
        print(name, [(d["sky"], round(d["excess"], 8)) for d in data if d["envelope"] == "wide"], flush=True)
    file = out/("paper_i_map_precision.json" if compare else "paper_i_sky_check.json")
    file.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
