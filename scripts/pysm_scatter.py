"""Power-weighted mean and scatter of the SED parameters of the PySM templates in the three regions (Linux; needs healpy and pysm3).
Weight: polarised intensity squared times the mask squared, i.e. the contribution of a pixel to the power spectrum.
usage: python scripts/pysm_scatter.py CACHE [d1,d4,...]      -> CACHE/scatter.json
       python scripts/pysm_scatter.py CACHE d1,d10,... patches OUT.json      the scatter that is left inside patches of the sky (HEALPix pixels of nside 2 to 64), averaged over the
                                                                            region: what an analysis with separate spectral parameters in every patch still has to cope with"""
import json, os, sys
import numpy as np
from pysm_spectra import regions, NSIDE


def flat(component):
    return [x for y in component.components for x in flat(y)] if hasattr(component, "components") else [component]


def patches(cache, names, out_path):
    import healpy as hp, pysm3
    out, masks = json.load(open(out_path)) if os.path.exists(out_path) else {}, regions(cache)
    where = {n: hp.vec2pix(n, *hp.pix2vec(NSIDE, np.arange(hp.nside2npix(NSIDE)))) for n in (2, 4, 8, 16, 32, 64)}
    for name in names:
        for i, comp in enumerate(flat(pysm3.Sky(nside=NSIDE, preset_strings=[name]))):
            layered = hasattr(comp, "layers")
            q, s = (comp.layers.value[:, 1], comp.layers.value[:, 2]) if layered else (comp.Q_ref.value[None], comp.U_ref.value[None])
            power = q ** 2 + s ** 2
            for key, attr in (("beta_d", "mbb_index"), ("temp_d", "mbb_temperature"), ("beta_s", "pl_index")):
                if not hasattr(comp, attr):
                    continue
                v = getattr(comp, attr)
                v = np.asarray(getattr(v, "value", v), float) * np.ones(power.shape)
                for region, m in masks.items():
                    w = power * m[None] ** 2
                    mean = np.sum(w * v) / w.sum()
                    rec = {"region": float(np.sqrt(np.sum(w * (v - mean) ** 2) / w.sum()))}
                    for n, p in where.items():
                        size = hp.nside2npix(n)
                        a, b, c = (np.bincount(p, weights=x.sum(axis=0), minlength=size) for x in (w, w * v, w * v ** 2))
                        ok = a > 0
                        rec[str(n)] = float(np.sqrt(max(np.sum(c[ok] - b[ok] ** 2 / a[ok]), 0.0) / w.sum()))
                    out[f"{name}.{i}.{region}.{key}"] = rec
                    print(name, i, region, key, {k: round(x, 4) for k, x in rec.items()}, flush=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)


def main(cache, names):
    import pysm3
    path = f"{cache}/scatter.json"
    out, masks = json.load(open(path)) if os.path.exists(path) else {}, regions(cache)
    for name in names:
        for i, comp in enumerate(flat(pysm3.Sky(nside=NSIDE, preset_strings=[name]))):
            layered = hasattr(comp, "layers")                                                     # d12: several layers in every pixel, counted as separate sources
            q, s = (comp.layers.value[:, 1], comp.layers.value[:, 2]) if layered else (comp.Q_ref.value[None], comp.U_ref.value[None])
            power, maps = q ** 2 + s ** 2, {}
            for key, attr in (("beta_d", "mbb_index"), ("temp_d", "mbb_temperature"), ("beta_s", "pl_index")):
                if hasattr(comp, attr):
                    v = getattr(comp, attr)
                    maps[key] = np.asarray(getattr(v, "value", v), float) * np.ones(power.shape)
            for region, m in masks.items():
                w = power * m[None] ** 2
                w = w / w.sum()
                rec = {}
                for key, v in maps.items():
                    mu = float(np.sum(w * v))
                    rec[key] = [round(mu, 4), round(float(np.sqrt(np.sum(w * (v - mu) ** 2))), 4)]
                if min(rec.get("beta_d", [0, 0])[1], rec.get("temp_d", [0, 0])[1]) > 0:
                    x, y = maps["beta_d"] - rec["beta_d"][0], maps["temp_d"] - rec["temp_d"][0]
                    rec["corr"] = round(float(np.sum(w * x * y) / (rec["beta_d"][1] * rec["temp_d"][1])), 3)
                out[f"{name}.{i}.{region}"] = rec
                print(name, i, region, rec, flush=True)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    if sys.argv[3:4] == ["patches"]:
        sys.exit(patches(sys.argv[1], sys.argv[2].split(","), sys.argv[4]))
    main(sys.argv[1], (sys.argv + ["d1,d4,s1"])[2].split(","))
