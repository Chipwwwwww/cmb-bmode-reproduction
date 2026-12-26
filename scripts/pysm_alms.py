"""B-mode multipoles of PySM foreground skies at every band of the instruments (Linux; needs healpy and pysm3).
usage: python scripts/pysm_alms.py MODEL OUTDIR FREQ [FREQ ...]      MODEL = d1, d4, d7, s1, ...
Written: OUTDIR/MODEL_NNNN.npy (complex64 a_lm^B up to l = 320 in uK_CMB, NNNN = GHz x 10)."""
import sys, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, healpy as hp
import pysm3, pysm3.units as u

LMAX, NSIDE = 320, 512


def main(model, out, freqs):
    os.makedirs(out, exist_ok=True)
    todo = [f for f in freqs if not os.path.exists(f"{out}/{model}_{round(10 * f):04d}.npy")]
    if not todo:
        return
    sky = pysm3.Sky(nside=NSIDE, preset_strings=[model])
    for f in todo:
        m = sky.get_emission(f * u.GHz).to(u.uK_CMB, equivalencies=u.cmb_equivalencies(f * u.GHz)).value
        b = hp.map2alm([np.zeros_like(m[0]), m[1], m[2]], lmax=LMAX, pol=True, iter=3)[2]
        np.save(f"{out}/{model}_{round(10 * f):04d}.npy", b.astype(np.complex128 if os.environ.get("PAPER_I_COMPLEX128") == "1" else np.complex64))
        print(model, f, "rms Q", float(m[1].std()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3:]])
