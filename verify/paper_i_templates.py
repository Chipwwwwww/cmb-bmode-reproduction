"""Recompute both CAMB templates without changing the input data."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from bmode_hide import templates


def check():
    for n, key in ((300,"nt0"),(600,"nt0_l600")):
        ell,T,L,meta = templates.run_camb(lmax=n,tensor_tilt=0.)
        print("CAMB",key,meta,flush=True)
        assert meta["nt"] == meta["ntrun"] == 0.
        assert meta["pivot_scalar"] == meta["pivot_tensor"] == .05
        grid,t,l = templates.load(key)
        np.testing.assert_array_equal(ell,grid)
        for name,old,new in (("tensor",t,T),("lens",l,L)):
            np.testing.assert_allclose(old,new,rtol=1.e-8,atol=0)
            print(name,"max relative difference ell>=2",
                  np.max(np.abs(old[2:]/new[2:]-1)),flush=True)


if __name__=="__main__":
    check()
