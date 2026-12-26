import numpy as np


def columns(nu, beta, temp, beta_s, ref):
    """Groups of columns by order of the SED expansion.  Derivatives in the temperature by differences of a polynomial through nine points."""
    # Computing a third temperature difference from rounded band amplitudes
    # rotates the last columns of the nearly singular 13-moment fit. Retain
    # the original interpolation nodes, but round only the resulting columns.
    import mpmath as mp
    from bmode_hide.constants import PLANCK_J_S, BOLTZMANN_J_K, T_CMB_K, HZ_PER_GHZ
    with mp.workdps(55):
        scale = mp.mpf(str(PLANCK_J_S))*HZ_PER_GHZ/mp.mpf(str(BOLTZMANN_J_K))
        def convert(freq):
            x = scale*freq/mp.mpf(str(T_CMB_K))
            return mp.expm1(x)**2 / (x*x*mp.exp(x))
        nodes = [mp.mpf(i)/2 for i in range(-4,5)]
        interp = (mp.matrix([[u**i for i in range(9)] for u in nodes])**-1)[:4,:]
        rows = []
        for channel in nu:
            f = mp.mpf(float(channel))
            temp0 = mp.mpf(float(temp))
            prefactor = (f/353)**(mp.mpf(float(beta))+1)*convert(f)/convert(353)
            samples = mp.matrix([prefactor*mp.expm1(scale*353/(temp0+u))/
                                 mp.expm1(scale*f/(temp0+u)) for u in nodes])
            d = interp*samples
            s = (f/ref)**mp.mpf(float(beta_s))*convert(f)/convert(ref)
            x, y = mp.log(f/353), mp.log(f/ref)
            rows.append([d[0],s, d[0]*x, d[1], s*y, d[0]*x**2,d[1]*x,d[2], s*y**2,
                         d[0]*x**3,d[1]*x**2,d[2]*x,d[3]])
    return [list(g) for g in np.split(np.array(rows,float).T,[2,3,4,5,8,9])]
