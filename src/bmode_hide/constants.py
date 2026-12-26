"""Physical constants.  Long names on purpose: the hidden bias is called ``h`` in the notes,
so no module may ever bind a one-letter name to a constant (see tests/test_constants.py)."""
import math

PLANCK_J_S = 6.62607015e-34        # exact, SI 2019
BOLTZMANN_J_K = 1.380649e-23       # exact, SI 2019
T_CMB_K = 2.7255                   # Fixsen 2009; CAMB default
HZ_PER_GHZ = 1.0e9
RAD_PER_ARCMIN = math.pi / 10800.0
FWHM_PER_SIGMA = math.sqrt(8.0 * math.log(2.0))
