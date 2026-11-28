
"""BSSA14 ground-motion model wrapper (GEM hazardlib implementation) for the L2 layer."""
import numpy as np
from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014
from openquake.hazardlib import imt as oqimt

_GSIM = BooreEtAl2014()

def bssa14(mag, rjb, vs30=760.0, rake=0.0, periods=(1.0,)):
    """Return (mu_ln_g, sigma_ln, tau_ln, phi_ln), each shape (n_periods, n_sites).

    mu is the natural log of median Sa in units of g (hazardlib returns ln g for SA/PGA).
    """
    mag = np.atleast_1d(np.asarray(mag, float))
    rjb = np.atleast_1d(np.asarray(rjb, float))
    n = max(mag.size, rjb.size)
    mag = np.resize(mag, n); rjb = np.resize(rjb, n)
    vs = np.resize(np.atleast_1d(vs30).astype(float), n)
    rk = np.resize(np.atleast_1d(rake).astype(float), n)
    ctx = np.recarray(n, dtype=np.dtype([('mag', float), ('rjb', float),
                                         ('vs30', float), ('rake', float),
                                         ('z1pt0', float), ('sids', np.uint32)]))
    ctx.mag = mag; ctx.rjb = rjb; ctx.vs30 = vs; ctx.rake = rk
    ctx.z1pt0 = np.full(n, np.nan)      # triggers the GMM's own default basin term
    ctx.sids = np.arange(n, dtype=np.uint32)
    imts = [oqimt.SA(T) if T > 0 else oqimt.PGA() for T in np.atleast_1d(periods)]
    sh = (len(imts), n)
    mean, sig, tau, phi = (np.zeros(sh) for _ in range(4))
    _GSIM.compute(ctx, imts, mean, sig, tau, phi)
    return mean, sig, tau, phi
