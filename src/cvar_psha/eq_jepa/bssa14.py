"""Boore, Stewart, Seyhan & Atkinson (2014) NGA-West2 GMM (BSSA14).

Boore, D.M., Stewart, J.P., Seyhan, E., Atkinson, G.M. (2014). NGA-West2 equations
for predicting PGA, PGV, and 5% damped PSA for shallow crustal earthquakes.
Earthquake Spectra 30(3), 1057-1085.

Equations are cited to the library copy
``Literature_MD/GMM/Regional/New Zealand/2014 - Boore - NGA-West2 equations for
predicting PGA, PGV, and 5% damped PSA for shallow crustal earthquakes.md``
(``BSSA14#Lx``). The coefficient table (published in the paper's electronic
supplement, not in the library text) is ported from the user's verified
implementation ``Projects/Seismic Agents/IS 1893 2025 MCP/GMMs/BSSA_2014_nga.py``
and checked against OpenQuake ``BooreEtAl2014`` (tests/test_audit_fixes.py).

Scope: RotD50 PGA and 5%-damped PSA (g) for 0.01 <= T <= 10 s; PGV is in the table
but not exposed. The basin term uses the BSSA14 default dz1 = 0 (BSSA14#L560-L565),
i.e. F_dz1 = 0, which is OpenQuake's ``region='nobasin'`` default.
"""
from __future__ import annotations

import numpy as np

# Index 0 = PGV (T = -1), index 1 = PGA (T = 0), then PSA periods (s).
PERIOD = np.array([-1, 0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10], dtype=float)
MH = np.array([6.2, 5.5, 5.5, 5.5, 5.5, 5.5, 5.5, 5.54, 5.74, 5.92, 6.05, 6.14, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2, 6.2])
E0 = np.array([5.037, 0.4473, 0.4534, 0.48598, 0.56916, 0.75436, 0.96447, 1.1268, 1.3095, 1.3255, 1.2766, 1.2217, 1.1046, 0.96991, 0.66903, 0.3932, -0.14954, -0.58669, -1.1898, -1.6388, -1.966, -2.5865, -3.0702])
E1 = np.array([5.078, 0.4856, 0.4916, 0.52359, 0.6092, 0.79905, 1.0077, 1.1669, 1.3481, 1.359, 1.3017, 1.2401, 1.1214, 0.99106, 0.69737, 0.4218, -0.11866, -0.55003, -1.142, -1.5748, -1.8882, -2.4874, -2.9537])
E2 = np.array([4.849, 0.2459, 0.2519, 0.29707, 0.40391, 0.60652, 0.77678, 0.8871, 1.0648, 1.122, 1.0828, 1.0246, 0.89765, 0.7615, 0.47523, 0.207, -0.3138, -0.71466, -1.23, -1.6673, -2.0245, -2.8176, -3.3776])
E3 = np.array([5.033, 0.4539, 0.4599, 0.48875, 0.55783, 0.72726, 0.9563, 1.1454, 1.3324, 1.3414, 1.3052, 1.2653, 1.1552, 1.012, 0.69173, 0.4124, -0.1437, -0.60658, -1.2664, -1.7516, -2.0928, -2.6854, -3.1726])
E4 = np.array([1.073, 1.431, 1.421, 1.4331, 1.4261, 1.3974, 1.4174, 1.4293, 1.2844, 1.1349, 1.0166, 0.95676, 0.96766, 1.0384, 1.2871, 1.5004, 1.7622, 1.9152, 2.1323, 2.204, 2.2299, 2.1187, 1.8837])
E5 = np.array([-0.1536, 0.05053, 0.04932, 0.053388, 0.061444, 0.067357, 0.073549, 0.055231, -0.042065, -0.11096, -0.16213, -0.1959, -0.22608, -0.23522, -0.21591, -0.18983, -0.1467, -0.11237, -0.04332, -0.014642, -0.014855, -0.081606, -0.15096])
E6 = np.array([0.2252, -0.1662, -0.1659, -0.16561, -0.1669, -0.18082, -0.19665, -0.19838, -0.18234, -0.15852, -0.12784, -0.092855, -0.023189, 0.029119, 0.10829, 0.17895, 0.33896, 0.44788, 0.62694, 0.76303, 0.87314, 1.0121, 1.0651])
C1 = np.array([-1.24300, -1.13400, -1.13400, -1.13940, -1.14210, -1.11590, -1.08310, -1.06520, -1.05320, -1.06070, -1.07730, -1.09480, -1.12430, -1.14590, -1.17770, -1.19300, -1.20630, -1.21590, -1.21790, -1.21620, -1.21890, -1.25430, -1.32530])
C2 = np.array([0.14890, 0.19170, 0.19160, 0.18962, 0.18842, 0.18709, 0.18225, 0.17203, 0.15401, 0.14489, 0.13925, 0.13388, 0.12512, 0.12015, 0.11054, 0.10248, 0.09645, 0.09636, 0.09764, 0.10218, 0.10353, 0.12507, 0.15183])
C3 = np.array([-0.00344, -0.00809, -0.00809, -0.00807, -0.00834, -0.00982, -0.01058, -0.01020, -0.00898, -0.00772, -0.00652, -0.00548, -0.00405, -0.00322, -0.00193, -0.00121, -0.00037, 0.00000, 0.00000, -0.00005, 0.00000, 0.00000, 0.00000])
H = np.array([5.3, 4.5, 4.5, 4.5, 4.49, 4.2, 4.04, 4.13, 4.39, 4.61, 4.78, 4.93, 5.16, 5.34, 5.6, 5.74, 6.18, 6.54, 6.93, 7.32, 7.78, 9.48, 9.66])
DELTAC3_CHTU = np.array([0.004350, 0.002860, 0.002820, 0.002780, 0.002760, 0.002960, 0.002960, 0.002880, 0.002790, 0.002610, 0.002440, 0.002200, 0.002110, 0.002350, 0.002690, 0.002920, 0.003040, 0.002920, 0.002620, 0.002610, 0.002600, 0.002600, 0.003030])
DELTAC3_ITJA = np.array([-0.000330, -0.002550, -0.002440, -0.002340, -0.002170, -0.001990, -0.002160, -0.002440, -0.002710, -0.002970, -0.003140, -0.003300, -0.003210, -0.002910, -0.002530, -0.002090, -0.001520, -0.001170, -0.001190, -0.001080, -0.000570, 0.000380, 0.001490])
C = np.array([-0.8400, -0.6000, -0.6037, -0.5739, -0.5341, -0.4580, -0.4441, -0.4872, -0.5796, -0.6876, -0.7718, -0.8417, -0.9109, -0.9693, -1.0154, -1.0500, -1.0454, -1.0392, -1.0112, -0.9694, -0.9195, -0.7766, -0.6558])
VC = np.array([1300.00, 1500.00, 1500.20, 1500.36, 1502.95, 1501.42, 1494.00, 1479.12, 1442.85, 1392.61, 1356.21, 1308.47, 1252.66, 1203.91, 1147.59, 1109.95, 1072.39, 1009.49, 922.43, 844.48, 793.13, 771.01, 775.00])
# f4 at T = 0.05, 0.075, 0.5 and 1.5 s: the reference implementation has -0.1963,
# -0.2287, -0.1704, -0.0679; OpenQuake 3.25.1 ``BooreEtAl2014.COEFFS`` has -0.192, -0.235,
# -0.175, -0.062 (consistent with the authors' July-2014 revised-f4 coefficient file).
# The OpenQuake values are used; the old ones moved soft-site (Vs30 < 760) medians by
# up to 2.4 % at those periods. All other entries agree with OpenQuake to rounding.
F4 = np.array([-0.1000, -0.1500, -0.1483, -0.1471, -0.1549, -0.1920, -0.2350, -0.2492, -0.2571, -0.2466, -0.2357, -0.2191, -0.1958, -0.1750, -0.1387, -0.1052, -0.0620, -0.0361, -0.0136, -0.0032, -0.0003, -0.0001, 0.0000])
F5 = np.array([-0.00844, -0.00701, -0.00701, -0.00728, -0.00735, -0.00647, -0.00573, -0.00560, -0.00585, -0.00614, -0.00644, -0.00670, -0.00713, -0.00744, -0.00812, -0.00844, -0.00771, -0.00479, -0.00183, -0.00152, -0.00144, -0.00137, -0.00136])
TAU1 = np.array([0.4010, 0.3980, 0.4020, 0.4090, 0.4450, 0.5030, 0.4740, 0.4150, 0.3540, 0.3440, 0.3500, 0.3630, 0.3810, 0.4100, 0.4570, 0.4980, 0.5250, 0.5320, 0.5370, 0.5430, 0.5320, 0.5110, 0.4870])
TAU2 = np.array([0.3460, 0.3480, 0.3450, 0.3460, 0.3640, 0.4260, 0.4660, 0.4580, 0.3880, 0.3090, 0.2660, 0.2290, 0.2100, 0.2240, 0.2660, 0.2980, 0.3150, 0.3290, 0.3440, 0.3490, 0.3350, 0.2700, 0.2390])
PHI1 = np.array([0.6440, 0.6950, 0.6980, 0.7020, 0.7210, 0.7530, 0.7450, 0.7280, 0.7200, 0.7110, 0.6980, 0.6750, 0.6430, 0.6150, 0.5810, 0.5530, 0.5320, 0.5260, 0.5340, 0.5360, 0.5280, 0.5120, 0.5100])
PHI2 = np.array([0.5520, 0.4950, 0.4990, 0.5020, 0.5140, 0.5320, 0.5420, 0.5410, 0.5370, 0.5390, 0.5470, 0.5610, 0.5800, 0.5990, 0.6220, 0.6250, 0.6190, 0.6180, 0.6190, 0.6160, 0.6220, 0.6340, 0.6040])
DPHIR = np.array([0.082, 0.100, 0.096, 0.092, 0.081, 0.063, 0.064, 0.087, 0.120, 0.136, 0.141, 0.138, 0.122, 0.109, 0.100, 0.098, 0.104, 0.105, 0.088, 0.070, 0.061, 0.058, 0.060])
DPHIV = np.array([0.080, 0.070, 0.070, 0.030, 0.029, 0.030, 0.022, 0.014, 0.015, 0.045, 0.055, 0.050, 0.049, 0.060, 0.070, 0.020, 0.010, 0.008, 0.000, 0.000, 0.000, 0.000, 0.000])
R1 = np.array([105.000, 110.000, 111.670, 113.100, 112.130, 97.930, 85.990, 79.590, 81.330, 90.910, 97.040, 103.150, 106.020, 105.540, 108.390, 116.390, 125.380, 130.370, 130.360, 129.490, 130.220, 130.720, 130.000])
R2 = np.array([272.000, 270.000, 270.000, 270.000, 270.000, 270.000, 270.040, 270.090, 270.160, 270.000, 269.450, 268.590, 266.540, 265.000, 266.510, 270.000, 262.410, 240.140, 195.000, 199.450, 230.000, 250.390, 210.000])

# Fixed constants: M_ref = 4.5, R_ref = 1 km (BSSA14#L718, #L761); V_ref = 760 m/s
# (BSSA14#L428); f1 = 0, f3 = 0.1 g, V1 = 225, V2 = 300 m/s (BSSA14 supplement, as in
# the reference implementation and OpenQuake).
M_REF, R_REF, V_REF = 4.5, 1.0, 760.0
F1, F3, V1, V2 = 0.0, 0.1, 225.0, 300.0
_IDX_PGA = 1
_SA_IDX = np.arange(2, len(PERIOD))           # PSA rows 0.01 ... 10 s
_LN_SA_T = np.log(PERIOD[_SA_IDX])

MECHANISMS = {"unspecified": 0, "SS": 1, "NS": 2, "RS": 3}
REGIONS = ("global", "california", "china_turkey", "italy_japan")


def _delta_c3(ip: int, region: str) -> float:
    # BSSA14#L363-L365: no correction for global / California-NZ-Taiwan.
    if region in ("global", "california"):
        return 0.0
    if region == "china_turkey":
        return float(DELTAC3_CHTU[ip])
    if region == "italy_japan":
        return float(DELTAC3_ITJA[ip])
    raise ValueError(f"unknown BSSA14 region {region!r}; choose from {REGIONS}")


def _ln_pga_rock(m: np.ndarray, rjb: np.ndarray, mech: int, region: str) -> np.ndarray:
    """ln PGA_r: Eq. 1 at V_S30 = 760 m/s (BSSA14#L432-L433), where F_S = 0."""
    return _source(_IDX_PGA, m, mech) + _path(_IDX_PGA, m, rjb, region)


def _source(ip: int, m: np.ndarray, mech: int) -> np.ndarray:
    """F_E, BSSA14 Eq. 2 (#L372)."""
    e_base = (E0, E1, E2, E3)[mech][ip]
    dm = m - MH[ip]
    return np.where(dm <= 0.0, e_base + E4[ip] * dm + E5[ip] * dm ** 2, e_base + E6[ip] * dm)


def _path(ip: int, m: np.ndarray, rjb: np.ndarray, region: str) -> np.ndarray:
    """F_P, BSSA14 Eqs. 3-4 (#L379, #L400)."""
    r = np.sqrt(rjb ** 2 + H[ip] ** 2)
    return (C1[ip] + C2[ip] * (m - M_REF)) * np.log(r / R_REF) + (C3[ip] + _delta_c3(ip, region)) * (r - R_REF)


def _site(ip: int, vs30: np.ndarray, pga_r: np.ndarray) -> np.ndarray:
    """F_S with dz1 = 0, BSSA14 Eqs. 5-8 (#L385, #L436, #L449-L450)."""
    ln_flin = C[ip] * np.log(np.minimum(vs30, VC[ip]) / V_REF)
    f2 = F4[ip] * (np.exp(F5[ip] * (np.minimum(vs30, 760.0) - 360.0)) - np.exp(F5[ip] * (760.0 - 360.0)))
    ln_fnl = F1 + f2 * np.log((pga_r + F3) / F3)
    return ln_flin + ln_fnl


def _tau_phi(ip: int, m: np.ndarray, rjb: np.ndarray, vs30: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """tau(M) and phi(M, R_JB, V_S30), BSSA14 Eqs. 14-17 (#L571, #L580-L582)."""
    w_m = np.clip(m - 4.5, 0.0, 1.0)
    tau = TAU1[ip] + (TAU2[ip] - TAU1[ip]) * w_m
    phi_m = PHI1[ip] + (PHI2[ip] - PHI1[ip]) * w_m
    w_r = np.clip(np.log(np.maximum(rjb, 1e-12) / R1[ip]) / np.log(R2[ip] / R1[ip]), 0.0, 1.0)
    phi_mr = phi_m + DPHIR[ip] * w_r
    w_v = np.clip(np.log(V2 / vs30) / np.log(V2 / V1), 0.0, 1.0)
    phi = phi_mr - DPHIV[ip] * w_v
    return tau, phi


def _at_index(ip, m, rjb, vs30, pga_r, mech, region):
    ln_y = _source(ip, m, mech) + _path(ip, m, rjb, region) + _site(ip, vs30, pga_r)
    tau, phi = _tau_phi(ip, m, rjb, vs30)
    return ln_y, tau, phi


def bssa14(
    mag: np.ndarray | float,
    rjb_km: np.ndarray | float,
    periods: np.ndarray | float,
    vs30: np.ndarray | float = 760.0,
    mechanism: str = "unspecified",
    region: str = "global",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """BSSA14 ``(ln_median_g, sigma, tau, phi)``, each of shape ``(n_periods, n_events)``.

    ``periods`` in seconds; ``0`` means PGA. PSA at 0.01 <= T <= 10 s; a period that
    is not in the coefficient table is handled by interpolating ln Y, tau and phi
    linearly in ln T between the bracketing tabulated periods (sigma =
    sqrt(tau^2 + phi^2), BSSA14 Eq. 13, #L613). ``mag``, ``rjb_km`` and ``vs30`` are
    broadcast against each other (event axis).
    """
    if mechanism not in MECHANISMS:
        raise ValueError(f"unknown mechanism {mechanism!r}; choose from {tuple(MECHANISMS)}")
    mech = MECHANISMS[mechanism]
    m, rjb, v = np.broadcast_arrays(
        np.atleast_1d(np.asarray(mag, dtype=np.float64)),
        np.atleast_1d(np.asarray(rjb_km, dtype=np.float64)),
        np.atleast_1d(np.asarray(vs30, dtype=np.float64)),
    )
    if np.any(rjb < 0.0) or np.any(v <= 0.0):
        raise ValueError("BSSA14 needs R_JB >= 0 and V_S30 > 0")
    T = np.atleast_1d(np.asarray(periods, dtype=np.float64))
    if np.any(T < 0.0) or np.any(T > 10.0) or np.any((T > 0.0) & (T < 0.01)):
        raise ValueError("BSSA14 periods must be 0 (PGA) or within [0.01, 10] s")

    pga_r = np.exp(_ln_pga_rock(m, rjb, mech, region))
    cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def at(ip: int):
        if ip not in cache:
            cache[ip] = _at_index(ip, m, rjb, v, pga_r, mech, region)
        return cache[ip]

    n_p, n_e = len(T), m.shape[0]
    ln_y = np.empty((n_p, n_e)); tau = np.empty((n_p, n_e)); phi = np.empty((n_p, n_e))
    for k, t in enumerate(T):
        if t == 0.0:
            ln_y[k], tau[k], phi[k] = at(_IDX_PGA)
            continue
        lt = np.log(t)
        j = int(np.searchsorted(_LN_SA_T, lt))
        if j < len(_LN_SA_T) and np.isclose(_LN_SA_T[j], lt, rtol=0.0, atol=1e-9):
            ln_y[k], tau[k], phi[k] = at(int(_SA_IDX[j]))
            continue
        lo, hi = j - 1, j
        w = (lt - _LN_SA_T[lo]) / (_LN_SA_T[hi] - _LN_SA_T[lo])
        a, b = at(int(_SA_IDX[lo])), at(int(_SA_IDX[hi]))
        ln_y[k] = (1.0 - w) * a[0] + w * b[0]
        tau[k] = (1.0 - w) * a[1] + w * b[1]
        phi[k] = (1.0 - w) * a[2] + w * b[2]
    sigma = np.sqrt(tau ** 2 + phi ** 2)
    return ln_y, sigma, tau, phi


def rjb_from_rhyp_point_source(r_hyp_km: np.ndarray | float, hypo_depth_km: np.ndarray | float) -> np.ndarray:
    """Point-source R_JB = R_epi = sqrt(R_hyp^2 - z_hyp^2), floored at 0.

    For a point rupture the Joyner-Boore distance (closest horizontal distance to the
    surface projection of the rupture) equals the epicentral distance. Finite-fault
    effects (R_JB < R_epi for large M) are not represented.
    """
    r = np.asarray(r_hyp_km, dtype=np.float64)
    z = np.maximum(np.asarray(hypo_depth_km, dtype=np.float64), 0.0)
    return np.sqrt(np.maximum(r ** 2 - z ** 2, 0.0))
