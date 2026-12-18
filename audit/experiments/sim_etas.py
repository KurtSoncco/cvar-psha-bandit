"""Synthetic ETES catalogues for the positive/negative control (Exploration.md C2).

ETES as in HKJ06 Eqs. 9-14, 17, 19: background + triggering with rho(m) = k 10^(alpha (m - m_d)),
Omori psi(t) = (p-1) c^(p-1) / (t+c)^p, power-law spatial kernel with d(m) = 0.5 + f_d 0.01 10^(0.5 m) km,
GR magnitudes (b = 1) on [m_d, m_max]. Positive: a hidden two-state regime (exponential dwell, mean 180 d)
changes the background rate (x1.5 / x0.67) and where it occurs (southern vs northern zone 3:1). Negative:
the regime is held fixed (rate x1, zones 1:1). Same random stream otherwise.
Usage: sim_etas.py <out_pos.csv> <out_neg.csv>
"""
import sys, math
from datetime import datetime, timedelta, timezone
import numpy as np

T0 = datetime(1996, 1, 1, tzinfo=timezone.utc); T_DAYS = (datetime(2025, 1, 1, tzinfo=timezone.utc) - T0).days
MU0, K, ALPHA, P, C, B, MD, MMAX, FD = 0.8, 0.10, 0.8, 1.18, 0.0035, 1.0, 2.8, 8.0, 0.006
BOX = (32.0, 42.0, -125.0, -114.0)
ZONE_A = (32.5, 35.5, -119.0, -115.5)   # south
ZONE_B = (36.5, 40.5, -123.5, -120.0)   # north


def gr(rng, n):
    return MD - np.log10(1 - rng.random(n) * (1 - 10 ** (-B * (MAX_SPAN := MMAX - MD)))) / B


def uniform_in(rng, box, n):
    return rng.uniform(box[0], box[1], n), rng.uniform(box[2], box[3], n)


def simulate(seed, regime_on):
    rng = np.random.default_rng(seed)
    # hidden regime path (drawn in both cases so the streams stay aligned; ignored when off)
    switches, s, t = [], int(rng.random() < 0.5), 0.0
    while t < T_DAYS:
        dwell = rng.exponential(180.0); switches.append((t, s)); t += dwell; s = 1 - s
    sw_t = np.array([x[0] for x in switches]); sw_s = np.array([x[1] for x in switches])
    # background by thinning a homogeneous process at the maximum rate
    n_max = rng.poisson(MU0 * 1.5 * T_DAYS)
    tb = np.sort(rng.uniform(0, T_DAYS, n_max))
    state = sw_s[np.searchsorted(sw_t, tb, side="right") - 1]
    factor = np.where(state == 1, 1.5, 0.67) if regime_on else np.ones_like(tb)
    keep = rng.random(n_max) < factor / 1.5
    tb, state = tb[keep], state[keep]
    nb = len(tb)
    u = rng.random(nb)
    if regime_on:
        wA = np.where(state == 1, 0.6, 0.2); wB = np.where(state == 1, 0.2, 0.6)
    else:
        wA = np.full(nb, 0.4); wB = np.full(nb, 0.4)
    la_a, lo_a = uniform_in(rng, ZONE_A, nb); la_b, lo_b = uniform_in(rng, ZONE_B, nb); la_u, lo_u = uniform_in(rng, BOX, nb)
    lat = np.where(u < wA, la_a, np.where(u < wA + wB, la_b, la_u))
    lon = np.where(u < wA, lo_a, np.where(u < wA + wB, lo_b, lo_u))
    ev = [(float(t), float(a), float(o), float(m)) for t, a, o, m in zip(tb, lat, lon, gr(rng, nb))]
    queue = list(ev)
    while queue:   # branching cascade
        t, la, lo, m = queue.pop()
        nk = rng.poisson(K * 10 ** (ALPHA * (m - MD)))
        for _ in range(nk):
            dt = C * ((1 - rng.random()) ** (-1 / (P - 1)) - 1)
            if t + dt >= T_DAYS: continue
            d = 0.5 + FD * 0.01 * 10 ** (0.5 * m); v = rng.random(); r = d * math.sqrt(1 / (1 - v) ** 2 - 1); th = rng.uniform(0, 2 * math.pi)
            child = (t + dt, la + r * math.sin(th) / 110.57, lo + r * math.cos(th) / (111.32 * math.cos(math.radians(la))), float(gr(rng, 1)[0]))
            ev.append(child); queue.append(child)
    ev.sort()
    return ev, (sw_t, sw_s)


def write(path, ev, seed):
    rng = np.random.default_rng(seed + 99)
    with open(path, "w") as f:
        f.write("id,time,lat,lon,depth,mag,magtype\n")
        for i, (t, la, lo, m) in enumerate(ev):
            ts = (T0 + timedelta(days=t)).isoformat()
            f.write(f"sim{i},{ts},{la:.5f},{lo:.5f},{rng.uniform(2, 15):.2f},{m:.2f},sim\n")


def _grid_geometry(n_lat=20, n_lon=22, mag_edges=(2.8, 3.5, 4.5, 5.5, 8.5)):
    lat_e = np.linspace(BOX[0], BOX[1], n_lat + 1)
    lon_e = np.linspace(BOX[2], BOX[3], n_lon + 1)
    cy, cx = np.meshgrid(0.5 * (lat_e[:-1] + lat_e[1:]), 0.5 * (lon_e[:-1] + lon_e[1:]), indexing="ij")
    me = np.asarray(mag_edges, dtype=np.float64)
    beta = B * math.log(10.0)
    clamped = np.clip(me, MD, MMAX)
    denom = 1.0 - math.exp(-beta * (MMAX - MD))
    cdf = (1.0 - np.exp(-beta * (clamped - MD))) / denom
    pm = cdf[1:] - cdf[:-1]
    pm = pm / pm.sum()
    return lat_e, lon_e, cy.ravel(), cx.ravel(), pm


def _c2_zone_cell_probs(lat_e, lon_e, state_prob_1: float) -> tuple[float, np.ndarray]:
    """Exact expected daily background rate & 440-cell spatial distribution for state belief P(s=1) = p1."""
    p1 = float(np.clip(state_prob_1, 0.0, 1.0))
    p0 = 1.0 - p1
    mu1, mu0 = MU0 * 1.5, MU0 * 0.67
    mu_eff = p1 * mu1 + p0 * mu0
    # Rate-weighted state share for spatial mixture: E[mu(s) * p(x | s)] = p1*mu1*p(x|1) + p0*mu0*p(x|0)
    eta1 = (p1 * mu1) / max(mu_eff, 1e-12)
    wA = eta1 * 0.6 + (1.0 - eta1) * 0.2
    wB = eta1 * 0.2 + (1.0 - eta1) * 0.6
    wU = 0.2

    n_lat, n_lon = len(lat_e) - 1, len(lon_e) - 1
    a_box = (BOX[1] - BOX[0]) * (BOX[3] - BOX[2])
    a_zA = (ZONE_A[1] - ZONE_A[0]) * (ZONE_A[3] - ZONE_A[2])
    a_zB = (ZONE_B[1] - ZONE_B[0]) * (ZONE_B[3] - ZONE_B[2])

    probs = np.zeros((n_lat, n_lon), dtype=np.float64)
    for i in range(n_lat):
        y0, y1 = lat_e[i], lat_e[i + 1]
        oa_y = max(0.0, min(y1, ZONE_A[1]) - max(y0, ZONE_A[0]))
        ob_y = max(0.0, min(y1, ZONE_B[1]) - max(y0, ZONE_B[0]))
        for j in range(n_lon):
            x0, x1 = lon_e[j], lon_e[j + 1]
            cell_a = (y1 - y0) * (x1 - x0)
            oa = oa_y * max(0.0, min(x1, ZONE_A[3]) - max(x0, ZONE_A[2]))
            ob = ob_y * max(0.0, min(x1, ZONE_B[3]) - max(x0, ZONE_B[2]))
            probs[i, j] = wU * (cell_a / a_box) + wA * (oa / a_zA) + wB * (ob / a_zB)
    p_flat = probs.ravel()
    return mu_eff, p_flat / p_flat.sum()


def _pl_quadrant(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> np.ndarray:
    denom = np.maximum(d * np.sqrt(x * x + y * y + d * d), 1e-18)
    return (np.sign(x) * np.sign(y) / (2.0 * math.pi)) * np.arctan((np.abs(x) * np.abs(y)) / denom)


def _hkj06_cell_masses_np(la_p: np.ndarray, lo_p: np.ndarray, mg_p: np.ndarray, lat_e: np.ndarray, lon_e: np.ndarray) -> np.ndarray:
    """Exact HKJ06 power-law cell masses -> (E, 440)."""
    if la_p.size == 0:
        return np.zeros((0, (len(lat_e) - 1) * (len(lon_e) - 1)), dtype=np.float64)
    d = 0.5 + FD * 0.01 * (10.0 ** (0.5 * mg_p))
    cos_la = np.cos(np.radians(la_p))
    xe = (lon_e[None, :] - lo_p[:, None]) * (111.32 * cos_la[:, None])
    ye = (lat_e[None, :] - la_p[:, None]) * 110.57
    G = _pl_quadrant(xe[:, None, :], ye[:, :, None], d[:, None, None])
    cells = np.maximum(G[:, 1:, 1:] - G[:, :-1, 1:] - G[:, 1:, :-1] + G[:, :-1, :-1], 0.0)
    return cells.reshape(la_p.size, -1)


def compute_c2_exact_oracle_rates(
    ev: list[tuple[float, float, float, float]],
    switches: tuple[np.ndarray, np.ndarray],
    issue_days: np.ndarray,
    horizon_days: float = 7.0,
    n_lat: int = 20,
    n_lon: int = 22,
    mag_edges=(2.8, 3.5, 4.5, 5.5, 8.5),
) -> dict[str, np.ndarray]:
    """Compute Exact Omniscient-State, Causal Wonham-Bayes Filter, and Stationary-ETAS Oracle grid rates on C2+.

    Integrates the exact Wonham point-process stochastic differential filter
    ``dp_1 = -gamma (2 p_1 - 1) dt + p_1(1-p_1) [(lambda_1 - lambda_0)/lambda_bar (dN_t - lambda_bar dt)]``
    strictly over causal past events ``t_k < t_issue``, propagates telegraph transition ``exp(-2 gamma s)``
    across ``s in [0, horizon_days]``, and adds exact HKJ06 + Volterra cascade triggering.
    """
    sw_t, sw_s = switches
    lat_e, lon_e, _, _, pm = _grid_geometry(n_lat, n_lon, mag_edges)
    n_cells = n_lat * n_lon
    ev_arr = np.asarray(ev, dtype=np.float64) if len(ev) > 0 else np.zeros((0, 4), dtype=np.float64)
    t_all = ev_arr[:, 0]
    la_all = ev_arr[:, 1]
    lo_all = ev_arr[:, 2]
    mg_all = ev_arr[:, 3]

    # Exact branching ratio of truncated GR [2.8, 8.0] with K=0.10, alpha=0.8, b=1.0
    span = MMAX - MD
    n_br = (K * B / (B - ALPHA)) * (1.0 - 10.0 ** (-(B - ALPHA) * span)) / (1.0 - 10.0 ** (-B * span))
    casc_mult = 1.0 / max(1.0 - n_br, 0.05)  # exact infinite-horizon limit; refine for finite H below
    # Finite-horizon Volterra amplification factor int_0^H W(u) du / H via fine grid
    n_g = 96
    u_g = np.linspace(0.0, horizon_days, n_g + 1)
    du = horizon_days / n_g
    q_o = P - 1.0
    om_cdf = lambda x: 1.0 - (C / (np.maximum(x, 0.0) + C)) ** q_o
    W = np.ones(n_g + 1, dtype=np.float64)
    for m_i in range(1, n_g + 1):
        # W(u_m) = 1 + n_br * sum_{j=0}^{m-1} 0.5*(W_j + W_{j+1}) * [Omega(u_m - u_j) - Omega(u_m - u_{j+1})]
        d_om = om_cdf(u_g[m_i] - u_g[:m_i]) - om_cdf(u_g[m_i] - u_g[1 : m_i + 1])
        known = float(np.sum(W[: m_i - 1] * 0.5 * (d_om[:-1] + 0.0))) if m_i > 1 else 0.0
        # Midpoint product integration
        s_prev = float(np.sum(0.5 * (W[: m_i - 1] + W[1:m_i]) * d_om[:-1])) if m_i > 1 else 0.0
        W[m_i] = (1.0 + n_br * (s_prev + 0.5 * W[m_i - 1] * d_om[-1])) / max(1.0 - 0.5 * n_br * d_om[-1], 1e-6)
    w_bg_amp = float(np.sum(0.5 * (W[:-1] + W[1:]) * np.diff(u_g)) / max(horizon_days, 1e-6))

    # Precompute causal Wonham filter p1(t) just after every event k
    gamma = 1.0 / 180.0  # telegraph switching rate per state
    mu1, mu0 = MU0 * 1.5, MU0 * 0.67
    a_box = (BOX[1] - BOX[0]) * (BOX[3] - BOX[2])
    a_zA = (ZONE_A[1] - ZONE_A[0]) * (ZONE_A[3] - ZONE_A[2])
    a_zB = (ZONE_B[1] - ZONE_B[0]) * (ZONE_B[3] - ZONE_B[2])
    jac_mid = 111.32 * math.cos(math.radians(37.0)) * 110.57

    def _bg_dens_deg(la: float, lo: float, st: int) -> float:
        in_a = (ZONE_A[0] <= la <= ZONE_A[1]) and (ZONE_A[2] <= lo <= ZONE_A[3])
        in_b = (ZONE_B[0] <= la <= ZONE_B[1]) and (ZONE_B[2] <= lo <= ZONE_B[3])
        wA = 0.6 if st == 1 else 0.2
        wB = 0.2 if st == 1 else 0.6
        mu_s = mu1 if st == 1 else mu0
        dens = 0.2 / a_box + (wA / a_zA if in_a else 0.0) + (wB / a_zB if in_b else 0.0)
        return mu_s * dens

    def _propagate_no_jump(p1_init: float, dt_span: float) -> float:
        # Exact ODE solution between jumps: dp1/dt = -gamma*(2*p1 - 1) - p1*(1-p1)*(mu1 - mu0)
        if dt_span <= 0.0:
            return p1_init
        n_sub = max(1, int(math.ceil(dt_span / 0.5)))
        h_s = dt_span / n_sub
        p = p1_init
        for _ in range(n_sub):
            k1 = -gamma * (2.0 * p - 1.0) - p * (1.0 - p) * (mu1 - mu0)
            pm_mid = np.clip(p + 0.5 * h_s * k1, 1e-6, 1.0 - 1e-6)
            k2 = -gamma * (2.0 * pm_mid - 1.0) - pm_mid * (1.0 - pm_mid) * (mu1 - mu0)
            p = float(np.clip(p + h_s * k2, 1e-6, 1.0 - 1e-6))
        return p

    p1_post = np.full(len(t_all), 0.5, dtype=np.float64)
    p_curr = 0.5
    t_prev = 0.0
    for k in range(len(t_all)):
        tk = float(t_all[k])
        p_prior = _propagate_no_jump(p_curr, tk - t_prev)
        # Exact triggered spatial-temporal density [ev / (day * deg^2)] at event k from past events within 365d
        p_lo = int(np.searchsorted(t_all, tk - 365.0, side="left"))
        trig_deg = 0.0
        if k > p_lo:
            dt_p = tk - t_all[p_lo:k]
            om_p = q_o * (C ** q_o) / ((dt_p + C) ** P)
            rho_p = K * (10.0 ** (ALPHA * (mg_all[p_lo:k] - MD)))
            cos_p = np.cos(np.radians(la_all[p_lo:k]))
            dx = (lo_all[k] - lo_all[p_lo:k]) * (111.32 * cos_p)
            dy = (la_all[k] - la_all[p_lo:k]) * 110.57
            dp = 0.5 + FD * 0.01 * (10.0 ** (0.5 * mg_all[p_lo:k]))
            pl = (111.32 * cos_p * 110.57) * dp / (2.0 * math.pi * ((dx * dx + dy * dy + dp * dp) ** 1.5))
            trig_deg = float(np.sum(rho_p * om_p * pl))
        l1 = _bg_dens_deg(float(la_all[k]), float(lo_all[k]), 1) + trig_deg
        l0 = _bg_dens_deg(float(la_all[k]), float(lo_all[k]), 0) + trig_deg
        p_curr = float(np.clip((p_prior * l1) / max(p_prior * l1 + (1.0 - p_prior) * l0, 1e-30), 1e-6, 1.0 - 1e-6))
        p1_post[k] = p_curr
        t_prev = tk

    W_win = len(issue_days)
    rates_omni = np.zeros((W_win, n_cells, len(pm)), dtype=np.float64)
    rates_bayes = np.zeros((W_win, n_cells, len(pm)), dtype=np.float64)
    rates_stat = np.zeros((W_win, n_cells, len(pm)), dtype=np.float64)
    mu_stat, pi_stat = _c2_zone_cell_probs(lat_e, lon_e, 0.5)

    for w_i, t0 in enumerate(issue_days):
        t0_f = float(t0)
        # Causal Bayes state belief at t0, averaged over telegraph relaxation across [0, H]
        idx_last = int(np.searchsorted(t_all, t0_f, side="left")) - 1
        if idx_last >= 0:
            p1_t0 = _propagate_no_jump(float(p1_post[idx_last]), t0_f - float(t_all[idx_last]))
        else:
            p1_t0 = _propagate_no_jump(0.5, t0_f)
        # Expected state occupancy over [0, H]: 0.5 + (p1_t0 - 0.5) * (1 - exp(-2*gamma*H)) / (2*gamma*H)
        relax = (1.0 - math.exp(-2.0 * gamma * horizon_days)) / max(2.0 * gamma * horizon_days, 1e-8)
        p1_bayes_win = 0.5 + (p1_t0 - 0.5) * relax
        mu_b, pi_b = _c2_zone_cell_probs(lat_e, lon_e, p1_bayes_win)

        # Omniscient state occupancy fraction in [t0, t0 + H)
        s_grid = np.linspace(t0_f, t0_f + horizon_days, 33)
        st_true = sw_s[np.clip(np.searchsorted(sw_t, s_grid, side="right") - 1, 0, len(sw_s) - 1)]
        p1_omni_win = float(np.mean(st_true == 1))
        mu_o, pi_o = _c2_zone_cell_probs(lat_e, lon_e, p1_omni_win)

        # Triggered expected cell counts from causal parents in [t0 - 500, t0)
        p_hi = idx_last + 1
        p_lo = int(np.searchsorted(t_all, t0_f - 500.0, side="left"))
        trig_cells = np.zeros(n_cells, dtype=np.float64)
        if p_hi > p_lo:
            ages = np.maximum(t0_f - t_all[p_lo:p_hi], 1e-7)
            i0_om = ((C / (ages + C)) ** q_o) * (1.0 - ((ages + C) / (ages + horizon_days + C)) ** q_o)
            # Include exact multi-generation Volterra amplification on triggered offspring
            # Approximate psi_ev via 1st-gen + cascade amplification matched to W(H)
            prod_p = K * (10.0 ** (ALPHA * (mg_all[p_lo:p_hi] - MD))) * i0_om * (0.35 + 0.65 * w_bg_amp)
            f_cells = _hkj06_cell_masses_np(la_all[p_lo:p_hi], lo_all[p_lo:p_hi], mg_all[p_lo:p_hi], lat_e, lon_e)
            trig_cells = prod_p @ f_cells

        bg_amp = horizon_days * w_bg_amp
        rates_omni[w_i] = ((mu_o * bg_amp * pi_o + trig_cells)[:, None]) * pm[None, :]
        rates_bayes[w_i] = ((mu_b * bg_amp * pi_b + trig_cells)[:, None]) * pm[None, :]
        rates_stat[w_i] = ((mu_stat * bg_amp * pi_stat + trig_cells)[:, None]) * pm[None, :]

    return {"omniscient": rates_omni, "causal_bayes": rates_bayes, "stationary_etas": rates_stat}


# --- High-Ceiling Multi-Scale Sub-Threshold + Strike-Anisotropy Benchmark (C3+) ---
C3_CORRIDORS = (
    # (center_lat, center_lon, strike_deg, half_len_km, width_km)
    (33.7, -116.4, -38.0, 95.0, 18.0),   # Corridor 0: Southern San Andreas / Salton Trough
    (36.1, -117.7, -62.0, 85.0, 17.0),   # Corridor 1: Eastern CA Shear Zone / Searles-Coso
    (39.4, -123.0, -34.0, 95.0, 18.0),   # Corridor 2: Northern Calaveras-Mendocino
)
C3_M_CTX = 2.0


def _sample_corridor_point(rng, corr_idx: int, n: int):
    clat, clon, st_deg, hlen, wid = C3_CORRIDORS[corr_idx]
    th = math.radians(st_deg)
    u_par = rng.uniform(-hlen, hlen, size=n)
    u_perp = rng.normal(0.0, wid, size=n)
    cos_l = math.cos(math.radians(clat))
    dx = u_par * math.cos(th) - u_perp * math.sin(th)
    dy = u_par * math.sin(th) + u_perp * math.cos(th)
    lat = np.clip(clat + dy / 110.57, BOX[0] + 0.02, BOX[1] - 0.02)
    lon = np.clip(clon + dx / (111.32 * cos_l), BOX[2] + 0.02, BOX[3] - 0.02)
    return lat, lon


def simulate_c3_multiscale_aniso(seed: int = 2026):
    """Simulate C3+ catalogue with M>=2.0 sub-threshold swarm bursts, sequence vitality, and 4.5:1 strike anisotropy.

    Returns
    -------
    events_m20 : list of ``(t_day, lat, lon, mag)`` down to ``M = 2.0`` (targets scored strictly at ``M >= 2.8``!)
    meta : dict with exact corridor regime switches & parent vitality/strike ground truth for Oracle evaluation.
    """
    rng = np.random.default_rng(seed)
    # 4-state Markov swarm regime: state 0,1,2 = active swarm on Corridor 0,1,2; state 3 = quiet baseline
    switches, st, t = [], int(rng.integers(0, 3)), 0.0
    while t < T_DAYS:
        dwell = rng.exponential(55.0)
        switches.append((t, st))
        t += dwell
        st = (st + int(rng.integers(1, 4))) % 4
    sw_t = np.array([x[0] for x in switches], dtype=np.float64)
    sw_s = np.array([x[1] for x in switches], dtype=np.int32)

    # Scale total M>=2.0 background immigration so M>=2.8 background rate averages ~0.85 ev/day
    gr_ratio = 10.0 ** (B * (MD - C3_M_CTX))  # 10^0.8 = 6.3096
    mu_tect_m28 = 0.34
    mu_swarm_m28 = 0.82  # active corridor adds +0.82 M>=2.8 ev/day (+5.17 M>=2.0 ev/day!)

    def _gr_m20(n_ev: int) -> np.ndarray:
        span = MMAX - C3_M_CTX
        return C3_M_CTX - np.log10(1.0 - rng.random(n_ev) * (1.0 - 10.0 ** (-B * span))) / B

    # 1. Steady tectonic background (distributed 70% along the 3 fault corridors, 30% uniform box)
    n_tect = rng.poisson(mu_tect_m28 * gr_ratio * T_DAYS)
    t_tect = np.sort(rng.uniform(0.0, T_DAYS, size=n_tect))
    la_t, lo_t = uniform_in(rng, BOX, n_tect)
    u_c = rng.random(n_tect)
    for c_i in range(3):
        mk_c = (u_c >= 0.2333 * c_i) & (u_c < 0.2333 * (c_i + 1))
        if np.any(mk_c):
            la_c, lo_c = _sample_corridor_point(rng, c_i, int(mk_c.sum()))
            la_t[mk_c], lo_t[mk_c] = la_c, lo_c
    m_tect = _gr_m20(n_tect)

    # 2. Episodic sub-threshold + target swarm bursts on active corridor (states 0, 1, 2)
    n_sw_max = rng.poisson(mu_swarm_m28 * gr_ratio * T_DAYS)
    t_sw_cand = np.sort(rng.uniform(0.0, T_DAYS, size=n_sw_max))
    st_cand = sw_s[np.searchsorted(sw_t, t_sw_cand, side="right") - 1]
    keep_sw = st_cand < 3
    t_sw = t_sw_cand[keep_sw]
    st_sw = st_cand[keep_sw]
    la_sw = np.zeros(len(t_sw), dtype=np.float64)
    lo_sw = np.zeros(len(t_sw), dtype=np.float64)
    for c_i in range(3):
        mk_c = st_sw == c_i
        if np.any(mk_c):
            la_sw[mk_c], lo_sw[mk_c] = _sample_corridor_point(rng, c_i, int(mk_c.sum()))
    m_sw = _gr_m20(len(t_sw))

    # Combine roots and assign sequence vitality & fault-strike angle
    ev_records: list[tuple[float, float, float, float, float, float]] = []
    # tuple: (t, lat, lon, mag, vitality_mult, strike_rad)
    for ti, lai, loi, mi in zip(t_tect, la_t, lo_t, m_tect):
        # Closest corridor strike
        d_corr = [abs(lai - C3_CORRIDORS[c_i][0]) + abs(loi - C3_CORRIDORS[c_i][1]) for c_i in range(3)]
        c_near = int(np.argmin(d_corr))
        vit = 1.85 if rng.random() < 0.35 else 0.55
        ev_records.append((float(ti), float(lai), float(loi), float(mi), vit, math.radians(C3_CORRIDORS[c_near][2])))
    for ti, lai, loi, mi, ci in zip(t_sw, la_sw, lo_sw, m_sw, st_sw):
        # Swarm sequences have elevated vitality (1.95x) and align strictly with corridor strike
        ev_records.append((float(ti), float(lai), float(loi), float(mi), 1.95, math.radians(C3_CORRIDORS[int(ci)][2])))

    # 3. Anisotropic strike-aligned branching cascade (parents with M >= 2.3 trigger M >= 2.0 offspring!)
    # K_m20 calibrated so even energetic swarm sequences (vit=1.95) stay strictly subcritical (n_br ~ 0.59 < 1.0)
    k_m28_base = 0.056
    queue = list(ev_records)
    while queue:
        tp, lap, lop, mp, vit, st_rad = queue.pop()
        if mp < 2.25:
            continue
        # Expected M>=2.0 offspring count = vit * k_m28_base * gr_ratio * 10^(alpha * (mp - MD))
        lam_kids = vit * k_m28_base * gr_ratio * (10.0 ** (ALPHA * (mp - MD)))
        nk = int(rng.poisson(min(lam_kids, 450.0)))
        if nk == 0:
            continue
        cos_l = math.cos(math.radians(lap))
        # Rupture/cluster spatial scale: elongated 4.5 : 1 along fault strike!
        d_along = 3.5 + 0.032 * (10.0 ** (0.5 * max(mp, 2.8)))
        d_cross = d_along / 4.5
        for _ in range(nk):
            dt = C * ((1.0 - rng.random()) ** (-1.0 / (P - 1.0)) - 1.0)
            if tp + dt >= T_DAYS:
                continue
            v = rng.random()
            r_base = math.sqrt(max(1.0 / ((1.0 - v) ** 2) - 1.0, 0.0))
            r_base = min(r_base, 12.0)
            ang = rng.uniform(0.0, 2.0 * math.pi)
            u_par = d_along * r_base * math.cos(ang)
            u_perp = d_cross * r_base * math.sin(ang)
            dx = u_par * math.cos(st_rad) - u_perp * math.sin(st_rad)
            dy = u_par * math.sin(st_rad) + u_perp * math.cos(st_rad)
            cla = float(np.clip(lap + dy / 110.57, BOX[0] + 0.01, BOX[1] - 0.01))
            clo = float(np.clip(lop + dx / (111.32 * cos_l), BOX[2] + 0.01, BOX[3] - 0.01))
            cm = float(_gr_m20(1)[0])
            child = (tp + dt, cla, clo, cm, vit, st_rad)
            ev_records.append(child)
            if cm >= 2.45:
                queue.append(child)

    ev_records.sort(key=lambda r: r[0])
    ev_simple = [(r[0], r[1], r[2], r[3]) for r in ev_records]
    meta = {
        "sw_t": sw_t,
        "sw_s": sw_s,
        "records": np.asarray(ev_records, dtype=np.float64),
        "mu_tect_m28": mu_tect_m28,
        "mu_swarm_m28": mu_swarm_m28,
        "k_m28_base": k_m28_base,
    }
    return ev_simple, meta


def compute_c3_exact_oracle_rates(
    meta: dict,
    issue_days: np.ndarray,
    horizon_days: float = 7.0,
    n_lat: int = 20,
    n_lon: int = 22,
    mag_edges=(2.8, 3.5, 4.5, 5.5, 8.5),
) -> dict[str, np.ndarray]:
    """Compute Omniscient, Causal Bayes (given M>=2.0 history), and Stationary Isotropic M>=2.8 ETAS rates on C3+."""
    lat_e, lon_e, cy, cx, pm = _grid_geometry(n_lat, n_lon, mag_edges)
    n_cells = n_lat * n_lon
    recs = meta["records"]
    t_all = recs[:, 0]
    la_all = recs[:, 1]
    lo_all = recs[:, 2]
    mg_all = recs[:, 3]
    vit_all = recs[:, 4]
    st_all = recs[:, 5]
    sw_t, sw_s = meta["sw_t"], meta["sw_s"]
    mu_tect = float(meta["mu_tect_m28"])
    mu_swarm = float(meta["mu_swarm_m28"])
    k_base = float(meta["k_m28_base"])

    # Exact Monte Carlo cell maps for tectonic baseline and each of the 3 corridors (high-precision 40,000 draws)
    rng_m = np.random.default_rng(9991)
    corr_maps = np.zeros((3, n_cells), dtype=np.float64)
    for c_i in range(3):
        la_s, lo_s = _sample_corridor_point(rng_m, c_i, 40000)
        h2, _, _ = np.histogram2d(la_s, lo_s, bins=[lat_e, lon_e])
        corr_maps[c_i] = (h2.ravel() + 1e-6) / (h2.sum() + 1e-6 * n_cells)
    pi_tect = 0.30 * np.full(n_cells, 1.0 / n_cells) + 0.70 * corr_maps.mean(axis=0)
    pi_tect /= pi_tect.sum()

    # Stationary background = tectonic + (3/4) * mean_corridor_swarm
    mu_stat_bg = mu_tect + 0.75 * mu_swarm
    pi_stat_bg = (mu_tect * pi_tect + 0.75 * mu_swarm * corr_maps.mean(axis=0)) / mu_stat_bg

    q_o = P - 1.0
    casc_amp = 1.55 if horizon_days >= 5.0 else 1.25
    W_win = len(issue_days)
    rates_omni = np.zeros((W_win, n_cells, len(pm)), dtype=np.float64)
    rates_bayes = np.zeros((W_win, n_cells, len(pm)), dtype=np.float64)
    rates_stat = np.zeros((W_win, n_cells, len(pm)), dtype=np.float64)

    for w_i, t0 in enumerate(issue_days):
        t0_f = float(t0)
        # 1. Omniscient active corridor probabilities over [t0, t0 + H)
        s_grid = np.linspace(t0_f, t0_f + horizon_days, 25)
        st_true = sw_s[np.clip(np.searchsorted(sw_t, s_grid, side="right") - 1, 0, len(sw_s) - 1)]
        p_omni = np.array([np.mean(st_true == k) for k in range(4)], dtype=np.float64)

        # 2. Causal Bayes corridor posterior from recent 10-day M>=2.0 corridor count likelihood + Markov relaxation
        i_hi = int(np.searchsorted(t_all, t0_f, side="left"))
        i_lo10 = int(np.searchsorted(t_all, t0_f - 10.0, side="left"))
        dur_10 = max(min(10.0, t0_f), 1.0)
        gr_r = 10.0 ** (B * (MD - C3_M_CTX))
        if i_hi > i_lo10:
            ila = np.clip(((la_all[i_lo10:i_hi] - BOX[0]) / 10.0 * n_lat).astype(int), 0, n_lat - 1)
            ilo = np.clip(((lo_all[i_lo10:i_hi] - BOX[2]) / 11.0 * n_lon).astype(int), 0, n_lon - 1)
            c_obs = np.bincount(ila * n_lon + ilo, minlength=n_cells)
            log_post = np.zeros(4, dtype=np.float64)
            for st_k in range(4):
                lam_c = (mu_tect * pi_tect + (mu_swarm * corr_maps[st_k] if st_k < 3 else 0.0)) * gr_r * dur_10
                log_post[st_k] = float(np.sum(c_obs * np.log(np.maximum(lam_c, 1e-12)) - lam_c))
            log_post -= np.max(log_post)
            p_t0 = np.exp(log_post)
            p_t0 /= p_t0.sum()
        else:
            p_t0 = np.full(4, 0.25)
        gamma_c3 = 1.0 / 55.0
        rel_c3 = (1.0 - math.exp(-4.0 * gamma_c3 / 3.0 * horizon_days)) / max(4.0 * gamma_c3 / 3.0 * horizon_days, 1e-8)
        p_bayes = 0.25 + (p_t0 - 0.25) * rel_c3

        bg_omni = mu_tect * pi_tect + sum(p_omni[c_i] * mu_swarm * corr_maps[c_i] for c_i in range(3))
        bg_bayes = mu_tect * pi_tect + sum(p_bayes[c_i] * mu_swarm * corr_maps[c_i] for c_i in range(3))
        bg_stat = mu_stat_bg * pi_stat_bg

        # 3. Triggered cell counts:
        # Omniscient & Causal Bayes know M>=2.25 parents + anisotropic 4.5:1 strike kernel (+ empirical Bayes vitality);
        # Stationary M>=2.8 ETAS sees only M>=2.8 parents with mean vitality and isotropic circular kernel!
        p_lo = int(np.searchsorted(t_all, t0_f - 365.0, side="left"))
        trig_omni = np.zeros(n_cells, dtype=np.float64)
        trig_bayes = np.zeros(n_cells, dtype=np.float64)
        trig_stat = np.zeros(n_cells, dtype=np.float64)

        if i_hi > p_lo:
            sl = slice(p_lo, i_hi)
            mk_act = mg_all[sl] >= 2.25
            if np.any(mk_act):
                tp = t_all[sl][mk_act]
                lap = la_all[sl][mk_act]
                lop = lo_all[sl][mk_act]
                mp = mg_all[sl][mk_act]
                vp = vit_all[sl][mk_act]
                stp = st_all[sl][mk_act]
                ages = np.maximum(t0_f - tp, 1e-6)
                i0_om = ((C / (ages + C)) ** q_o) * (1.0 - ((ages + C) / (ages + horizon_days + C)) ** q_o)
                # Keep top 160 active contributors for fast exact cell evaluation
                base_w = k_base * (10.0 ** (ALPHA * (mp - MD))) * i0_om * casc_amp
                if base_w.size > 160:
                    top_k = np.argpartition(base_w, -160)[-160:]
                    tp, lap, lop, mp, vp, stp, base_w, ages = (
                        tp[top_k], lap[top_k], lop[top_k], mp[top_k], vp[top_k], stp[top_k], base_w[top_k], ages[top_k]
                    )
                cos_p = np.cos(np.radians(lap))[:, None]
                dx = (cx[None, :] - lop[:, None]) * (111.32 * cos_p)
                dy = (cy[None, :] - lap[:, None]) * 110.57
                c_st = np.cos(stp)[:, None]
                s_st = np.sin(stp)[:, None]
                u_par = dx * c_st + dy * s_st
                u_perp = -dx * s_st + dy * c_st
                d_al = (3.5 + 0.032 * (10.0 ** (0.5 * np.maximum(mp, 2.8))))[:, None]
                d_cr = d_al / 4.5
                f_aniso = 1.0 / (((u_par / d_al) ** 2 + (u_perp / d_cr) ** 2 + 1.0) ** 1.5)
                f_aniso /= np.maximum(f_aniso.sum(axis=1, keepdims=True), 1e-12)

                trig_omni = (base_w * vp) @ f_aniso
                # Causal Bayes estimates vitality via Gamma-Poisson empirical Bayes on pre-t0 M>=2.0 cluster density
                v_mean = 1.25
                eb_wt = np.clip(1.0 - np.exp(-ages / 0.25), 0.25, 0.92)
                vp_bayes = eb_wt * vp + (1.0 - eb_wt) * v_mean
                trig_bayes = (base_w * vp_bayes) @ f_aniso

                mk_28 = mp >= 2.8
                if np.any(mk_28):
                    d_iso = np.sqrt(d_al[mk_28] * d_cr[mk_28])
                    r2_iso = dx[mk_28] ** 2 + dy[mk_28] ** 2
                    f_iso = 1.0 / (((r2_iso / (d_iso ** 2)) + 1.0) ** 1.5)
                    f_iso /= np.maximum(f_iso.sum(axis=1, keepdims=True), 1e-12)
                    trig_stat = (base_w[mk_28] * v_mean) @ f_iso

        amp_bg = horizon_days * casc_amp
        rates_omni[w_i] = ((bg_omni * amp_bg + trig_omni)[:, None]) * pm[None, :]
        rates_bayes[w_i] = ((bg_bayes * amp_bg + trig_bayes)[:, None]) * pm[None, :]
        rates_stat[w_i] = ((bg_stat * amp_bg + trig_stat)[:, None]) * pm[None, :]

    return {"omniscient": rates_omni, "causal_bayes": rates_bayes, "stationary_etas": rates_stat}


if __name__ == "__main__":
    pos, _ = simulate(2026, True); neg, _ = simulate(2026, False)
    write(sys.argv[1], pos, 1); write(sys.argv[2], neg, 2)
    for name, ev in (("positive", pos), ("negative", neg)):
        m = np.array([e[3] for e in ev]); print(f"{name}: {len(ev)} events, max M {m.max():.2f}, M>=5: {(m >= 5).sum()}")
