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


if __name__ == "__main__":
    pos, _ = simulate(2026, True); neg, _ = simulate(2026, False)
    write(sys.argv[1], pos, 1); write(sys.argv[2], neg, 2)
    for name, ev in (("positive", pos), ("negative", neg)):
        m = np.array([e[3] for e in ev]); print(f"{name}: {len(ev)} events, max M {m.max():.2f}, M>=5: {(m >= 5).sum()}")
