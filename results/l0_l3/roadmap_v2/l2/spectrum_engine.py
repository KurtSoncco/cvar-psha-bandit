
"""Exact linear SDOF response-spectrum engine for the L2 layer.

Two independent code paths:
  sa_foh  : exact discretisation under a first-order hold on the input
            (= the Nigam-Jennings piecewise-linear-excitation recursion),
            obtained from scipy.signal.cont2discrete(method='foh') and run with lfilter.
  sa_lsim : scipy.signal.lsim on the same continuous state-space system.
Both return pseudo-spectral acceleration Sa = omega^2 * max|u|.
"""
import numpy as np
from scipy import signal

G = 9.80665

def _ss(T, zeta):
    w = 2.0 * np.pi / T
    A = np.array([[0.0, 1.0], [-w * w, -2.0 * zeta * w]])
    B = np.array([[0.0], [-1.0]])          # input is ground acceleration
    C = np.array([[1.0, 0.0]])             # output is relative displacement
    D = np.array([[0.0]])
    return A, B, C, D, w

def sa_foh(acc, dt, periods, zeta=0.05):
    """Sa (same units as acc) via exact first-order-hold discretisation."""
    acc = np.asarray(acc, dtype=np.float64)
    out = np.empty(len(periods))
    for i, T in enumerate(np.atleast_1d(periods)):
        A, B, C, D, w = _ss(T, zeta)
        Ad, Bd, Cd, Dd, _ = signal.cont2discrete((A, B, C, D), dt, method="foh")
        n = acc.size
        x = np.zeros(2)
        umax = 0.0
        # explicit loop in numpy over the 2-state recursion
        a0 = Bd[:, 0]
        for k in range(n):
            x = Ad @ x + a0 * acc[k]
            u = x[0]
            if abs(u) > umax:
                umax = abs(u)
        out[i] = w * w * umax
    return out

def sa_foh_fast(acc, dt, periods, zeta=0.05):
    """Same recursion expressed as an IIR filter (identical algebra, lfilter kernel)."""
    acc = np.asarray(acc, dtype=np.float64)
    out = np.empty(len(np.atleast_1d(periods)))
    for i, T in enumerate(np.atleast_1d(periods)):
        A, B, C, D, w = _ss(T, zeta)
        Ad, Bd, Cd, Dd, _ = signal.cont2discrete((A, B, C, D), dt, method="foh")
        num, den = signal.ss2tf(Ad, Bd, Cd, Dd)
        u = signal.lfilter(num[0], den, acc)
        out[i] = w * w * np.max(np.abs(u))
    return out

def sa_lsim(acc, dt, periods, zeta=0.05):
    """Sa via scipy.signal.lsim (independent integration path)."""
    acc = np.asarray(acc, dtype=np.float64)
    t = np.arange(acc.size) * dt
    out = np.empty(len(np.atleast_1d(periods)))
    for i, T in enumerate(np.atleast_1d(periods)):
        A, B, C, D, w = _ss(T, zeta)
        _, u, _ = signal.lsim((A, B, C, D), U=acc, T=t)
        out[i] = w * w * np.max(np.abs(np.asarray(u).ravel()))
    return out

def sa_duhamel(acc, dt, T, zeta=0.05):
    """Direct Duhamel convolution with the exact impulse response (third path)."""
    acc = np.asarray(acc, dtype=np.float64)
    w = 2.0 * np.pi / T
    wd = w * np.sqrt(1.0 - zeta ** 2)
    tau = np.arange(acc.size) * dt
    h = -np.exp(-zeta * w * tau) * np.sin(wd * tau) / wd
    u = signal.fftconvolve(acc, h)[: acc.size] * dt
    return w * w * np.max(np.abs(u))

def _upsample(acc, dt, periods, pts_per_cycle=20):
    """Band-limited upsampling so that dt <= min(T)/pts_per_cycle.

    Required because a 100 Hz record has only 5 samples per cycle at T = 0.05 s,
    which makes the peak of the oscillator response resolution-limited (the three
    integration paths then differ by up to 13%, see spectrum_engine_checks.txt).
    The records are low-passed below the Nyquist, so band-limited interpolation
    adds no content.
    """
    Tmin = float(np.min(np.atleast_1d(periods)))
    need = Tmin / pts_per_cycle
    k = int(np.ceil(dt / need)) if dt > need else 1
    if k <= 1:
        return np.asarray(acc, float), dt
    return signal.resample_poly(np.asarray(acc, float), k, 1), dt / k

def sa_spectrum(acc, dt, periods, zeta=0.05, pts_per_cycle=20):
    """Pseudo-acceleration response spectrum, resolution-safe at every period."""
    a, d = _upsample(acc, dt, periods, pts_per_cycle)
    return sa_foh_fast(a, d, periods, zeta)

def rotd50(a1, a2, dt, periods, zeta=0.05, n_angle=180):
    """RotD50: median over rotation angle of the as-rotated single-component Sa."""
    n = min(a1.size, a2.size)
    a1, a2 = np.asarray(a1[:n], float), np.asarray(a2[:n], float)
    sa = np.empty((n_angle, len(periods)))
    for j, th in enumerate(np.linspace(0.0, np.pi, n_angle, endpoint=False)):
        sa[j] = sa_spectrum(a1 * np.cos(th) + a2 * np.sin(th), dt, periods, zeta)
    return np.median(sa, axis=0), sa.max(axis=0)
