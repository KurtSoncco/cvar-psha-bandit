"""Continuous marked point-process decoder for EQ-JEPA L0 (section 9.1 redesign).

Replaces the gridded softmax allocation head with an intensity

    lambda(t, x, y, z, m | latent, horizon)
        = N(latent, horizon) * f_t(t) * f_xy(x, y) * f_z(z) * f_m(m)

conditioned on the same JEPA latent. Every factor is closed-form and exactly
normalized over the modelling domain, which is what makes three things possible that
the gridded head could not do:

* the likelihood is the standard inhomogeneous-Poisson log-likelihood of the actual
  event locations, so training needs no grid and no binning;
* the forecast can be simulated as catalogs with real coordinates, depths and
  magnitudes, which is what pycsep's catalog-based test track consumes;
* the magnitude factor is a truncated Gutenberg-Richter law with a learned b and a
  learned (global) upper bound, so the implied seismic moment is finite and
  well-posed -- unlike a gridded forecast with an open top magnitude bin, whose
  Kostrov integral is dominated by the bin edge.

Spatial and depth components are axis-aligned Gaussians, which keeps the truncated
normalization and the per-cell integrals exact (products of error functions) rather
than approximate. Time is uniform within the forecast window: the CSEP window tests
do not resolve within-window timing, and an Omori-style f_t is the natural next
extension.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SQRT2 = math.sqrt(2.0)

def _norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / SQRT2))

def _trunc_norm_logpdf(x, mu, log_sigma, lo, hi):
    """log density of N(mu, sigma) truncated to [lo, hi], broadcast over components."""
    sigma = log_sigma.exp()
    zc = (x - mu) / sigma
    log_phi = -0.5 * zc.pow(2) - math.log(math.sqrt(2 * math.pi)) - log_sigma
    mass = (_norm_cdf((hi - mu) / sigma) - _norm_cdf((lo - mu) / sigma)).clamp_min(1e-8)
    return log_phi - mass.log()

def _trunc_norm_cell_mass(lo_edge, hi_edge, mu, log_sigma, lo, hi):
    """probability mass of the truncated normal inside [lo_edge, hi_edge]."""
    sigma = log_sigma.exp()
    num = _norm_cdf((hi_edge - mu) / sigma) - _norm_cdf((lo_edge - mu) / sigma)
    den = (_norm_cdf((hi - mu) / sigma) - _norm_cdf((lo - mu) / sigma)).clamp_min(1e-8)
    return (num / den).clamp_min(0.0)


def truncated_gr_logpdf(mag: torch.Tensor, beta: torch.Tensor, m0: float,
                        mmax: torch.Tensor) -> torch.Tensor:
    """log-density of the doubly truncated Gutenberg-Richter law.

    Baker 2022 Eq. 3.19 (Books/Seismology/2022 - Baker - Seismic Hazard and Risk
    Analysis.md#L1114-L1116): f(m) = beta e^{-beta(m-m0)} / (1 - e^{-beta(mmax-m0)})
    for m0 <= m <= mmax and f(m) = 0 outside. The upper support indicator is what
    makes mmax identifiable: the log-likelihood is -inf for any mmax below an
    observed magnitude. The lower bound m >= m0 is enforced by the catalogue cut
    (padded tokens carry mag = 0 and are masked by callers), so it is not
    re-imposed here.
    """
    norm = (1.0 - torch.exp(-beta * (mmax - m0))).clamp_min(1e-8)
    lp = torch.log(beta) - beta * (mag - m0) - torch.log(norm)
    return torch.where(mag <= mmax, lp, torch.full_like(lp, -math.inf))


def kijko_sellevoll_mmax(mags, m_min: float, beta: float | None = None,
                         tol: float = 1e-5, max_iter: int = 1000) -> float:
    """Kijko-Sellevoll estimate of the truncated-GR upper bound from a catalogue.

    Baker 2022 Eq. B.21 (#L6143-L6169): mmax = m_obs + int_{m_min}^{mmax} F_M(m)^n dm,
    solved by fixed-point iteration from mmax = m_obs. The plain maximum-likelihood
    estimate (= m_obs) is biased low; this adds the expected shortfall of the
    largest of n draws. ``beta`` defaults to the Aki estimate 1 / mean(m - m_min).
    Raises ``ValueError`` when the iteration does not converge, which Baker (L6169)
    notes happens for m_obs > m_min + (0.5772 + ln n) / beta.
    """
    from scipy.integrate import quad
    m = np.asarray(mags, dtype=np.float64)
    m = m[m >= m_min]
    n = m.size
    if n == 0:
        raise ValueError("no magnitudes at or above m_min")
    m_obs = float(m.max())
    if beta is None:
        beta = 1.0 / max(float(np.mean(m - m_min)), 1e-6)

    def shortfall(mx: float) -> float:
        span = mx - m_min
        log_den = math.log(-math.expm1(-beta * span))
        # integrand F_M(mx - u)^n, u = distance below mx; F_M from Baker Eq. 3.20
        def g(u: float) -> float:
            x = span - u
            if x <= 0.0:
                return 0.0
            return math.exp(n * (math.log(-math.expm1(-beta * x)) - log_den))
        scale = 1.0 / max(n * beta * math.exp(-beta * span) / -math.expm1(-beta * span), 1e-300)
        pts = [p for p in (scale, 10 * scale, 100 * scale) if p < span]
        val, _ = quad(g, 0.0, span, points=pts or None, limit=400)
        return val

    mx = m_obs
    for _ in range(max_iter):
        nxt = m_obs + shortfall(mx)
        if abs(nxt - mx) < tol:
            return float(nxt)
        if nxt - m_obs > 50.0:
            break
        mx = nxt
    raise ValueError("Kijko-Sellevoll iteration did not converge (m_obs above the critical value)")


@dataclass
class PPConfig:
    dim: int = 128
    n_components: int = 24
    min_lat: float = 32.0
    max_lat: float = 42.0
    min_lon: float = -125.0
    max_lon: float = -114.0
    min_depth: float = -5.0
    max_depth: float = 60.0
    mag_min: float = 2.8
    horizon_dim: int = 16


class MmaxFloorMixin:
    """Keeps the learned truncated-GR upper bound at or above the observed maximum.

    mmax = mmax_obs + MMAX_SPAN * sigmoid(mmax_raw), where the buffer ``mmax_obs`` is
    max(MMAX_PRIOR_LO, largest training/conditioning magnitude seen so far). Under the
    truncated law the likelihood is -inf for mmax < m_obs and decreasing in mmax above
    it, so its maximiser is m_obs (Koravos 2006 Eq. 2, Hazards/Japan/Earthquake/2006 -
    Koravos - Probabilistic Seismic Hazard Assessment for Japan.md#L67-L71); gradient
    training therefore drives mmax towards the observed maximum, never below it. For a
    bias-corrected point estimate use ``set_mmax_from_catalog`` (Kijko-Sellevoll) and
    freeze ``mmax_raw``.
    """
    MMAX_PRIOR_LO: float = 6.5
    MMAX_SPAN: float = 2.0

    def mmax(self) -> torch.Tensor:
        return self.mmax_obs + self.MMAX_SPAN * torch.sigmoid(self.mmax_raw)

    @torch.no_grad()
    def observe_magnitudes(self, mag: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Raise the mmax floor to the largest (masked) magnitude in ``mag``."""
        m = mag.detach().to(self.mmax_obs.dtype)
        if mask is not None:
            m = torch.where(mask.bool(), m, torch.full_like(m, -math.inf))
        if m.numel() > 0:
            self.mmax_obs.copy_(torch.maximum(self.mmax_obs, m.max()))

    @torch.no_grad()
    def set_mmax_from_catalog(self, mags, method: str = "kijko_sellevoll",
                              beta: float | None = None) -> float:
        """Set the floor to the catalogue maximum and mmax to a data-based estimate.

        ``method="mle"`` puts mmax at the observed maximum (the truncated-GR MLE);
        ``"kijko_sellevoll"`` uses Baker 2022 Eq. B.21 and falls back to the MLE if the
        iteration diverges. Returns the value set.
        """
        m = np.asarray(mags, dtype=np.float64)
        m = m[m >= self.cfg.mag_min]
        self.observe_magnitudes(torch.as_tensor(m))
        floor = float(self.mmax_obs)
        target = floor
        if method == "kijko_sellevoll":
            try:
                target = kijko_sellevoll_mmax(m, self.cfg.mag_min, beta)
            except ValueError:
                target = floor
        elif method != "mle":
            raise ValueError(f"unknown method {method!r}")
        frac = min(max((target - floor) / self.MMAX_SPAN, 1e-6), 1.0 - 1e-6)
        self.mmax_raw.copy_(torch.tensor(math.log(frac / (1.0 - frac)), dtype=self.mmax_raw.dtype))
        return float(self.mmax())

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # checkpoints written before the mmax floor existed: use the prior bound,
        # which reproduces their mmax exactly (old mmax = prior_lo + span*sigmoid(raw)).
        key = prefix + "mmax_obs"
        if key not in state_dict:
            state_dict[key] = torch.tensor(self.MMAX_PRIOR_LO)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)


class PointProcessHead(MmaxFloorMixin, nn.Module):
    """Decodes a latent into total count plus normalized space/depth/magnitude densities."""
    def __init__(self, cfg: PPConfig):
        super().__init__()
        self.cfg = cfg
        K = cfg.n_components
        self.rate = nn.Linear(cfg.dim, 1)
        self.horizon = nn.Sequential(nn.Linear(1, cfg.horizon_dim), nn.GELU(),
                                     nn.Linear(cfg.horizon_dim, cfg.horizon_dim))
        self.horizon_scale = nn.Sequential(nn.Linear(cfg.dim + cfg.horizon_dim, cfg.dim),
                                           nn.GELU(), nn.Linear(cfg.dim, 1))
        self.mix = nn.Linear(cfg.dim, K)
        self.loc = nn.Linear(cfg.dim, 4 * K)          # lon mu, lat mu, log sigmas
        self.dep = nn.Linear(cfg.dim, 2 * K)          # depth mu, log sigma
        self.bval = nn.Linear(cfg.dim, 1)
        self.mmax_raw = nn.Parameter(torch.tensor(0.0))   # global upper magnitude bound
        # Lower bound of mmax = max(prior bound 6.5, largest magnitude seen in training
        # data). Updated by ``observe_magnitudes`` (automatically in training mode).
        self.register_buffer("mmax_obs", torch.tensor(self.MMAX_PRIOR_LO))
        # initialize component means spread over the region, sigmas ~ 1 degree
        with torch.no_grad():
            self.loc.bias[:K].uniform_(cfg.min_lon + 1, cfg.max_lon - 1)
            self.loc.bias[K:2*K].uniform_(cfg.min_lat + 1, cfg.max_lat - 1)
            self.loc.bias[2*K:].fill_(math.log(0.7))
            self.dep.bias[:K].uniform_(4.0, 12.0)
            self.dep.bias[K:].fill_(math.log(5.0))
            self.bval.bias.fill_(0.0)
            self.loc.weight.mul_(0.01); self.dep.weight.mul_(0.01); self.mix.weight.mul_(0.1)

    def forward(self, z: torch.Tensor, horizon_days: torch.Tensor) -> dict:
        c, K = self.cfg, self.cfg.n_components
        h = self.horizon(torch.log(horizon_days.clamp_min(1e-3))[:, None])
        total = (F.softplus(self.rate(z)).squeeze(-1) * horizon_days
                 * F.softplus(self.horizon_scale(torch.cat([z, h], -1))).squeeze(-1)).clamp_min(1e-6)
        logw = F.log_softmax(self.mix(z), -1)
        p = self.loc(z)
        mu_lon = p[:, :K].clamp(c.min_lon, c.max_lon)
        mu_lat = p[:, K:2*K].clamp(c.min_lat, c.max_lat)
        ls_lon = p[:, 2*K:3*K].clamp(math.log(0.08), math.log(6.0))
        ls_lat = p[:, 3*K:4*K].clamp(math.log(0.08), math.log(6.0))
        d = self.dep(z)
        mu_dep = d[:, :K].clamp(c.min_depth, c.max_depth)
        ls_dep = d[:, K:].clamp(math.log(0.5), math.log(25.0))
        beta = (F.softplus(self.bval(z)).squeeze(-1) + 0.2) * math.log(10.0)   # b in (0.2, inf)
        return dict(total=total, logw=logw, mu_lon=mu_lon, mu_lat=mu_lat, ls_lon=ls_lon,
                    ls_lat=ls_lat, mu_dep=mu_dep, ls_dep=ls_dep, beta=beta, mmax=self.mmax())

    # ---------- densities ----------
    def log_space_depth(self, par: dict, lon, lat, dep) -> torch.Tensor:
        """log f_xy,z at event coordinates; lon/lat/dep are (B, n_ev)."""
        c = self.cfg
        lp = (_trunc_norm_logpdf(lon[..., None], par["mu_lon"][:, None], par["ls_lon"][:, None],
                                 c.min_lon, c.max_lon)
              + _trunc_norm_logpdf(lat[..., None], par["mu_lat"][:, None], par["ls_lat"][:, None],
                                   c.min_lat, c.max_lat)
              + _trunc_norm_logpdf(dep[..., None], par["mu_dep"][:, None], par["ls_dep"][:, None],
                                   c.min_depth, c.max_depth))
        return torch.logsumexp(par["logw"][:, None] + lp, -1)

    def log_magnitude(self, par: dict, mag) -> torch.Tensor:
        # Baker 2022 Eq. 3.19 with the support indicator m <= mmax (-inf above mmax);
        # mmax is never below the floor seen so far (the floor may have just been raised).
        mmax = torch.maximum(par["mmax"], self.mmax_obs)
        return truncated_gr_logpdf(mag, par["beta"][:, None], self.cfg.mag_min, mmax)

    def log_likelihood(self, par: dict, lon, lat, dep, mag, mask, horizon_days) -> torch.Tensor:
        """Inhomogeneous marked-Poisson log-likelihood per batch element.

        In training mode the mmax floor is first raised to the largest training magnitude,
        so mmax can never be fitted below the data; in eval mode an event above mmax
        scores -inf, as the truncated law requires.
        """
        if self.training:
            self.observe_magnitudes(mag, mask)
        ll_ev = (self.log_space_depth(par, lon, lat, dep) + self.log_magnitude(par, mag)
                 + torch.log(par["total"])[:, None] - torch.log(horizon_days)[:, None])
        return torch.where(mask.bool(), ll_ev, torch.zeros_like(ll_ev)).sum(-1) - par["total"]

    # ---------- grid integration (exact, for the gridded CSEP tests) ----------
    def grid_rates(self, par: dict, lon_edges, lat_edges, mag_edges) -> torch.Tensor:
        """Integrate the intensity over a lat/lon/magnitude grid -> (B, n_cells, n_mag)."""
        c = self.cfg
        mlon = _trunc_norm_cell_mass(lon_edges[:-1][None, :, None], lon_edges[1:][None, :, None],
                                     par["mu_lon"][:, None], par["ls_lon"][:, None],
                                     c.min_lon, c.max_lon)
        mlat = _trunc_norm_cell_mass(lat_edges[:-1][None, :, None], lat_edges[1:][None, :, None],
                                     par["mu_lat"][:, None], par["ls_lat"][:, None],
                                     c.min_lat, c.max_lat)
        w = par["logw"].exp()
        # (B, n_lat, n_lon) = sum_k w_k * mlat[:, i, k] * mlon[:, j, k]
        cell = torch.einsum("bk,bik,bjk->bij", w, mlat, mlon).reshape(w.shape[0], -1)
        beta, mmax, m0 = par["beta"][:, None], par["mmax"], c.mag_min
        cdf = (1.0 - torch.exp(-beta * (mag_edges[None, :].clamp(max=mmax.detach()) - m0))) / \
              (1.0 - torch.exp(-beta * (mmax - m0))).clamp_min(1e-8)
        pm = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
        return par["total"][:, None, None] * cell[:, :, None] * pm[:, None, :]

    # ---------- simulation (for CatalogForecast) ----------
    @torch.no_grad()
    def simulate(self, par: dict, b: int, n_cat: int, gen: torch.Generator):
        """Draw n_cat catalogs for batch element b; returns list of (lon, lat, dep, mag)."""
        c = self.cfg
        total = float(par["total"][b])
        n = torch.poisson(torch.full((n_cat,), total), generator=gen).long()
        w = par["logw"][b].exp()
        out = []
        for i in range(n_cat):
            ni = int(n[i])
            if ni <= 0:
                empty = np.empty(0, dtype=np.float32)
                out.append((empty, empty.copy(), empty.copy(), empty.copy()))
                continue
            k = torch.multinomial(w, ni, replacement=True, generator=gen)
            def tn(mu, ls, lo, hi):
                m, s = mu[k], ls[k].exp()
                a, bb = _norm_cdf((lo - m) / s), _norm_cdf((hi - m) / s)
                u = torch.rand(int(n[i]), generator=gen) * (bb - a) + a
                return m + s * SQRT2 * torch.erfinv((2 * u - 1).clamp(-1 + 1e-7, 1 - 1e-7))
            lon = tn(par["mu_lon"][b], par["ls_lon"][b], c.min_lon, c.max_lon)
            lat = tn(par["mu_lat"][b], par["ls_lat"][b], c.min_lat, c.max_lat)
            dep = tn(par["mu_dep"][b], par["ls_dep"][b], c.min_depth, c.max_depth)
            beta, mmax = float(par["beta"][b]), float(par["mmax"])
            u = torch.rand(int(n[i]), generator=gen)
            mag = c.mag_min - torch.log1p(-u * (1 - math.exp(-beta * (mmax - c.mag_min)))) / beta
            out.append((lon.numpy(), lat.numpy(), dep.numpy(), mag.numpy()))
        return out
