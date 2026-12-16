"""Hierarchical JEPA with a CSEP-ready, horizon-conditioned negative-binomial rate head.

Design (see EQ-JEPA_sequential_definition.md, L0): the representation ``z`` produced by
``encode()`` is horizon-agnostic -- it is the same latent regardless of what forecast
horizon is later queried. Horizon conditioning happens only at decode time, in
``forecast_rates()``: a daily baseline rate is scaled by the requested horizon length and
by a learned multiplicative correction for the well-known non-linearity of near-term
seismicity (elevated short-horizon rates from ongoing aftershock decay that a naive
linear-in-horizon Poisson rate would miss). This is what makes the field
"horizon-coherent" -- forecasts at different horizons from the same issue time are
decodes of one latent, not independently-fit models that can silently disagree.

The count head is Negative-Binomial rather than Poisson: earthquake counts in a
cell/magnitude bin are over-dispersed (variance >> mean) because of spatial-temporal
clustering, so a Poisson head under-penalizes confidently-wrong high-density predictions.
"""
from __future__ import annotations
import copy
import math
from dataclasses import asdict, dataclass
import torch
from torch import nn
import torch.nn.functional as F

@dataclass
class EQJEPAConfig:
    n_cells: int; n_mag: int; event_dim: int = 5; long_dim: int = 2; dim: int = 128; heads: int = 4; layers: int = 3
    ema_tau: float = 0.996
    horizon_dim: int = 16          # width of the horizon-length embedding
    min_dispersion: float = 1e-2   # floor on NB dispersion r, avoids a degenerate/unstable fit

class HorizonEncoder(nn.Module):
    """Embeds the requested forecast horizon (in days) on a log scale.

    Log scale because the domain of interest spans 1-day nowcasts to multi-decade
    hazard horizons, and the near-term non-linearity being modeled (aftershock decay)
    is itself power-law-in-time, i.e. linear in log-time.
    """
    def __init__(self, cfg: "EQJEPAConfig"):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, cfg.horizon_dim), nn.GELU(), nn.Linear(cfg.horizon_dim, cfg.horizon_dim))
    def forward(self, horizon_days: torch.Tensor) -> torch.Tensor:
        return self.net(torch.log(horizon_days.clamp_min(1e-3))[:, None])

class EventHistoryEncoder(nn.Module):
    def __init__(self, cfg: EQJEPAConfig):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(cfg.event_dim, cfg.dim), nn.GELU(), nn.LayerNorm(cfg.dim))
        layer = nn.TransformerEncoderLayer(cfg.dim, cfg.heads, 4 * cfg.dim, batch_first=True, activation="gelu")
        self.net = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.empty = nn.Parameter(torch.zeros(cfg.dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if bool(empty_rows.any()):
            safe_mask[empty_rows, 0] = True
        h = self.net(self.input(x), src_key_padding_mask=~safe_mask)
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = (h * mask[..., None].to(h.dtype)).sum(dim=1) / denom
        return torch.where(mask.any(dim=1, keepdim=True), pooled, self.empty.expand_as(pooled))

class LongHistoryEncoder(nn.Module):
    def __init__(self, cfg): super().__init__(); self.net = nn.GRU(cfg.long_dim, cfg.dim, num_layers=2, batch_first=True)
    def forward(self, x): return self.net(x)[1][-1]

def ema_momentum(tau_base: float, step: int | None = None, total_steps: int | None = None) -> float:
    """EMA momentum at training step k of K: tau = 1 - (1 - tau_base) (cos(pi k / K) + 1) / 2
    (BYOL, "Waveforms/Cross Domain Papers/Cross-Domain Transfer Learning/2020 - Grill - Bootstrap
    your own latent - a new approach to self-supervised learning.md#L100"; I-JEPA ramps
    0.996 -> 1 likewise, Assran 2023 #L202). Without a schedule it is the constant tau_base."""
    if step is None or total_steps is None or total_steps <= 0:
        return float(tau_base)
    k = min(max(float(step), 0.0), float(total_steps))
    return float(1.0 - (1.0 - tau_base) * (math.cos(math.pi * k / total_steps) + 1.0) / 2.0)

def negative_binomial_nll(counts: torch.Tensor, mu: torch.Tensor, r: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-element NB negative log-likelihood, mean/dispersion parametrization.

    ``mu`` is the predicted mean count, ``r`` the dispersion (r -> inf recovers Poisson;
    small r means heavy over-dispersion, i.e. clustered/bursty counts).
    """
    mu = mu.clamp_min(eps)
    return -(torch.lgamma(counts + r) - torch.lgamma(r) - torch.lgamma(counts + 1)
             + r * torch.log(r / (r + mu) + eps) + counts * torch.log(mu / (r + mu) + eps))

class EQJEPA(nn.Module):
    def __init__(self, cfg: EQJEPAConfig):
        super().__init__(); self.cfg = cfg; self.events = EventHistoryEncoder(cfg); self.long = LongHistoryEncoder(cfg)
        self.fuse = nn.Sequential(nn.Linear(2*cfg.dim, cfg.dim), nn.GELU(), nn.LayerNorm(cfg.dim))
        self.predictor = nn.Sequential(nn.Linear(cfg.dim, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, cfg.dim))
        self.rate_parent = nn.Linear(cfg.dim, 1); self.rate_allocation = nn.Linear(cfg.dim, cfg.n_cells*cfg.n_mag)
        self.rate_dispersion = nn.Linear(cfg.dim, cfg.n_cells*cfg.n_mag)
        self.horizon = HorizonEncoder(cfg); self.horizon_scale = nn.Sequential(
            nn.Linear(cfg.dim + cfg.horizon_dim, cfg.dim), nn.GELU(), nn.Linear(cfg.dim, 1))
        self.target_events, self.target_long, self.target_fuse = copy.deepcopy(self.events), copy.deepcopy(self.long), copy.deepcopy(self.fuse)
        for module in (self.target_events, self.target_long, self.target_fuse):
            module.requires_grad_(False)
    def encode(self, batch, target=False):
        ev, lo, fu = (self.target_events, self.target_long, self.target_fuse) if target else (self.events, self.long, self.fuse)
        if target:  # audit F12: the EMA target is a deterministic function (no dropout), as in BYOL/I-JEPA
            for m in (ev, lo, fu): m.train(False)
        return fu(torch.cat([ev(batch["events"], batch["event_mask"]), lo(batch["long_history"])], -1))
    def forecast_rates(self, batch, horizon_days: torch.Tensor | None = None):
        """Decode the horizon-agnostic latent into a (rate, dispersion) pair at a chosen horizon.

        ``horizon_days`` overrides ``batch["horizon_days"]`` when given, so a single
        trained model can be queried at any horizon post-hoc (e.g. floatCSEP's 1-day and
        30-day windows from the same L0 forward pass) without retraining.
        """
        z = self.encode(batch)
        if horizon_days is None:
            horizon_days = batch["horizon_days"]
        daily_rate = F.softplus(self.rate_parent(z)).squeeze(-1)          # events/day baseline, horizon-independent
        h_embed = self.horizon(horizon_days)
        correction = F.softplus(self.horizon_scale(torch.cat([z, h_embed], -1))).squeeze(-1)  # near-term non-linearity
        total = daily_rate * horizon_days * correction
        allocation = F.softmax(self.rate_allocation(z), -1).view(-1, self.cfg.n_cells, self.cfg.n_mag)
        rates = total[:, None, None] * allocation
        dispersion = F.softplus(self.rate_dispersion(z)).view(-1, self.cfg.n_cells, self.cfg.n_mag) + self.cfg.min_dispersion
        return rates, dispersion
    @torch.no_grad()
    def update_target(self, step: int | None = None, total_steps: int | None = None):
        """EMA target update; with ``step``/``total_steps`` the momentum follows the BYOL cosine
        ramp from ``cfg.ema_tau`` to 1 (audit F12, see ``ema_momentum``)."""
        tau = ema_momentum(self.cfg.ema_tau, step, total_steps)
        for online, target in ((self.events,self.target_events),(self.long,self.target_long),(self.fuse,self.target_fuse)):
            for p, q in zip(online.parameters(), target.parameters()): q.mul_(tau).add_(p, alpha=1-tau)
    def loss(self, context, future):
        z = self.encode(context); pred = F.normalize(self.predictor(z), dim=-1)
        target_view = {"events": future["future_events"], "event_mask": future["future_mask"], "long_history": future["future_long_history"]}
        with torch.no_grad(): target = F.normalize(self.encode(target_view, target=True), dim=-1)
        jepa = F.mse_loss(pred, target)
        rates, dispersion = self.forecast_rates(context); counts = context["counts"]
        nll = negative_binomial_nll(counts, rates, dispersion).sum((-1,-2)).mean()
        return jepa+nll, {"loss": float((jepa+nll).detach()), "jepa": float(jepa.detach()), "nb_nll": float(nll.detach())}


if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([EQJEPAConfig])


