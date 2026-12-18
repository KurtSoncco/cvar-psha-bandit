"""Unit and independent-truth tests for Next-Gen L0 Multi-Scale/Anisotropic JEPA & L2-L4 Cross-Layer JEPA."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from dataclasses import replace
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import gammaln
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "audit" / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "audit" / "experiments"))

import sim_etas  # type: ignore[import-not-found]
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    AnisotropicPointProcessHead,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)
from cvar_psha.methods.evolutionary_agent import (
    DiagnosticInspector,
    DiagnosticReport,
    GatedEvolutionaryAgent,
    LatentArchiveCriticJEPA,
    ProposalHypothesis,
)
from cvar_psha.methods.hjepa_pipeline_is import (
    EpistemicHJEPAConfig,
    get_pretrained_cross_layer_tail_jepa,
)


def _make_multiscale_catalog(seed: int = 2026, n_days: int = 240) -> tuple[list[EarthquakeEvent], datetime]:
    rng = np.random.default_rng(seed)
    t0 = datetime(2022, 1, 1, tzinfo=timezone.utc)
    evs: list[EarthquakeEvent] = []
    # Sub-threshold (2.0 <= M < 2.8) + target (M >= 2.8) events along NW-SE fault strike
    for i in range(420):
        day = float(rng.uniform(0.0, n_days))
        u_par = float(rng.normal(0.0, 28.0))
        u_perp = float(rng.normal(0.0, 5.0))
        th = math.radians(-38.0)
        lat = 35.8 + (u_par * math.sin(th) + u_perp * math.cos(th)) / 110.57
        lon = -117.7 + (u_par * math.cos(th) - u_perp * math.sin(th)) / (111.32 * math.cos(math.radians(35.8)))
        mag = float(min(2.0 + rng.exponential(1.0 / math.log(10.0)), 6.4))
        evs.append(EarthquakeEvent(t0 + timedelta(days=day), lat, lon, 8.0, mag, f"ev_{i}"))
    evs.sort(key=lambda e: e.time)
    return evs, t0


def test_subthreshold_and_sequence_strict_causality_zero_future_leakage():
    """Perturbing future t >= t0 events (both 2.0 <= M < 2.8 and M >= 2.8) produces exact 0.0 change at t0."""
    events_a, t0 = _make_multiscale_catalog(seed=31, n_days=220)
    t_issue = t0 + timedelta(days=150.0)

    events_b = [e for e in events_a if e.time < t_issue]
    for k in range(180):
        mag_pert = 2.25 if (k % 2 == 0) else 5.8
        events_b.append(
            EarthquakeEvent(t_issue + timedelta(minutes=30 * k), 35.9, -117.6, 7.0, mag_pert, f"fut_{k}")
        )

    ds_kwargs = dict(
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        enable_spatial_field_jepa=True,
        enable_sequence_jepa=True,
    )
    ds_a = MultiScaleCatalogDataset(events_a, [t_issue], **ds_kwargs)
    ds_b = MultiScaleCatalogDataset(events_b, [t_issue], **ds_kwargs)
    ia, ib = ds_a[0], ds_b[0]

    assert torch.equal(ia["cell_field_context"], ib["cell_field_context"])
    assert torch.equal(ia["sub_trig_mass"], ib["sub_trig_mass"])
    assert torch.equal(ia["parent_seq_context"], ib["parent_seq_context"])
    assert not torch.equal(ia["cell_field_target"], ib["cell_field_target"])

    pp_cfg = AnisotropicPPConfig(
        dim_slow=16,
        dim_fast=32,
        n_components=8,
        enable_spatial_field_jepa=True,
        fast_sequence_jepa=True,
    )
    model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, heads=2, layers=1, pp=pp_cfg))
    model.pp_head.fit_etas_anchor([ia], [0])
    model.tgt_pp_head.load_state_dict(model.pp_head.state_dict())
    model.eval()

    ba = {k: v[None] for k, v in ia.items()}
    bb = {k: v[None] for k, v in ib.items()}
    mag_edges = torch.tensor([2.8, 3.5, 4.5, 5.5, 8.5])
    with torch.no_grad():
        pa = model.decode_intensity(ba)
        pb = model.decode_intensity(bb)
        ra = model.pp_head.grid_rates(pa, mag_edges)
        rb = model.pp_head.grid_rates(pb, mag_edges)

    assert float((pa["z_cell"] - pb["z_cell"]).abs().max()) == 0.0
    assert float((pa["z_seq"] - pb["z_seq"]).abs().max()) == 0.0
    assert float((ra - rb).abs().max()) == 0.0

    # Verify gradients flow cleanly through both Track 1 (cell_enc) and Track 2 (seq_enc)
    ds_tr = MultiScaleCatalogDataset(
        events_a,
        [t0 + timedelta(days=80 + 10 * j) for j in range(6)],
        **ds_kwargs,
    )
    items = [ds_tr[i] for i in range(len(ds_tr))]
    batch = {k: torch.stack([it[k] for it in items]) for k in items[0]}
    model.train()
    loss, metrics = model.loss(batch)
    assert math.isfinite(float(loss.detach()))
    assert metrics["jepa_cell_nll"] > 0.0
    loss.backward()
    assert model.cell_enc[0].weight.grad is not None
    assert float(model.cell_enc[0].weight.grad.abs().sum()) > 0.0
    assert model.seq_enc[0].weight.grad is not None
    assert float(model.seq_enc[0].weight.grad.abs().sum()) > 0.0


def test_anisotropic_hkj06_exact_cell_mass_conservation_and_zero_collapse():
    """Anisotropic HKJ06 preserves exact total cell mass (<1e-6) and collapses identically to isotropic at z_seq=0."""
    cfg = AnisotropicPPConfig(
        dim_slow=8,
        dim_fast=16,
        n_components=6,
        enable_spatial_field_jepa=True,
        fast_sequence_jepa=True,
    )
    head = AnisotropicPointProcessHead(cfg)
    lat_p = torch.tensor([[35.75, 33.80, 38.50]])
    lon_p = torch.tensor([[-117.60, -116.40, -122.20]])
    mag_p = torch.tensor([[6.4, 5.6, 4.9]])
    mask_p = torch.ones((1, 3), dtype=torch.bool)

    f_iso = head._hkj06_parent_cell_masses(lat_p, lon_p, mag_p, mask_p)
    q_zero = torch.zeros((1, 3, 2))
    m_zero = torch.zeros((1, 3, 2))
    f_zero = head._hkj06_parent_cell_masses(lat_p, lon_p, mag_p, mask_p, q12=q_zero, mxy=m_zero)
    assert float((f_iso - f_zero).abs().max()) == 0.0

    gen = torch.Generator().manual_seed(99)
    q_rand = torch.randn((1, 3, 2), generator=gen) * 1.1
    m_rand = torch.randn((1, 3, 2), generator=gen) * 0.45
    f_aniso = head._hkj06_parent_cell_masses(lat_p, lon_p, mag_p, mask_p, q12=q_rand, mxy=m_rand)
    np.testing.assert_allclose(
        f_aniso.sum(dim=-1).numpy(),
        f_iso.sum(dim=-1).numpy(),
        rtol=1e-6,
        atol=1e-7,
    )
    # Confirm directional concentration meaningfully redistributes off-center cells along strike
    assert float((f_aniso - f_iso).abs().max()) > 1e-3


def test_spatial_field_jepa_preserves_cellwise_tectonic_floor():
    """Track 1 cell_latents preserve mu_bg_c(z_cell) >= mu_bg_c(0) == mu_sec_c across all 440 cells."""
    events, t0 = _make_multiscale_catalog(seed=77, n_days=160)
    ds = MultiScaleCatalogDataset(
        events,
        [t0 + timedelta(days=110.0)],
        horizons_days=7.0,
        context_mag_min=2.0,
        enable_spatial_field_jepa=True,
    )
    it = ds[0]
    cfg = AnisotropicPPConfig(
        dim_slow=16,
        dim_fast=32,
        n_components=6,
        tectonic_floor_additive=True,
        enable_spatial_field_jepa=True,
    )
    head = AnisotropicPointProcessHead(cfg)
    head.fit_etas_anchor([it], [0])
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        head.cell_bg_prop_res.weight.copy_(torch.randn_like(head.cell_bg_prop_res.weight, generator=gen) * 1.8)
        head.cell_bg_nuc_res.weight.copy_(torch.randn_like(head.cell_bg_nuc_res.weight, generator=gen) * 2.2)
        head.cell_sub_trig_res.weight.copy_(torch.randn_like(head.cell_sub_trig_res.weight, generator=gen) * 1.5)
        head.cell_bval_res.weight.zero_()

    B = 32
    p_ev = it["parent_events"][None]
    p_mk = it["parent_mask"][None]
    sub_m = it["sub_trig_mass"][None]
    mag_edges = torch.tensor([2.8, 3.5, 4.5, 5.5, 8.5])
    with torch.no_grad():
        par0 = head(
            torch.zeros(1, 16),
            torch.zeros(1, 32),
            torch.tensor([7.0]),
            events=p_ev,
            event_mask=p_mk,
            cell_latents=torch.zeros(1, 440, cfg.cell_jepa_dim),
            sub_trig_mass=sub_m,
        )
        par_u = head(
            torch.randn(B, 16, generator=gen) * 3.0,
            torch.randn(B, 32, generator=gen) * 3.0,
            torch.full((B,), 7.0),
            events=p_ev.expand(B, -1, -1),
            event_mask=p_mk.expand(B, -1),
            cell_latents=torch.randn(B, 440, cfg.cell_jepa_dim, generator=gen) * 3.5,
            sub_trig_mass=sub_m.expand(B, -1),
        )
        r0 = head.grid_rates(par0, mag_edges).sum(dim=-1)
        ru = head.grid_rates(par_u, mag_edges).sum(dim=-1)

    np.testing.assert_allclose(par0["mu_bg_cells"].numpy(), par0["mu_sec_cells"].numpy(), rtol=1e-6, atol=1e-8)
    assert float((par_u["mu_bg_cells"] - par0["mu_bg_cells"]).min()) >= -1e-7
    assert float((ru - r0).min()) >= -1e-6
    assert float((ru - r0).max()) > 1e-3


def test_exact_bayes_oracle_dominance_c2_and_c3():
    """Exact Omniscient >= Causal Bayes > Stationary ETAS log-likelihood ordering holds on C2+ and C3+."""
    def _score_ig(rates_dict: dict[str, np.ndarray], ev_list: list[tuple[float, float, float, float]], t0s: np.ndarray, h: float):
        grid = RegionGrid(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0,
                          n_lat=20, n_lon=22, magnitude_edges=(2.8, 3.5, 4.5, 5.5, 8.5))
        ev_28 = [e for e in ev_list if e[3] >= 2.8]
        tt = np.array([e[0] for e in ev_28], dtype=np.float64)
        obs = np.zeros((len(t0s), 440, 4), dtype=np.float64)
        for w, t0 in enumerate(t0s):
            a, b = int(np.searchsorted(tt, t0)), int(np.searchsorted(tt, t0 + h))
            for _, la, lo, mg in ev_28[a:b]:
                ev_obj = EarthquakeEvent(datetime(2020, 1, 1, tzinfo=timezone.utc), la, lo, 5.0, mg, "x")
                ci, mi = grid.cell_index(ev_obj), grid.mag_index(mg)
                if ci is not None and mi is not None:
                    obs[w, ci, mi] += 1.0
        N = max(float(obs.sum()), 1.0)
        out = {}
        for k, r in rates_dict.items():
            rc = np.clip(r, 1e-12, None)
            out[k] = float((obs * np.log(rc) - rc - gammaln(obs + 1.0)).sum() / N)
        return out

    # 1. C2+ Oracle ordering & theoretical ceiling (~ +0.065 to +0.090 nats/ev)
    pos_ev, sw_c2 = sim_etas.simulate(2026, True)
    t0s = np.arange(8300.0, 10500.0, 14.0)
    oracles_c2 = sim_etas.compute_c2_exact_oracle_rates(pos_ev, sw_c2, t0s, horizon_days=7.0)
    ll_c2 = _score_ig(oracles_c2, pos_ev, t0s, 7.0)
    gain_bayes_c2 = ll_c2["causal_bayes"] - ll_c2["stationary_etas"]
    gain_omni_c2 = ll_c2["omniscient"] - ll_c2["stationary_etas"]
    assert gain_omni_c2 >= gain_bayes_c2 - 1e-3
    assert 0.045 <= gain_bayes_c2 <= 0.105

    # 2. C3+ High-Ceiling Oracle ordering (Bayes ceiling > +0.25 nats/ev)
    c3_ev, c3_meta = sim_etas.simulate_c3_multiscale_aniso(2026)
    oracles_c3 = sim_etas.compute_c3_exact_oracle_rates(c3_meta, t0s, horizon_days=7.0)
    ll_c3 = _score_ig(oracles_c3, c3_ev, t0s, 7.0)
    gain_bayes_c3 = ll_c3["causal_bayes"] - ll_c3["stationary_etas"]
    gain_omni_c3 = ll_c3["omniscient"] - ll_c3["stationary_etas"]
    assert gain_omni_c3 >= gain_bayes_c3 - 1e-3
    assert gain_bayes_c3 >= 0.25


def test_cross_layer_tail_jepa_unbiasedness_and_pretrained_proposal_critic():
    """Track 3: F_0-frozen CrossLayerTailJEPA reduces HF-LF residual variance (>25%) with exact HT unbiasedness,
    and pretrained LatentArchiveCriticJEPA ranks I5-safe proposals above heavy-tailed configs (rho > 0.5)."""
    l2 = LatentL2Generator()
    l3 = MultiFidelityL3(l2.periods, seed=0)
    asset = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.28)
    cl_jepa = get_pretrained_cross_layer_tail_jepa(l2, l3, asset, n_pretrain=160, seed=7771)
    assert cl_jepa.is_pretrained

    # Held-out test scenarios
    rng = np.random.default_rng(8881)
    n_te = 140
    mag = rng.uniform(5.2, 7.4, size=n_te)
    r_hyp = np.exp(rng.uniform(math.log(8.0), math.log(80.0), size=n_te))
    depth = rng.uniform(5.0, 15.0, size=n_te)
    th_ep = rng.normal(0.08, 0.18, size=n_te)
    eps = rng.normal(0.60, 1.10, size=n_te)
    z_gm = rng.normal(0.0, 1.0, size=(n_te, l2.cfg.k_gm))

    spec = l2.generate_spectra(mag, r_hyp, eps, z_gm, epistemic_ln_scale=0.0, hypo_depth_km=depth)
    sa_g = spec["sa_g"] * np.exp(th_ep)[:, None]
    res_lf = l3.evaluate(sa_g, asset, fidelity=0)
    res_hf = l3.evaluate(sa_g, asset, fidelity=2, l2_gen=l2, z_gm=z_gm, mag=mag, r_hyp_km=r_hyp)
    y_lf, pc_lf, y_hf = res_lf["loss"], res_lf["p_collapse"], res_hf["loss"]

    ctx_te = cl_jepa.build_context(mag, r_hyp, th_ep, 0.18, eps, z_gm, y_lf, pc_lf)
    y_cv = cl_jepa.predict_control_variate(ctx_te, y_lf, pc_lf)
    mse_raw = float(np.mean((y_hf - y_lf) ** 2))
    mse_jepa = float(np.mean((y_hf - y_cv) ** 2))
    assert mse_jepa < 0.75 * mse_raw

    # Exact Horvitz-Thompson expectation over independent Bernoulli randomization
    p_hf = np.full(n_te, 0.25)
    ht_means = []
    for _ in range(400):
        xi = (rng.random(n_te) < p_hf).astype(np.float64)
        ht_est = y_cv + (xi / p_hf) * (y_hf - y_cv)
        ht_means.append(float(np.mean(ht_est)))
    assert abs(float(np.mean(ht_means)) - float(np.mean(y_hf))) < 0.004

    # Pretrained LatentArchiveCriticJEPA out-of-sample rank correlation & tail-alarm retention
    critic = LatentArchiveCriticJEPA(seed=42, pretrain=True, n_pretrain=260)
    bad_diag = DiagnosticReport(
        ess_ratio=0.07,
        ess_tail=4.5,
        psis_k_hat=0.74,
        hf_fraction=0.35,
        cvar_alpha=0.45,
        cvar_se=0.095,
        fz_score=0.38,
        compute_cost_units=1800.0,
        failure_modes=("ESS_COLLAPSE", "PSIS_HEAVY_TAIL", "LOW_TAIL_ESS", "HIGH_CVAR_SE"),
        passed_hard_gates=False,
        composite_objective=4.15,
    )
    base_cfg = EpistemicHJEPAConfig(defensive_eps=0.06, max_eps_tilt=1.85)
    test_hyps = []
    true_quality = []
    for i, (de, et, cf) in enumerate([
        (0.05, 1.92, False),
        (0.07, 1.78, False),
        (0.10, 1.62, False),
        (0.15, 1.38, True),
        (0.19, 1.24, True),
        (0.22, 1.16, True),
    ]):
        c_i = replace(
            base_cfg,
            defensive_eps=de,
            max_eps_tilt=et,
            weight_aware_hf_gate=cf,
            crossfit_cv_beta=cf,
            use_action_conditioned_jepa=cf,
        )
        test_hyps.append(ProposalHypothesis(name=f"h_{i}", config=c_i, source=f"s_{i}", rationale="test"))
        true_quality.append(float(i))
    scores = critic.score_hypotheses(bad_diag, test_hyps)
    rho, _ = spearmanr(scores, true_quality)
    assert float(rho) > 0.50

    agent = GatedEvolutionaryAgent(seed=19, use_jepa_critic=True, pretrain_critic=True)
    chosen = agent.propose_candidates(bad_diag, base_cfg, generation=1, max_candidates=3)
    assert any(h.source in ("tail_stabilizer", "psis_regularizer") for h in chosen)
