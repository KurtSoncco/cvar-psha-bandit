"""Stage 3 mathematical & architectural invariant tests (PR #5 & AGENTS.md §0 reconciled).

Verifies:
1. AC-2 Quadrature-Differential Martingale VoI under VIOLATION_SCALE = 10^6:
   - Exact probability-simplex martingale conservation (damage & posterior weights < 1e-13).
   - Zero-switch VoI exactness: whenever ``decision_switch_prob == 0.0`` (both feasible and
     infeasible caps, ``per_node`` and ``ru_exact``), ``abs(gross_voi) < 1e-13``
     (eliminating the Stage-2 +497.5 false positive).
2. Symmetric Full-Strength B1_ml & Float64-Exact B1NestedAnisotropicHead Nesting:
   - Empirical ``[m_d, m0_tgt)`` sub-threshold moments, ``causal_rolling_thin_days``,
     parent-cap diagnostics, continuous parent rupture sampler parity, and
     ``max |(c_m20) - B1_ml| < 1e-12`` in float64 both at initialization and after training.
3. Disjoint-Block Causal Temporal JEPA (0.0% Overlap & Hard Cutoff Anti-Leakage):
   - Poisoning ``< t_0`` events changes ``disjoint_*_target`` on ``[t_0, t_0 + Delta_l)`` by 0.0.
   - Poisoning ``>= t_0`` events changes ``disjoint_*_past`` by 0.0.
   - Poisoning ``>= train_end_time`` events changes training SSL tensors and ``disjoint_ssl_loss`` by 0.0.
   - ``update_target_ema`` tracks online encoder weights actively at short schedule ``total_steps``.
4. Real-MFIS LatentArchiveCriticJEPA Anti-Leakage:
   - Rejects any ``LatentL2Generator`` loaded with real ``spectra.npz`` records.
   - Trains purely on real ``run_hjepa_mfis_pipeline`` rollouts with ``spectra_npz_path=None``
     (``spectra_bank_records_used == 0``) and produces finite hypothesis scores.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p_add in (ROOT / "src", ROOT / "scripts", ROOT / "audit" / "experiments"):
    if str(p_add) not in sys.path:
        sys.path.insert(0, str(p_add))

from cvar_psha.envs.asset_pomdp import ACTION_NAME_TO_ID, CALIFORNIA_10SITE_PORTFOLIO, ParticleBeliefState
from cvar_psha.eq_jepa.baselines import ETASLiteBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import MultiFidelityL3
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    B1NestedAnisotropicHead,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)
from cvar_psha.methods.evolutionary_agent import (
    DiagnosticInspector,
    LatentArchiveCriticJEPA,
    StructuralStrategyProposer,
)
from cvar_psha.methods.hjepa_mpc import HJEPAMPCConfig, HazardScenarioCache, TwoTimescaleHJEPAMPC
from cvar_psha.methods.hjepa_pipeline_is import EpistemicHJEPAConfig, run_hjepa_mfis_pipeline


def _make_synthetic_m20_catalog(n_events: int = 320, seed: int = 17) -> list[EarthquakeEvent]:
    rng = np.random.default_rng(seed)
    t0 = datetime(2012, 1, 1, tzinfo=timezone.utc)
    dt_days = np.sort(rng.uniform(0.0, 1460.0, size=n_events))
    mags = 2.0 + rng.exponential(scale=1.0 / np.log(10.0), size=n_events)
    mags = np.clip(mags, 2.0, 6.4)
    # Inject a tight M6.2 mainshock-aftershock sequence around mid-catalog
    i_ms = max(10, n_events // 2)
    i_end = min(n_events, i_ms + 25)
    mags[i_ms] = 6.2
    for k in range(i_ms + 1, i_end):
        dt_days[k] = dt_days[i_ms] + 0.01 * (k - i_ms)
        mags[k] = max(2.05, 4.8 - 0.09 * (k - i_ms))
    lats = np.clip(35.5 + rng.normal(0.0, 0.9, size=n_events), 32.2, 41.8)
    lons = np.clip(-118.5 + rng.normal(0.0, 1.1, size=n_events), -124.2, -114.2)
    lats[i_ms:i_end] = 35.75 + rng.normal(0.0, 0.04, size=i_end - i_ms)
    lons[i_ms:i_end] = -117.60 + rng.normal(0.0, 0.04, size=i_end - i_ms)

    out: list[EarthquakeEvent] = []
    for i in range(n_events):
        out.append(
            EarthquakeEvent(
                time=t0 + timedelta(days=float(dt_days[i])),
                latitude=float(lats[i]),
                longitude=float(lons[i]),
                depth_km=8.0,
                magnitude=float(mags[i]),
                event_id=f"syn_{i}",
            )
        )
    out.sort(key=lambda e: e.time)
    return out


def test_ac2_martingale_and_zero_switch_voi_under_1e6_penalty() -> None:
    """Whenever decision_switch_prob == 0.0, |gross_voi| < 1e-13 even under VIOLATION_SCALE = 10^6."""
    l2 = LatentL2Generator(spectra_npz_path=None)
    assert len(l2.record_ids) == 0
    l3 = MultiFidelityL3(l2.periods, seed=101)
    site = CALIFORNIA_10SITE_PORTFOLIO[0]
    rng_sc = np.random.default_rng(101)
    n_sc = 48
    mags = rng_sc.uniform(5.2, 6.5, size=n_sc)
    r_hyp = rng_sc.uniform(10.0, 65.0, size=n_sc)
    deps = rng_sc.uniform(5.0, 14.0, size=n_sc)
    eps = rng_sc.standard_normal(n_sc)
    z_gm = rng_sc.standard_normal((n_sc, l2.cfg.k_gm))
    sa_g = l2.generate_spectra(mags, r_hyp, eps, z_gm, vs30=site.vs30_mps, hypo_depth_km=deps)["sa_g"]
    weights = np.ones(n_sc, dtype=np.float64)
    cache = HazardScenarioCache(sa_g=sa_g, z_gm=z_gm, weights=weights, expected_count=0.22)

    for cap in (0.35, 0.01):  # both feasible (0.35) and severely infeasible (0.01, triggers VIOLATION_SCALE=1e6)
        mpc = TwoTimescaleHJEPAMPC(
            l2,
            l3,
            HJEPAMPCConfig(alpha=0.95, meso_cvar_cap=cap),
        )
        # Tight belief centered away from switching boundary -> decision_switch_prob == 0.0
        belief_no_switch = ParticleBeliefState(
            n_particles=64, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=0.05, damage_std=0.012, seed=55
        )
        for inspect_name in ("inspect_visual", "inspect_shm_ndt"):  # coarse (sigma=0.09) & fine (sigma=0.03)
            act_id = ACTION_NAME_TO_ID[inspect_name]
            for mode in ("per_node", "ru_exact"):
                voi = mpc.compute_inspection_voi(
                    belief_no_switch,
                    act_id,
                    cache,
                    cvar_cap=cap,
                    policy_opt=mode,
                )
                assert float(voi["martingale_err_damage"]) < 1e-13
                assert float(voi["gross_voi"]) >= 0.0
                if float(voi["decision_switch_prob"]) == 0.0:
                    assert abs(float(voi["gross_voi"])) < 1e-13, (
                        f"Spurious non-zero VoI {voi['gross_voi']} at cap={cap}, mode={mode}, act={inspect_name}"
                    )

    # Also verify positive gross_voi near switching boundary
    mpc_b = TwoTimescaleHJEPAMPC(
        l2,
        l3,
        HJEPAMPCConfig(alpha=0.95, meso_cvar_cap=0.125),
    )
    belief_wide = ParticleBeliefState(
        n_particles=64, eta_init=0.22, alpha_pv_init=-0.06, damage_mean=0.33, damage_std=0.18, seed=77
    )
    voi_pos = mpc_b.compute_inspection_voi(
        belief_wide, ACTION_NAME_TO_ID["inspect_shm_ndt"], cache, cvar_cap=0.125, policy_opt="ru_exact"
    )
    assert float(voi_pos["martingale_err_damage"]) < 1e-13
    if float(voi_pos["decision_switch_prob"]) > 0.02:
        assert float(voi_pos["gross_voi"]) > 0.0


def test_b1_ml_fit_and_float64_exact_nested_anisotropic_head() -> None:
    """B1NestedAnisotropicHead reproduces B1_ml to < 1e-12 in float64 for (c_m20) before & after training."""
    events = _make_synthetic_m20_catalog(n_events=320, seed=19)
    mag_edges = (2.8, 3.3, 3.8, 4.3, 4.8, 5.3, 9.0)
    box = dict(min_lat=32.0, max_lat=42.0, min_lon=-124.5, max_lon=-114.0)
    grid = RegionGrid(**box, n_lat=10, n_lon=11, magnitude_edges=mag_edges)
    t_start = datetime(2012, 6, 1, tzinfo=timezone.utc)
    t_split = datetime(2015, 3, 1, tzinfo=timezone.utc)

    b1 = ETASLiteBaseline(
        grid,
        in_window_cascade=True,
        decluster_background=True,
        m_d=2.0,
        fit_kernel_params=True,
        max_branching_ratio=0.985,
        causal_rolling_thin_days=365.0,
    )
    fit_info = b1.fit(events, t_start, t_split)
    assert fit_info["branching_ratio"] < 0.99
    assert fit_info["causal_rolling_thin_days"] == 365.0

    # Inject an eval-period M6.3 mainshock so M6+ sequence capture diagnostic is actively exercised
    events_eval = sorted(
        events
        + [
            EarthquakeEvent(
                time=t_split + timedelta(days=3),
                latitude=35.75,
                longitude=-117.60,
                depth_km=8.0,
                magnitude=6.3,
                event_id="eval_m63",
            )
        ],
        key=lambda e: e.time,
    )
    eval_dates = [t_split + timedelta(days=14 * k) for k in range(8)]
    dec = b1.export_window_parent_decomposition(
        events_eval, eval_dates, horizon_days=7.0, max_active_parents=64
    )
    assert dec["cap_diagnostics"]["max_abs_reconstruction_err_64"] < 1e-12
    assert dec["cap_diagnostics"]["m6_plus_sequence_capture_fraction"] is not None
    assert dec["cap_diagnostics"]["m6_plus_sequence_capture_fraction"] > 0.90

    pp_cfg = AnisotropicPPConfig(
        n_grid_lat=10,
        n_grid_lon=11,
        cell_jepa_dim=6,
        **box,
    )
    head = B1NestedAnisotropicHead(pp_cfg, d_macro=12, d_cell=6, d_fast=6)
    dev = torch.device("cpu")
    dev_decomp = B1NestedAnisotropicHead.prepare_device_decomposition(dec, mag_edges, dev)

    n_w = len(eval_dates)
    n_c = 10 * 11
    torch.manual_seed(23)
    zm = torch.randn((n_w, 12), dtype=torch.float32)
    zc = torch.randn((n_w, n_c, 6), dtype=torch.float32)
    zf = torch.randn((n_w, n_c, 6), dtype=torch.float32)
    head.set_latent_centers(zm, zc, zf)

    w_idx = torch.arange(n_w, dtype=torch.long)
    b1_ref = dec["rates_b1_64"]

    # 1. At initialization, both constant_latent=True and constant_latent=False reproduce B1_ml (< 1e-12)
    r_init_const, _ = head.forward_rates_64(zm, zc, zf, dev_decomp, w_idx, constant_latent=True)
    r_init_var, _ = head.forward_rates_64(zm, zc, zf, dev_decomp, w_idx, constant_latent=False)
    assert float(np.max(np.abs(r_init_const.detach().numpy() - b1_ref))) < 1e-12
    assert float(np.max(np.abs(r_init_var.detach().numpy() - b1_ref))) < 1e-12

    # 2. Train head weights so constant_latent=False diverges, and assert constant_latent=True ((c_m20)) STILL matches B1_ml to < 1e-12!
    opt = torch.optim.AdamW(head.parameters(), lr=8e-3)
    fake_obs = torch.from_numpy(b1_ref * 1.20)
    for _ in range(8):
        opt.zero_grad()
        r_tr, aux = head.forward_rates_64(zm, zc, zf, dev_decomp, w_idx, constant_latent=False)
        loss = -(fake_obs * torch.log(r_tr.clamp_min(1e-12)) - r_tr).sum() + head.regularization_penalty(aux)
        loss.backward()
        opt.step()

    r_trained_var, _ = head.forward_rates_64(zm, zc, zf, dev_decomp, w_idx, constant_latent=False)
    r_trained_const, _ = head.forward_rates_64(zm, zc, zf, dev_decomp, w_idx, constant_latent=True)
    assert float(np.max(np.abs(r_trained_var.detach().numpy() - b1_ref))) > 1e-5
    assert float(np.max(np.abs(r_trained_const.detach().numpy() - b1_ref))) < 1e-12

    # 3. Continuous parent rupture sampler parity: float64 centered latents & constant_latent=True match B1_ml to < 1e-14
    zm_c = head.z_macro_center.clone()
    zc_c = head.z_cell_center.expand(1, n_c, -1).clone()
    zf_c = head.z_fast_center.expand(1, n_c, -1).clone()
    mult_c = head.extract_window_multipliers_np(zm_c, zc_c, zf_c, dev_decomp, 0)
    mult_const = head.extract_window_multipliers_np(zm[:1], zc[:1], zf[:1], dev_decomp, 0, constant_latent=True)
    for k_m in mult_c:
        assert np.allclose(mult_c[k_m], mult_const[k_m], atol=1e-14)
    s_b1 = b1.sample_continuous_parent_ruptures(
        dec, window_idx=0, site_lat=35.75, site_lon=-117.60, n_draws=64, rng=np.random.default_rng(12)
    )
    s_cm20 = b1.sample_continuous_parent_ruptures(
        dec,
        window_idx=0,
        site_lat=35.75,
        site_lon=-117.60,
        n_draws=64,
        rng=np.random.default_rng(12),
        bg_cell_mult=mult_c["bg_cell_mult"],
        parent_prod_mult=mult_c["parent_prod_mult"],
        parent_q12=mult_c["parent_q12"],
        parent_mxy=mult_c["parent_mxy"],
        b_cell_delta=mult_c["b_cell_delta"],
    )
    assert abs(float(s_b1["expected_count"]) - float(s_cm20["expected_count"])) < 1e-12
    assert np.allclose(np.asarray(s_b1["weights"]), np.asarray(s_cm20["weights"]), atol=1e-12)
    assert np.allclose(np.asarray(s_b1["lat"]), np.asarray(s_cm20["lat"]), atol=1e-12)


def test_disjoint_block_jepa_zero_overlap_and_strict_cutoff() -> None:
    """Disjoint-block SSL has 0.0% pre-t0 overlap and 0.0 sensitivity to post-cutoff poisoning."""
    events = _make_synthetic_m20_catalog(n_events=340, seed=29)
    box = dict(min_lat=32.0, max_lat=42.0, min_lon=-124.5, max_lon=-114.0)
    t_issue = datetime(2014, 7, 1, tzinfo=timezone.utc)
    cutoff = datetime(2015, 1, 1, tzinfo=timezone.utc)
    issue_dates = [
        datetime(2014, 5, 1, tzinfo=timezone.utc),
        t_issue,
        datetime(2014, 12, 15, tzinfo=timezone.utc),  # +17d to cutoff -> fast 7d valid, meso 28d & macro 60d masked!
    ]

    ds_clean = MultiScaleCatalogDataset(
        [e for e in events if e.time < cutoff],
        issue_dates,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        ssl_block_geometry="disjoint_block_stack",
        train_end_time=cutoff,
        **box,
    )
    ssl_clean = ds_clean.build_disjoint_ssl_tensors()

    # Check cutoff masking on index 2 (2014-12-15 vs 2015-01-01 cutoff)
    assert float(ssl_clean["ssl_valid_fast"][2]) == 1.0
    assert float(ssl_clean["ssl_valid_meso"][2]) == 0.0
    assert float(ssl_clean["ssl_valid_macro"][2]) == 0.0

    # 1. Poison strictly pre-t_issue events (< t_issue): post-t_issue targets [t_issue, t_issue + Delta_l) MUST change by 0.0!
    poison_pre = [e for e in events if e.time < cutoff] + [
        EarthquakeEvent(
            time=t_issue - timedelta(hours=2),
            latitude=36.0,
            longitude=-118.0,
            depth_km=7.0,
            magnitude=7.4,
            event_id="poison_pre",
        )
    ]
    poison_pre.sort(key=lambda e: e.time)
    ds_pre = MultiScaleCatalogDataset(
        poison_pre,
        issue_dates,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        ssl_block_geometry="disjoint_block_stack",
        train_end_time=cutoff,
        **box,
    )
    ssl_pre = ds_pre.build_disjoint_ssl_tensors()
    for key_tgt in ("disjoint_macro_target", "disjoint_meso_target", "disjoint_fast_target"):
        diff = float((ssl_clean[key_tgt][1] - ssl_pre[key_tgt][1]).abs().max().item())
        assert diff == 0.0, f"Pre-t0 poisoning leaked into {key_tgt}: max_diff={diff}"

    # 2. Poison strictly post-t_issue events (>= t_issue): past blocks MUST change by 0.0!
    poison_post_t0 = [e for e in events if e.time < cutoff] + [
        EarthquakeEvent(
            time=t_issue + timedelta(minutes=1),
            latitude=36.0,
            longitude=-118.0,
            depth_km=7.0,
            magnitude=7.5,
            event_id="poison_post_t0",
        )
    ]
    poison_post_t0.sort(key=lambda e: e.time)
    ds_post_t0 = MultiScaleCatalogDataset(
        poison_post_t0,
        issue_dates,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        ssl_block_geometry="disjoint_block_stack",
        train_end_time=cutoff,
        **box,
    )
    ssl_post_t0 = ds_post_t0.build_disjoint_ssl_tensors()
    for key_past in ("disjoint_macro_past", "disjoint_meso_past", "disjoint_fast_past"):
        diff_p = float((ssl_clean[key_past][1] - ssl_post_t0[key_past][1]).abs().max().item())
        assert diff_p == 0.0, f"Post-t0 poisoning leaked backward into {key_past}: max_diff={diff_p}"

    # 3. Poison >= cutoff events: ALL SSL tensors MUST change by 0.0!
    poison_after_cutoff = events + [
        EarthquakeEvent(
            time=cutoff + timedelta(seconds=1),
            latitude=35.5,
            longitude=-117.5,
            depth_km=5.0,
            magnitude=7.9,
            event_id="poison_cutoff",
        )
    ]
    poison_after_cutoff.sort(key=lambda e: e.time)
    ds_after_cut = MultiScaleCatalogDataset(
        poison_after_cutoff,
        issue_dates,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        ssl_block_geometry="disjoint_block_stack",
        train_end_time=cutoff,
        **box,
    )
    ssl_after_cut = ds_after_cut.build_disjoint_ssl_tensors()
    for k in ssl_clean:
        assert torch.equal(ssl_clean[k], ssl_after_cut[k]), f"Post-cutoff event altered {k}!"

    # 4. Verify TwoScaleHJEPA disjoint_ssl_loss & active EMA tracking
    torch.manual_seed(7)
    pp_cfg = AnisotropicPPConfig(dim_slow=32, dim_fast=64, n_components=12, cell_jepa_dim=6, **box)
    cfg = TwoScaleHJEPAConfig(
        dim_slow=32,
        dim_fast=64,
        true_ema_jepa_targets=True,
        ema_force_active_schedule=True,
        ssl_block_geometry="disjoint_block_stack",
        use_b1_nested_head=True,
        disjoint_macro_dim=12,
        disjoint_fast_dim=6,
        pp=pp_cfg,
    )
    model = TwoScaleHJEPA(cfg)
    w_before = next(model.tgt_fast_block_enc.parameters()).detach().clone()

    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if not n.startswith("tgt_")], lr=1e-2)
    loss, diag = model.disjoint_ssl_loss(ssl_clean)
    assert torch.isfinite(loss)
    assert diag["mse_fast"] >= 0.0
    loss.backward()
    opt.step()
    model.update_target_ema(step=1, total_steps=100)
    w_after = next(model.tgt_fast_block_enc.parameters()).detach().clone()
    assert float((w_after - w_before).abs().max().item()) > 1e-6


def test_critic_jepa_real_mfis_pretraining_rejects_spectra_bank() -> None:
    """LatentArchiveCriticJEPA rejects spectra.npz and pretrains cleanly on real MFIS rollouts."""
    events = _make_synthetic_m20_catalog(n_events=180, seed=41)
    box = dict(min_lat=32.0, max_lat=42.0, min_lon=-124.5, max_lon=-114.0)
    ds_l0 = MultiScaleCatalogDataset(events, [datetime(2015, 1, 1, tzinfo=timezone.utc)], horizons_days=7.0, mag_min=2.8, **box)
    m_l0 = TwoScaleHJEPA(
        TwoScaleHJEPAConfig(dim_slow=32, dim_fast=64, pp=AnisotropicPPConfig(dim_slow=32, dim_fast=64, n_components=12, **box))
    )
    m_l0.eval()
    with torch.no_grad():
        par_l0 = m_l0.decode_intensity({k: v[None] for k, v in ds_l0[0].items()})

    critic = LatentArchiveCriticJEPA(seed=13, pretrain=False)

    # Fake a generator that claims to have loaded real spectra records -> must raise ValueError
    l2_contaminated = LatentL2Generator(spectra_npz_path=None)
    l2_contaminated.record_ids = np.array(["rec_001"])
    with pytest.raises(ValueError, match="spectra_npz_path=None"):
        critic.pretrain_from_real_mfis_rollouts(m_l0.pp_head, par_l0, l2_gen=l2_contaminated, n_episodes=8)

    # Clean ergodic generator (0 spectra.npz records) -> runs real MFIS rollouts cleanly
    l2_clean = LatentL2Generator(spectra_npz_path=None)
    l3_clean = MultiFidelityL3(l2_clean.periods, seed=31)
    insp = DiagnosticInspector()
    info = critic.pretrain_from_real_mfis_rollouts(
        m_l0.pp_head,
        par_l0,
        l2_gen=l2_clean,
        l3_eval=l3_clean,
        inspector=insp,
        n_episodes=8,
        batch_size=16,
        n_batches=2,
        seed=31,
    )
    assert info["spectra_bank_records_used"] == 0
    assert info["n_real_transitions"] >= 24
    assert np.isfinite(info["loss_pred"])

    base_cfg = EpistemicHJEPAConfig(alpha=0.99, batch_size=32, n_batches=2, seed=51)
    from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState

    diag0 = insp.inspect(
        run_hjepa_mfis_pipeline(m_l0.pp_head, par_l0, l2_clean, l3_clean, AssetCapacityState(0.21, -0.06, 0.32), base_cfg)
    )
    hyps = StructuralStrategyProposer(np.random.default_rng(51), allow_tail_jepa_proposals=True).generate(
        diag0, base_cfg, generation=1
    )
    scores = critic.score_hypotheses(diag0, hyps)
    assert len(scores) == len(hyps)
    assert np.all(np.isfinite(scores))


def test_review_fixes_look_r2_parity_pure_ema_ssl_centered_a0_and_cutoff_probes() -> None:
    """Regression suite for Stage-3 review fixes:
    1. Look R2 m20_info_matched_etas (fit_kernel_params=False, causal_rolling_thin_days=None) keeps
       target_thin_ratio=None (preserving analytical GR projection), while B1_ml updates target_thin_ratio
       fresh on every .fit() call (zero stale state across splits).
    2. disjoint_ssl_loss accesses post-t0 target blocks EXCLUSIVELY through encode_disjoint_targets
       (0.0 sensitivity to raw post-t0 count channel 0 when EMA target embeddings are held fixed).
    3. build_split_ssl_and_b1_bundle masks end-of-fold probe_post60_te windows crossing eval_cutoff_utc
       to NaN, and train_seed_shared_ssl_and_readouts trains centered, B1-nested (a_0) +Audit-V7 AC-4 cleanly.
    """
    from run_stage3_from_scratch_benchmark import (
        FAULT_CORRIDOR_PORTFOLIO,
        build_split_ssl_and_b1_bundle,
        evaluate_continuous_realized_ac4_and_hp3,
        evaluate_hp1_hp2_probes,
        summarize_stage3_horizon,
        train_seed_shared_ssl_and_readouts,
    )

    events = _make_synthetic_m20_catalog(n_events=360, seed=73)
    # Inject an M5.8 earthquake inside the eval window near FAULT_CORRIDOR_PORTFOLIO[2] so AC-4 Audit-V7 branch runs
    t_eval0 = datetime(2014, 9, 1, tzinfo=timezone.utc)
    eval_cutoff = datetime(2014, 12, 25, tzinfo=timezone.utc)
    events.append(
        EarthquakeEvent(
            time=t_eval0 + timedelta(days=2),
            latitude=FAULT_CORRIDOR_PORTFOLIO[2].lat + 0.04,
            longitude=FAULT_CORRIDOR_PORTFOLIO[2].lon - 0.03,
            depth_km=7.5,
            magnitude=6.3,
            event_id="near_site_m63",
        )
    )
    events = sorted([e for e in events if e.time < eval_cutoff], key=lambda e: e.time)

    box = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0)
    grid = RegionGrid(**box, n_lat=20, n_lon=22, magnitude_edges=(2.8, 3.5, 4.5, 5.5, 8.5))

    # 1. Fixed-HKJ06 m_d=2.0 (Look R2 m20_info_matched_etas) vs B1_ml re-fit freshness
    et_r2 = ETASLiteBaseline(grid, m_d=2.0, fit_kernel_params=False, causal_rolling_thin_days=None)
    et_r2.fit(events, datetime(2012, 3, 1, tzinfo=timezone.utc), t_eval0)
    assert et_r2.target_thin_ratio is None
    assert et_r2._sub_mags_train is None

    et_b1 = ETASLiteBaseline(grid, m_d=2.0, fit_kernel_params=False, causal_rolling_thin_days=365.0)
    et_b1.fit(events, datetime(2012, 3, 1, tzinfo=timezone.utc), datetime(2013, 6, 1, tzinfo=timezone.utc))
    r_first = et_b1.target_thin_ratio
    assert r_first is not None
    # Re-fit on an expanded split with extra sub-threshold events -> target_thin_ratio must update, not stay stale!
    events_more_sub = sorted(
        events
        + [
            EarthquakeEvent(
                time=datetime(2013, 8, 1, tzinfo=timezone.utc) + timedelta(hours=k),
                latitude=35.5,
                longitude=-118.0,
                depth_km=8.0,
                magnitude=2.15,
                event_id=f"extra_sub_{k}",
            )
            for k in range(40)
        ],
        key=lambda e: e.time,
    )
    et_b1.fit(events_more_sub, datetime(2012, 3, 1, tzinfo=timezone.utc), t_eval0)
    assert et_b1.target_thin_ratio != r_first

    # 2. Pure stop-gradient EMA target dependence in disjoint_ssl_loss (zero direct raw target-channel access)
    tr_dates = [datetime(2013, 6, 1, tzinfo=timezone.utc) + timedelta(days=28 * k) for k in range(14)]
    eval_dates = [t_eval0 + timedelta(days=14 * k) for k in range(8)]  # last windows cross eval_cutoff - 60d!
    bnd = build_split_ssl_and_b1_bundle(
        events,
        tr_dates,
        {"H7": (7.0, eval_dates)},
        box,
        eval_cutoff_utc=eval_cutoff,
    )
    # Last eval date is 2014-09-01 + 98d = 2014-12-08; +60d > 2014-12-25 -> MUST be masked to NaN!
    p60_te = bnd["horizons"]["H7"]["probe_post60_te"]
    assert np.isnan(p60_te[-1]), "End-of-fold truncated 60d probe window must be masked to NaN!"
    assert np.isfinite(p60_te[0]), "Interior 60d probe window must remain finite!"

    pp_cfg = AnisotropicPPConfig(dim_slow=32, dim_fast=64, n_components=12, cell_jepa_dim=6, **box)
    m_chk = TwoScaleHJEPA(
        TwoScaleHJEPAConfig(
            dim_slow=32,
            dim_fast=64,
            true_ema_jepa_targets=True,
            ema_force_active_schedule=True,
            ssl_block_geometry="disjoint_block_stack",
            use_b1_nested_head=True,
            disjoint_macro_dim=12,
            disjoint_fast_dim=6,
            pp=pp_cfg,
        )
    )
    ssl_b = {k: v[:4].clone() for k, v in bnd["ssl_train_tensors"].items()}
    with torch.no_grad():
        fixed_tgts = m_chk.encode_disjoint_targets(ssl_b)
    orig_enc_tgts = m_chk.encode_disjoint_targets
    m_chk.encode_disjoint_targets = lambda _b: fixed_tgts  # type: ignore[method-assign]
    try:
        loss_1, _ = m_chk.disjoint_ssl_loss(ssl_b)
        ssl_b_mut = {k: v.clone() for k, v in ssl_b.items()}
        ssl_b_mut["disjoint_meso_target"][..., 0] = 99.0
        ssl_b_mut["disjoint_fast_target"][..., 0] = 99.0
        loss_2, _ = m_chk.disjoint_ssl_loss(ssl_b_mut)
        assert float((loss_1 - loss_2).abs().item()) == 0.0, (
            "disjoint_ssl_loss leaked raw post-t0 target channels outside encode_disjoint_targets!"
        )
    finally:
        m_chk.encode_disjoint_targets = orig_enc_tgts  # type: ignore[method-assign]

    # 3. End-to-end (a_ssl) & centered B1-nested (a_0) + HP-2a + Audit-V7 AC-4 check
    sr0 = train_seed_shared_ssl_and_readouts(
        bnd, seed=0, epochs_stage1=2, epochs_readout=2, device=torch.device("cpu"), return_artifacts=True
    )
    h7_sum = summarize_stage3_horizon([sr0["horizons"]["H7"]], bnd["horizons"]["H7"])
    assert "a_0_vs_B1_ml_m20" in h7_sum["comparisons"]
    probes = evaluate_hp1_hp2_probes(bnd, "H7", sr0["horizons"]["H7"])
    assert np.isfinite(probes["HP2_physical_latent_probes"]["macro_post60d_r2_test_mean_centered"])
    ac4 = evaluate_continuous_realized_ac4_and_hp3(
        bnd, "H7", sr0["horizons"]["H7"], [FAULT_CORRIDOR_PORTFOLIO[2]], evaluate_hp3=False
    )
    assert ac4["n_site_local_125km_m45_exposures"] >= 1
    assert np.isfinite(ac4["all_windows"]["jepa_mean_fz_poisson"])
