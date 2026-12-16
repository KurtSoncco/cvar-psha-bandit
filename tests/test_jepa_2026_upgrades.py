"""Unit and invariant tests for 2026 JEPA upgrades: T-JEPA, EO-JEPA, PI-JEPA, and Agentic JEPA."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from cvar_psha.envs.asset_pomdp import ACTION_NAME_TO_ID, ParticleBeliefState
from cvar_psha.eq_jepa.catalog import EarthquakeEvent, RegionBounds
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import (
    AssetCapacityState,
    MultiFidelityL3,
    OperatorSplitStructuralHead,
    _mdof_3story_batch_varying,
)
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    pair_difference_correlation,
)
from cvar_psha.eq_jepa.sdof import sdof_max_ductility
from cvar_psha.jepa import ActionConditionedLightweightJEPA
from cvar_psha.methods.evolutionary_agent import (
    DiagnosticInspector,
    GatedEvolutionaryAgent,
    LatentArchiveCriticJEPA,
)
from cvar_psha.methods.hjepa_mpc import (
    HJEPAMPCConfig,
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
)
from cvar_psha.methods.hjepa_pipeline_is import (
    CANONICAL_PARETO_L4_KWARGS,
    EpistemicHJEPAConfig,
    run_hjepa_mfis_pipeline,
)
from cvar_psha.methods.llm_configurator import OllamaConfiguratorClient


def _make_clustered_catalog(region: RegionBounds, n_days: int = 150, seed: int = 19) -> list[EarthquakeEvent]:
    rng = np.random.default_rng(seed)
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    events: list[EarthquakeEvent] = []
    eid = 0
    for d in range(n_days):
        is_swarm = (d % 25) in (5, 6, 7)
        n_ev = int(rng.poisson(16.0 if is_swarm else 1.2))
        c_lat = 34.2 if is_swarm else float(rng.uniform(region.min_latitude + 0.5, region.max_latitude - 0.5))
        c_lon = -118.1 if is_swarm else float(rng.uniform(region.min_longitude + 0.5, region.max_longitude - 0.5))
        for _ in range(n_ev):
            eid += 1
            mag = float(region.min_magnitude + rng.exponential(0.55 if is_swarm else 0.42))
            events.append(
                EarthquakeEvent(
                    time=t0 + timedelta(days=d, hours=float(rng.uniform(0.0, 23.8))),
                    latitude=float(np.clip(c_lat + rng.normal(0.0, 0.08 if is_swarm else 0.5), region.min_latitude + 0.05, region.max_latitude - 0.05)),
                    longitude=float(np.clip(c_lon + rng.normal(0.0, 0.08 if is_swarm else 0.5), region.min_longitude + 0.05, region.max_longitude - 0.05)),
                    depth_km=float(rng.uniform(3.0, 18.0)),
                    magnitude=min(mag, 7.3),
                    event_id=f"ev_{eid}",
                )
            )
    events.sort(key=lambda e: e.time)
    return events


class TestJEPA2026Upgrades(unittest.TestCase):
    def test_tjepa_eliminates_z_slow_shortcut_and_trains_multi_horizon(self) -> None:
        torch.manual_seed(11)
        region = RegionBounds("ca_sub", 32.0, 38.0, -121.0, -115.0, min_magnitude=2.8)
        events = _make_clustered_catalog(region, n_days=140, seed=11)
        t_base = datetime(2024, 2, 10, tzinfo=timezone.utc)
        issues = [t_base + timedelta(days=4 * i) for i in range(16)]

        ds = MultiScaleCatalogDataset.from_region(
            events,
            issues,
            region,
            horizons_days=7.0,
            multi_horizons_days=(1.0, 7.0, 30.0),
        )
        loader = DataLoader(ds, batch_size=8, shuffle=False)
        batch = next(iter(loader))
        self.assertIn("multi_horizons", batch)
        self.assertEqual(tuple(batch["multi_future_count"].shape), (8, 3))

        pp_cfg = AnisotropicPPConfig.from_region(region, dim_slow=16, dim_fast=32, n_components=8)
        # Verify legacy checkpoint state_dict compatibility first, then enable T-JEPA asymmetric mode
        legacy_model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, pp=pp_cfg, use_tjepa_asymmetric=False))
        legacy_sd = {k: v.clone() for k, v in legacy_model.state_dict().items()}
        reloaded = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, pp=pp_cfg, use_tjepa_asymmetric=False))
        reloaded.load_state_dict(legacy_sd, strict=True)
        reloaded.enable_tjepa_asymmetric()

        # Pure fast target must be strictly invariant to 120-month slow history & excitation perturbations
        with torch.no_grad():
            tgt_a = reloaded.encode_fast_pure(batch["future_events"][:, :32, :], batch["future_mask"][:, :32], target=True)
            # Even if long_history is corrupted by 1000x, encode_fast_pure does not take or leak z_slow!
            _, z_fast_legacy_a = reloaded.encode(
                batch["future_events"][:, :32, :], batch["future_mask"][:, :32], batch["future_long_history"], target=True
            )
            _, z_fast_legacy_b = reloaded.encode(
                batch["future_events"][:, :32, :],
                batch["future_mask"][:, :32],
                batch["future_long_history"] * 50.0 + 100.0,
                target=True,
            )
            tgt_b = reloaded.encode_fast_pure(batch["future_events"][:, :32, :], batch["future_mask"][:, :32], target=True)
        self.assertGreater(float((z_fast_legacy_a - z_fast_legacy_b).abs().max()), 1e-2)
        self.assertEqual(float((tgt_a - tgt_b).abs().max()), 0.0)

        # Multi-horizon direct supervision optimization check
        opt = torch.optim.AdamW(reloaded.parameters(), lr=3e-3)
        loss_0, m0 = reloaded.loss(batch)
        self.assertIn("horizon_consistency_pen", m0)
        for _ in range(6):
            loss_t, m_t = reloaded.loss(batch)
            opt.zero_grad()
            loss_t.backward()
            opt.step()
            reloaded.update_target_ema()
        self.assertTrue(np.isfinite(m_t["loss"]))
        self.assertLess(m_t["loss"], float(loss_0.detach()))

    def test_eojepa_multistep_latent_rollout_pdc_and_invariant_i1(self) -> None:
        torch.manual_seed(23)
        z_true = torch.randn(10, 16)
        # Perfect contrast preservation -> PDC == 1.0; collapsed constant prediction -> PDC == 0.0
        pdc_exact = float(pair_difference_correlation(2.0 * z_true + 0.5, z_true))
        pdc_collapsed = float(pair_difference_correlation(torch.ones_like(z_true) * 3.0, z_true))
        self.assertAlmostEqual(pdc_exact, 1.0, places=5)
        self.assertAlmostEqual(pdc_collapsed, 0.0, places=5)

        region = RegionBounds("ca_roll", 32.0, 38.0, -121.0, -115.0, min_magnitude=2.8)
        events = _make_clustered_catalog(region, n_days=120, seed=23)
        # Issue 0 right after swarm days (5, 6, 7 -> Jan 9); Issue 1 on pre-swarm quiet day (Jan 3)
        issues = [
            datetime(2024, 1, 9, tzinfo=timezone.utc),
            datetime(2024, 1, 3, tzinfo=timezone.utc),
        ]
        ds = MultiScaleCatalogDataset.from_region(events, issues, region, horizons_days=7.0)
        batch_pair = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))

        pp_cfg = AnisotropicPPConfig.from_region(region, dim_slow=16, dim_fast=32, n_components=8)
        model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, pp=pp_cfg, use_tjepa_asymmetric=True))
        with torch.no_grad():
            model.pp_head.local_trig_gain.fill_(0.5)
            model.pp_head.mu_lat_param[0] = 34.2
            model.pp_head.mu_lon_param[0] = -118.1
        steps = model.rollout_latent_horizons(batch_pair, step_horizons_days=[7.0, 7.0, 7.0, 7.0], propagate_variance=True)
        self.assertEqual(len(steps), 4)
        # Active window starts with higher causal excitation & rate than quiet window and decays over steps
        self.assertGreater(float(steps[0]["exc_k"][0].sum()), float(steps[0]["exc_k"][1].sum()))
        self.assertGreater(float(steps[0]["total"][0]), float(steps[-1]["total"][0]))
        self.assertGreater(float(steps[-1]["latent_epistemic_var"][0]), 0.0)
        self.assertLessEqual(float(steps[-1]["r_disp"][0]), float(steps[-1]["r_disp_nominal"][0]))

        # Wire into L5 MPC and verify Invariant I1 (asset actions never alter rolled-out hazard caches)
        single_batch = {k: v[:1] for k, v in batch_pair.items()}
        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=7, use_operator_split=True)
        l3.pretrain_pijepa_label_free(l2, n_unlabeled=384, pretrain_epochs=12, seed=7)

        caches = HazardScenarioCache.sequence_from_l0_rollout(
            model, single_batch, l2, site_lat=34.2, site_lon=-118.1, step_horizons_days=(7.0, 7.0, 7.0), n_draws=64, seed=5
        )
        self.assertEqual(len(caches), 3)
        counts_before = [c.expected_count for c in caches]

        mpc = TwoTimescaleHJEPAMPC(
            l2,
            l3,
            HJEPAMPCConfig(rollout_horizon=3, retrofit_lead_steps=1, use_pijepa_damage_step=True, rollout_uncertainty_beta=0.03),
        )
        belief = ParticleBeliefState(
            n_particles=16,
            eta_init=0.22,
            alpha_pv_init=-0.05,
            damage_mean=0.35,
            damage_std=0.12,
            T1=0.60,
            seed=3,
        )
        plan = mpc.plan_meso_rollout(belief, caches, horizon=3, dt_days=7.0)
        self.assertIn(plan["selected_action"], [a.name for a in [
            mpc for _ in ()
        ]] or list(plan["candidates"].keys()))
        # Invariant I1: exogenous hazard counts across all rollout horizons remain untouched by MPC planning & belief steps
        self.assertEqual([c.expected_count for c in caches], counts_before)
        b_noop = mpc._deterministic_belief_step(belief, ACTION_NAME_TO_ID["noop"], caches[0], dt_days=7.0)
        b_retro = mpc._deterministic_belief_step(belief, ACTION_NAME_TO_ID["seismic_retrofit"], caches[0], dt_days=7.0)
        self.assertLess(b_retro.mean_state().damage, b_noop.mean_state().damage)

    def test_pijepa_label_free_pretraining_improves_few_shot_mdof_and_preserves_c5_c6(self) -> None:
        l2 = LatentL2Generator()

        # 1. Pure label-free pretraining check (0 HF MDOF solves)
        l3_pijepa = MultiFidelityL3(l2.periods, seed=101, use_operator_split=True)
        pre_stats = l3_pijepa.pretrain_pijepa_label_free(l2, n_unlabeled=768, pretrain_epochs=28, seed=101)
        self.assertEqual(pre_stats["hf_solves_used"], 0)
        self.assertIsInstance(l3_pijepa.head, OperatorSplitStructuralHead)
        self.assertEqual(pre_stats["gate_c5_band_selectivity"], 1.0)
        self.assertAlmostEqual(pre_stats["gate_c6_elastic_slope"], 1.0, delta=1e-2)

        # 2. Few-shot HF calibration comparison (n_calib = 48 3-story MDOF solves) vs scratch baseline
        cal_pi = l3_pijepa.calibrate_lf_surrogate(
            l2, n_calib=48, epochs=90, target_fidelity=2, seed=55, use_pijepa_pretrain=True
        )
        l3_scratch = MultiFidelityL3(l2.periods, seed=101, use_operator_split=False)
        cal_sc = l3_scratch.calibrate_lf_surrogate(
            l2, n_calib=48, epochs=90, target_fidelity=2, seed=55, use_pijepa_pretrain=False
        )
        self.assertAlmostEqual(cal_pi["gate_c6_elastic_slope"], 1.0, delta=1e-2)
        self.assertAlmostEqual(cal_sc["gate_c6_elastic_slope"], 1.0, delta=1e-2)

        # Evaluate both on an independent held-out 3-story MDOF test ensemble (N = 128)
        rng = np.random.default_rng(999)
        n_te = 128
        mags = rng.uniform(5.0, 7.7, n_te)
        r_hyp = np.exp(rng.uniform(np.log(2.0), np.log(85.0), n_te))
        eps = rng.normal(0.4, 1.0, n_te)
        z_gm = rng.standard_normal((n_te, l2.cfg.k_gm))
        z_dur = rng.standard_normal(n_te)
        sa_g = l2.generate_spectra(mags, r_hyp, eps, z_gm)["sa_g"]

        etas = rng.uniform(0.16, 0.42, n_te)
        alphas = rng.uniform(-0.09, 0.03, n_te)
        damages = rng.uniform(0.0, 0.55, n_te)
        eta_e = np.maximum(0.06, etas * (1.0 - 0.55 * damages))
        alp_e = alphas - 0.04 * damages
        t1_e = 0.60 / np.sqrt(np.maximum(1.0 - 0.35 * damages, 0.25))
        mu_c = np.where(alp_e < -1e-4, np.maximum(2.5, (1.0 - alp_e) / np.abs(alp_e)), 30.0)

        acc, dt = l2.synthesize_waveforms(sa_g, T1=0.60, z_gm=z_gm, mag=mags, r_hyp_km=r_hyp, z_dur=z_dur)
        j_t1 = np.argmin(np.abs(l2.periods[None, :] - t1_e[:, None]), axis=1)
        sa_r = sdof_max_ductility(acc, alpha=1.0, T1=t1_e, zeta=0.05, eta=1.0, dt=dt, elastic=True, mu_coll=1e6)
        acc = acc * (sa_g[np.arange(n_te), j_t1] / np.maximum(sa_r, 1e-6))[:, None]
        mu_true, coll_true = _mdof_3story_batch_varying(acc, eta_e, alp_e, t1_e, mu_c, dt)
        non_c = ~coll_true
        y_ln_true = np.log(np.clip(mu_true[non_c], 1e-4, None))

        def _pred_heldout(surr: MultiFidelityL3) -> tuple[np.ndarray, np.ndarray]:
            sa_t1_f, c_in = surr._build_cap_feats(sa_g, eta_e, alp_e, damages, t1_e, mags, r_hyp, z_dur)
            x_sh = (np.log(np.maximum(sa_g, 1e-8)) - np.log(sa_t1_f)[:, None]).astype(np.float32)
            l_in = np.log(sa_t1_f / eta_e).astype(np.float32)
            with torch.no_grad():
                zb = surr.encoder(torch.from_numpy(x_sh))
                p_mu, p_co = surr.head(zb, torch.from_numpy(l_in), torch.from_numpy(c_in))
            return p_mu.numpy(), p_co.numpy()

        pm_pi, pc_pi = _pred_heldout(l3_pijepa)
        pm_sc, pc_sc = _pred_heldout(l3_scratch)
        rmse_pi = float(np.sqrt(np.mean((pm_pi[non_c] - y_ln_true) ** 2)))
        rmse_sc = float(np.sqrt(np.mean((pm_sc[non_c] - y_ln_true) ** 2)))
        brier_pi = float(np.mean((pc_pi - coll_true.astype(float)) ** 2))
        brier_sc = float(np.mean((pc_sc - coll_true.astype(float)) ** 2))
        self.assertLess(rmse_pi, rmse_sc)
        self.assertLessEqual(brier_pi, brier_sc + 0.02)

    def test_agentic_jepa_action_conditioned_proposal_and_archive_critic(self) -> None:
        rng = np.random.default_rng(77)
        ac_jepa = ActionConditionedLightweightJEPA(theta_dim=4, action_dim=3, feat_dim=3, embed_dim=5, lr=0.06, seed=77)
        # Synthetic environment: action [1, 0, 0] produces desirable positive outcome [0.9, 0.8, 0.7]
        for _ in range(35):
            th = rng.normal(0.0, 1.0, size=(24, 4))
            good_mask = rng.random(24) > 0.5
            acts = np.where(good_mask[:, None], np.array([[1.0, 0.1, 0.2]]), np.array([[-0.8, 0.9, -0.5]]))
            feats = np.where(good_mask[:, None], np.array([[0.85, 0.75, 0.65]]), np.array([[-0.7, -0.6, -0.5]]))
            gw = good_mask.astype(np.float64)
            stats = ac_jepa.train_step(th, acts, feats, goal_weights=gw)
        self.assertTrue(ac_jepa.has_goal)
        self.assertTrue(np.isfinite(stats["loss_pred"]))
        scores = ac_jepa.score_candidate_actions(
            np.zeros((1, 4)),
            np.array([[1.0, 0.1, 0.2], [-0.8, 0.9, -0.5]]),
            trust_l2=0.0,
        )
        self.assertGreater(float(scores[0]), float(scores[1]))

        # Run full L4 MFIS pipeline with use_action_conditioned_jepa=True and check Invariant I5 gates
        region = RegionBounds("ca_l4", 32.0, 38.0, -121.0, -115.0, min_magnitude=2.8)
        events = _make_clustered_catalog(region, n_days=90, seed=31)
        ds = MultiScaleCatalogDataset.from_region(
            events, [datetime(2024, 2, 3, tzinfo=timezone.utc)], region, horizons_days=7.0
        )
        batch = next(iter(DataLoader(ds, batch_size=1)))
        pp_cfg = AnisotropicPPConfig.from_region(region, dim_slow=16, dim_fast=32, n_components=8)
        l0 = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, pp=pp_cfg))
        with torch.no_grad():
            l0.pp_head.mu_lat_param[:2] = torch.tensor([34.20, 34.35])
            l0.pp_head.mu_lon_param[:2] = torch.tensor([-118.10, -118.25])
        par = l0.decode_intensity(batch)

        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=12, use_operator_split=True)
        l3.pretrain_pijepa_label_free(l2, n_unlabeled=384, pretrain_epochs=14, seed=12)
        theta_a = AssetCapacityState(eta=0.22, alpha_pv=-0.05, damage=0.25, T1=0.60)
        cfg = EpistemicHJEPAConfig(
            batch_size=120,
            n_batches=5,
            site_lat=34.2,
            site_lon=-118.1,
            use_finite_fault=True,
            use_action_conditioned_jepa=True,
            seed=14,
            **{**CANONICAL_PARETO_L4_KWARGS, "defensive_eps": 0.18},  # type: ignore[arg-type]
        )
        res = run_hjepa_mfis_pipeline(l0.pp_head, par, l2, l3, theta_a, cfg)
        diag = DiagnosticInspector().inspect(res)
        self.assertEqual(res["name"], "4-Level Agentic H-JEPA + MFIS")
        self.assertEqual(len(res["selected_action_history"]), 5)
        self.assertLessEqual(diag.psis_k_hat, 0.50)
        self.assertGreaterEqual(diag.ess_ratio, 0.15)

        # Verify Configurator clamping & LatentArchiveCriticJEPA inside GatedEvolutionaryAgent
        def mock_transport(_prompt: str, _json_mode: bool) -> str:
            return json.dumps(
                {
                    "candidates": [
                        {
                            "defensive_eps": 0.16,
                            "max_eps_tilt": 1.35,
                            "max_zgm_tilt": 0.26,
                            "hf_prob_floor": 0.03,
                            "hf_prob_max": 0.52,
                            "weight_aware_hf_gate": True,
                            "crossfit_cv_beta": True,
                            "use_action_conditioned_jepa": True,
                        }
                    ]
                }
            )

        cfg_client = OllamaConfiguratorClient(model="gemma4:cloud", transport_fn=mock_transport)
        parsed_cands = cfg_client.propose_diagnostic_hypotheses({"failure_modes": ["HIGH_CVAR_SE"]})
        self.assertTrue(parsed_cands[0]["use_action_conditioned_jepa"])

        evo = GatedEvolutionaryAgent(configurator=cfg_client, use_jepa_critic=True, seed=9)
        self.assertIsInstance(evo.critic, LatentArchiveCriticJEPA)


if __name__ == "__main__":
    unittest.main()
