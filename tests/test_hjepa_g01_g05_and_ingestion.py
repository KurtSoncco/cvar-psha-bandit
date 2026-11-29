"""Lightweight CI unit tests for L0/L1 frontier closures & global/site extensions."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from cvar_psha.envs.asset_pomdp import LognormalFragilitySpec, ParticleBeliefState, PortfolioSiteSpec, SeismicAssetPOMDP
from cvar_psha.eq_jepa.catalog import (
    CatalogQuery,
    EarthquakeEvent,
    JAPAN_REGION,
    RegionBounds,
    USGSComCatStreamer,
)
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3, mdof_3story_response
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    AnisotropicPointProcessHead,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    csep_clustered_etas_s_quantiles,
    csep_iid_s_quantiles,
)
from cvar_psha.methods.hjepa_mpc import (
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
    compound_poisson_window_cvar,
)


class _MockFDSNClient:
    """Deterministic in-memory FDSN client for testing USGSComCatStreamer."""

    def __init__(self, events: list[EarthquakeEvent]):
        self._events = events
        self.queries: list[CatalogQuery] = []

    def fetch(self, query: CatalogQuery) -> list[EarthquakeEvent]:
        self.queries.append(query)
        return [
            e
            for e in self._events
            if query.start_time <= e.time <= query.end_time
            and query.min_latitude <= e.latitude <= query.max_latitude
            and query.min_longitude <= e.longitude <= query.max_longitude
            and e.magnitude >= query.min_magnitude
        ]


def _make_synthetic_events(
    region: RegionBounds,
    n_days: int = 120,
    seed: int = 42,
) -> list[EarthquakeEvent]:
    rng = np.random.default_rng(seed)
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    events: list[EarthquakeEvent] = []
    eid = 0
    for d in range(n_days):
        # Alternate quiet days and localized swarm days to induce overdispersion
        is_swarm = (d % 15) in (3, 4)
        n_ev = int(rng.poisson(14.0 if is_swarm else 1.5))
        c_lat = 0.5 * (region.min_latitude + region.max_latitude) + (0.4 if is_swarm else rng.uniform(-1.5, 1.5))
        c_lon = 0.5 * (region.min_longitude + region.max_longitude) + (0.4 if is_swarm else rng.uniform(-1.5, 1.5))
        for _ in range(n_ev):
            eid += 1
            dt_h = float(rng.uniform(0.0, 23.9))
            events.append(
                EarthquakeEvent(
                    time=t0 + timedelta(days=d, hours=dt_h),
                    latitude=float(np.clip(c_lat + rng.normal(0.0, 0.08 if is_swarm else 0.6), region.min_latitude + 0.1, region.max_latitude - 0.1)),
                    longitude=float(np.clip(c_lon + rng.normal(0.0, 0.08 if is_swarm else 0.6), region.min_longitude + 0.1, region.max_longitude - 0.1)),
                    depth_km=float(rng.uniform(2.0, 20.0)),
                    magnitude=float(region.min_magnitude + rng.exponential(0.45)),
                    event_id=f"syn_{eid}",
                )
            )
    events.sort(key=lambda e: e.time)
    return events


class TestHJEPAFrontiersAndIngestion(unittest.TestCase):
    def test_nb_count_log_janossy_poisson_limit(self) -> None:
        counts = torch.tensor([0.0, 2.0, 12.0, 45.0], dtype=torch.float64)
        mu = torch.tensor([3.5, 3.5, 10.0, 30.0], dtype=torch.float64)
        poisson_janossy = counts * torch.log(mu) - mu
        nb_large_r = AnisotropicPointProcessHead.nb_count_log_janossy(
            counts, mu, torch.full_like(mu, 1e6)
        )
        self.assertTrue(torch.allclose(nb_large_r, poisson_janossy, atol=1e-2, rtol=1e-3))

        # PMF normalization check for small discrete counts
        k_grid = torch.arange(0, 120, dtype=torch.float32)
        mu_s = torch.full_like(k_grid, 5.0)
        r_s = torch.full_like(k_grid, 2.5)
        pmf_sum = AnisotropicPointProcessHead.nb_count_log_pmf(k_grid, mu_s, r_s).exp().sum()
        self.assertAlmostEqual(float(pmf_sum), 1.0, places=4)

    def test_compound_window_cvar_gamma_poisson_limit(self) -> None:
        rng = np.random.default_rng(7)
        losses = rng.uniform(0.0, 1.0, size=200)
        weights = np.ones(200)
        pois = compound_poisson_window_cvar(losses, weights, expected_window_events=1.5, alpha=0.95, r_disp=None)
        nb_hi = compound_poisson_window_cvar(losses, weights, expected_window_events=1.5, alpha=0.95, r_disp=1e6)
        nb_lo = compound_poisson_window_cvar(losses, weights, expected_window_events=1.5, alpha=0.95, r_disp=1.2)
        self.assertAlmostEqual(pois["cvar_alpha"], nb_hi["cvar_alpha"], places=5)
        self.assertLess(nb_lo["cvar_alpha"], pois["cvar_alpha"])

    def test_fit_endogenous_dispersion_oof(self) -> None:
        torch.manual_seed(0)
        np.random.seed(0)
        region = RegionBounds("test_box", 32.0, 38.0, -121.0, -115.0, min_magnitude=2.8)
        events = _make_synthetic_events(region, n_days=140, seed=11)
        t0 = datetime(2024, 1, 15, tzinfo=timezone.utc)
        issue_times = [t0 + timedelta(days=7 * k) for k in range(16)]
        ds = MultiScaleCatalogDataset.from_region(events, issue_times, region, horizons_days=7.0, history_days=14.0, long_months=12)
        cached = [ds[i] for i in range(len(ds))]

        pp_cfg = AnisotropicPPConfig.from_region(region, dim_slow=16, dim_fast=32, n_components=8)
        hj_cfg = TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, heads=2, layers=1, pp=pp_cfg)
        model = TwoScaleHJEPA(hj_cfg)
        stats = model.fit_endogenous_dispersion_oof(cached, list(range(len(cached))), n_folds=2, oof_epochs=2, l2_reg=0.8, seed=0)

        self.assertGreater(stats["train_r_min"], 0.1)
        self.assertLess(stats["train_r_max"], 251.0)
        batch = {k: torch.stack([cached[i][k] for i in range(4)]) for k in cached[0]}
        par = model.decode_intensity(batch)
        ll_nb = model.pp_head.log_likelihood(
            par, batch["future_events"][..., 2], batch["future_events"][..., 1],
            batch["future_events"][..., 3], batch["future_events"][..., 4],
            batch["future_mask"], batch["horizon_days"], use_nb_dispersion=True, future_count=batch["future_count"],
        )
        self.assertTrue(torch.isfinite(ll_nb).all())

    def test_csep_clustered_etas_s_quantiles(self) -> None:
        cfg = AnisotropicPPConfig(n_grid_lat=12, n_grid_lon=12)
        n_cells = cfg.n_grid_lat * cfg.n_grid_lon
        probs = np.full((2, n_cells), 1e-4, dtype=np.float64)
        # Sharp fault prior concentrated on one cell
        probs[:, 6 * 12 + 6] = 0.85
        probs /= probs.sum(axis=1, keepdims=True)
        # Concentrated cross-fault swarm inside that same cell
        lat_c = cfg.min_lat + 6.5 * (cfg.max_lat - cfg.min_lat) / cfg.n_grid_lat
        lon_c = cfg.min_lon + 6.5 * (cfg.max_lon - cfg.min_lon) / cfg.n_grid_lon
        swarm = np.column_stack([np.linspace(0.1, 2.0, 25), np.full(25, lat_c), np.full(25, lon_c), np.full(25, 7.0), np.full(25, 3.2)])

        q_clust = csep_clustered_etas_s_quantiles(probs, [swarm, swarm], cfg, imm_rate_7d=3.0, n_sim=60, seed=5)
        q_iid = csep_iid_s_quantiles(probs, [swarm, swarm], cfg, n_sim=60, seed=5)
        self.assertEqual(q_clust.shape, (2,))
        self.assertTrue(np.all((q_clust >= 0.0) & (q_clust <= 1.0)))
        self.assertTrue(np.all(q_clust >= q_iid - 1e-9))

    def test_global_region_comcat_streamer_and_site_vs30_fragility(self) -> None:
        events_jp = _make_synthetic_events(JAPAN_REGION, n_days=40, seed=99)
        mock_client = _MockFDSNClient(events_jp)
        streamer = USGSComCatStreamer(region=JAPAN_REGION, client=mock_client, lookback_days=60.0)

        t_mid = datetime(2024, 1, 20, tzinfo=timezone.utc)
        n1 = streamer.backfill(datetime(2024, 1, 1, tzinfo=timezone.utc), t_mid, chunk_days=10.0)
        n2 = streamer.poll_once(now_utc=datetime(2024, 2, 10, tzinfo=timezone.utc), overlap_minutes=60.0)
        # Re-polling the same window should deduplicate cleanly
        n3 = streamer.poll_once(now_utc=datetime(2024, 2, 10, tzinfo=timezone.utc), overlap_minutes=60.0)

        self.assertGreater(n1, 0)
        self.assertGreater(n2, 0)
        self.assertEqual(n3, 0)
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td) / "japan_snap.csv"
            streamer.save_snapshot(snap)
            self.assertTrue(snap.exists())

        ds_jp = MultiScaleCatalogDataset.from_region(
            streamer.events, [datetime(2024, 1, 25, tzinfo=timezone.utc)], JAPAN_REGION, horizons_days=7.0, history_days=14.0, long_months=6
        )
        self.assertEqual(len(ds_jp), 1)
        self.assertEqual(ds_jp.mag_min, JAPAN_REGION.min_magnitude)

        # Site-specific Vs30 amplification & lognormal fragility curve
        l2 = LatentL2Generator()
        m_arr = np.array([6.5, 6.5])
        r_arr = np.array([20.0, 20.0])
        eps = np.zeros(2)
        zgm = np.zeros((2, l2.cfg.k_gm))
        sa_rock = l2.generate_spectra(m_arr, r_arr, eps, zgm, vs30=760.0)["sa_g"]
        sa_soft = l2.generate_spectra(m_arr, r_arr, eps, zgm, vs30=260.0)["sa_g"]
        self.assertTrue(np.all(sa_soft > sa_rock))

        frag = LognormalFragilitySpec()
        site = PortfolioSiteSpec("Tokyo_SoftSoil_Bridge", 35.68, 139.76, vs30_mps=260.0, fragility_curve=frag)
        loss_rock = site.fragility_curve.expected_loss(sa_rock, l2.periods)
        loss_soft = site.fragility_curve.expected_loss(sa_soft, l2.periods)
        self.assertTrue(np.all(loss_soft > loss_rock))
        self.assertTrue(np.all((loss_soft >= 0.0) & (loss_soft <= 1.0)))

    def test_full_inelastic_spectra_mdof_edps_and_catastrophic_actions(self) -> None:
        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=3)
        st = AssetCapacityState(eta=0.21, alpha_pv=-0.065, damage=0.30, T1=0.60)
        self.assertEqual(len(st.modal_periods()), 3)

        mags = np.array([6.0, 7.4])
        r_hyp = np.array([25.0, 10.0])
        eps = np.array([0.0, 1.0])
        zgm = np.zeros((2, l2.cfg.k_gm))
        sa_g = l2.generate_spectra(mags, r_hyp, eps, zgm, vs30=240.0)["sa_g"]

        # Full inelastic ductility spectrum across all 40 periods
        spec_inel = l3.inelastic_spectrum(sa_g, st, fidelity=0)
        self.assertEqual(spec_inel["mu_spectrum"].shape, sa_g.shape)
        self.assertTrue(np.all(spec_inel["mu_spectrum"] >= 0.0))

        # Full 3-story MDOF EDPs: story IDR, base shear Vb/W, floor acceleration, residual drift, hysteretic energy
        accel, dt = l2.synthesize_waveforms(sa_g, T1=st.effective_params()[2], z_gm=zgm)
        edp = mdof_3story_response(accel, st, dt)
        self.assertEqual(edp["story_idr"].shape, (2, 3))
        self.assertTrue(np.all(edp["base_shear_ratio"] > 0.0))
        self.assertTrue(np.all(edp["peak_floor_accel_g"] > 0.0))
        self.assertTrue(np.all(edp["hysteretic_energy_ratio"] >= 0.0))
        self.assertGreater(float(edp["max_idr"][1]), float(edp["max_idr"][0]))

        # Multi-period fragility curve & full-spectrum POMDP step_physical
        frag_mp = LognormalFragilitySpec(period_weights=((0.60, 0.55), (0.22, 0.25), (0.04, 0.20)))
        loss_mp = frag_mp.expected_loss(sa_g, l2.periods)
        self.assertGreater(float(loss_mp[1]), float(loss_mp[0]))

        env = SeismicAssetPOMDP(true_initial_state=st, belief_seed=1, env_seed=2)
        step_out = env.step_physical(
            0, dt_days=30.0, realized_max_sa_g=0.2, realized_loss=0.35,
            realized_sa_spectrum=sa_g[1], periods=l2.periods,
            realized_edps={"max_idr": float(edp["max_idr"][1]), "hysteretic_energy_ratio": float(edp["hysteretic_energy_ratio"][1])},
        )
        self.assertGreater(step_out["true_damage"], st.damage)

        # Catastrophic M7.5 soft-soil action comparison
        cat_cache = HazardScenarioCache.from_catastrophic_rupture(l2, n_draws=120, seed=11)
        mpc = TwoTimescaleHJEPAMPC(l2, l3)
        belief = ParticleBeliefState(n_particles=24, eta_init=0.21, alpha_pv_init=-0.065, damage_mean=0.34, damage_std=0.20, seed=5)
        comp = mpc.compare_all_actions(belief, cat_cache, cvar_cap=0.08)
        self.assertLess(comp["seismic_retrofit"]["cvar_alpha"], comp["noop"]["cvar_alpha"])
        self.assertLess(comp["temporary_closure"]["cvar_alpha"], comp["noop"]["cvar_alpha"])

    def test_etas_baseline_and_neural_l2_duration(self):
        from cvar_psha.eq_jepa.etas_baseline import SpatiotemporalETASBaseline
        from cvar_psha.eq_jepa.l2_generator import NeuralL2Generator

        nl2 = NeuralL2Generator(calib_steps=0, seed=7)
        rng = np.random.default_rng(7)
        z = rng.standard_normal((4, nl2.cfg.k_gm))
        spec = nl2.generate_spectra(np.array([5.2, 5.2, 7.1, 7.1]), np.array([15.0, 15.0, 15.0, 15.0]), np.zeros(4), z)
        acc, dt = nl2.synthesize_waveforms(
            spec["sa_g"], T1=0.60, z_gm=z, mag=np.array([5.2, 5.2, 7.1, 7.1]), r_hyp_km=np.array([15.0, 15.0, 15.0, 15.0]),
            z_dur=np.array([-1.0, 0.0, 0.0, 1.5]),
        )
        self.assertEqual(acc.shape[0], 4)
        self.assertGreater(acc.shape[1], int(round(14.0 / dt)))
        # Verify z_dur > 0 increases realized D_{5-95} relative to z_dur = 0 for M7.1
        ia_c = np.cumsum(acc[2:] ** 2, axis=1)
        fr = ia_c / np.maximum(ia_c[:, -1:], 1e-12)
        d0 = (np.searchsorted(fr[0], 0.95) - np.searchsorted(fr[0], 0.05)) * dt
        d1 = (np.searchsorted(fr[1], 0.95) - np.searchsorted(fr[1], 0.05)) * dt
        self.assertGreater(d1, d0)

        # Verify SpatiotemporalETASBaseline fits and predicts finite rates/probabilities
        etas = SpatiotemporalETASBaseline(AnisotropicPPConfig())
        evs = _make_synthetic_events(RegionBounds(
            name="CA", min_latitude=32.0, max_latitude=42.0, min_longitude=-125.0, max_longitude=-114.0
        ))
        ds = MultiScaleCatalogDataset(evs, [evs[0].time + timedelta(days=40), evs[0].time + timedelta(days=70)], horizons_days=7.0)
        items = [ds[0], ds[1]]
        etas.fit(items, [0])
        ll, mu, probs = etas.log_likelihood_item(items[1])
        self.assertTrue(math.isfinite(ll) and mu > 0.0)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)

    def test_l4_hjepa_mfis_with_zdur_girsanov(self):
        from cvar_psha.eq_jepa.l2_generator import NeuralL2Generator
        from cvar_psha.methods.hjepa_pipeline_is import EpistemicHJEPAConfig, run_hjepa_mfis_pipeline

        nl2 = NeuralL2Generator(calib_steps=0, seed=11)
        l3 = MultiFidelityL3(nl2.periods, seed=11)
        pp_cfg = AnisotropicPPConfig(dim_slow=16, dim_fast=32, n_components=4)
        model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, pp=pp_cfg))
        evs = _make_synthetic_events(RegionBounds(
            name="CA", min_latitude=32.0, max_latitude=42.0, min_longitude=-125.0, max_longitude=-114.0
        ))
        ds = MultiScaleCatalogDataset(evs, [evs[0].time + timedelta(days=40)], horizons_days=7.0)
        batch = {k: v.unsqueeze(0) for k, v in ds[0].items()}
        with torch.no_grad():
            par = model.decode_intensity(batch)
        asset = AssetCapacityState(eta=0.22, alpha_pv=-0.06, damage=0.25, T1=0.60)
        res = run_hjepa_mfis_pipeline(
            model.pp_head, par, nl2, l3, asset, EpistemicHJEPAConfig(batch_size=32, n_batches=2, seed=11)
        )
        self.assertTrue(math.isfinite(res["report"].cvar_alpha))
        self.assertTrue(math.isfinite(res["mean_zdur_tilt"]))
        self.assertLess(res["report"].psis_k_hat, 0.5)


if __name__ == "__main__":
    unittest.main()
