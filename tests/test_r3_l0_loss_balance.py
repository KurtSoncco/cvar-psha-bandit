"""Black-box acceptance & regression tests for M4 (R3): L0 JEPA vs Point-Process Loss Balance."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from cvar_psha.eq_jepa.catalog import EarthquakeEvent, RegionBounds
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
)


def _make_clustered_catalog(region: RegionBounds, n_days: int = 140, seed: int = 11) -> list[EarthquakeEvent]:
    rng = np.random.default_rng(seed)
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    events: list[EarthquakeEvent] = []
    eid = 0
    for d in range(n_days):
        is_swarm = (d % 25) in (5, 6, 7)
        n_ev = int(rng.poisson(14.0 if is_swarm else 1.2))
        c_lat = 34.2 if is_swarm else float(rng.uniform(region.min_latitude + 0.5, region.max_latitude - 0.5))
        c_lon = -118.1 if is_swarm else float(rng.uniform(region.min_longitude + 0.5, region.max_longitude - 0.5))
        for _ in range(n_ev):
            eid += 1
            mag = float(region.min_magnitude + rng.exponential(0.55 if is_swarm else 0.42))
            events.append(
                EarthquakeEvent(
                    time=t0 + timedelta(days=d, hours=float(rng.uniform(0.0, 23.8))),
                    latitude=float(
                        np.clip(
                            c_lat + rng.normal(0.0, 0.08 if is_swarm else 0.5),
                            region.min_latitude + 0.05,
                            region.max_latitude - 0.05,
                        )
                    ),
                    longitude=float(
                        np.clip(
                            c_lon + rng.normal(0.0, 0.08 if is_swarm else 0.5),
                            region.min_longitude + 0.05,
                            region.max_longitude - 0.05,
                        )
                    ),
                    depth_km=float(rng.uniform(3.0, 18.0)),
                    magnitude=min(mag, 7.3),
                    event_id=f"ev_{eid}",
                )
            )
    events.sort(key=lambda e: e.time)
    return events


def _grad_norm(grads: tuple[torch.Tensor | None, ...]) -> float:
    sq = 0.0
    for g in grads:
        if g is not None:
            sq += float(g.detach().pow(2).sum())
    return sq ** 0.5


def _grad_diff_norm(
    grads_a: tuple[torch.Tensor | None, ...],
    grads_b: tuple[torch.Tensor | None, ...],
) -> float:
    sq = 0.0
    for ga, gb in zip(grads_a, grads_b):
        if ga is None and gb is None:
            continue
        ta = torch.zeros_like(gb) if ga is None else ga.detach()
        tb = torch.zeros_like(ga) if gb is None else gb.detach()
        sq += float((ta - tb).pow(2).sum())
    return sq ** 0.5


class TestR3L0LossBalance(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.region = RegionBounds("ca_r3", 32.0, 38.0, -121.0, -115.0, min_magnitude=2.8)
        cls.events = _make_clustered_catalog(cls.region, n_days=140, seed=11)
        t_base = datetime(2024, 2, 10, tzinfo=timezone.utc)
        issues = [t_base + timedelta(days=4 * i) for i in range(12)]
        ds_single = MultiScaleCatalogDataset.from_region(cls.events, issues, cls.region, horizons_days=7.0)
        ds_multi = MultiScaleCatalogDataset.from_region(
            cls.events, issues, cls.region, horizons_days=7.0, multi_horizons_days=(1.0, 7.0, 30.0)
        )
        cls.batch_single = next(iter(DataLoader(ds_single, batch_size=8, shuffle=False)))
        cls.batch_multi = next(iter(DataLoader(ds_multi, batch_size=8, shuffle=False)))

    def test_jepa_gradient_balance_and_fast_fuse_gradient_single_and_multi_horizon(self) -> None:
        """Verify ||grad_enc L_jepa_scaled|| / ||grad_enc L_pp|| >= 0.15 and fast_fuse receives JEPA grad."""
        torch.manual_seed(7)
        pp_cfg = AnisotropicPPConfig.from_region(self.region, dim_slow=16, dim_fast=32, n_components=8)

        for label, batch in (("single", self.batch_single), ("multi", self.batch_multi)):
            # Disable auxiliary regularizers so total == loss_pp + scaled_loss_jepa cleanly
            cfg = TwoScaleHJEPAConfig(
                dim_slow=16,
                dim_fast=32,
                pp=pp_cfg,
                use_tjepa_asymmetric=True,
                sigreg_weight=0.0,
                vicreg_weight=0.0,
                pdc_weight=0.0,
                horizon_consistency_weight=0.0,
                moment_budget_weight=0.0,
            )
            model = TwoScaleHJEPA(cfg)
            model.train()

            shared_enc_params = [
                p
                for mod in (model.slow_enc, model.ev_emb, model.ev_transformer, model.fast_fuse)
                for p in mod.parameters()
                if p.requires_grad
            ]
            fast_fuse_params = [p for p in model.fast_fuse.parameters() if p.requires_grad]

            # Exact PP loss component on the same forward pass
            if label == "single":
                par = model.decode_intensity(batch)
                fut = batch["future_events"]
                ll = model.pp_head.log_likelihood(
                    par,
                    lon=fut[..., 2],
                    lat=fut[..., 1],
                    dep=fut[..., 3],
                    mag=fut[..., 4],
                    mask=batch["future_mask"],
                    horizon_days=batch["horizon_days"],
                    future_count=batch.get("future_count"),
                    ht_scale=batch.get("ht_scale"),
                )
                loss_pp_ref = -ll.mean() / 12.0
                expected_pp_nll = float((-ll.mean()).detach())
            else:
                z_s, z_f = model.encode(
                    batch["events"], batch["event_mask"], batch["long_history"], batch.get("excitation")
                )
                mh = batch["multi_horizons"]
                horizons_1d = mh[0] if mh.ndim == 2 else mh
                n_mh = int(horizons_1d.shape[0])
                loss_pp_sum = z_f.new_zeros(())
                for m_idx in range(n_mh):
                    h_val = float(horizons_1d[m_idx])
                    h_vec = torch.full((z_f.shape[0],), h_val, dtype=z_f.dtype, device=z_f.device)
                    fut_m = batch["multi_future_events"][:, m_idx]
                    mask_m = batch["multi_future_mask"][:, m_idx]
                    cnt_m = batch["multi_future_count"][:, m_idx]
                    ht_m = batch["multi_ht_scale"][:, m_idx] if "multi_ht_scale" in batch else None
                    par_m = model.pp_head(z_s, z_f, h_vec, events=batch["events"], event_mask=batch["event_mask"])
                    ll_m = model.pp_head.log_likelihood(
                        par_m,
                        lon=fut_m[..., 2],
                        lat=fut_m[..., 1],
                        dep=fut_m[..., 3],
                        mag=fut_m[..., 4],
                        mask=mask_m,
                        horizon_days=h_vec,
                        future_count=cnt_m,
                        ht_scale=ht_m,
                    )
                    loss_pp_sum = loss_pp_sum + (-ll_m.mean() / (12.0 * ((max(h_val / 7.0, 0.25)) ** 0.5)))
                loss_pp_ref = loss_pp_sum / n_mh
                expected_pp_nll = float(loss_pp_ref.detach() * 12.0)

            g_pp_enc = torch.autograd.grad(loss_pp_ref, shared_enc_params, retain_graph=True, allow_unused=True)
            g_pp_fuse = torch.autograd.grad(loss_pp_ref, fast_fuse_params, allow_unused=True)

            total, metrics = model.loss(batch)
            self.assertGreater(metrics["jepa_nll"], 0.0)
            self.assertAlmostEqual(metrics["pp_nll"], expected_pp_nll, places=4)

            g_tot_enc = torch.autograd.grad(total, shared_enc_params, retain_graph=True, allow_unused=True)
            g_tot_fuse = torch.autograd.grad(total, fast_fuse_params, allow_unused=True)

            norm_pp = _grad_norm(g_pp_enc)
            norm_jepa_scaled = _grad_diff_norm(g_tot_enc, g_pp_enc)
            ratio = norm_jepa_scaled / max(norm_pp, 1e-12)
            self.assertGreaterEqual(
                ratio,
                0.15,
                msg=f"[{label}] JEPA/PP shared-encoder gradient ratio too small: {ratio:.4f}",
            )

            # fast_fuse (z_fast) must receive non-zero JEPA gradient under use_tjepa_asymmetric=True
            fuse_jepa_grad = _grad_diff_norm(g_tot_fuse, g_pp_fuse)
            self.assertGreater(
                fuse_jepa_grad,
                1e-5,
                msg=f"[{label}] fast_fuse received zero JEPA gradient under use_tjepa_asymmetric=True",
            )

    def test_no_z_slow_leakage_no_grad_safety_and_six_step_loss_decrease(self) -> None:
        """Verify 0.0 z_slow leakage, torch.no_grad() safety, legacy state_dict, and 6-step loss decrease."""
        torch.manual_seed(13)
        pp_cfg = AnisotropicPPConfig.from_region(self.region, dim_slow=16, dim_fast=32, n_components=8)

        # Legacy checkpoint strict load_state_dict compatibility
        legacy = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, pp=pp_cfg, use_tjepa_asymmetric=False))
        legacy_sd = {k: v.clone() for k, v in legacy.state_dict().items()}
        model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=16, dim_fast=32, pp=pp_cfg, use_tjepa_asymmetric=False))
        model.load_state_dict(legacy_sd, strict=True)
        model.enable_tjepa_asymmetric()

        # 1. Zero z_slow leakage on encode_fast_pure(..., target=True)
        with torch.no_grad():
            tgt_a = model.encode_fast_pure(
                self.batch_single["future_events"][:, :32, :],
                self.batch_single["future_mask"][:, :32],
                target=True,
            )
            _, z_fast_a = model.encode(
                self.batch_single["future_events"][:, :32, :],
                self.batch_single["future_mask"][:, :32],
                self.batch_single["future_long_history"],
                target=True,
            )
            _, z_fast_b = model.encode(
                self.batch_single["future_events"][:, :32, :],
                self.batch_single["future_mask"][:, :32],
                self.batch_single["future_long_history"] * 50.0 + 100.0,
                target=True,
            )
            tgt_b = model.encode_fast_pure(
                self.batch_single["future_events"][:, :32, :],
                self.batch_single["future_mask"][:, :32],
                target=True,
            )
        self.assertGreater(float((z_fast_a - z_fast_b).abs().max()), 1e-2)
        self.assertEqual(float((tgt_a - tgt_b).abs().max()), 0.0)

        # 2. torch.no_grad() and eval() safety (must not crash on autograd.grad probe)
        model.eval()
        with torch.no_grad():
            tot_ng_s, met_ng_s = model.loss(self.batch_single)
            tot_ng_m, met_ng_m = model.loss(self.batch_multi)
        self.assertTrue(torch.isfinite(tot_ng_s))
        self.assertTrue(torch.isfinite(tot_ng_m))
        self.assertTrue(np.isfinite(met_ng_s["loss"]))
        self.assertTrue(np.isfinite(met_ng_m["loss"]))

        # 3. Step-0 -> step-6 loss decrease with default balanced config
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        loss_0, m0 = model.loss(self.batch_multi)
        self.assertIn("pp_nll", m0)
        self.assertIn("jepa_nll", m0)
        for _ in range(6):
            loss_t, m_t = model.loss(self.batch_multi)
            opt.zero_grad()
            loss_t.backward()
            opt.step()
            model.update_target_ema()
        self.assertTrue(np.isfinite(m_t["loss"]))
        self.assertLess(m_t["loss"], float(loss_0.detach()))


if __name__ == "__main__":
    unittest.main()
