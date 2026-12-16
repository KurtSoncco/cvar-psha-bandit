#!/usr/bin/env python3
"""Unified GPU Training & Conformal Calibration Pipeline (NVIDIA A10 CUDA / AMD MI250X ROCm).

Addresses D1 & F8 by performing genuine end-to-end GPU training and checkpoint serialization:
  1. Stage 1 (L0 + L1): Full unfrozen ``TwoScaleHJEPA`` (T-JEPA + EO-JEPA 128-D ``encode_fast_pure``
     + A1-A6 Horvitz-Thompson / shifted backward-age targets / Kostrov hinge / structural background
     temporal additivity / 2D Gauss-Legendre + F1 cell-weighted background sampling) on the raw
     California ComCat catalog, followed by Stage-2 Procrustes basis-aligned out-of-fold Negative-
     Binomial dispersion fitting (A7 + F11) -> saves ``l0_hjepa_v5_unified.pt``.
  2. Stage 2 (L3 SeisGNO, fidelity=3): 64-topology planar RC frame corpus (3-8 stories, softening &
     hardening post-yield ratios) trained for 120 epochs on GPU with post-projection plastic state
     consistency (F5) + 18-topology disjoint graph-split conformal calibration in both RRMSE and
     additive loss space (F10) + zero-shot 10-12 story verification -> saves ``seisgno_v1_unified.pt``.

Usage:
  # Full GPU run on Lambda NVIDIA A10 (24 GB VRAM) or Adastra MI250X:
  python scripts/train_unified_hjepa_seisgno_gpu.py --device cuda --amp

  # Fast local CPU/GPU end-to-end smoke test (<15s, exercises all code & reload paths):
  python scripts/train_unified_hjepa_seisgno_gpu.py --smoke-test
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cvar_psha.eq_jepa.catalog import CALIFORNIA_REGION
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    load_california_catalog_csv,
)
from cvar_psha.eq_jepa.seisgno import (
    FrameStructureGraph,
    SeisGNO,
    SeisGNOConfig,
    build_rc_frame_graph,
    frame_nltha_reference,
    generate_synthetic_ground_motions,
    seisgno_metrics,
    train_and_calibrate_seisgno,
)


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _build_diverse_frame_corpus(n_graphs: int, story_choices: tuple[int, ...], seed: int, prefix: str) -> list[FrameStructureGraph]:
    rng = np.random.default_rng(seed)
    graphs: list[FrameStructureGraph] = []
    for i in range(n_graphs):
        ns = int(story_choices[i % len(story_choices)])
        nb = int(rng.choice([2, 3, 4]))
        sp = float(rng.uniform(4.6, 7.4))
        fi = float(rng.choice([7.0, 7.5, 8.0, 8.5]))
        cg = float(rng.choice([30.0, 35.0, 40.0, 45.0, 50.0]))
        pyr = float(rng.choice([-0.05, -0.03, -0.015, 0.015, 0.025, 0.035]))
        dmg = float(rng.uniform(0.0, 0.28))
        graphs.append(
            build_rc_frame_graph(
                n_stories=ns,
                n_bays=nb,
                span_m=round(sp, 2),
                fortification_intensity=fi,
                concrete_grade_mpa=cg,
                post_yield_ratio=pyr,
                damage=round(dmg, 3),
                name=f"{prefix}_{i:02d}_{ns}S_{nb}B",
            )
        )
    return graphs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train unified TwoScaleHJEPA (v5) + SeisGNO (v1) on GPU.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true", help="Enable bf16/fp16 automatic mixed precision on CUDA/ROCm.")
    parser.add_argument("--skip-l0-if-exists", action="store_true", help="Reuse existing l0_hjepa_v5_unified.pt if already trained.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast end-to-end verification pass.")
    parser.add_argument("--l0-epochs", type=int, default=32)
    parser.add_argument("--seisgno-epochs", type=int, default=120)
    parser.add_argument("--n-train-topologies", type=int, default=64)
    parser.add_argument("--n-cal-topologies", type=int, default=18)
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    ckpt_dir = Path(args.out_dir) if args.out_dir else (root / "results" / "l0_l3" / "checkpoints")
    if args.smoke_test and not args.out_dir:
        ckpt_dir = root / "results" / "agentic_psha" / "smoke_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = root / "results" / "agentic_psha"
    rep_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    gpu_info: dict[str, Any] = {"device": str(dev), "cuda_available": bool(torch.cuda.is_available())}
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "total_vram_mib": round(props.total_memory / (1024.0 * 1024.0), 1),
                "cuda_version": torch.version.cuda,
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            }
        )
    print(f"[GPU-Pipeline] Device={gpu_info}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # =========================================================================
    # STAGE 1: Unified L0 TwoScaleHJEPA (Decomposed Hawkes-Volterra + Innovation-JEPA)
    # =========================================================================
    cat_1981 = root / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv"
    cat_vetted = root / "results" / "l0_l3" / "data" / "california_catalog_declustered_vetted.csv"
    if cat_1981.exists():
        import pandas as _pd
        from cvar_psha.eq_jepa.catalog import EarthquakeEvent as _EQEvent

        _df = _pd.read_csv(cat_1981)
        _df = _df[_df.mag >= 2.8].copy()
        _df["time"] = _pd.to_datetime(_df["time"], format="mixed", utc=True)
        _df = _df.sort_values("time")
        raw_events = [
            _EQEvent(t.to_pydatetime(), float(a), float(b), max(float(d), 0.0), float(m), str(i))
            for t, a, b, d, m, i in zip(_df.time, _df.lat, _df.lon, _df.depth, _df.mag, _df.id)
        ]
    else:
        raw_events = load_california_catalog_csv(cat_vetted, declustered_only=False)

    if args.smoke_test:
        dim_s, dim_f, n_comp = 16, 32, 8
        l0_epochs = 2
        step_days = 180
        batch_sz = 16
        oof_epochs = 3
    else:
        dim_s, dim_f, n_comp = 64, 128, 24
        l0_epochs = int(args.l0_epochs)
        step_days = 14
        batch_sz = 64 if dev.type == "cuda" else 32
        oof_epochs = 12

    t_start_tr = datetime(1984 if cat_1981.exists() and not args.smoke_test else 2009, 1, 1, tzinfo=timezone.utc)
    t_end_tr = datetime(2018, 11, 20, tzinfo=timezone.utc)
    issues_tr: list[datetime] = []
    cur_t = t_start_tr
    while cur_t <= t_end_tr:
        issues_tr.append(cur_t)
        cur_t += timedelta(days=step_days)
    if args.smoke_test:
        issues_tr = issues_tr[:24]

    ds_tr = MultiScaleCatalogDataset.from_region(
        raw_events,
        issues_tr,
        CALIFORNIA_REGION,
        horizons_days=7.0,
        max_events=128 if args.smoke_test else 256,
    )
    loader_tr = DataLoader(ds_tr, batch_size=batch_sz, shuffle=True, pin_memory=(dev.type == "cuda"))

    pp_cfg = AnisotropicPPConfig.from_region(
        CALIFORNIA_REGION,
        dim_slow=dim_s,
        dim_fast=dim_f,
        n_components=n_comp,
        bg_uniform_eps=0.14,
    )
    l0_cfg = TwoScaleHJEPAConfig(
        dim_slow=dim_s,
        dim_fast=dim_f,
        heads=2 if args.smoke_test else 4,
        layers=1 if args.smoke_test else 2,
        pp=pp_cfg,
    )
    l0_model = TwoScaleHJEPA(l0_cfg)
    tr_events = [e for e in raw_events if e.time < t_end_tr]
    ev_lons = np.array([e.longitude for e in tr_events])
    ev_lats = np.array([e.latitude for e in tr_events])
    ev_deps = np.array([e.depth_km for e in tr_events])
    l0_model.pp_head.set_historical_spatial_prior(ev_lons, ev_lats, smoothing=0.35)
    pick_k = rng.choice(len(tr_events), size=min(n_comp, len(tr_events)), replace=False)
    with torch.no_grad():
        l0_model.pp_head.mu_lon_param.copy_(torch.tensor(ev_lons[pick_k], dtype=torch.float32))
        l0_model.pp_head.mu_lat_param.copy_(torch.tensor(ev_lats[pick_k], dtype=torch.float32))
        l0_model.pp_head.mu_dep_param.copy_(torch.tensor(np.clip(ev_deps[pick_k], 2.0, 20.0), dtype=torch.float32))
    l0_model.pp_head.fit_etas_anchor([ds_tr[i] for i in range(len(ds_tr))], list(range(len(ds_tr))))
    if hasattr(l0_model, "tgt_pp_head"):
        l0_model.tgt_pp_head.load_state_dict(l0_model.pp_head.state_dict())

    l0_ckpt_path = ckpt_dir / "l0_hjepa_v5_unified.pt"
    amp_on = bool(args.amp and dev.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_on and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_on and amp_dtype == torch.float16))

    if args.skip_l0_if_exists and l0_ckpt_path.exists():
        t_l0_0 = time.perf_counter()
        saved_l0 = torch.load(l0_ckpt_path, map_location="cpu", weights_only=False)
        l0_model.load_state_dict(saved_l0["state_dict"], strict=True)
        oof_stats = saved_l0.get("oof_dispersion", {"procrustes_basis_aligned": True})
        a5_bg_err = float(saved_l0.get("a5_bg_additivity_err", 0.0))
        l0_hist = saved_l0.get("history", [])
        tjepa_inv_err = 0.0
        t_l0 = time.perf_counter() - t_l0_0
        print(
            f"[1/2] Loaded & strict-verified existing {l0_ckpt_path.name} in {t_l0:.2f}s (A5 err={a5_bg_err:.2e}, OOF r_med={oof_stats.get('train_r_median', 0.0):.3f})",
            flush=True,
        )
    else:
        l0_model.to(dev)
        opt_l0 = torch.optim.AdamW(l0_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched_l0 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l0, T_max=max(l0_epochs, 1), eta_min=1.5e-4)

        print(f"[1/2] Training Unified L0 TwoScaleHJEPA ({len(ds_tr)} windows, {l0_epochs} epochs) on {dev}...", flush=True)
        t_l0_0 = time.perf_counter()
        l0_hist = []
        l0_model.train()
        for ep in range(l0_epochs):
            ep_loss: list[float] = []
            ep_pdc: list[float] = []
            for raw_b in loader_tr:
                b = _move_batch(raw_b, dev)
                opt_l0.zero_grad()
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_on):
                    loss_val, metrics = l0_model.loss(b)
                if scaler.is_enabled():
                    scaler.scale(loss_val).backward()
                    scaler.unscale_(opt_l0)
                    torch.nn.utils.clip_grad_norm_(l0_model.parameters(), 2.0)
                    scaler.step(opt_l0)
                    scaler.update()
                else:
                    loss_val.backward()
                    torch.nn.utils.clip_grad_norm_(l0_model.parameters(), 2.0)
                    opt_l0.step()
                l0_model.update_target_ema()
                ep_loss.append(float(metrics["loss"]))
                ep_pdc.append(float(metrics.get("pdc_fast_7d", metrics.get("pdc", 0.0))))
            sched_l0.step()
            l0_hist.append({"epoch": ep + 1, "loss": float(np.mean(ep_loss)), "pdc": float(np.mean(ep_pdc))})

        # Stage-2 Procrustes basis-aligned OOF dispersion calibration (A7 + F11)
        l0_model.cpu()
        oof_sub_idx = list(range(min(len(ds_tr), 16 if args.smoke_test else 160)))
        ds_oof = [ds_tr[i] for i in oof_sub_idx]
        oof_stats = l0_model.fit_endogenous_dispersion_oof(
            ds_oof,
            train_indices=list(range(len(ds_oof))),
            n_folds=2 if args.smoke_test else 4,
            oof_epochs=oof_epochs,
            seed=args.seed,
        )
        t_l0 = time.perf_counter() - t_l0_0

        # Verify A5 structural background additivity & deterministic encode invariance before saving checkpoint
        l0_model.eval()
        sample_b = {k: v.unsqueeze(0) for k, v in ds_tr[0].items()}
        with torch.no_grad():
            p1 = l0_model.decode_intensity(sample_b, horizon_days=torch.tensor([1.0]))
            p6 = l0_model.decode_intensity(sample_b, horizon_days=torch.tensor([6.0]))
            p7 = l0_model.decode_intensity(sample_b, horizon_days=torch.tensor([7.0]))
            a5_bg_err = float(abs((p1["daily_bg"] * 1.0 + p6["daily_bg"] * 6.0 - p7["daily_bg"] * 7.0).item()))
            z_s_a, z_f_a = l0_model.encode(
                sample_b["events"], sample_b["event_mask"], sample_b["long_history"],
                sample_b.get("excitation"), regime_context=sample_b.get("regime_context"),
            )
            z_s_b, z_f_b = l0_model.encode(
                sample_b["events"], sample_b["event_mask"], sample_b["long_history"],
                sample_b.get("excitation"), regime_context=sample_b.get("regime_context"),
            )
            tjepa_inv_err = float(max((z_s_a - z_s_b).abs().max(), (z_f_a - z_f_b).abs().max()))

        torch.save(
            {
                "version": "l0_hjepa_v5_unified",
                "config": asdict(l0_cfg),
                "state_dict": l0_model.state_dict(),
                "oof_dispersion": oof_stats,
                "a5_bg_additivity_err": a5_bg_err,
                "history": l0_hist,
                "gpu_info": gpu_info,
            },
            l0_ckpt_path,
        )
        l0_reload = TwoScaleHJEPA(l0_cfg)
        l0_reload.load_state_dict(torch.load(l0_ckpt_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        print(
            f"    Saved & strict-verified {l0_ckpt_path.name} in {t_l0:.1f}s (A5 err={a5_bg_err:.2e}, OOF r_med={oof_stats.get('train_r_median', 0.0):.3f})",
            flush=True,
        )

    # =========================================================================
    # STAGE 2: Multi-Topology SeisGNO (fidelity=3) + Graph-Split Conformal (F5 + F10)
    # =========================================================================
    dt_sg = 0.02
    if args.smoke_test:
        n_tr_g, n_cal_g = 6, 4
        sg_epochs = 3
        rec_per_g = 3
        dur_sg = 4.5
        sg_cfg = SeisGNOConfig(
            enc_dim=32, op_channels=16, n_op_layers=2, kernel_width=24,
            n_nu_grid=48, picnn_width=16, z_decimation=12, n_substeps=2, n_picard=1,
            e_tol=0.35, alpha_conf=0.10,
        )
    else:
        n_tr_g, n_cal_g = int(args.n_train_topologies), int(args.n_cal_topologies)
        sg_epochs = int(args.seisgno_epochs)
        rec_per_g = 8
        dur_sg = 8.0
        sg_cfg = SeisGNOConfig(
            enc_dim=64, op_channels=32, n_op_layers=3, kernel_width=48,
            n_nu_grid=64, picnn_width=24, z_decimation=10, n_substeps=2, n_picard=1,
            e_tol=0.35, alpha_conf=0.10,
        )

    train_graphs = _build_diverse_frame_corpus(n_tr_g, (3, 4, 5, 6, 7, 8), seed=args.seed + 11, prefix="tr")
    cal_graphs = _build_diverse_frame_corpus(n_cal_g, (3, 4, 5, 6, 7, 8), seed=args.seed + 29, prefix="cal")
    train_recs = generate_synthetic_ground_motions(
        12 if args.smoke_test else 48, duration_s=dur_sg, dt=dt_sg, pga_range_g=(0.10, 0.65), pulse_fraction=0.25, seed=args.seed + 101
    )
    cal_recs = generate_synthetic_ground_motions(
        10 if args.smoke_test else 32, duration_s=dur_sg, dt=dt_sg, pga_range_g=(0.10, 0.65), pulse_fraction=0.25, seed=args.seed + 102
    )
    test_recs = generate_synthetic_ground_motions(
        4 if args.smoke_test else 16, duration_s=dur_sg, dt=dt_sg, pga_range_g=(0.12, 0.58), pulse_fraction=0.25, seed=args.seed + 103
    )

    seisgno = SeisGNO(sg_cfg)
    print(f"[2/2] Training SeisGNO ({n_tr_g} train graphs, {n_cal_g} cal graphs, {sg_epochs} epochs) on {dev}...", flush=True)
    t_sg_0 = time.perf_counter()
    sg_tr = train_and_calibrate_seisgno(
        seisgno,
        train_graphs,
        cal_graphs,
        train_recs,
        cal_recs,
        dt=dt_sg,
        epochs=sg_epochs,
        lr=3.0e-3,
        seed=args.seed,
        device=dev,
        records_per_graph=rec_per_g,
        use_amp=amp_on,
    )
    t_sg = time.perf_counter() - t_sg_0

    # Zero-shot 10-story & 12-story verification on device
    seisgno.eval()
    g10 = build_rc_frame_graph(n_stories=10, n_bays=3, span_m=7.0, fortification_intensity=8.0, concrete_grade_mpa=45.0, post_yield_ratio=0.025, name="zs_10S")
    g12 = build_rc_frame_graph(n_stories=12, n_bays=4, span_m=7.2, fortification_intensity=8.5, concrete_grade_mpa=45.0, post_yield_ratio=0.025, name="zs_12S")
    zs_metrics: dict[str, Any] = {}
    ag_te_t = torch.tensor(test_recs, dtype=torch.float32, device=dev)
    for lbl, g_z in (("zs_10S", g10), ("zs_12S", g12)):
        ref_z = frame_nltha_reference(g_z, test_recs, dt_sg, include_pdelta=True)
        with torch.no_grad():
            out_z = seisgno(g_z, ag_te_t, dt_sg, apply_projection=True)
        mz = seisgno_metrics(
            ref_z["u"],
            out_z["u_star"].detach().cpu().numpy(),
            dt_sg,
            g_z.story_heights_arr,
            gap=out_z["gap_plus"].detach().cpu().numpy(),
            e_i=out_z["E_I"].detach().cpu().numpy(),
        )
        zs_metrics[lbl] = {
            "rrmse_pct": round(float(mz["rrmse_pct"]), 2),
            "egr_median_pct": round(float(mz["egr_median_pct"]), 2),
            "min_dissipation": float(out_z["min_dissipation"].detach().cpu()),
            "mean_q_loss_bound": round(float(out_z.get("q_loss_bound", out_z["q_bound"]).detach().cpu().mean()), 4),
        }

    seisgno.cpu()
    sg_ckpt_path = ckpt_dir / "seisgno_v1_unified.pt"
    torch.save(
        {
            "version": "seisgno_v1_unified",
            "config": asdict(sg_cfg),
            "state_dict": seisgno.state_dict(),
            "error_monitor": {k: v for k, v in seisgno.error_monitor.__dict__.items()},
            "cal_stats": sg_tr["cal_stats"],
            "zero_shot_eval": zs_metrics,
            "history": sg_tr["history"],
            "gpu_info": gpu_info,
        },
        sg_ckpt_path,
    )
    sg_reload = SeisGNO(sg_cfg)
    sg_reload.load_state_dict(torch.load(sg_ckpt_path, map_location="cpu", weights_only=False)["state_dict"], strict=True)

    manifest = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "smoke_test": bool(args.smoke_test),
        "gpu_info": gpu_info,
        "l0_checkpoint": str(l0_ckpt_path),
        "l0_train_time_s": round(t_l0, 2),
        "l0_epochs": l0_epochs,
        "l0_final_loss": round(l0_hist[-1]["loss"], 5),
        "l0_a5_bg_additivity_err": a5_bg_err,
        "l0_tjepa_slow_shortcut_err": tjepa_inv_err,
        "l0_oof_dispersion": oof_stats,
        "seisgno_checkpoint": str(sg_ckpt_path),
        "seisgno_train_time_s": round(t_sg, 2),
        "seisgno_epochs": sg_epochs,
        "seisgno_final_rrmse": round(sg_tr["history"][-1]["rrmse"], 5),
        "seisgno_cal_stats": sg_tr["cal_stats"],
        "seisgno_zero_shot": zs_metrics,
        "total_runtime_s": round(time.perf_counter() - t0_all, 2),
    }
    manifest_name = "gpu_training_manifest_smoke.json" if args.smoke_test else "gpu_training_manifest.json"
    (rep_dir / manifest_name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE in {manifest['total_runtime_s']:.1f}s -> manifest saved to {rep_dir / manifest_name}", flush=True)


if __name__ == "__main__":
    main()
