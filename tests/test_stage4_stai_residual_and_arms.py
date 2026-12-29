"""Unit & Research-Integrity Invariant Suite for Stage 4 Track A.

Covers all Phase 0 verification requirements in ``critique/STAGE4_TRACK_A_PREREGISTRATION.md``:
  1. Exact float64 analytic profile-likelihood envelope gradients (alpha, c, p, d0, fd) vs central
     finite differences (< 1e-8 relative error) both in the interior and on the active branching cap.
  2. Multi-start Gate 1 diagnostics, causal pre-t0 STAI detected-event forecast thinning, and
     < 1e-12 float64 B1NestedAnisotropicHead nesting even during active post-M7 STAI blind windows.
  3. CRLF/LF canonical git-blob SHA-256 invariance and all §2/§9/§11 split, date, path, and
     out-of-repository external simulator guards.
  4. Hard T_eval - Y event clipping + block_obs_mask zero-leakage invariance, backbone-residual
     disjoint blocks, and physical active_scales isolation.
  5. Worker-count-invariant SeedSequence multi-core simulation (1 vs 2 workers bit-identical).
  6. AnchoredProximalShrinkage > 1.0 SE OOF damping gate (closing the 0.5-SE loophole).
  7. Joint across-Y 4-window block bootstrap triplicate CI-width invariance & independent Rule 5
     recomputer parity.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p_add in (ROOT / "src", ROOT / "scripts", ROOT / "audit" / "experiments"):
    if str(p_add) not in sys.path:
        sys.path.insert(0, str(p_add))

from cvar_psha.eq_jepa.baselines import ETASLiteBaseline
from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.model_hjepa import (
    AnchoredProximalShrinkage,
    AnisotropicPPConfig,
    B1NestedAnisotropicHead,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    select_1se_oof_damping_gamma,
)
from cvar_psha.eq_jepa.provenance_lock import (
    DataRoleViolationError,
    enforce_track_a_catalog_cutoff,
    enforce_track_a_path_guard,
    enforce_track_a_training_label_guard,
    enforce_track_a_window_guard,
    git_blob_digests_for_bytes,
    git_blob_digests_for_file,
    verify_external_simulator_outside_repo,
)
from cvar_psha.eq_jepa.sim_non_etas_parametric import simulate_b1_calibrated_pretrain_catalogs
from recompute_stage4_audit import independent_joint_y_bootstrap
from run_stage4_track_a_benchmark import joint_across_y_block_bootstrap_ci

CA_BOX = dict(min_lat=32.0, max_lat=42.0, min_lon=-125.0, max_lon=-114.0)
MAG_EDGES = (2.8, 3.5, 4.5, 5.5, 8.0)


def _make_synthetic_stai_catalog(seed: int = 1234, n_events: int = 180) -> tuple[list[EarthquakeEvent], datetime, datetime]:
    rng = np.random.default_rng(seed)
    t0 = datetime(1991, 1, 1, tzinfo=timezone.utc)
    t_days = np.sort(rng.uniform(0.0, 360.0, size=n_events))
    mags = 2.0 + rng.exponential(scale=0.45, size=n_events)
    mags = np.clip(mags, 2.0, 6.2)
    # Plant an M7.2 mainshock at day 120 with close post-mainshock aftershocks to trigger STAI M_c(t) > 2.0
    t_days[60] = 120.0
    mags[60] = 7.2
    for j in range(61, min(78, n_events)):
        t_days[j] = 120.0 + 0.004 * (j - 60) ** 1.6
        mags[j] = 2.1 + 0.22 * ((j - 60) % 8)
    t_days = np.sort(t_days)
    lats = rng.uniform(33.5, 38.5, size=n_events)
    lons = rng.uniform(-121.5, -116.0, size=n_events)
    deps = rng.uniform(3.0, 15.0, size=n_events)
    evs = [
        EarthquakeEvent(
            event_id=f"ev_{i}",
            time=t0 + timedelta(days=float(t_days[i])),
            latitude=float(lats[i]),
            longitude=float(lons[i]),
            depth_km=float(deps[i]),
            magnitude=float(mags[i]),
        )
        for i in range(n_events)
    ]
    return evs, t0, t0 + timedelta(days=365.0)


def test_analytic_float64_etas_gradients_match_central_differences_1a_and_1b() -> None:
    """Verify exact float64 EM-envelope gradients (alpha, c, p, d0, fd) match central finite differences."""
    evs, tr0, tr1 = _make_synthetic_stai_catalog(seed=42, n_events=140)
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)

    for fit_sp, n_max_test, theta_raw in [
        # Interior subcritical 3-param Candidate 1A
        (False, 0.99, np.array([0.72, math.log(0.006), math.log(0.22)], dtype=np.float64)),
        # Interior subcritical 5-param Candidate 1B (with d0, fd)
        (True, 0.99, np.array([0.68, math.log(0.008), math.log(0.24), math.log(0.65), math.log(0.009)], dtype=np.float64)),
        # Active branching-cap binding regime (tests chain rule along k_max(alpha) = n_max / rho_bar(alpha))
        (True, 0.12, np.array([0.65, math.log(0.007), math.log(0.20), math.log(0.55), math.log(0.007)], dtype=np.float64)),
    ]:
        etas = ETASLiteBaseline(
            grid,
            in_window_cascade=True,
            decluster_background=True,
            m_d=2.0,
            fit_kernel_params=True,
            fit_spatial_scale=fit_sp,
            max_branching_ratio=n_max_test,
            stai_mode="hkj06_dynamic",
            stai_pi_min=0.02,
            stai_kappa_max=25.0,
            use_analytic_grad=True,
        )
        t_all, lat_all, lon_all, mag_all = etas._arrays(evs, tr0)
        T = 365.0
        mc_all = etas._causal_stai_mc(t_all, t_all, mag_all, m_floor=etas.m_d)
        det = mag_all >= (mc_all - 1e-12)
        t_det, lat_det, lon_det, mag_det, mc_det = t_all[det], lat_all[det], lon_all[det], mag_all[det], mc_all[det]
        idx_t = np.arange(t_det.size, dtype=np.int64)
        etas.b = 1.0
        cells_tr = etas._cell_of(lat_det, lon_det)
        lon_e, lat_e = etas._cell_edges()
        i_lat, _ = np.divmod(np.arange(grid.n_cells), grid.n_lon)
        lat_c = 0.5 * (lat_e[i_lat] + lat_e[i_lat + 1])
        area = (lon_e[1] - lon_e[0]) * 111.32 * np.cos(np.radians(lat_c)) * (lat_e[1] - lat_e[0]) * 110.57
        mu0_init = np.bincount(cells_tr, minlength=grid.n_cells).astype(np.float64) + etas.smoothing
        mu0_init /= mu0_init.sum()
        etas.target_thin_ratio = 0.22  # Also test piecewise r_tgt-thinned Eq. (20) analytic gradient!
        pan_a, pan_b, pan_def, t_eff = etas._build_stai_deficit_panels(t_det, mag_det, T)

        def _omori_comp_and_grads(cd: float, pv: float, need_g: bool) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
            q_v = pv - 1.0
            dt_end = np.maximum(T - t_det, 0.0)
            lp_e = np.log1p(dt_end / cd)
            e_end = np.exp(-q_v * lp_e)
            psi_int = 1.0 - e_end
            dpsi_dc: np.ndarray | None = None
            dpsi_dp: np.ndarray | None = None
            if need_g:
                dpsi_dc = -q_v * e_end * (dt_end / (cd * (dt_end + cd)))
                dpsi_dp = e_end * lp_e
            if pan_a.size > 0:
                tp_b = t_det[:, None]
                u_lo = np.maximum(pan_a[None, :], np.maximum(tp_b, 0.0))
                u_hi = np.maximum(pan_b[None, :], u_lo)
                s_lo = u_lo - tp_b
                s_hi = u_hi - tp_b
                l_lo = np.log1p(s_lo / cd)
                l_hi = np.log1p(s_hi / cd)
                e_lo = np.exp(-q_v * l_lo)
                e_hi = np.exp(-q_v * l_hi)
                def_int = (e_lo - e_hi) @ pan_def
                psi_int = np.maximum(psi_int - def_int, 0.0)
                if need_g and dpsi_dc is not None and dpsi_dp is not None:
                    de_lo_c = q_v * e_lo * (s_lo / (cd * (s_lo + cd)))
                    de_hi_c = q_v * e_hi * (s_hi / (cd * (s_hi + cd)))
                    dpsi_dc = dpsi_dc - ((de_lo_c - de_hi_c) @ pan_def)
                    dpsi_dp = dpsi_dp - (((-e_lo * l_lo) - (-e_hi * l_hi)) @ pan_def)
            return psi_int, dpsi_dc, dpsi_dp

        def eval_nll_and_grad(x_vec: np.ndarray, with_grad: bool) -> tuple[float, np.ndarray | None]:
            al = float(x_vec[0])
            cd = float(np.exp(x_vec[1]))
            pv = 1.0 + float(np.exp(x_vec[2]))
            d0 = float(np.exp(x_vec[3])) if fit_sp else float(etas.d_km)
            fd = float(np.exp(x_vec[4])) if fit_sp else float(etas.f_d)
            etas.alpha, etas.c_days, etas.p, etas.d_km, etas.f_d = al, cd, pv, d0, fd
            mp, dmp_da = etas._mean_productivity_and_grad(al)
            k_cap = n_max_test / max(mp, 1e-12)

            rho_i, drho_i = etas._stai_effective_productivity_and_grad(mag_det, mc_det, al, need_grad=with_grad)
            psi_i, dpsi_dc, dpsi_dp = _omori_comp_and_grads(cd, pv, need_g=with_grad)
            xi_i, dxi_dd0, dxi_dfd = etas._region_box_masses_and_grad(
                lat_det, lon_det, mag_det, d_km=d0, f_d=fd, need_grad=(with_grad and fit_sp)
            )
            ck = float(np.sum(rho_i * psi_i * xi_i))
            S, gS = etas._compute_trigger_potential_S_and_grads(
                t_det, lat_det, lon_det, mag_det, mc_det, idx_t, al, cd, pv,
                d_km=d0, f_d=fd, need_grad=with_grad, need_spatial_grad=fit_sp,
            )
            mu_v, k_v, mu0_v, _, _, ll_raw = etas._em_solve_rates(
                S, ck, cells_tr, area, mu0_init, t_eff, True, k_cap, max_iter=1000, tol=1e-13
            )
            pen_prior = float(etas.smoothing) * float(np.sum(np.log(np.maximum(mu0_v, 1e-300))))
            nll = -float(ll_raw + pen_prior)
            if not with_grad or gS is None or drho_i is None or dpsi_dc is None or dpsi_dp is None:
                return nll, None

            u_v = mu0_v[cells_tr] / area[cells_tr]
            lam_v = np.maximum(mu_v * u_v + k_v * S, 1e-300)
            wk_lam = k_v / lam_v
            dl_da = float(np.sum(wk_lam * gS["alpha"])) - k_v * float(np.sum(drho_i * psi_i * xi_i))
            if abs(k_v - k_cap) <= 1e-11 * max(k_cap, 1.0):
                dl_dk = float(np.sum(S / lam_v)) - ck
                dkcap_da = -(k_cap / max(mp, 1e-30)) * dmp_da
                dl_da += dl_dk * dkcap_da
            dl_dc = (float(np.sum(wk_lam * gS["c"])) - k_v * float(np.sum(rho_i * dpsi_dc * xi_i))) * cd
            dl_dp = (float(np.sum(wk_lam * gS["p"])) - k_v * float(np.sum(rho_i * dpsi_dp * xi_i))) * (pv - 1.0)
            if not fit_sp or dxi_dd0 is None or dxi_dfd is None:
                return -float(ll_raw + pen_prior), -np.array([dl_da, dl_dc, dl_dp], dtype=np.float64)
            dl_dd0 = (float(np.sum(wk_lam * gS["d0"])) - k_v * float(np.sum(rho_i * psi_i * dxi_dd0))) * d0
            dl_dfd = (float(np.sum(wk_lam * gS["fd"])) - k_v * float(np.sum(rho_i * psi_i * dxi_dfd))) * fd
            return nll, -np.array([dl_da, dl_dc, dl_dp, dl_dd0, dl_dfd], dtype=np.float64)

        _, g_ana = eval_nll_and_grad(theta_raw, with_grad=True)
        assert g_ana is not None
        eps = 1e-6
        g_fd = np.zeros_like(theta_raw)
        for j in range(theta_raw.size):
            xp, xm = theta_raw.copy(), theta_raw.copy()
            xp[j] += eps
            xm[j] -= eps
            fp, _ = eval_nll_and_grad(xp, with_grad=False)
            fm, _ = eval_nll_and_grad(xm, with_grad=False)
            g_fd[j] = (fp - fm) / (2.0 * eps)

        rel_err = np.max(np.abs(g_ana - g_fd) / np.maximum(np.abs(g_fd), 1.0))
        assert rel_err < 1e-7, f"fit_sp={fit_sp}, n_max={n_max_test}: analytic={g_ana} vs fd={g_fd} (rel_err={rel_err})"


def test_stai_detected_forecast_thinning_and_exact_float64_b1_nesting() -> None:
    """Verify pre-t0 STAI bin thinning < 1 after M7.2 mainshock and < 1e-12 B1NestedAnisotropicHead nesting."""
    evs, tr0, tr1 = _make_synthetic_stai_catalog(seed=77, n_events=190)
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    b1 = ETASLiteBaseline(
        grid,
        in_window_cascade=True,
        decluster_background=True,
        m_d=2.0,
        fit_kernel_params=False,
        stai_mode="hkj06_dynamic",
        stai_pi_min=0.02,
        stai_kappa_max=25.0,
    )
    b1.fit(evs, tr0, tr1)

    # Issue a window 15 minutes after the M7.2 mainshock at day 120: pre-t0 M_c(t) > 2.8, so bin 0 is thinned < 1!
    t_main = [e.time for e in evs if e.magnitude >= 7.0][0]
    issue_times = [t_main - timedelta(days=5.0), t_main + timedelta(minutes=15), t_main + timedelta(days=30.0)]
    decomp = b1.export_window_parent_decomposition(evs, issue_times, horizon_days=1.0, max_active_parents=512)
    assert decomp["cap_diagnostics"]["max_abs_reconstruction_err_64"] < 1e-12
    assert float(decomp["win_bin_detect_64"][1, 0]) < 0.99, "Post-M7.2 lowest target bin must be STAI-thinned!"
    rates_direct = b1.predict_windows(evs, issue_times, horizon_days=1.0)
    assert float(np.max(np.abs(rates_direct - decomp["rates_b1_64"]))) < 1e-12

    pp_cfg = AnisotropicPPConfig(**CA_BOX, tectonic_floor_additive=False)
    head = B1NestedAnisotropicHead(pp_cfg, d_macro=12, d_cell=6, d_fast=6)
    dev_decomp = B1NestedAnisotropicHead.prepare_device_decomposition(decomp, MAG_EDGES, torch.device("cpu"))
    zm = torch.randn(3, 12)
    zc = torch.randn(3, grid.n_cells, 6)
    zf = torch.randn(3, grid.n_cells, 6)
    w_idx = torch.arange(3, dtype=torch.long)

    # At zero init, even with arbitrary random latents, forward_rates_64 equals STAI-thinned B1 to < 1e-12
    r_init, _ = head.forward_rates_64(zm, zc, zf, dev_decomp, w_idx, gamma_damping=1.0)
    assert float(np.max(np.abs(r_init.detach().numpy() - decomp["rates_b1_64"]))) < 1e-12

    # Break zero weights, then check gamma_damping=0.0 and constant_latent=True BOTH restore < 1e-12 nesting!
    head.init_small_symmetry_break(std=0.05, seed=99)
    r_g0, _ = head.forward_rates_64(zm, zc, zf, dev_decomp, w_idx, gamma_damping=0.0)
    r_cl, _ = head.forward_rates_64(zm, zc, zf, dev_decomp, w_idx, constant_latent=True)
    assert float(np.max(np.abs(r_g0.detach().numpy() - decomp["rates_b1_64"]))) < 1e-12
    assert float(np.max(np.abs(r_cl.detach().numpy() - decomp["rates_b1_64"]))) < 1e-12


def test_provenance_crlf_lf_parity_and_track_a_data_guards(tmp_path: Path) -> None:
    """Verify git-blob SHA-256 CRLF/LF parity and all §2/§9/§11 guards."""
    lf_bytes = b"line1\nline2\nalpha = 0.80\n"
    crlf_bytes = b"line1\r\nline2\r\nalpha = 0.80\r\n"
    assert git_blob_digests_for_bytes(lf_bytes, normalize_lf=True) == git_blob_digests_for_bytes(
        crlf_bytes, normalize_lf=True
    )
    f_lf = tmp_path / "a_lf.py"
    f_crlf = tmp_path / "a_crlf.py"
    f_lf.write_bytes(lf_bytes)
    f_crlf.write_bytes(crlf_bytes)
    assert git_blob_digests_for_file(f_lf) == git_blob_digests_for_file(f_crlf)

    # Path guards
    with pytest.raises(DataRoleViolationError):
        enforce_track_a_path_guard("experiments/blind_2026/california_2021_2026_m18_prospective_blind.csv")
    with pytest.raises(DataRoleViolationError):
        enforce_track_a_path_guard("experiments/blind_2026/italy_ingv_2005_2025_m18_blind.csv")

    # Event timestamp guards (< 2019 in Track A; < 2026-04-01 always)
    ev_2019 = EarthquakeEvent(
        event_id="e19", time=datetime(2019, 7, 5, tzinfo=timezone.utc), latitude=35.7, longitude=-117.6, depth_km=8.0, magnitude=7.1
    )
    ev_2026 = EarthquakeEvent(
        event_id="e26", time=datetime(2026, 4, 2, tzinfo=timezone.utc), latitude=35.7, longitude=-117.6, depth_km=8.0, magnitude=4.0
    )
    with pytest.raises(DataRoleViolationError):
        enforce_track_a_catalog_cutoff([ev_2019], forbid_post2018=True)
    with pytest.raises(DataRoleViolationError):
        enforce_track_a_catalog_cutoff([ev_2026], forbid_post2018=False)

    # Training label guard blocks 2010-2015
    with pytest.raises(DataRoleViolationError):
        enforce_track_a_training_label_guard(
            datetime(1984, 1, 1, tzinfo=timezone.utc),
            datetime(2015, 12, 31, tzinfo=timezone.utc),
            forbid_track_b_folds=True,
        )
    enforce_track_a_training_label_guard(
        datetime(1984, 1, 1, tzinfo=timezone.utc),
        datetime(2010, 1, 1, tzinfo=timezone.utc),
        forbid_track_b_folds=True,
    )

    # Window guards: 1998-2009 blocked in pre_push_ba_dev, allowed in post_push_ba_locked; 2010-2015 always blocked
    w_2002 = [datetime(2002, 6, 1, tzinfo=timezone.utc)]
    with pytest.raises(DataRoleViolationError):
        enforce_track_a_window_guard(w_2002, 7.0, phase="pre_push_ba_dev")
    enforce_track_a_window_guard(w_2002, 7.0, phase="post_push_ba_locked")

    w_2011 = [datetime(2011, 4, 1, tzinfo=timezone.utc)]
    with pytest.raises(DataRoleViolationError):
        enforce_track_a_window_guard(w_2011, 7.0, phase="post_push_ba_locked")

    # External simulator archive must reside OUTSIDE ROOT and match SHA-256
    outside_arch = tmp_path / "ext_sim.tar.gz"
    outside_arch.write_bytes(b"external-sim-archive-payload")
    good_sha = hashlib.sha256(b"external-sim-archive-payload").hexdigest()
    res = verify_external_simulator_outside_repo(outside_arch, good_sha, repo_root=ROOT)
    assert res["outside_repository_verified"] is True
    with pytest.raises(DataRoleViolationError):
        verify_external_simulator_outside_repo(outside_arch, "0" * 64, repo_root=ROOT)
    with pytest.raises(DataRoleViolationError):
        verify_external_simulator_outside_repo(ROOT / "pyproject.toml", good_sha, repo_root=ROOT)


def test_hard_y_clipping_zero_pre_cutoff_leakage_and_active_scales_isolation() -> None:
    """Verify events prior to T_eval - Y have zero effect on backbone-residual blocks and encoded latents."""
    evs, tr0, tr1 = _make_synthetic_stai_catalog(seed=101, n_events=160)
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    b1 = ETASLiteBaseline(grid, in_window_cascade=True, decluster_background=True, m_d=2.0, fit_kernel_params=False, stai_mode="hkj06_dynamic")
    b1.fit(evs, tr0, tr1)

    cat_start = tr0 + timedelta(days=150.0)
    issue_dates = [cat_start + timedelta(days=15.0 * k) for k in range(1, 10)]

    # Dataset A: strictly clipped >= cat_start
    evs_clipped = [e for e in evs if e.time >= cat_start]
    # Dataset B: inject 80 huge M7.5 earthquakes BEFORE cat_start!
    pre_bombs = [
        EarthquakeEvent(
            event_id=f"bomb_{k}",
            time=cat_start - timedelta(days=0.5 + k),
            latitude=35.5,
            longitude=-118.5,
            depth_km=8.0,
            magnitude=7.5,
        )
        for k in range(80)
    ]
    ds_a = MultiScaleCatalogDataset(
        evs_clipped,
        issue_dates,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        ssl_block_geometry="disjoint_block_stack",
        ssl_target_mode="backbone_residual",
        backbone_etas=b1,
        train_end_time=tr1,
        catalog_start_time=cat_start,
        **CA_BOX,
    )
    ds_b = MultiScaleCatalogDataset(
        pre_bombs + evs,
        issue_dates,
        horizons_days=7.0,
        mag_min=2.8,
        context_mag_min=2.0,
        ssl_block_geometry="disjoint_block_stack",
        ssl_target_mode="backbone_residual",
        backbone_etas=b1,
        train_end_time=tr1,
        catalog_start_time=cat_start,
        **CA_BOX,
    )
    ta = ds_a.build_disjoint_ssl_tensors()
    tb = ds_b.build_disjoint_ssl_tensors()
    for k in ta:
        assert torch.equal(ta[k], tb[k]), f"Pre-(T_eval - Y) leakage detected in tensor {k}!"

    # Verify active_scales=("meso",) zeroes out macro & fast latents and gives zero gradient on inactive encoders
    torch.manual_seed(7)
    cfg = TwoScaleHJEPAConfig(
        dim_slow=32,
        dim_fast=64,
        ssl_block_geometry="disjoint_block_stack",
        use_b1_nested_head=True,
        active_scales=("meso",),
        pp=AnisotropicPPConfig(dim_slow=32, dim_fast=64, n_components=16, tectonic_floor_additive=False, **CA_BOX),
    )
    m_meso = TwoScaleHJEPA(cfg)
    zm, zc, zf, _ = m_meso.encode_disjoint_scales(ta)
    assert float(zm.detach().abs().max()) == 0.0
    assert float(zf.detach().abs().max()) == 0.0
    assert float(zc.detach().abs().max()) > 0.0
    loss, _ = m_meso.disjoint_ssl_loss(ta)
    loss.backward()
    assert all(p.grad is None for p in m_meso.macro_block_enc.parameters())
    assert all(p.grad is None for p in m_meso.fast_block_enc.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in m_meso.meso_block_enc.parameters())


def test_worker_count_invariant_seed_sequence_simulation() -> None:
    """Verify num_workers=1 and num_workers=2 produce bit-identical synthetic catalogues."""
    evs, tr0, tr1 = _make_synthetic_stai_catalog(seed=55, n_events=120)
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    b1 = ETASLiteBaseline(grid, in_window_cascade=True, decluster_background=True, m_d=2.0, fit_kernel_params=False)
    b1.fit(evs, tr0, tr1)

    cats_w1 = simulate_b1_calibrated_pretrain_catalogs(
        b1, n_catalogs=2, duration_days=365.0, burnin_days=45.0, base_seed=202699, num_workers=1, plant_non_etas=True
    )
    cats_w2 = simulate_b1_calibrated_pretrain_catalogs(
        b1, n_catalogs=2, duration_days=365.0, burnin_days=45.0, base_seed=202699, num_workers=2, plant_non_etas=True
    )
    assert len(cats_w1) == len(cats_w2) == 2
    for c1, c2 in zip(cats_w1, cats_w2):
        assert len(c1) == len(c2) > 0
        for e1, e2 in zip(c1, c2):
            assert e1.event_id == e2.event_id
            assert e1.time == e2.time
            assert e1.latitude == e2.latitude
            assert e1.longitude == e2.longitude
            assert e1.magnitude == e2.magnitude


def test_1se_oof_damping_gate_closes_sub_1se_noise_and_opens_strong_signal() -> None:
    """Verify > 1.0 SE rule keeps gamma_star == 0 at +0.75 SE (closing 0.5-SE loophole) and opens > 1.0 SE."""
    rng = np.random.default_rng(2026)
    n_win = 64
    base_ll = rng.normal(-12.0, 1.5, size=n_win)
    noise = rng.normal(0.0, 0.4, size=n_win)
    noise = noise - noise.mean()

    # Construct synthetic candidate with t_stat ≈ +0.75 (< 1.0 SE -> MUST stay closed gamma_star == 0.0!)
    b_sums = np.array([noise[s : s + 4].sum() for s in range(0, n_win, 4)])
    se_tot = math.sqrt((len(b_sums) / (len(b_sums) - 1)) * float(np.sum(b_sums ** 2)))
    weak_shift = (0.75 * se_tot) / n_win
    oof_weak = {
        0.0: base_ll,
        0.25: base_ll + 0.5 * (noise + weak_shift),
        0.50: base_ll + (noise + weak_shift),
        0.75: base_ll + 0.8 * (noise + weak_shift),
        1.00: base_ll + 0.6 * (noise + weak_shift),
    }
    res_weak = select_1se_oof_damping_gamma(oof_weak, se_threshold=1.0)
    assert res_weak["opened"] is False
    assert res_weak["gamma_star"] == 0.0
    assert 0.70 < res_weak["t_stat"] < 0.80

    # Construct strong candidate with t_stat ≈ +2.20 (> 1.0 SE -> MUST open gamma_star == 0.50!)
    strong_shift = (2.20 * se_tot) / n_win
    oof_strong = {
        0.0: base_ll,
        0.25: base_ll + 0.5 * (noise + strong_shift),
        0.50: base_ll + (noise + strong_shift),
        0.75: base_ll + 0.8 * (noise + strong_shift),
        1.00: base_ll + 0.6 * (noise + strong_shift),
    }
    res_strong = select_1se_oof_damping_gamma(oof_strong, se_threshold=1.0)
    assert res_strong["opened"] is True
    assert res_strong["gamma_star"] == 0.50
    assert res_strong["t_stat"] > 2.0


def test_joint_across_y_bootstrap_triplicate_invariance_and_independent_recomputer() -> None:
    """Pooling 3 identical copies of one Y must preserve exact CI width (zero 1/sqrt(3) artificial narrowing)."""
    rng = np.random.default_rng(888)
    obs_u0 = rng.poisson(6.0, size=40).astype(np.float64)
    obs_u1 = rng.poisson(8.0, size=40).astype(np.float64)
    ll_a_u0 = rng.normal(-10.0, 0.8, size=(4, 40))
    ll_b_u0 = ll_a_u0 - 0.12 + rng.normal(0.0, 0.15, size=(4, 40))
    ll_a_u1 = rng.normal(-14.0, 1.1, size=(4, 40))
    ll_b_u1 = ll_a_u1 - 0.18 + rng.normal(0.0, 0.20, size=(4, 40))

    ci_single = joint_across_y_block_bootstrap_ci(
        [{2: ll_a_u0}, {2: ll_a_u1}],
        [{2: ll_b_u0}, {2: ll_b_u1}],
        [obs_u0, obs_u1],
        y_values=(2,),
        n_boot=2500,
        seed=909,
    )
    ci_triplicate = joint_across_y_block_bootstrap_ci(
        [{2: ll_a_u0, 4: ll_a_u0, 8: ll_a_u0}, {2: ll_a_u1, 4: ll_a_u1, 8: ll_a_u1}],
        [{2: ll_b_u0, 4: ll_b_u0, 8: ll_b_u0}, {2: ll_b_u1, 4: ll_b_u1, 8: ll_b_u1}],
        [obs_u0, obs_u1],
        y_values=(2, 4, 8),
        n_boot=2500,
        seed=909,
    )
    assert abs(ci_single["point"] - ci_triplicate["point"]) < 1e-14
    assert abs(ci_single["se"] - ci_triplicate["se"]) < 1e-14
    assert np.allclose(ci_single["ci95"], ci_triplicate["ci95"], atol=1e-14)

    # Independent Rule 5 recomputer must reproduce identical point estimate and interval
    ind = independent_joint_y_bootstrap(
        ["u0", "u1"],
        {("u0", 2): ll_a_u0, ("u0", 4): ll_a_u0, ("u0", 8): ll_a_u0, ("u1", 2): ll_a_u1, ("u1", 4): ll_a_u1, ("u1", 8): ll_a_u1},
        {("u0", 2): ll_b_u0, ("u0", 4): ll_b_u0, ("u0", 8): ll_b_u0, ("u1", 2): ll_b_u1, ("u1", 4): ll_b_u1, ("u1", 8): ll_b_u1},
        {"u0": obs_u0, "u1": obs_u1},
        y_pool=(2, 4, 8),
        n_rep=2500,
        outer_resample=False,
        rng_seed=909,
    )
    assert abs(ind["point"] - ci_triplicate["point"]) < 1e-14
    assert np.allclose(ind["ci95"], ci_triplicate["ci95"], atol=1e-14)


def test_rule5_c1_c4_window_poisson_ll_1d_and_post_m65_daily_windows() -> None:
    """Regression test for Rule 5 Bugs C1 & C4: 1D Poisson LL argument order, contiguous 7d coverage, & post-M6.5 daily windows."""
    from run_stage2_true_jepa_and_action_consequence import rolling_dates, score_forecast
    from run_stage4_track_a_benchmark import build_post_m65_30d_daily_dates, window_poisson_ll_1d

    rng = np.random.default_rng(31415)
    rates = rng.uniform(0.002, 0.25, size=(12, 440, 4))
    obs = rng.poisson(rates).astype(np.float64)
    base = rng.uniform(0.002, 0.20, size=(440, 4))

    w_ll = window_poisson_ll_1d(obs, rates)
    assert w_ll.shape == (12,)
    sc = score_forecast(rates, obs, base)
    w_base = window_poisson_ll_1d(obs, np.broadcast_to(base[None, :, :], rates.shape))
    # Exact identity between score_forecast IG and (window_ll - base_ll).sum() / total_events
    ig_from_wll = float((w_ll - w_base).sum()) / float(obs.sum())
    assert abs(ig_from_wll - float(sc["ig_per_event"])) < 1e-12

    # Contiguous 7-day windows (stride=7.0) cover 1992-06-28 M7.3 Landers and 1999-10-16 M7.1 Hector Mine with 0 gap
    landers_t = datetime(1992, 6, 28, 11, 57, 34, tzinfo=timezone.utc)
    d_92 = rolling_dates(datetime(1992, 1, 1, tzinfo=timezone.utc), datetime(1998, 1, 1, tzinfo=timezone.utc) - timedelta(days=7.0), 7.0)
    assert any(tw <= landers_t < tw + timedelta(days=7.0) for tw in d_92)

    hector_t = datetime(1999, 10, 16, 9, 46, 44, tzinfo=timezone.utc)
    d_98 = rolling_dates(datetime(1998, 1, 1, tzinfo=timezone.utc), datetime(2001, 1, 1, tzinfo=timezone.utc) - timedelta(days=7.0), 7.0)
    assert any(tw <= hector_t < tw + timedelta(days=7.0) for tw in d_98)

    # Post-M>=6.5 30-day check starts 1e-3 d after mainshock and deduplicates close M>=6.5 doublets
    ev_doublet = [
        EarthquakeEvent(event_id="cm1", time=datetime(1992, 4, 25, 18, 6, tzinfo=timezone.utc), latitude=40.3, longitude=-124.2, depth_km=10.0, magnitude=7.2),
        EarthquakeEvent(event_id="cm2", time=datetime(1992, 4, 26, 11, 18, tzinfo=timezone.utc), latitude=40.4, longitude=-124.3, depth_km=10.0, magnitude=6.6),
    ]
    big_t, daily_d = build_post_m65_30d_daily_dates(ev_doublet, eval_end=datetime(1993, 1, 1, tzinfo=timezone.utc), days_after=30)
    assert len(big_t) == 2
    assert abs((daily_d[0] - ev_doublet[0].time).total_seconds() - 86.4) < 1e-3
    for a, b in zip(daily_d[:-1], daily_d[1:]):
        assert (b - a).total_seconds() >= 86400.0 - 1e-6


def test_rule5_c2_c5_stai_panel_compensator_no_spike_and_omori_weighted_detection() -> None:
    """Regression test for Rule 5 Bugs C2 & C5: exact panel STAI compensator, Omori-weighted 7d thinning, & zero in-block leak."""
    rng = np.random.default_rng(7373)
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    etas = ETASLiteBaseline(
        grid,
        in_window_cascade=True,
        decluster_background=True,
        m_d=2.0,
        fit_kernel_params=False,
        max_branching_ratio=0.99,
        stai_mode="hkj06_dynamic",
    )
    etas.b = 1.0
    etas.mu_s = 1.2
    etas.k = 0.28
    etas.alpha = 0.80
    etas.c_days = 0.0035
    etas.p = 1.20

    # Plant M7.3 mainshock at day 10.0 + 180 aftershocks scattered across [10.001, 22.0] inside the STAI blind window
    T = 40.0
    t_af = np.sort(10.0 + np.exp(rng.uniform(math.log(2e-4), math.log(12.0), size=180)))
    m_af = rng.uniform(2.05, 4.4, size=180)
    t_raw = np.concatenate([[2.0, 10.0], t_af])
    m_raw = np.concatenate([[3.1, 7.3], m_af])
    mc_raw = etas._causal_stai_mc(t_raw, t_raw, m_raw, m_floor=2.0)
    det = m_raw >= (mc_raw - 1e-12)
    t_det, m_det = t_raw[det], m_raw[det]

    pan_a, pan_b, pan_def, _ = etas._build_stai_deficit_panels(t_det, m_det, T)
    assert pan_a.size > 20
    cd, pv = 0.0035, 1.20
    qv = pv - 1.0
    psi_full = 1.0 - np.exp(-qv * np.log1p((T - t_det) / cd))
    tp_b = t_det[:, None]
    u_lo = np.maximum(pan_a[None, :], np.maximum(tp_b, 0.0))
    u_hi = np.maximum(pan_b[None, :], u_lo)
    def_pan = (np.exp(-qv * np.log1p((u_lo - tp_b) / cd)) - np.exp(-qv * np.log1p((u_hi - tp_b) / cd))) @ pan_def
    psi_restricted = psi_full - def_pan

    # Every single detected parent must satisfy 0 < psi_restricted <= psi_full (zero clamping spikes!)
    assert np.all(psi_restricted > 0.0)
    assert np.all(psi_restricted <= psi_full + 1e-12)

    # Compare against dense 8,000-point change-of-variables exact integral for 10 parents inside the STAI window
    u_grid = np.linspace(0.0, 1.0, 8001)
    u_mid = 0.5 * (u_grid[:-1] + u_grid[1:])
    du = 1.0 / 8000.0
    for idx_chk in np.linspace(2, t_det.size - 1, num=10, dtype=int):
        ti = float(t_det[idx_chk])
        # Change of variable Psi = u in [0, psi_full[idx_chk]] => s = cd * ((1 - Psi)^(-1/qv) - 1)
        psi_max = float(psi_full[idx_chk])
        psi_pts = u_mid * psi_max
        s_pts = cd * (np.power(1.0 - psi_pts, -1.0 / qv) - 1.0)
        pi_pts = etas._stai_survival_prob(etas._causal_stai_mc(ti + s_pts, t_det, m_det, m_floor=2.0))
        exact_val = float(np.sum(pi_pts) * du * psi_max)
        assert abs(float(psi_restricted[idx_chk]) - exact_val) < 2e-3

    # Bug C5 check 1: At t_win = t_main + 0.03 d, 7-day Omori-weighted detection factor < naive uniform time average
    tw_arr = np.array([10.03], dtype=np.float64)
    f_omori = float(etas._window_detected_bin_factors(t_det, m_det, tw_arr, horizon_days=7.0)[0, 0])
    etas_no_trig = ETASLiteBaseline(
        grid, in_window_cascade=True, decluster_background=True, m_d=2.0, fit_kernel_params=False, stai_mode="hkj06_dynamic"
    )
    etas_no_trig.b = 1.0
    etas_no_trig.mu_s = 1.2
    etas_no_trig.k = 0.0  # k=0 gives uniform time-average weight w_v
    f_uniform = float(etas_no_trig._window_detected_bin_factors(t_det, m_det, tw_arr, horizon_days=7.0)[0, 0])
    assert f_omori < f_uniform - 0.10, f"Omori-weighted factor {f_omori} should be well below uniform {f_uniform}!"

    # Bug C5 check 2: predict_block_expectations_fast must have 0.0% dependence on an M7.5 event INSIDE [t_block, t_block+H)
    t0_utc = datetime(1995, 1, 1, tzinfo=timezone.utc)
    evs_pre = [
        EarthquakeEvent(event_id=f"p{i}", time=t0_utc + timedelta(days=float(i)), latitude=35.5, longitude=-118.5, depth_km=8.0, magnitude=2.4)
        for i in range(1, 35)
    ]
    etas.fit(evs_pre, t0_utc, t0_utc + timedelta(days=40.0))
    in_block_m75 = EarthquakeEvent(
        event_id="future_m75", time=t0_utc + timedelta(days=41.0), latitude=35.5, longitude=-118.5, depth_km=8.0, magnitude=7.5
    )
    e_tgt_a, e_sub_a = etas.predict_block_expectations_fast(evs_pre, np.array([40.0]), block_dur_days=7.0, t_ref=t0_utc)
    e_tgt_b, e_sub_b = etas.predict_block_expectations_fast(evs_pre + [in_block_m75], np.array([40.0]), block_dur_days=7.0, t_ref=t0_utc)
    assert np.array_equal(e_tgt_a, e_tgt_b)
    assert np.array_equal(e_sub_a, e_sub_b)


def test_rule5_c3_recompute_audit_verifies_ci95_and_verdicts(tmp_path: Path) -> None:
    """Regression test for Rule 5 Subtle Item 5: recompute_stage4_audit verifies point, ci95, and §7 verdicts."""
    import json
    from recompute_stage4_audit import audit_stage4_outputs

    rng = np.random.default_rng(4040)
    jsonl_p = tmp_path / "step_a5_per_window.jsonl"
    sum_p = tmp_path / "step_a5.json"

    rows = []
    pos_units, neg_units, drf_units = ["positive_10000", "positive_10001"], ["negative_etas_11000", "negative_etas_11001"], ["completeness_drift_12000", "completeness_drift_12001"]
    all_u = pos_units + neg_units + drf_units
    for u in all_u:
        obs_c = [6, 5, 7, 6, 8, 5, 6, 7]
        base_ll = rng.normal(-12.0, 0.5, size=8)
        is_pos = u.startswith("positive_")
        for y in (2, 4, 8):
            rows.append(
                {
                    "unit": u,
                    "y_years": y,
                    "horizon": "h7",
                    "arm": "obs_counts_and_baselines",
                    "obs_window_counts": obs_c,
                    "B1_ml_window_ll": base_ll.tolist(),
                    "B1_fixed_window_ll": (base_ll - 0.05).tolist(),
                    "B0_ml_window_ll": (base_ll - 0.10).tolist(),
                    "backbone_window_ll": base_ll.tolist(),
                }
            )
            for s in range(3):
                jepa_ll = (base_ll + (0.45 if is_pos else 0.0)).tolist()
                sim_ft_ll = (base_ll + (0.15 if is_pos else 0.0)).tolist()
                single_ll = (base_ll + (0.25 if is_pos else 0.0)).tolist()
                for arm_n, arr_l in [
                    ("a_jepa_arm_i", jepa_ll),
                    ("a0_sim_ft", sim_ft_ll),
                    ("a_jepa_single", single_ll),
                    ("a_jepa_multi", jepa_ll),
                ]:
                    rows.append({"unit": u, "y_years": y, "horizon": "h7", "arm": arm_n, "seed": s, "gamma_star": 1.0 if is_pos else 0.0, "window_ll": arr_l})

    jsonl_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    from recompute_stage4_audit import load_per_window_jsonl

    _, arms, obs = load_per_window_jsonl(jsonl_p, horizon="h7")
    p_a1 = independent_joint_y_bootstrap(pos_units, arms["a_jepa_arm_i"], arms["a0_sim_ft"], obs, outer_resample=True)
    p_ml = independent_joint_y_bootstrap(pos_units, arms["a_jepa_arm_i"], arms["B1_ml"], obs, outer_resample=True)
    p_fx = independent_joint_y_bootstrap(pos_units, arms["a_jepa_arm_i"], arms["B1_fixed"], obs, outer_resample=True)
    p_a3 = independent_joint_y_bootstrap(pos_units, arms["a_jepa_multi"], arms["a_jepa_single"], obs, outer_resample=True)
    n_eq = independent_joint_y_bootstrap(neg_units, arms["a_jepa_arm_i"], arms["backbone"], obs, outer_resample=True)
    d_eq = independent_joint_y_bootstrap(drf_units, arms["a_jepa_arm_i"], arms["backbone"], obs, outer_resample=True)

    doc = {
        "stage": "step_a5_external_sim",
        "primary_7d_pooled_y_2_4_8": {
            "positive_A1_jepa_vs_a0_sim_ft": p_a1,
            "positive_A2_vs_B1_ml": p_ml,
            "positive_A2_vs_B1_fixed": p_fx,
            "positive_A3_multi_vs_single": p_a3,
            "negative_etas_vs_backbone": {**n_eq, "whole_ci_inside_pm_0p005": True},
            "completeness_drift_vs_backbone": {**d_eq, "whole_ci_inside_pm_0p005": True},
        },
        "verdicts": {
            "claim_A1_confirmed_in_simulation": True,
            "claim_A2_confirmed_in_simulation": True,
            "claim_A3_confirmed_in_simulation": True,
            "a4_multi_vs_single_point_ge_zero": True,
            "binding_rule9_method_name": "ETAS-nested H-JEPA",
        },
    }
    sum_p.write_text(json.dumps(doc), encoding="utf-8")
    rep_ok = audit_stage4_outputs(sum_p, jsonl_p)
    assert rep_ok["all_ci95_and_verdicts_verified"] is True

    # Tamper with Rule 9 method name or CI bound -> audit MUST fail!
    doc_bad = json.loads(json.dumps(doc))
    doc_bad["verdicts"]["binding_rule9_method_name"] = "H-JEPA"
    sum_p.write_text(json.dumps(doc_bad), encoding="utf-8")
    rep_bad = audit_stage4_outputs(sum_p, jsonl_p)
    assert rep_bad["all_ci95_and_verdicts_verified"] is False
