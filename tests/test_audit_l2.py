"""Audit L2 tests against independent truth.

* V12/V14: ``ergodic_crustal_gmm`` (now BSSA14) vs OpenQuake 3.25.1 ``BooreEtAl2014``.
  Reference values were generated in the ``seismic`` env and stored in
  ``test_audit_l2_bssa14_oq_reference.json`` so this test runs in the ``ml`` env.
* V8: spatial portfolio residuals vs the closed-form between/within-event covariance
  (Jayaram & Baker 2009 exponential model), an independent multivariate-normal sampler,
  and the correlated-vs-iid portfolio CVaR ordering.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cvar_psha.eq_jepa import bssa14 as B
from cvar_psha.eq_jepa.l2_generator import ergodic_crustal_gmm
from cvar_psha.spatial_env import SpatialPortfolioEnv
from cvar_psha.spatial_ground_truth import compute_spatial_ground_truth

REF = json.loads((Path(__file__).with_name("test_audit_l2_bssa14_oq_reference.json")).read_text())
_MM, _RR, _VV = (a.ravel() for a in np.meshgrid(REF["mags"], REF["rjbs"], REF["vs30s"], indexing="ij"))
_P = np.asarray(REF["periods"], dtype=float)
_TAB = np.isin(np.round(_P, 6), np.round(B.PERIOD[1:], 6))  # PGA + tabulated PSA periods


def _rel(a, b):
    return np.abs(np.asarray(a) / np.asarray(b) - 1.0)


def test_bssa14_median_sigma_tau_phi_match_openquake_on_table_periods():
    """Unspecified mechanism, M 5-7.8, R_JB 1-200 km, Vs30 250/360/760, PGA-3 s: <= 1 %.

    Goes through the public ``ergodic_crustal_gmm`` API with R_hyp = sqrt(R_JB^2 + 8^2)
    and the default 8 km point-source depth, so the R_hyp -> R_JB conversion is covered.
    """
    rec = REF["cases"]["unspecified"]
    r_hyp = np.hypot(_RR, 8.0)
    worst = {}
    for vs in REF["vs30s"]:
        sel = np.isclose(_VV, vs)
        mu, sig, tau, phi = ergodic_crustal_gmm(_MM[sel], r_hyp[sel], _P[_TAB], vs30=vs)
        for key, ours, ln in (("median", mu, True), ("sigma", sig, False), ("tau", tau, False), ("phi", phi, False)):
            ref = np.asarray(rec["mean_ln" if key == "median" else {"sigma": "sig"}.get(key, key)])[_TAB][:, sel]
            err = np.abs(np.exp(ours - ref) - 1.0) if ln else _rel(ours, ref)
            worst[(key, vs)] = float(err.max())
    bad = {k: v for k, v in worst.items() if v > 0.01}
    assert not bad, f"BSSA14 vs OpenQuake relative error > 1%: {bad}"


@pytest.mark.parametrize("mech", ["SS", "NS", "RS"])
def test_bssa14_mechanism_medians_match_openquake(mech):
    rec = REF["cases"][mech]
    sel = np.isclose(_VV, 760.0)
    mu, *_ = B.bssa14(_MM[sel], _RR[sel], _P[_TAB], vs30=760.0, mechanism=mech)
    err = np.abs(np.exp(mu - np.asarray(rec["mean_ln"])[_TAB]) - 1.0)
    assert err.max() < 0.01, err.max()


def test_bssa14_off_table_periods_bracketed_and_close_to_openquake():
    """Off-table periods (0.04, 0.6, 1.25, 2.5 s): ln Y is interpolated in ln T.

    OpenQuake interpolates the coefficients instead, so agreement is only to a few %
    (see CHANGES_l2.md); the interpolated median must lie between its two neighbours.
    """
    rec = REF["cases"]["unspecified"]
    off = ~_TAB
    mu, sig, *_ = B.bssa14(_MM, _RR, _P[off], vs30=_VV)
    ref_mu = np.asarray(rec["mean_ln"])[off]
    ref_sig = np.asarray(rec["sig"])[off]
    assert np.abs(np.exp(mu - ref_mu) - 1.0).max() < 0.04
    assert _rel(sig, ref_sig).max() < 0.03
    sa_t = B.PERIOD[2:]
    for k, t in enumerate(_P[off]):
        lo, hi = sa_t[sa_t < t].max(), sa_t[sa_t > t].min()
        mlo, *_ = B.bssa14(_MM, _RR, [lo], vs30=_VV)
        mhi, *_ = B.bssa14(_MM, _RR, [hi], vs30=_VV)
        assert np.all(mu[k] >= np.minimum(mlo[0], mhi[0]) - 1e-12)
        assert np.all(mu[k] <= np.maximum(mlo[0], mhi[0]) + 1e-12)


def test_rjb_point_source_conversion_and_med_scale():
    m = np.array([6.0, 7.0])
    r_jb = np.array([3.0, 40.0])
    z = np.array([5.0, 12.0])
    mu_h, *_ = ergodic_crustal_gmm(m, np.hypot(r_jb, z), np.array([0.0, 1.0]), hypo_depth_km=z, med_scale=2.0)
    mu_j, *_ = B.bssa14(m, r_jb, [0.0, 1.0])
    np.testing.assert_allclose(mu_h, mu_j + np.log(2.0), atol=1e-12)


# ---------------------------------------------------------------------------- V8

def _model_corr(env: SpatialPortfolioEnv, g: int) -> np.ndarray:
    """Closed-form correlation of ln PGA between sites: (tau^2 + phi^2 rho(h)) / sigma^2."""
    br = env.gmms[g]
    tau, phi = br.tau_phi()
    h = np.linalg.norm(env.site_xy[:, None] - env.site_xy[None, :], axis=2)
    rho = np.exp(-3.0 * h / env.corr_range_km)  # J&B 2009 Eq. 20
    c = tau ** 2 + phi ** 2 * rho
    return c / c[0, 0], np.sqrt(c[0, 0])


@pytest.mark.parametrize("corr_range_km", [None, 40.0])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_spatial_residual_correlation_matches_jayaram_baker(seed, corr_range_km):
    env = SpatialPortfolioEnv(rng=np.random.default_rng(seed), corr_range_km=corr_range_km)
    if corr_range_km is None:
        assert env.corr_range_km == pytest.approx(8.5)  # J&B 2009 case 1, PGA
    path = (0, 1, 5, 7)
    n = 200_000
    ln_pga = np.log(env.sample_pga_field_batch(np.repeat(np.asarray([path]), n, axis=0)))
    corr_emp = np.corrcoef(ln_pga, rowvar=False)
    corr_mod, sigma = _model_corr(env, path[1])
    assert np.abs(corr_emp - corr_mod).max() < 0.012
    np.testing.assert_allclose(ln_pga.std(axis=0), sigma, rtol=0.012)
    assert sigma == pytest.approx(env.gmms[path[1]].sigma, rel=1e-12)  # total sigma unchanged


def _cvar(x, a=0.95):
    v = np.quantile(x, a)
    return float(x[x > v].mean())


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_portfolio_loss_matches_independent_mvn_sampler(seed):
    """Env portfolio CVaR95 for one path vs an independent multivariate-normal sampler."""
    env = SpatialPortfolioEnv(rng=np.random.default_rng(seed))
    path = (1, 2, 8, 10)
    n = 400_000
    L_env = env.sample_pga_field_batch(np.repeat(np.asarray([path]), n, axis=0)).sum(axis=1)
    # Independent construction of the median and covariance.
    g = env.gmms[path[1]]
    rup = env.rupture_xy(path[0], path[3])
    d = np.linalg.norm(env.site_xy - rup, axis=1)
    mu = g.mu_a + g.mu_b * (env.mags[path[2]] - env.m_ref) - env.gamma_atten * np.log(d + env.r0)
    corr, sigma = _model_corr(env, path[1])
    cov = corr * sigma ** 2
    z = np.random.default_rng(seed + 1000).multivariate_normal(mu, cov, size=n)
    L_ref = np.exp(z).sum(axis=1)
    assert _cvar(L_env) == pytest.approx(_cvar(L_ref), rel=0.02)
    assert np.quantile(L_env, 0.95) == pytest.approx(np.quantile(L_ref, 0.95), rel=0.015)


@pytest.mark.parametrize("seed", [21, 22])
def test_portfolio_cvar_with_correlation_exceeds_iid(seed):
    gt_c = compute_spatial_ground_truth(SpatialPortfolioEnv(rng=np.random.default_rng(seed)), n=200_000)
    gt_i = compute_spatial_ground_truth(
        SpatialPortfolioEnv(rng=np.random.default_rng(seed), correlated_residuals=False), n=200_000
    )
    assert gt_c.cvar > 1.05 * gt_i.cvar
    assert gt_c.v95 > gt_i.v95
