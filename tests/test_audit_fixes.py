"""Regression tests for the audit fixes of branch filippo (bf09012).

Each test compares the code with an independent truth (closed form, brute-force Monte Carlo,
scipy/ArviZ, or OpenQuake reference values). Evidence and before/after numbers are in the
audit report "Implementation audit - filippo branch.md".
"""
from __future__ import annotations

# ============================================================================
# L4 tail-risk estimation
# ============================================================================
"""Audit L4 (tail-risk estimation) regression tests against independent truths.

Findings covered: V1 (PSIS), V2 (clipped-proposal IS), V3 (ground-truth
leakage / CPO dual term), V16 (JEPA-CVaR NaN), L4 F3 (CEM-IS likelihood
ratio), L4 F4/F5 (oracle VaR, "estimator variance").
"""


import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from cvar_psha.continuous_env import (
    ContinuousEpistemicEnv,
    ContinuousEpistemicSpec,
    GaussianProposal,
    sadigh_ln_pga_median,
    sadigh_ln_pga_sigma,
)
from cvar_psha.core.categorical import run_cem, run_cvar_cpo
from cvar_psha.core.estimators import OnlineCVaRTracker, reestimate_at_level, weighted_var_cvar
from cvar_psha.core.psis import _gpd_fit_zhang_stephens, psis_smooth
from cvar_psha.core.result import MethodResult

REPO = Path(__file__).resolve().parents[1]
SPEC = ContinuousEpistemicSpec()
# gt.v95 of experiments/config_continuous.yaml (nu = 0.01, target rate 1e-4).
V_CONT = 0.16811125633075466


# ----------------------------------------------------------------------------
# Independent truth for the continuous environment: brute-force prior Monte
# Carlo over theta with the exact conditional law of Y | theta (GR mixture of
# Sadigh lognormals), re-derived here in vectorised form (no env code paths).
# ----------------------------------------------------------------------------
def _cond(theta: np.ndarray, v: float) -> tuple[np.ndarray, np.ndarray]:
    theta = np.atleast_2d(theta)
    b, mm, dmu, ds = theta.T
    mags = np.arange(SPEC.m_min, SPEC.mmax_hi + 1e-9, SPEC.m_step)
    valid = mags[None, :] <= mm[:, None] + 1e-9
    w = np.exp(-b[:, None] * np.log(10.0) * (mags[None, :] - SPEC.m_min)) * valid
    w /= w.sum(1, keepdims=True)
    mu = sadigh_ln_pga_median(mags, SPEC.distance_km)[None, :] + dmu[:, None]
    sg = np.maximum(sadigh_ln_pga_sigma(mags, SPEC.sigma0, SPEC.sigma_mag_factor)[None, :] + ds[:, None], 0.08)
    z = np.log(v)
    p = (w * stats.norm.sf((z - mu) / sg)).sum(1)
    t = (w * np.exp(mu + 0.5 * sg**2) * stats.norm.cdf((mu + sg**2 - z) / sg)).sum(1)
    return p, t


def _in_support(theta: np.ndarray) -> np.ndarray:
    return (
        (theta[:, 0] >= SPEC.b_lo) & (theta[:, 0] <= SPEC.b_hi)
        & (theta[:, 1] >= SPEC.mmax_lo) & (theta[:, 1] <= SPEC.mmax_hi)
    )


@pytest.fixture(scope="module")
def prior_truth() -> tuple[float, float]:
    """P(Y > v) and E[Y 1{Y>v}] from 400k prior draws (scipy truncnorm)."""
    rng = np.random.default_rng(20251216)
    n = 400_000
    ab = ((SPEC.b_lo - SPEC.b_mean) / SPEC.b_std, (SPEC.b_hi - SPEC.b_mean) / SPEC.b_std)
    am = ((SPEC.mmax_lo - SPEC.mmax_mean) / SPEC.mmax_std, (SPEC.mmax_hi - SPEC.mmax_mean) / SPEC.mmax_std)
    th = np.column_stack([
        stats.truncnorm.rvs(*ab, loc=SPEC.b_mean, scale=SPEC.b_std, size=n, random_state=rng),
        stats.truncnorm.rvs(*am, loc=SPEC.mmax_mean, scale=SPEC.mmax_std, size=n, random_state=rng),
        rng.normal(0.0, SPEC.dmu_std, n),
        rng.normal(0.0, SPEC.dsigma_std, n),
    ])
    p, t = _cond(th, V_CONT)
    return float(p.mean()), float(t.mean())


def _check_is(theta, w, truth, label, z_tol=4.0):
    """Rao-Blackwellised IS estimates of P(Y>v) and E[Y|Y>v] against the truth.
    Tolerance: z_tol standard errors (per-draw CLT / delta method)."""
    p_true, t_true = truth
    p_c, t_c = _cond(theta, V_CONT)
    n = len(w)
    a, b = w * p_c, w * t_c
    p_hat = a.mean()
    se_p = a.std(ddof=1) / np.sqrt(n)
    assert abs(p_hat - p_true) < z_tol * se_p, (
        f"{label}: P_hat={p_hat:.6f} vs truth {p_true:.6f} ({100 * (p_hat / p_true - 1):+.1f}%), se={se_p:.2e}"
    )
    r = b.sum() / a.sum()
    se_r = np.sqrt(np.sum((b - r * a) ** 2)) / a.sum()
    r_true = t_true / p_true
    assert abs(r - r_true) < z_tol * se_r + 1e-12, (
        f"{label}: E[Y|Y>v]_hat={r:.5f} vs truth {r_true:.5f}, se={se_r:.2e}"
    )
    return p_hat


# ============================================================================
# V1: PSIS / Zhang-Stephens
# ============================================================================
@pytest.mark.parametrize("k_true", [0.2, 0.5, 0.7, 0.9, 1.2])
def test_v1_zhang_stephens_khat_recovers_gpd_shape(k_true):
    n, seeds = 1000, range(5)
    ks = []
    for s in seeds:
        x = np.sort(stats.genpareto.rvs(k_true, scale=1.0, size=n, random_state=np.random.default_rng(s)))
        k_hat, sigma_hat = _gpd_fit_zhang_stephens(x)
        ks.append(k_hat)
        assert sigma_hat > 1e-6, f"sigma_hat collapsed to {sigma_hat}"
        # External reference implementation (ArviZ, same algorithm as loo).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from arviz.stats.stats import _gpdfit

            k_az, s_az = _gpdfit(x)
        assert k_hat == pytest.approx(k_az, rel=1e-8, abs=1e-10)
        assert sigma_hat == pytest.approx(s_az, rel=1e-8)
    # Sampling error: sd(k_hat) ~ (1 + k)/sqrt(n) (GPD MLE); +0.01 for the
    # weight-10 shrinkage toward 0.5 (Vehtari App. G).
    tol = 3.0 * (1.0 + k_true) / np.sqrt(n * len(ks)) + 0.01
    assert abs(np.mean(ks) - k_true) < tol, f"k_true={k_true}: mean k_hat={np.mean(ks):.3f}"


def test_v1_psis_weights_are_pareto_smoothed_and_match_arviz():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import arviz as az

        for k_true, s in [(0.3, 1), (0.6, 2), (0.9, 3)]:
            raw = 1.0 + stats.genpareto.rvs(k_true, scale=1.0, size=4000, random_state=np.random.default_rng(s))
            res = psis_smooth(raw)
            lw_az, k_az = az.psislw(np.log(raw), reff=1.0)
            ours = res.weights / res.weights.sum()
            np.testing.assert_allclose(ours, np.exp(lw_az), rtol=1e-7)
            assert res.k_hat == pytest.approx(float(k_az), rel=1e-8)
            # Smoothing, not truncation: the M tail weights are distinct GPD
            # expected order statistics, not all equal to the threshold u.
            tail = np.sort(res.weights)[-res.n_tail:]
            assert np.unique(np.round(tail, 12)).size == res.n_tail
            # Vehtari threshold min(1 - 1/log10 S, 0.7) = 0.7 for S = 4000.
            assert res.reliable == (res.k_hat < 0.7)
        assert psis_smooth(1.0 + stats.genpareto.rvs(1.2, size=4000, random_state=np.random.default_rng(9))).reliable is False


# ============================================================================
# V2: proposals restricted to the prior support
# ============================================================================
def test_v2_truncated_gaussian_support_mass_and_draws():
    lo, hi = SPEC.prior_bounds
    rng = np.random.default_rng(0)
    cov = np.diag(SPEC.prior_scales**2)
    cov[0, 1] = cov[1, 0] = 0.6 * SPEC.b_std * SPEC.mmax_std  # correlated case
    for prop in (GaussianProposal(np.array([0.95, 7.05, 0.05, 0.0]), cov),
                 GaussianProposal(np.array([0.6, 7.4, 0.1, 0.02]), np.diag((0.5 * SPEC.prior_scales) ** 2))):
        big = prop.sample(rng, n=1_000_000)
        inside = _in_support(big)
        z_mc = inside.mean()
        se = np.sqrt(z_mc * (1 - z_mc) / big.shape[0])
        assert abs(np.exp(prop.log_support_mass(lo, hi)) - z_mc) < 4 * se + 1e-9
        draws = prop.sample_truncated(rng, 200_000, lo, hi)
        assert _in_support(draws).all()
        ref = big[inside]
        for d in range(4):  # same law as rejection from numpy draws
            ks = stats.ks_2samp(draws[:, d], ref[:50_000, d]).pvalue
            assert ks > 1e-4, f"dim {d}: KS p={ks:.2e}"


@pytest.mark.parametrize(
    "label,proposal",
    [
        ("prior-matched", GaussianProposal.from_spec(SPEC)),
        ("tail-shifted", GaussianProposal(np.array([0.85, 7.1, 0.15, 0.05]), np.diag(SPEC.prior_scales**2))),
    ],
)
def test_v2_rollout_with_proposal_is_unbiased(label, proposal, prior_truth):
    th, ws = [], []
    for s in range(3):
        env = ContinuousEpistemicEnv(spec=SPEC, rng=np.random.default_rng(1000 + s))
        for _ in range(2500):
            theta, _y, w = env.rollout_with_proposal(proposal)
            th.append(theta)
            ws.append(w)
    th, ws = np.asarray(th), np.asarray(ws)
    assert _in_support(th).all()
    # No atoms on the bounds (the clipped version put 46-53% of draws there).
    on_bound = np.mean((th[:, 0] == SPEC.b_lo) | (th[:, 0] == SPEC.b_hi)
                       | (th[:, 1] == SPEC.mmax_lo) | (th[:, 1] == SPEC.mmax_hi))
    assert on_bound < 0.001
    _check_is(th, ws, prior_truth, f"rollout {label}")


def test_v2_gpmc_ais_weights_are_unbiased(prior_truth):
    from cvar_psha.methods.gpmc_ais import run_gpmc_ais

    th, ws = [], []
    for s in range(4):
        env = ContinuousEpistemicEnv(spec=SPEC, rng=np.random.default_rng(2000 + s))
        res = run_gpmc_ais(env, V_CONT, 3000, batch_size=300, log_samples=True, eval_every=500)
        th.append(res.extras["thetas"])
        ws.append(res.extras["iws"])
    th, ws = np.concatenate(th), np.concatenate(ws)
    assert _in_support(th).all()
    _check_is(th, ws, prior_truth, "G-PMC AIS")
    # Defensive mixture contains the target itself: w <= 1/eps (Hesterberg).
    assert ws.max() <= 1.0 / 0.1 + 1e-9


def test_v2_jepa_cvar_v1_weights_are_unbiased_for_fixed_proposal(prior_truth):
    from cvar_psha.methods.jepa_cvar import run_jepa_cvar

    th, ws = [], []
    for s in range(3):
        env = ContinuousEpistemicEnv(spec=SPEC, rng=np.random.default_rng(3000 + s))
        rec = []
        orig = env.sample_y

        def sample_y(theta, _orig=orig, _rec=rec):
            _rec.append(np.atleast_2d(theta)[0].copy())
            return _orig(theta)

        env.sample_y = sample_y
        res = run_jepa_cvar(env, V_CONT, 1500, manager_lr=0.0, worker_lr=0.0,
                            std_start=0.9, std_end=0.9, eval_every=500, seed=s)
        th.append(np.asarray(rec))
        ws.append(res.metrics["samples_w"])
    th, ws = np.concatenate(th), np.concatenate(ws)
    assert _in_support(th).all()
    _check_is(th, ws, prior_truth, "JEPA-CVaR v1 (frozen proposal)")


# ============================================================================
# V16: JEPA-CVaR v1 on config_continuous.yaml replication 1
# ============================================================================
def test_v16_jepa_cvar_v1_rep1_stays_finite():
    from cvar_psha.methods.jepa_cvar import run_jepa_cvar

    # Replication 1 of run_continuous: rng seed 42 + 1000 + 2, seed=0. The
    # original code reached mean_b = -inf at step 369 and crashed at 655.
    env = ContinuousEpistemicEnv(spec=SPEC, rng=np.random.default_rng(42 + 1000 + 2))
    with np.errstate(all="ignore"):
        res = run_jepa_cvar(env, V_CONT, 2000, eval_every=500, seed=0)
    mh = res.extras["mean_history"]
    assert np.all(np.isfinite(mh))
    # The bounded coordinates of the mean cannot run away geometrically any more.
    assert np.abs(mh[:, :2]).max() < 1e3


# ============================================================================
# V3: no ground-truth CVaR reaches a method; CPO dual term is action-dependent
# ============================================================================
def _stub_runner(name, calls):
    def run(*args, **kwargs):
        calls.append((name, args, kwargs))
        tr = OnlineCVaRTracker(v95=1.0, eval_every=50)
        rng = np.random.default_rng(len(calls))
        for y in rng.lognormal(0.0, 1.0, 100):
            tr.update(float(y), 1.0)
        extras = {
            "proposal_mean": SPEC.prior_means.copy(), "proposal_cov": np.diag(SPEC.prior_scales**2),
            "tail_avg_mean": SPEC.prior_means.copy(), "final_std": SPEC.prior_scales.copy(),
            "final_beta": 0.9, "final_delta": 0.0, "frac_qp_active": 0.0,
            "final_srm": 0.0, "lambda_mean": 0.1, "spectrum": "srm_mix",
        }
        return MethodResult(name=name, metrics=tr.finalize(), final_q=None, extras=extras)

    return run


@pytest.mark.parametrize(
    "module_name,config,overrides",
    [
        ("run_continuous", "config_continuous.yaml",
         {"continuous": {"quadrature_deg_trunc": 3, "quadrature_deg_normal": 2}}),
        ("run_3node", "config_3node.yaml", {"ground_truth_n": 20000}),
        ("run_spatial", "config_spatial.yaml", {"ground_truth_n": 20000}),
    ],
)
def test_v3_drivers_do_not_pass_ground_truth_cvar(module_name, config, overrides, tmp_path, monkeypatch):
    import importlib

    from cvar_psha.experiment.io import load_config

    mod = importlib.import_module(f"cvar_psha.experiment.{module_name}")
    calls: list = []
    for attr in dir(mod):
        if attr.startswith("run_") and attr != module_name and callable(getattr(mod, attr)):
            monkeypatch.setattr(mod, attr, _stub_runner(attr, calls))
    cfg = load_config(REPO / "experiments" / config)
    for k, v in overrides.items():
        if isinstance(v, dict):
            cfg.setdefault(k, {}).update(v)
        else:
            cfg[k] = v
    cfg.update({"n_replications": 1, "budget": 100, "eval_every": 50, "output_dir": str(tmp_path)})
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        summary = getattr(mod, module_name)(cfg, None)
    true_cvar = summary["true_cvar"]
    assert calls, "no method runner was called"
    for name, args, kwargs in calls:
        assert "true_cvar" not in kwargs, f"{name} received true_cvar"
        for a in list(args) + list(kwargs.values()):
            if np.isscalar(a) and isinstance(a, (float, np.floating)):
                assert a != true_cvar, f"{name} received the ground-truth CVaR"


class _TwoArm:
    """Arm 0 never reaches the tail (it cannot move the CVaR estimate);
    arm 1 always does. Exact IS weights p/q."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.p = np.array([0.5, 0.5])
        self.drawn: list[int] = []

    @property
    def n_actions(self):
        return 2

    @property
    def prior_mass(self):
        return self.p

    def sample_from_q(self, q):
        i = int(self.rng.choice(2, p=q))
        self.drawn.append(i)
        y = 0.0 if i == 0 else 1.0 + self.rng.random()
        return i, y, self.p[i] / q[i]


def test_v3_cpo_dual_term_only_acts_through_actions_that_move_the_estimate():
    prob = _TwoArm(0)
    # A target far from the estimate forces lambda > 0 (ablation use of true_cvar).
    res = run_cvar_cpo(prob, v95=0.5, budget=400, learning_rate=0.05, dual_lr=0.05,
                       kl_coef=0.1, prior_kl_coef=0.0, true_cvar=10.0)
    assert res.extras["final_lambda"] > 1.0
    qh = res.extras["q_history"]
    drawn = np.asarray(prob.drawn)
    moved = np.abs(np.diff(qh[:, 0]))
    # Arm-0 draws have zero reward and cannot change the CVaR estimate, so the
    # policy-gradient step for them must be exactly zero.
    assert moved[drawn[:-1] == 0].max() < 1e-12, moved[drawn[:-1] == 0].max()
    assert moved[drawn[:-1] == 1].max() > 1e-6


# ============================================================================
# L4 F3: CEM-IS converges to the CE optimum q ∝ p P(Y>v | i)
# ============================================================================
class _LognormalArms:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.p = np.array([0.4, 0.3, 0.2, 0.1])
        self.mu = np.array([0.0, 0.3, 0.6, 0.9])
        self.sig = np.array([0.5, 0.6, 0.7, 0.8])

    @property
    def n_actions(self):
        return 4

    @property
    def prior_mass(self):
        return self.p

    def sample_from_q(self, q):
        i = int(self.rng.choice(4, p=q))
        return i, float(self.rng.lognormal(self.mu[i], self.sig[i])), self.p[i] / q[i]


def test_f3_cem_converges_to_cross_entropy_optimum():
    arms = _LognormalArms(0)
    v = 5.0
    q_ce = arms.p * stats.norm.sf((np.log(v) - arms.mu) / arms.sig)
    q_ce /= q_ce.sum()  # closed-form CE optimum for H = 1{Y > v} (Kurtz Eq. 7/17)
    finals = []
    for s in range(5):
        res = run_cem(_LognormalArms(s), v, budget=20_000, batch_size=2000, elite_frac=0.05, smoothing=0.7)
        finals.append(res.final_q)
    q_bar = np.mean(finals, axis=0)
    tv = 0.5 * np.abs(q_bar - q_ce).sum()
    assert tv < 0.05, f"TV(q_cem, q_CE*)={tv:.3f}; q_cem={np.round(q_bar, 3)} q*={np.round(q_ce, 3)}"


# ============================================================================
# L4 F4/F5: VaR estimated from the weighted sample; MCSE is an estimator variance
# ============================================================================
def _lognormal_is_sample(rng, n, mu=0.0, sig=1.0, shift=1.5):
    """Y ~ LN(mu, sig) target, sampled from LN(mu + shift, sig) with exact LR."""
    z = rng.normal(mu + shift, sig, n)
    w = np.exp(stats.norm.logpdf(z, mu, sig) - stats.norm.logpdf(z, mu + shift, sig))
    return np.exp(z), w


def test_f5_var_cvar_estimated_without_oracle_match_closed_form():
    alpha, mu, sig = 0.99, 0.0, 1.0
    v_true = np.exp(mu + sig * stats.norm.ppf(alpha))
    c_true = np.exp(mu + sig**2 / 2) * stats.norm.cdf(sig - stats.norm.ppf(alpha)) / (1 - alpha)
    vs, cs, s2 = [], [], []
    for s in range(60):
        y, w = _lognormal_is_sample(np.random.default_rng(s), 5000)
        v, c, m2 = weighted_var_cvar(y, w, alpha)
        vs.append(v), cs.append(c), s2.append(m2)
    vs, cs, s2 = map(np.asarray, (vs, cs, s2))
    se = cs.std(ddof=1) / np.sqrt(len(cs))
    assert abs(cs.mean() - c_true) < 4 * se + 0.01 * c_true, (cs.mean(), c_true)
    assert abs(vs.mean() - v_true) < 4 * vs.std(ddof=1) / np.sqrt(len(vs)) + 0.01 * v_true
    # F4: the reported variance must estimate the across-replication variance.
    ratio = s2.mean() / cs.var(ddof=1)
    assert 0.6 < ratio < 1.7, f"MCSE^2 / replication variance = {ratio:.3f}"

    # Through the tracker, with a deliberately WRONG threshold: the re-estimated
    # CVaR must not depend on the threshold handed to the tracker.
    y, w = _lognormal_is_sample(np.random.default_rng(99), 20000)
    for v_given in (0.5 * v_true, v_true, 1.5 * v_true):
        tr = OnlineCVaRTracker(v95=v_given, eval_every=5000)
        for yi, wi in zip(y, w):
            tr.update(float(yi), float(wi))
        m = reestimate_at_level(tr.finalize(), alpha)
        assert m["cvar"][-1] == pytest.approx(weighted_var_cvar(y, w, alpha)[1], rel=1e-12)
        assert abs(m["cvar"][-1] - c_true) < 4 * np.sqrt(m["variance"][-1])


def test_f4_tracker_variance_is_estimator_variance():
    alpha, mu, sig = 0.95, 0.0, 1.0
    v_true = np.exp(mu + sig * stats.norm.ppf(alpha))
    finals, reported = [], []
    for s in range(40):
        rng = np.random.default_rng(s)
        tr = OnlineCVaRTracker(v95=v_true, eval_every=1000)
        for yi in rng.lognormal(mu, sig, 4000):
            tr.update(float(yi), 1.0)
        m = tr.finalize()
        finals.append(m["cvar"][-1])
        reported.append(m["variance"][-1])
    ratio = np.mean(reported) / np.var(finals, ddof=1)
    assert 0.6 < ratio < 1.7, f"reported variance / replication variance = {ratio:.3g}"


# ============================================================================
# L0 seismicity
# ============================================================================
"""Audit fixes for the L0 seismicity layer (V15/F05, V10/F02, V5, F04).

Every check compares the code with an independent truth: a closed form, a known
generating parameter, scipy's bivariate-normal CDF, or a brute-force uncapped sum.
"""

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import multivariate_normal

from cvar_psha.eq_jepa.catalog import EarthquakeEvent
from cvar_psha.eq_jepa.data import (
    REF_ETAS_ALPHA,
    REF_ETAS_C_DAYS,
    REF_ETAS_P,
    CatalogWindowDataset,
    RegionGrid,
    select_triggering_history,
)
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPointProcessHead,
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
)
from cvar_psha.eq_jepa.model_pp import PointProcessHead, PPConfig, kijko_sellevoll_mmax

CATALOG = Path(__file__).resolve().parents[1] / "experiments" / "iter3" / "california_m2_catalog.csv"
M0 = 2.8


def _catalog_mags() -> np.ndarray:
    out = []
    with CATALOG.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m, la, lo, de = float(row["mag"]), float(row["lat"]), float(row["lon"]), float(row["depth"])
            if m >= M0 and 32 <= la <= 42 and -125 <= lo <= -114 and -5 <= de <= 60:
                out.append(m)
    return np.asarray(out)


def _gr_sample(n: int, b: float, mmax: float, seed: int) -> np.ndarray:
    beta = b * math.log(10.0)
    u = np.random.default_rng(seed).random(n)
    return M0 - np.log1p(-u * (1.0 - math.exp(-beta * (mmax - M0)))) / beta   # Baker Eq. 3.20 inverse


def _fit_mmax(mags: np.ndarray, steps: int = 400, lr: float = 0.05) -> PointProcessHead:
    """Gradient MLE of (b, mmax) through PointProcessHead.log_likelihood in training mode."""
    torch.manual_seed(0)
    h = PointProcessHead(PPConfig(dim=8, n_components=1))   # only the magnitude factor matters here
    h.train()
    opt = torch.optim.Adam([h.bval.bias, h.mmax_raw], lr=lr)
    m = torch.tensor(mags, dtype=torch.float32)[None]
    lon, lat, dep = torch.full_like(m, -119.0), torch.full_like(m, 37.0), torch.full_like(m, 8.0)
    mask = torch.ones_like(m, dtype=torch.bool)
    z, hz = torch.zeros(1, h.cfg.dim), torch.tensor([1.0])
    for _ in range(steps):
        ll = h.log_likelihood(h(z, hz), lon, lat, dep, m, mask, hz)
        opt.zero_grad()
        (-ll.sum() / m.shape[1]).backward()
        opt.step()
    return h


# ---------------------------------------------------------------- V15 / F05
@pytest.mark.skipif(not CATALOG.exists(), reason="repo catalogue missing")
def test_v15_catalogue_likelihood_support_and_fit():
    mags = _catalog_mags()
    assert mags.size > 19000 and abs(mags.max() - 7.2) < 1e-9
    beta = 1.0 / float(np.mean(mags - M0))
    head = PointProcessHead(PPConfig())
    head.eval()
    t = torch.tensor(mags, dtype=torch.float32)[None]
    for mm in (6.5, 7.0, 7.19, 7.2, 7.5, 8.5):
        ll = float(head.log_magnitude({"beta": torch.tensor([beta]), "mmax": torch.tensor(mm)}, t).sum())
        if mm < mags.max():
            assert ll == -math.inf, mm
        else:   # closed-form truncated-GR log-likelihood (Baker Eq. 3.19)
            ref = mags.size * math.log(beta) - beta * float(np.sum(mags - M0)) \
                - mags.size * math.log(-math.expm1(-beta * (mm - M0)))
            assert ll == pytest.approx(ref, rel=2e-5)
    fitted = float(_fit_mmax(mags, steps=150).mmax().detach())
    assert fitted >= 7.2                         # baseline code: 6.502
    assert fitted < 7.25                         # the MLE is the observed maximum
    # Baker 2022 L6169: K-S diverges when m_obs > m_min + (gamma + ln n)/beta (= 7.16 here)
    assert M0 + (0.5772 + math.log(mags.size)) * float(np.mean(mags - M0)) < mags.max()
    with pytest.raises(ValueError):
        kijko_sellevoll_mmax(mags, M0)
    assert PointProcessHead(PPConfig(dim=8, n_components=1)).set_mmax_from_catalog(mags) == pytest.approx(7.2, abs=1e-4)


def test_v15_synthetic_recovery_mle_and_kijko_sellevoll():
    true_mmax, fits, ks, smax = 7.0, [], [], []
    for seed in range(5):
        x = _gr_sample(50_000, b=0.8, mmax=true_mmax, seed=seed)
        smax.append(x.max())
        ks.append(kijko_sellevoll_mmax(x, M0))
        if seed < 3:
            fits.append(float(_fit_mmax(x, steps=120, lr=0.08).mmax().detach()))
    fits, ks, smax = map(np.asarray, (fits, ks, smax))
    assert np.all(fits >= smax[:3] - 1e-6)                # never below the data
    assert np.all(np.abs(fits - true_mmax) < 0.05)
    assert abs(ks.mean() - true_mmax) < 0.03               # bias-corrected point estimate
    assert abs(ks.mean() - true_mmax) < abs(smax.mean() - true_mmax)
    head = PointProcessHead(PPConfig(dim=8, n_components=1))
    assert head.set_mmax_from_catalog(x) == pytest.approx(ks[-1], abs=1e-4)
    assert float(head.mmax_obs) == pytest.approx(smax[-1], abs=1e-5)


def test_v15_hjepa_head_floor_and_checkpoint_compat():
    cfg = AnisotropicPPConfig(n_components=4)
    head = AnisotropicPointProcessHead(cfg)
    old_state = {k: v for k, v in head.state_dict().items() if k != "mmax_obs"}
    zs, zf, h = torch.zeros(1, cfg.dim_slow), torch.zeros(1, cfg.dim_fast), torch.tensor([7.0])
    fut = torch.tensor([[[0.5, 37.0, -119.0, 8.0, 8.9]]])          # an M8.9 above the initial range
    mask = torch.ones(1, 1, dtype=torch.bool)
    head.eval()
    with torch.no_grad():
        par = head(zs, zf, h)
        ll = head.log_likelihood(par, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4], mask, h)
    assert float(ll) == -math.inf                                  # truncated law: zero density
    head.train()
    par = head(zs, zf, h)
    ll = head.log_likelihood(par, fut[..., 2], fut[..., 1], fut[..., 3], fut[..., 4], mask, h)
    assert math.isfinite(float(ll.detach())) and float(head.mmax().detach()) >= 8.9
    # a checkpoint written before the floor existed reproduces its old mmax exactly
    fresh = AnisotropicPointProcessHead(cfg)
    fresh.load_state_dict(old_state)
    assert float(fresh.mmax().detach()) == pytest.approx(6.8 + 1.5 / (1.0 + math.exp(-0.25)), abs=1e-6)


# ---------------------------------------------------------------- V10 / F02
def _set_component(head, mx, my, smaj, smin, th):
    with torch.no_grad():
        head.mu_lon_param.fill_(mx)
        head.mu_lat_param.fill_(my)
        head.ls_maj_param.fill_(math.log(smaj))
        head.ls_min_param.fill_(math.log(smin))
        head.raw_theta_param.fill_(math.atanh(th / (0.5 * math.pi)))


def _mvn_cells(cfg, mx, my, smaj, smin, th):
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[c, -s], [s, c]])
    cov = rot @ np.diag([smaj ** 2, smin ** 2]) @ rot.T
    mvn = multivariate_normal([mx, my], cov, abseps=1e-12, releps=1e-10, maxpts=200_000)
    lon_e = np.linspace(cfg.min_lon, cfg.max_lon, cfg.n_grid_lon + 1)
    lat_e = np.linspace(cfg.min_lat, cfg.max_lat, cfg.n_grid_lat + 1)
    X, Y = np.meshgrid(lon_e, lat_e)
    F = mvn.cdf(np.stack([X.ravel(), Y.ravel()], -1)).reshape(X.shape)
    cells = np.clip(F[1:, 1:] - F[1:, :-1] - F[:-1, 1:] + F[:-1, :-1], 0.0, None).ravel()
    return cells, F[-1, -1] - F[-1, 0] - F[0, -1] + F[0, 0]


def test_v10_cell_masses_and_normaliser_vs_scipy_bvn():
    cfg = AnisotropicPPConfig(n_components=1)
    node = 0.25 * math.sqrt(0.6)          # old 3-point GL node offset in a 0.5 deg cell
    cases = []
    for smin in (0.025, 0.05, 0.1, 0.3):
        for smaj in (0.05, 0.4, 1.0):
            if smaj < smin:
                continue
            for th in (0.0, 0.35, math.pi / 4, 1.2):
                for off in (node, node / 2, 0.25):          # on a node, between nodes, on a cell edge
                    cases.append((-119.25 + off, 36.75 + off, smaj, smin, th))
    cases += [(-124.85, 41.9, 0.6, 0.05, 0.35), (-114.1, 32.1, 0.3, 0.025, 1.2), (-124.9, 37.3, 1.0, 0.025, 0.0)]
    worst_norm, worst_cell = 0.0, 0.0
    for mx, my, smaj, smin, th in cases:
        head = AnisotropicPointProcessHead(cfg)
        head.eval()
        _set_component(head, mx, my, smaj, smin, th)
        with torch.no_grad():
            par = head(torch.zeros(1, cfg.dim_slow), torch.zeros(1, cfg.dim_fast), torch.tensor([7.0]))
        ref_cells, ref_norm = _mvn_cells(cfg, mx, my, smaj, smin, th)
        norm = float(par["norm_k"][0, 0])
        cell = par["cell_k"][0, :, 0].numpy().astype(np.float64)
        p_ref = ref_cells / ref_cells.sum()
        big = p_ref > 1e-3
        worst_norm = max(worst_norm, abs(norm / ref_norm - 1.0))
        worst_cell = max(worst_cell, float(np.max(np.abs(cell[big] / p_ref[big] - 1.0))))
    assert worst_norm < 0.01, worst_norm       # baseline: 0.0014x - 2.65x
    assert worst_cell < 0.01, worst_cell       # baseline: up to 99.8% relative error


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v10_density_integrates_to_one_by_monte_carlo(seed):
    """The model density is g/Z on the domain A, g the rotated Gaussian. Brute-force MC of
    int_A g/Z = P_g(A)/Z must be 1; this component straddles the western boundary (P_g(A) ~ 0.5)."""
    cfg = AnisotropicPPConfig(n_components=1, bg_uniform_eps=0.0)
    head = AnisotropicPointProcessHead(cfg)
    head.eval()
    smaj, smin, th = 1.0, 0.025, 0.35
    _set_component(head, -124.9, 37.3, smaj, smin, th)
    with torch.no_grad():
        par = head(torch.zeros(1, cfg.dim_slow), torch.zeros(1, cfg.dim_fast), torch.tensor([7.0]))
    rng = np.random.default_rng(seed)
    n = 2_000_000
    u, v = rng.normal(0, smaj, n), rng.normal(0, smin, n)
    x = float(par["mu_lon"][0, 0]) + u * math.cos(th) - v * math.sin(th)
    y = float(par["mu_lat"][0, 0]) + u * math.sin(th) + v * math.cos(th)
    p_in = np.mean((x >= cfg.min_lon) & (x <= cfg.max_lon) & (y >= cfg.min_lat) & (y <= cfg.max_lat))
    assert 0.3 < p_in < 0.7
    assert p_in / float(par["norm_k"][0, 0]) == pytest.approx(1.0, abs=0.003)


def test_v10_gradients_finite():
    cfg = AnisotropicPPConfig(n_components=6)
    head = AnisotropicPointProcessHead(cfg)
    par = head(torch.zeros(2, cfg.dim_slow), torch.zeros(2, cfg.dim_fast), torch.tensor([7.0, 7.0]))
    (par["norm_k"].log().sum() + par["cell_k"].clamp_min(1e-12).log().sum()).backward()
    for p in (head.mu_lon_param, head.ls_min_param, head.raw_theta_param):
        assert p.grad is not None and torch.isfinite(p.grad).all()


# ---------------------------------------------------------------- V5
def test_v5_moment_channel_matches_iaspei():
    t0 = datetime(2020, 1, 1, tzinfo=timezone.utc)
    grid = RegionGrid(min_lat=32, max_lat=42, min_lon=-125, max_lon=-114)
    for m in (5.0, 6.0, 7.1):
        ev = [EarthquakeEvent(time=t0 - timedelta(days=3), latitude=37.0, longitude=-119.0, depth_km=8.0, magnitude=m)]
        item = CatalogWindowDataset(ev, grid, [t0], long_months=2)[0]
        truth = 10.0 ** (1.5 * (m + 6.07)) / 1e18      # Havskov 2010 Eq. 6.20, in 1e18 N m
        assert float(item["long_history"][-1, 1]) == pytest.approx(truth, rel=0.02)
        # same units as the H-JEPA dataset's moment channel
        ds = MultiScaleCatalogDataset(ev, [t0], long_months=2)
        assert float(ds[0]["long_history"][-1, 1]) == pytest.approx(float(item["long_history"][-1, 1]), rel=1e-5)


# ---------------------------------------------------------------- F04
def _sequence(seed: int = 1):
    rng = np.random.default_rng(seed)
    t0 = datetime(2020, 1, 1, tzinfo=timezone.utc)
    ev = [EarthquakeEvent(time=t0 - timedelta(days=float(a)), latitude=37 + rng.normal(0, .5),
                          longitude=-119 + rng.normal(0, .5), depth_km=8.0,
                          magnitude=M0 + rng.exponential(1 / math.log(10)), event_id=f"bg{i}")
          for i, a in enumerate(rng.uniform(0.1, 29.9, 40))]
    t_main = 5.0
    ev.append(EarthquakeEvent(time=t0 - timedelta(days=t_main), latitude=37.0, longitude=-119.0,
                              depth_km=8.0, magnitude=7.0, event_id="main"))
    c, q = 0.05, 0.1
    u = rng.random(3000)
    dt = c * ((1 - u * (1 - (1 + t_main / c) ** (-q))) ** (-1 / q) - 1)   # Omori aftershock delays
    for i, d in enumerate(dt):
        ev.append(EarthquakeEvent(time=t0 - timedelta(days=t_main - float(d)), latitude=37 + rng.normal(0, .1),
                                  longitude=-119 + rng.normal(0, .1), depth_km=8.0,
                                  magnitude=min(M0 + rng.exponential(1 / math.log(10)), 5.5), event_id=f"as{i}"))
    return ev, t0


def _offspring(ages, mags, horizon, alpha, c, p):
    q = p - 1.0
    A = np.asarray(ages, dtype=np.float64) + c
    return 10 ** (alpha * (np.asarray(mags) - M0)) * (c / A) ** q * (-np.expm1(-q * np.log1p(horizon / A)))


def test_f04_mainshock_kept_and_triggered_sum_vs_uncapped():
    ev, t0 = _sequence()
    cap = MultiScaleCatalogDataset(ev, [t0], horizons_days=7.0, max_events=96)[0]
    full = MultiScaleCatalogDataset(ev, [t0], horizons_days=7.0, max_events=5000)[0]
    mk_c, mk_f = cap["event_mask"].numpy(), full["event_mask"].numpy()
    assert mk_f.sum() > 3000 and mk_c.sum() == 96
    assert (cap["events"][:, 4].numpy()[mk_c] >= 7.0 - 1e-6).any()            # baseline: dropped
    # brute-force uncapped direct-offspring sum under the HKJ06 reference kernel
    kern = (REF_ETAS_ALPHA, REF_ETAS_C_DAYS, REF_ETAS_P)
    ec, ef = cap["events"].numpy()[mk_c], full["events"].numpy()[mk_f]
    frac_ref = _offspring(ec[:, 0], ec[:, 4], 7.0, *kern).sum() / _offspring(ef[:, 0], ef[:, 4], 7.0, *kern).sum()
    assert frac_ref > 0.40                                                    # baseline: 0.069 (now 0.423)
    # and under the head's own (different) initial kernel, through the model code path
    head = AnisotropicPointProcessHead(AnisotropicPPConfig())
    head.eval()
    with torch.no_grad():
        zs, zf, h = torch.zeros(1, 64), torch.zeros(1, 128), torch.tensor([7.0])
        pc = head(zs, zf, h, events=cap["events"][None], event_mask=cap["event_mask"][None])
        pf = head(zs, zf, h, events=full["events"][None], event_mask=full["event_mask"][None])
    assert float(pc["first_gen_trig"]) / float(pf["first_gen_trig"]) > 0.25  # baseline: 0.070 (now 0.287)


def test_f04_selection_unchanged_below_budget_and_legacy_dataset():
    ages = np.array([3.0, 1.0, 0.2]); mags = np.array([3.0, 4.0, 2.9])
    assert select_triggering_history(ages, mags, 7.0, 5).tolist() == [0, 1, 2]
    ev, t0 = _sequence()
    grid = RegionGrid(min_lat=32, max_lat=42, min_lon=-125, max_lon=-114)
    item = CatalogWindowDataset(ev, grid, [t0], long_months=1, horizon_days=7, max_events=96)[0]
    m = item["event_mask"].numpy()
    assert (item["events"][:, 4].numpy()[m] >= 7.0 - 1e-6).any()
    ages_kept = item["events"][:, 0].numpy()[m]
    assert np.all(np.diff(ages_kept) <= 1e-9)        # still oldest-to-newest


# ============================================================================
# L2 ground motion (BSSA14, spatial correlation)
# ============================================================================
"""Audit L2 tests against independent truth.

* V12/V14: ``ergodic_crustal_gmm`` (now BSSA14) vs OpenQuake 3.25.1 ``BooreEtAl2014``.
  Reference values were generated in the ``seismic`` env and stored in
  ``test_audit_fixes_bssa14_openquake.json`` so this test runs in the ``ml`` env.
* V8: spatial portfolio residuals vs the closed-form between/within-event covariance
  (Jayaram & Baker 2009 exponential model), an independent multivariate-normal sampler,
  and the correlated-vs-iid portfolio CVaR ordering.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from cvar_psha.eq_jepa import bssa14 as B
from cvar_psha.eq_jepa.l2_generator import ergodic_crustal_gmm
from cvar_psha.spatial_env import SpatialPortfolioEnv
from cvar_psha.spatial_ground_truth import compute_spatial_ground_truth

REF = json.loads((Path(__file__).with_name("test_audit_fixes_bssa14_openquake.json")).read_text())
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


# ============================================================================
# L3 fragility and L5 planning
# ============================================================================
"""Audit tests for area l3l5 (asset response and decisions): V6, V7, V9, L5 F5, L5 F6.

Every test compares against an independent truth: a monotonic pushover of the spring law
(V9), brute-force Monte Carlo of the window loss (V7, F5), the constrained problem's
definition evaluated by enumeration (V6) and exhaustive enumeration of the knapsack (F6).
The metric helpers only use APIs that also exist in the pre-fix code, so the same helpers
give the "before" numbers reported in CHANGES_l3l5.md.
"""

import itertools
import math
import unittest

import numpy as np
import torch

from cvar_psha.envs.asset_pomdp import ACTION_NAME_TO_ID, ACTIONS, ParticleBeliefState, PortfolioSiteSpec, apply_physical_action
from cvar_psha.eq_jepa.l3_multifidelity import AdditiveElasticHead, AssetCapacityState, MultiFidelityL3
from cvar_psha.methods.hjepa_mpc import HazardScenarioCache, HJEPAMPCConfig, TwoTimescaleHJEPAMPC

PERIODS = np.geomspace(0.04, 5.0, 40)
ALPHA = 0.99


# ----------------------------------------------------------------------------- helpers
def synthetic_cache(n: int, lam: float, seed: int, median_g: float = 0.30, sigma: float = 0.8) -> HazardScenarioCache:
    """Lognormal-amplitude spectra with a fixed spectral shape and non-uniform IS-like weights."""
    rng = np.random.default_rng(seed)
    amp = median_g * np.exp(sigma * rng.standard_normal(n))
    shape = np.where(PERIODS < 0.5, 1.0 + 1.5 * np.minimum(PERIODS / 0.15, 1.0), 2.5 * (0.5 / PERIODS) ** 0.9)
    shape[0] = 1.0
    sa = amp[:, None] * shape[None, :]
    w = rng.gamma(2.0, 0.5, size=n)
    return HazardScenarioCache(sa_g=sa, z_gm=np.zeros((n, 4)), weights=w, expected_count=lam, r_disp=None)


def single_particle_belief(state: AssetCapacityState) -> ParticleBeliefState:
    b = ParticleBeliefState(n_particles=1, seed=0)
    b.particles = [state]
    b.weights = np.array([1.0])
    return b


def empirical_cvar(w_samples: np.ndarray, alpha: float) -> float:
    """Rockafellar-Uryasev with the empirical quantile (exact for atoms)."""
    v = float(np.quantile(w_samples, alpha, method="inverted_cdf"))
    return v + float(np.mean(np.maximum(w_samples - v, 0.0))) / (1.0 - alpha)


def event_mixture_from_public_outputs(out: dict, closed: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Per-event loss mixture derived ONLY from the pre-existing outputs ``loss`` and ``p_collapse``.

    Fidelity-0 loss is E[Y | Sa] = (1 - p) y_nc + p c with c = 0.42 (closed) or 1.0, hence
    y_nc = (loss - p c) / (1 - p).  This does not use the new component keys.
    """
    c = 0.42 if closed else 1.0
    p = np.clip(np.asarray(out["p_collapse"], dtype=np.float64), 0.0, 1.0)
    loss = np.asarray(out["loss"], dtype=np.float64)
    y_nc = np.where(p < 1.0 - 1e-12, (loss - p * c) / np.maximum(1.0 - p, 1e-12), c)
    return y_nc, p, c


def simulate_window_max(
    rng: np.random.Generator,
    n_windows: int,
    lam: float,
    event_atoms: np.ndarray,
    event_probs: np.ndarray,
    atom_is_collapse: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Brute force: N ~ Poisson(lam) events per window, i.i.d. marks from a discrete law; W = max."""
    counts = rng.poisson(lam, size=n_windows)
    total = int(counts.sum())
    idx = rng.choice(len(event_atoms), size=total, p=event_probs / event_probs.sum())
    win = np.repeat(np.arange(n_windows), counts)
    w_max = np.zeros(n_windows)
    np.maximum.at(w_max, win, event_atoms[idx])
    coll = np.zeros(n_windows, dtype=bool)
    np.logical_or.at(coll, win, atom_is_collapse[idx])
    return w_max, coll


V7_CASES = (
    # (state, action, Lambda, median Sa(PGA) g, cache seed)
    (AssetCapacityState(eta=0.12, alpha_pv=-0.08, damage=0.40), "noop", 0.8, 0.30, 3),
    (AssetCapacityState(eta=0.16, alpha_pv=-0.06, damage=0.20), "noop", 0.1, 0.30, 3),
    (AssetCapacityState(eta=0.16, alpha_pv=-0.06, damage=0.20), "temporary_closure", 0.8, 0.15, 3),
)


def l5_cvar_vs_bruteforce(state: AssetCapacityState, action: str, lam: float, median_g: float, cache_seed: int,
                          mc_seeds=(0, 1, 2), n_windows=400_000):
    """Returns (code CVaR, MC CVaR mean over seeds, MC CVaR seeds, code P(collapse), MC P(collapse))."""
    l3 = MultiFidelityL3(PERIODS, seed=0)
    mpc = TwoTimescaleHJEPAMPC(None, l3, HJEPAMPCConfig(alpha=ALPHA))
    cache = synthetic_cache(300, lam, cache_seed, median_g=median_g)
    aid = ACTION_NAME_TO_ID[action]
    risk = mpc.evaluate_belief_risk(single_particle_belief(state), aid, cache)
    st_post = apply_physical_action(state, aid)
    out = l3.evaluate(cache.sa_g, st_post, fidelity=0)
    y_nc, p, c = event_mixture_from_public_outputs(out, closed=st_post.closed)
    # The no-collapse branch already books the collapse structural loss when demand >= mu_c (same rule
    # as L3's _loss_with_exposure; otherwise the structural loss is <= 0.88 open / 0.22 closed).
    # Recover it from the pre-existing ``loss_structural`` = (1 - p) s_nc + p c output.
    s_nc = np.where(p < 1.0 - 1e-12, (np.asarray(out["loss_structural"]) - p * c) / np.maximum(1.0 - p, 1e-12), c)
    nc_is_coll = s_nc >= c - 1e-9
    w = cache.weights / cache.weights.sum()
    atoms = np.concatenate([y_nc, np.full_like(y_nc, c)])
    probs = np.concatenate([w * (1.0 - p), w * p])
    flags = np.concatenate([nc_is_coll, np.ones_like(nc_is_coll)])
    cv, pc = [], []
    for s in mc_seeds:
        w_max, coll = simulate_window_max(np.random.default_rng(1000 + s), n_windows, lam, atoms, probs, flags)
        cv.append(empirical_cvar(w_max, ALPHA))
        pc.append(float(coll.mean()))
    return float(risk["cvar_alpha"]), float(np.mean(cv)), cv, float(risk["prob_collapse"]), float(np.mean(pc))


def cap_sweep_violations(belief: ParticleBeliefState, cache: HazardScenarioCache, caps) -> list[dict]:
    """For each cap: selected option vs the constrained problem solved by enumeration of the table."""
    l3 = MultiFidelityL3(PERIODS, seed=0)
    mpc = TwoTimescaleHJEPAMPC(None, l3, HJEPAMPCConfig(alpha=ALPHA))
    rows = []
    for cap in caps:
        plan = mpc.plan_meso_operational(belief, cache, cvar_cap=float(cap))
        table = plan["candidates"]
        # Truth for direct actions: independently re-evaluated risk of every direct action.
        direct = {}
        for name in ("noop", "temporary_closure", "minor_repair", "seismic_retrofit"):
            r = mpc.evaluate_belief_risk(belief, ACTION_NAME_TO_ID[name], cache)
            direct[name] = (float(r["expected_total_cost"]), float(r["cvar_alpha"]))
        sel = plan["selected_action"]
        sel_cvar = float(table[sel]["cvar_alpha"])
        any_feasible = any(cv <= cap for _, cv in direct.values()) or any(
            float(table[n]["cvar_alpha"]) <= cap for n in ("inspect_visual", "inspect_shm_ndt")
        )
        rows.append({"cap": float(cap), "selected": sel, "sel_cvar": sel_cvar, "any_feasible": any_feasible,
                     "violates": bool(any_feasible and sel_cvar > cap + 1e-12), "direct": direct, "table": table})
    return rows


def macro_cap_sweep(belief: ParticleBeliefState, cache: HazardScenarioCache, caps) -> list[dict]:
    """Annual planner (noop / minor_repair / seismic_retrofit, no closure) over a sweep of caps."""
    rows = []
    for cap in caps:
        mpc = TwoTimescaleHJEPAMPC(None, MultiFidelityL3(PERIODS, seed=0),
                                   HJEPAMPCConfig(alpha=ALPHA, macro_cvar_cap=float(cap)))
        plan = mpc.plan_macro_annual(belief, cache)
        ev = plan["evaluations"]
        sel = plan["recommended_macro_action"]
        feas = {n: r for n, r in ev.items() if float(r["cvar_alpha"]) <= cap}
        rows.append({"cap": float(cap), "selected": sel, "sel_cvar": float(ev[sel]["cvar_alpha"]),
                     "violates": bool(feas and float(ev[sel]["cvar_alpha"]) > cap + 1e-12), "feasible": feas, "table": ev})
    return rows


V6_MESO = dict(median_g=0.12, lam=0.05, damage_mean=0.10)
V6_MACRO = dict(median_g=0.08, lam=0.05, damage_mean=0.10)


def v6_setup(median_g: float, lam: float, damage_mean: float):
    belief = ParticleBeliefState(n_particles=8, eta_init=0.15, alpha_pv_init=-0.07, damage_mean=damage_mean,
                                 damage_std=0.10, seed=4)
    cache = synthetic_cache(120, lam, 11, median_g=median_g)
    mpc = TwoTimescaleHJEPAMPC(None, MultiFidelityL3(PERIODS, seed=0), HJEPAMPCConfig(alpha=ALPHA))
    cvars = sorted(float(mpc.evaluate_belief_risk(belief, a, cache)["cvar_alpha"]) for a in (0, 3, 4, 5))
    # Caps just below / above each action's CVaR, where a finite penalty trades risk for cost.
    caps = sorted({round(max(0.0, c + d), 6) for c in cvars for d in (-0.03, -0.01, -0.002, 0.001)})
    return belief, cache, caps


# ----------------------------------------------------------------------------- tests
class TestAuditL3L5(unittest.TestCase):
    # ---------------- V9
    def test_v9_collapse_ductility_matches_pushover_monotone_continuous(self) -> None:
        # Independent truth: monotonic pushover of the kinematic bilinear spring law used by sdof.py
        # (F = alpha k u + f_h, f_h = clip(f_h + (1 - alpha) k du, +-(1 - alpha) f_y)); mu at F = 0.
        for a in (-0.30, -0.12, -0.08, -0.05, -0.04):
            k, fy, du = 1.0, 1.0, 1e-4
            u, fh = 0.0, 0.0
            while True:
                fh = float(np.clip(fh + (1.0 - a) * k * du, -(1.0 - a) * fy, (1.0 - a) * fy))
                u += du
                if a * k * u + fh <= 0.0:
                    break
            mu0 = u / (fy / k)
            st = AssetCapacityState(alpha_pv=a, damage=0.0)
            self.assertAlmostEqual(st.collapse_ductility(), min(30.0, max(2.5, mu0)), delta=2e-3)

        alphas = np.arange(-0.30, 0.10, 1e-5)
        mu = np.array([AssetCapacityState(alpha_pv=float(a), damage=0.0).collapse_ductility() for a in alphas])
        self.assertTrue(np.all(np.diff(mu) >= -1e-12), "mu_c must be non-decreasing in alpha")
        self.assertLess(float(np.max(np.abs(np.diff(mu)))), 0.05, "mu_c must be continuous in alpha")
        self.assertTrue(np.all(mu <= 30.0 + 1e-12))
        # A retrofit that raises alpha (-0.03 -> 0.02) must not lower collapse capacity.
        self.assertGreaterEqual(AssetCapacityState(alpha_pv=0.02, damage=0.0).collapse_ductility(),
                                AssetCapacityState(alpha_pv=-0.03, damage=0.0).collapse_ductility())

    def test_v9_torch_fragility_path_uses_same_mu_c(self) -> None:
        torch.manual_seed(0)
        head = AdditiveElasticHead(k_lat=4, cap_dim=3).eval()
        alphas = np.array([-0.12, -0.08, -0.05, -0.04, -0.035, -0.03, -0.02, -0.01, -1e-3, -5e-5, 0.0, 0.03])
        z_b = torch.randn(len(alphas), 4)
        ln_sa = torch.full((len(alphas),), math.log(8.0))
        cap = torch.tensor([[0.2, 10.0 * a, 0.1] for a in alphas], dtype=torch.float32)
        ln_mu_c_np = torch.tensor(
            [math.log(AssetCapacityState(alpha_pv=float(a), damage=0.0).collapse_ductility()) for a in alphas],
            dtype=torch.float32,
        )
        with torch.no_grad():
            _, p_infer = head(z_b, ln_sa, cap, ln_mu_coll=None)
            _, p_eval = head(z_b, ln_sa, cap, ln_mu_coll=ln_mu_c_np)
        self.assertLess(float(torch.max(torch.abs(p_infer - p_eval))), 1e-5)

    # ---------------- V7
    def test_v7_l5_cvar_and_collapse_prob_match_bruteforce_mixture(self) -> None:
        for case in V7_CASES:
            code_cv, mc_cv, mc_seeds, code_pc, mc_pc = l5_cvar_vs_bruteforce(*case)
            spread = float(np.std(mc_seeds, ddof=1))
            # grid error <= 0.002 (two 1e-3 cells) + MC spread
            self.assertLess(abs(code_cv - mc_cv), 0.004 + 3.0 * spread, (code_cv, mc_cv, mc_seeds))
            self.assertLess(abs(code_pc - mc_pc), 0.002 + 4.0 * math.sqrt(mc_pc * (1 - mc_pc) / 1.2e6), (code_pc, mc_pc))
            self.assertGreater(code_pc, 0.0)

    # ---------------- V6
    def test_v6_selected_action_never_violates_cap_when_feasible_exists(self) -> None:
        # Annual planner: truth = min expected cost among feasible actions, else least violation.
        belief, cache, caps = v6_setup(**V6_MACRO)
        for r in macro_cap_sweep(belief, cache, caps):
            self.assertFalse(r["violates"], (r["cap"], r["selected"], r["sel_cvar"]))
            if r["feasible"]:
                best = min(r["feasible"], key=lambda n: float(r["feasible"][n]["expected_total_cost"]))
                self.assertEqual(r["selected"], best, r["cap"])
            else:
                # No feasible option: least violation.  Violations closer than cost-range / 1e6 = 2.5e-6
                # are numerical ties and are broken by cost, by design of VIOLATION_SCALE.
                self.assertLessEqual(r["sel_cvar"], min(float(v["cvar_alpha"]) for v in r["table"].values()) + 2.5e-6)

        # Operational planner (direct actions + inspect-then-act policies).
        belief, cache, caps = v6_setup(**V6_MESO)
        rows = cap_sweep_violations(belief, cache, caps)
        for r in rows:
            self.assertFalse(r["violates"], (r["cap"], r["selected"], r["sel_cvar"]))
            if r["any_feasible"]:
                # Truth: min expected cost among feasible options (enumeration of the table)
                feas = {n: v for n, v in r["table"].items() if float(v["cvar_alpha"]) <= r["cap"]}
                best = min(feas, key=lambda n: float(feas[n]["expected_total_cost"]))
                self.assertAlmostEqual(float(r["table"][r["selected"]]["expected_total_cost"]),
                                       float(feas[best]["expected_total_cost"]), places=12)
            else:
                # No feasible option: least violation, up to numerical ties (see above)
                self.assertLessEqual(r["sel_cvar"], min(float(v["cvar_alpha"]) for v in r["table"].values()) + 2.5e-6)

    # ---------------- F5
    def test_f5_inspection_policy_cvar_matches_bruteforce_policy_simulation(self) -> None:
        for median_g, lam, cap in F5_CASES:
            voi, mc = f5_policy_vs_bruteforce(median_g, lam, cap)
            mc_cv = float(np.mean(mc))
            spread = float(np.std(mc, ddof=1))
            self.assertLess(abs(voi["policy_cvar"] - mc_cv), 0.004 + 3.0 * spread,
                            (median_g, lam, voi["policy_cvar"], mc, voi["expected_post_cvar"]))

    def test_f5_belief_risk_matches_bruteforce_with_state_fixed_over_window(self) -> None:
        # Multi-particle belief, direct action: brute force draws theta_i ~ b once per window, then
        # N ~ Poisson events with marks from theta_i's loss mixture.  Also: inspecting and then taking
        # the same action on every outcome must carry the same risk as the direct action.
        for median_g, lam, cap in F5_CASES:
            l3 = MultiFidelityL3(PERIODS, seed=0)
            mpc = TwoTimescaleHJEPAMPC(None, l3, HJEPAMPCConfig(alpha=ALPHA))
            belief = ParticleBeliefState(n_particles=10, eta_init=0.15, alpha_pv_init=-0.07, damage_mean=0.35,
                                         damage_std=0.25, seed=8)
            cache = synthetic_cache(120, lam, 21, median_g=median_g)
            aid = ACTION_NAME_TO_ID["temporary_closure"]
            risk = mpc.evaluate_belief_risk(belief, aid, cache)
            w0 = belief.weights / belief.weights.sum()
            w_haz = cache.weights / cache.weights.sum()
            atoms, probs = [], []
            for p in belief.particles:
                st = apply_physical_action(p, aid)
                y_nc, pc, c = event_mixture_from_public_outputs(l3.evaluate(cache.sa_g, st, fidelity=0), closed=st.closed)
                atoms.append(np.concatenate([y_nc, np.full_like(y_nc, c)]))
                probs.append(np.concatenate([w_haz * (1 - pc), w_haz * pc]))
            mc = []
            for s in range(3):
                rng = np.random.default_rng(900 + s)
                n_win = 300_000
                part = rng.choice(len(w0), size=n_win, p=w0)
                counts = rng.poisson(lam, size=n_win)
                w_max = np.zeros(n_win)
                for i in range(len(w0)):
                    sel = np.flatnonzero(part == i)
                    tot = int(counts[sel].sum())
                    if tot:
                        idx = rng.choice(len(atoms[i]), size=tot, p=probs[i] / probs[i].sum())
                        np.maximum.at(w_max, np.repeat(sel, counts[sel]), atoms[i][idx])
                mc.append(empirical_cvar(w_max, ALPHA))
            self.assertLess(abs(risk["cvar_alpha"] - float(np.mean(mc))), 0.004 + 3.0 * float(np.std(mc, ddof=1)),
                            (median_g, lam, risk["cvar_alpha"], mc))
            voi = mpc.compute_inspection_voi(belief, ACTION_NAME_TO_ID["inspect_visual"], cache, cvar_cap=cap)
            if voi["decision_switch_prob"] == 0.0 and voi["prior_best_action"] == "temporary_closure":
                self.assertLess(abs(voi["policy_cvar"] - risk["cvar_alpha"]), 1e-6)

    # ---------------- F6
    def test_f6_knapsack_budget_counts_followups_and_is_optimal(self) -> None:
        from cvar_psha.methods.hjepa_mpc import budgeted_action_cost, solve_mckp

        # (a) Exact optimality vs exhaustive enumeration, including off-grid (expected) costs.
        rng = np.random.default_rng(0)
        for trial in range(25):
            n_s = 4
            opts = []
            for _ in range(n_s):
                site = [(0, 0.0, 0.0)]
                for a in range(1, 6):
                    site.append((a, float(rng.uniform(0.0, 0.06)), float(rng.normal(0.02, 0.03))))
                opts.append(site)
            budget = float(rng.uniform(0.02, 0.12))
            chosen, dp_last, _ = solve_mckp(opts, budget)
            best = -1e18
            for combo in itertools.product(range(6), repeat=n_s):
                cost = sum(opts[s][combo[s]][1] for s in range(n_s))
                if cost <= budget + 1e-12:
                    best = max(best, sum(opts[s][combo[s]][2] for s in range(n_s)))
            got_cost = sum(opts[s][chosen[s]][1] for s in range(n_s))
            got_gain = sum(opts[s][chosen[s]][2] for s in range(n_s))
            self.assertLessEqual(got_cost, budget + 1e-12)
            # Costs are rounded up to the 0.001 grid: optimum can only lose combos within 0.001*n_s of the budget.
            self.assertLessEqual(got_gain, best + 1e-12)
            best_tight = -1e18
            for combo in itertools.product(range(6), repeat=n_s):
                cost = sum(math.ceil(opts[s][combo[s]][1] / 0.001 - 1e-9) for s in range(n_s)) * 0.001
                if cost <= budget + 1e-12:
                    best_tight = max(best_tight, sum(opts[s][combo[s]][2] for s in range(n_s)))
            self.assertAlmostEqual(got_gain, best_tight, places=12)

        # (b) End-to-end through coordinate_portfolio_ddmac: expected spend (inspection + expected
        # follow-ups) never exceeds the budget.
        res, tables = run_portfolio_with_synthetic_tables(budget=0.08)
        exp_spend = 0.0
        for alloc in res["allocations"]:
            row = tables[alloc["site"]][alloc["action"]]
            exp_spend += ACTIONS[ACTION_NAME_TO_ID[alloc["action"]]].direct_cost + float(row.get("expected_followup_cost", 0.0))
        self.assertLessEqual(exp_spend, 0.08 + 1e-12)
        self.assertAlmostEqual(budgeted_action_cost(tables["s0"]["inspect_visual"], 1), 0.004 + 0.05)
        self.assertAlmostEqual(budgeted_action_cost(tables["s0"]["inspect_visual"], 1, "worst_case"), 0.004 + 0.18)


F5_CASES = ((0.12, 0.8, 0.5), (0.08, 0.2, 0.5))


def f5_policy_vs_bruteforce(median_g: float, lam: float, cap: float):
    """Returns (VoI dict, list of MC CVaRs of the inspect-then-act policy's unconditional window loss)."""
    l3 = MultiFidelityL3(PERIODS, seed=0)
    mpc = TwoTimescaleHJEPAMPC(None, l3, HJEPAMPCConfig(alpha=ALPHA))
    belief = ParticleBeliefState(n_particles=10, eta_init=0.15, alpha_pv_init=-0.07, damage_mean=0.35,
                                 damage_std=0.25, seed=8)
    cache = synthetic_cache(120, lam, 21, median_g=median_g)
    aid = ACTION_NAME_TO_ID["inspect_visual"]
    voi = mpc.compute_inspection_voi(belief, aid, cache, cvar_cap=cap)
    nodes, q, _, sig = mpc.build_preposterior_quadrature(belief, aid)
    # Independent policy evaluation.  Posterior weights by the Tobit likelihood written here;
    # follow-up chosen from the constrained problem's definition using evaluate_belief_risk
    # (validated against brute force in the V7 test); then brute-force window simulation of the
    # unconditional loss: per window, node k ~ q and the asset state theta_i ~ b^k are drawn ONCE
    # (the state does not change within the window), then N ~ Poisson events with i.i.d. marks
    # from theta_i's loss mixture under the follow-up a*(o_k).
    d = np.array([p.damage for p in belief.particles])
    w0 = belief.weights / belief.weights.sum()
    w_haz = cache.weights / cache.weights.sum()
    from scipy.stats import norm
    atoms_all, probs_all, pair_mass = [], [], []
    for o, qk in zip(nodes, q):
        if o <= 0.0:
            lik = norm.cdf((0.0 - d) / sig)
        elif o >= 0.98:
            lik = norm.cdf((d - 0.98) / sig)
        else:
            lik = norm.pdf((o - d) / sig)
        wk = w0 * lik
        wk = wk / wk.sum()
        bk = belief.copy()
        bk.weights = wk
        best = None
        for a in (0, 3, 4, 5):
            r = mpc.evaluate_belief_risk(bk, a, cache)
            key = (0 if r["cvar_alpha"] <= cap else 1, r["cvar_alpha"] if r["cvar_alpha"] > cap else 0.0,
                   r["expected_total_cost"])
            if best is None or key < best[0]:
                best = (key, a)
        a_k = best[1]
        for i_p, p in enumerate(belief.particles):
            st = apply_physical_action(p, a_k)
            out = l3.evaluate(cache.sa_g, st, fidelity=0)
            y_nc, pc, c = event_mixture_from_public_outputs(out, closed=st.closed)
            atoms_all.append(np.concatenate([y_nc, np.full_like(y_nc, c)]))
            probs_all.append(np.concatenate([w_haz * (1 - pc), w_haz * pc]))  # marks given (k, i)
            pair_mass.append(qk * wk[i_p])
    n_pairs = len(pair_mass)
    pair_mass_a = np.asarray(pair_mass)
    mc = []
    for s in range(3):
        rng = np.random.default_rng(500 + s)
        n_win = 300_000
        pair_of_win = rng.choice(n_pairs, size=n_win, p=pair_mass_a / pair_mass_a.sum())
        counts = rng.poisson(cache.expected_count, size=n_win)
        w_max = np.zeros(n_win)
        for k in range(n_pairs):
            sel = np.flatnonzero(pair_of_win == k)
            tot = int(counts[sel].sum())
            if tot == 0:
                continue
            idx = rng.choice(len(atoms_all[k]), size=tot, p=probs_all[k] / probs_all[k].sum())
            win = np.repeat(sel, counts[sel])
            np.maximum.at(w_max, win, atoms_all[k][idx])
        mc.append(empirical_cvar(w_max, ALPHA))
    return voi, mc


def _synthetic_tables() -> dict[str, dict[str, dict]]:
    """Per-site planner tables: inspection gains already include expected follow-up repairs/retrofits."""
    tables = {}
    for s in range(3):
        t = {}
        for a, spec in ACTIONS.items():
            t[spec.name] = {"objective": 0.30, "cvar_alpha": 0.2, "expected_total_cost": 0.30}
        # Inspection: big gain (because the follow-up retrofit/repair is included) for 0.004 direct cost,
        # but expected follow-up spend 0.05 (max 0.18).
        t["inspect_visual"].update({"objective": 0.20 - 0.01 * s, "expected_followup_cost": 0.05, "max_followup_cost": 0.18})
        t["inspect_shm_ndt"].update({"objective": 0.25, "expected_followup_cost": 0.05, "max_followup_cost": 0.18})
        t["temporary_closure"].update({"objective": 0.27})
        tables[f"s{s}"] = t
    return tables


class _StubPP:
    def sample_scenarios(self, params, batch_idx, n_draws, rng, **kw):
        return {"lat": np.full(n_draws, kw["site_lat"] + 0.1), "lon": np.full(n_draws, kw["site_lon"]),
                "depth_km": np.full(n_draws, 8.0), "mag": rng.uniform(5.0, 7.0, n_draws),
                "iw_scenario": np.ones(n_draws), "expected_count": 0.5}


def run_portfolio_with_synthetic_tables(budget: float):
    from cvar_psha.eq_jepa.l2_generator import LatentL2Generator

    tables = _synthetic_tables()
    l2 = LatentL2Generator()
    mpc = TwoTimescaleHJEPAMPC(l2, MultiFidelityL3(l2.periods, seed=0))
    sites = [PortfolioSiteSpec(name=f"s{i}", lat=34.0, lon=-118.0 + 0.1 * i) for i in range(3)]
    calls = iter(sites)

    def fake_plan(belief, cache, cvar_cap=None):
        return {"candidates": tables[next(calls).name]}

    mpc.plan_meso_operational = fake_plan  # type: ignore[assignment]
    beliefs = [ParticleBeliefState(n_particles=4, seed=i) for i in range(3)]
    res = mpc.coordinate_portfolio_ddmac(sites, beliefs, _StubPP(), {}, max_emergency_budget=budget)
    return res, tables


# ============================================================================
# Frame NLTHA solver vs OpenSees
# ============================================================================
"""Audit tests for the nonlinear frame solver ``frame_nltha_reference`` (findings F1/F2 of the filippo audit).

Independent truths used here:
  * closed-form concentrated-plasticity solutions for a single member;
  * the exact (first-order-hold state-space) solution of the condensed linear system M, C_L, K_L - K_G;
  * OpenSees 3.8 results of the concentrated-plasticity twin (frame_check/os_side.py, hinge stiffness
    n_h = 20, Newmark dt/10, 12 s free vibration), stored in ``test_audit_fixes_frame_opensees.npz``.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from cvar_psha.eq_jepa import seisgno as sg

FRAME_REF = Path(__file__).with_name("test_audit_fixes_frame_opensees.npz")


@pytest.fixture(scope="module")
def g3():
    return sg.build_rc_frame_graph(n_stories=3, n_bays=2)


@pytest.fixture(scope="module")
def ref():
    return np.load(FRAME_REF)


def _drifts(u, h):
    d = np.diff(np.concatenate([np.zeros(u.shape[:-1] + (1,)), u], axis=-1), axis=-1)
    return d / h


# --------------------------------------------------------------------------------------------- single member
def test_single_member_far_end_moment_matches_closed_form(g3):
    """End 1 rotated (monotonic to 6 kappa_y, then reversed to -6 kappa_y), end 2 held (kappa_2 = 0).

    Closed form (rigid-plastic hinge, linear kinematic hardening H = a/(1-a) 6EI/L): while end 1 yields with
    sign sigma, theta_p = (k11 kappa_1 - sigma My)/(k11 + H); s = k (kappa - [theta_p, 0]).  The far end stays
    elastic, M2 = k21 (kappa_1 - theta_p) ~ 0.45 My (the old end-by-end clipping gave ~0.97 My).
    """
    m = [i for i, mm in enumerate(g3.members) if mm.member_type == 1][0]
    mem = g3.members[m]
    EI, L, My, a = mem.ei_nm2, mem.length_m, mem.my_nm, mem.post_yield_ratio
    k11, k21 = 4 * EI / L, 2 * EI / L
    H = a / (1 - a) * 6 * EI / L
    ky = My / k11
    mdl = sg._HingedFrame(g3)
    path = np.concatenate([np.linspace(0, 6, 601)[1:], np.linspace(6, -6, 1201)[1:]]) * ky
    kap = np.zeros((1, mdl.n_mem, 2))
    thp = np.zeros((1, mdl.n_mem, 2))
    th_ref, err, m2_at_peak = 0.0, 0.0, None
    for i, k1 in enumerate(path):
        kap[0, m, 0] = k1
        s, _, thp, n_bad = mdl.return_map(kap, thp)
        assert n_bad == 0
        # closed form: elastic trial against the yield surface |s1 - H th| <= My
        xi = k11 * (k1 - th_ref) - H * th_ref
        if abs(xi) > My:
            th_ref = (k11 * k1 - np.sign(xi) * My) / (k11 + H)
        m1, m2 = k11 * (k1 - th_ref), k21 * (k1 - th_ref)
        err = max(err, abs(s[0, m, 0] - m1) / My, abs(s[0, m, 1] - m2) / My)
        if i == 599:
            m2_at_peak = s[0, m, 1] / My
    assert err < 1e-9                 # target 0.02 My; exact up to round-off
    # far-end moment at kappa_1 = 6 kappa_y: closed form 0.424 My (frame_check report table), old law 0.96 My
    assert m2_at_peak == pytest.approx(0.424, abs=0.005)


def test_member_post_yield_ratio_in_double_curvature(g3):
    """Both ends rotated equally (double curvature): M = a 6EI/L c + (1 - a) My after yield (closed form)."""
    mdl = sg._HingedFrame(g3)
    for m in (0, len(g3.members) - 1):
        mem = g3.members[m]
        K6 = 6 * mem.ei_nm2 / mem.length_m
        cy = mem.my_nm / K6
        thp = np.zeros((1, mdl.n_mem, 2))
        for c in np.linspace(0, 8 * cy, 161)[1:]:
            kap = np.zeros((1, mdl.n_mem, 2))
            kap[0, m] = c
            s, _, thp, _ = mdl.return_map(kap, thp)
            M_ref = K6 * c if c <= cy else mem.post_yield_ratio * K6 * c + (1 - mem.post_yield_ratio) * mem.my_nm
            assert s[0, m, 0] == pytest.approx(M_ref, rel=1e-9, abs=1e-9 * mem.my_nm)
            assert s[0, m, 1] == pytest.approx(M_ref, rel=1e-9, abs=1e-9 * mem.my_nm)


# --------------------------------------------------------------------------------------------- elastic
@pytest.mark.parametrize("ns", [3, 6])
def test_elastic_response_matches_exact_linear_solution(ns):
    """Small motion: the solver must reproduce the exact solution of M u'' + C_L u' + (K_L - K_G) u = -M 1 a_g
    (state space, first-order-hold input = exact for the piecewise-linear record) within 1 % on the peaks."""
    g = sg.build_rc_frame_graph(n_stories=ns, n_bays=2)
    dt = 0.02
    ag = sg.generate_synthetic_ground_motions(2, duration_s=10.0, dt=dt, pga_range_g=(0.03, 0.03), seed=11)
    out = sg.frame_nltha_reference(g, ag, dt)
    assert np.all(out["E_H"] == 0.0)                      # no hinge yielded: the test is in the elastic range
    N = ns
    Minv = 1.0 / np.diag(g.M_L)
    K = g.K_L - g.K_G
    A = np.block([[np.zeros((N, N)), np.eye(N)], [-Minv[:, None] * K, -Minv[:, None] * g.C_L]])
    Bm = np.concatenate([np.zeros(N), -np.ones(N)])[:, None]
    sysd = signal.StateSpace(A, Bm, np.hstack([np.eye(N), np.zeros((N, N))]), np.zeros((N, 1)))
    t = np.arange(ag.shape[1]) * dt
    for r in range(ag.shape[0]):
        _, u_ex, _ = signal.lsim(sysd, ag[r], t, interp=True)
        u = out["u"][r]
        assert np.max(np.abs(u[:, -1])) == pytest.approx(np.max(np.abs(u_ex[:, -1])), rel=0.01)
        idr, idr_ex = np.abs(_drifts(u, g.story_heights_arr)).max(0), np.abs(_drifts(u_ex, g.story_heights_arr)).max(0)
        np.testing.assert_allclose(idr, idr_ex, rtol=0.01)
        assert np.sqrt(np.mean((u[:, -1] - u_ex[:, -1]) ** 2)) < 0.02 * np.sqrt(np.mean(u_ex[:, -1] ** 2))


# --------------------------------------------------------------------------------------------- OpenSees
def _run_padded(g, acc, dt, pad_s, **kw):
    acc_p = np.concatenate([acc, np.zeros((acc.shape[0], int(round(pad_s / dt))))], axis=1)
    out = sg._frame_nltha_core(g, acc_p, dt, **kw)
    n = acc.shape[1]
    d = _drifts(out["u"], g.story_heights_arr)
    return out, np.abs(d[:, :n]).max(axis=1), d[:, -50:].mean(axis=1)


@pytest.mark.parametrize("lev", ["moderate", "high"])
def test_time_histories_match_opensees_twin(g3, ref, lev):
    """3-story frame, R = 2.0 (4 records) and R = 3.5 (3 records, one collapse), vs OpenSees n_h = 20.

    Like for like (same hinge stiffness n_h = 20): per-story peak IDR within 2 %, residual drift within
    0.02 % (absolute), identical collapse flags.  Production model (rigid-plastic hinges = n_h -> inf):
    per-story peak IDR within 5 % and median within 3 % of the same OpenSees results.
    """
    dt, pad = float(ref["dt"]), float(ref["pad_s"])
    acc = ref[f"{lev}_acc"]
    os_idr, os_res, os_coll = ref[f"{lev}_os_idr"], ref[f"{lev}_os_res"], ref[f"{lev}_os_coll"]
    out, idr, res = _run_padded(g3, acc, dt, pad, hinge_stiffness_factor=20.0, diagnostics=True)
    np.testing.assert_array_equal(out["collapsed"], os_coll)
    ok = ~os_coll
    np.testing.assert_allclose(idr[ok], os_idr[ok], rtol=0.02)
    np.testing.assert_allclose(res[ok], os_res[ok], atol=2e-4)
    assert int(out["nan_collapse_count"][0]) == 0
    out_p, idr_p, _ = _run_padded(g3, acc, dt, pad)
    np.testing.assert_array_equal(out_p["collapsed"], os_coll)
    ratio = idr_p[ok] / os_idr[ok]
    assert np.max(np.abs(ratio - 1.0)) < 0.05
    assert abs(np.median(ratio) - 1.0) < 0.03


def _story_push(g, U, nh=None):
    mdl = sg._HingedFrame(g, True, nh)
    N, n = mdl.N, mdl.n
    W = g.m_tot_kg * sg.G_ACCEL
    tol = mdl.tolerances(W)
    free = np.r_[np.zeros(N, bool), np.ones(n - N, bool)]
    x = np.zeros((1, n))
    thp = np.zeros((1, mdl.n_mem, 2))
    V = np.zeros((len(U), N))
    jres = 0.0
    for k, u in enumerate(U):
        x[0, :N] = u
        x, _, thp, ok = mdl.static_solve(x, thp, np.zeros((1, n)), free, tol)
        assert ok[0]
        f = mdl.internal(x, thp)[0][0]
        V[k] = np.cumsum(f[:N][::-1])[::-1] / W
        jres = max(jres, float(np.max(np.abs(f[N:]) / mdl.my_joint)))
    return V, jres


def test_story_push_matches_opensees_twin(g3, ref):
    """Single-story monotonic pushes to 4 % drift (floors prescribed, joints in equilibrium): story shear within
    2 % of the OpenSees peak at every point, joint moment residual at solver tolerance.  The old solver was
    13-42 % too strong on these pushes (frame_check report, single-story push table)."""
    for s in range(3):
        V, jres = _story_push(g3, ref[f"story{s + 1}_U"], 20.0)
        o = ref[f"story{s + 1}_os_V"]
        assert np.max(np.abs(V[:, s] - o)) < 0.02 * np.max(o)
        assert jres < 1e-8
        Vr, _ = _story_push(g3, ref[f"story{s + 1}_U"])          # production rigid-plastic hinge
        assert np.max(np.abs(Vr[:, s] - o)) < 0.02 * np.max(o)


def test_cyclic_push_matches_opensees_twin(g3, ref):
    """First-mode cyclic protocol (+-0.5, 1, 2, 3 % roof drift): base shear within 5 % of the OpenSees peak."""
    V, jres = _story_push(g3, ref["cyc_U"], 20.0)
    o = ref["cyc_os_Vb"]
    assert np.max(np.abs(V[:, 0] - o)) < 0.05 * np.max(np.abs(o))
    assert jres < 1e-8


# --------------------------------------------------------------------------------------------- invariants
def test_joint_equilibrium_and_energy_balance(g3, ref):
    """Joint moment balance (incl. the small joint rotational inertia) at solver tolerance during the run; at rest
    after free vibration the member-end moments, recomputed here from the end state with an independently
    written incidence, sum to ~0 at every joint.  Energy: E_I = E_K + E_D + E_S + E_H + E_G."""
    dt, pad = float(ref["dt"]), float(ref["pad_s"])
    out, _, _ = _run_padded(g3, ref["moderate_acc"][:2], dt, pad, diagnostics=True)
    assert np.max(out["_joint_residual_max"]) < 1e-8
    # independent recomputation of the joint moment sums at the end (structure at rest)
    N, ncl = g3.n_stories, g3.n_bays + 1
    x, thp = out["_x_end"], out["_thp_end"]
    msum = np.zeros((x.shape[0], N * ncl))
    for mi, mem in enumerate(g3.members):
        zi, zj = g3.node_story[mem.node_i], g3.node_story[mem.node_j]
        ui = x[:, zi - 1] if zi > 0 else 0.0
        uj = x[:, zj - 1]
        th_i = x[:, N + (zi - 1) * ncl + mem.node_i % ncl] if zi > 0 else 0.0
        th_j = x[:, N + (zj - 1) * ncl + mem.node_j % ncl]
        psi = (uj - ui) / mem.length_m if mem.member_type == 0 else 0.0
        kap = np.stack([th_i - psi, th_j - psi], axis=1) - thp[:, mi]
        s = kap @ (mem.ei_nm2 / mem.length_m * np.array([[4.0, 2.0], [2.0, 4.0]]))
        if zi > 0:
            msum[:, (zi - 1) * ncl + mem.node_i % ncl] += s[:, 0]
        msum[:, (zj - 1) * ncl + mem.node_j % ncl] += s[:, 1]
    # dynamic joint balance with the joint rotational inertia J = m_joint (0.1 m)^2
    J = np.asarray(g3.node_masses_kg) * 0.1 ** 2
    assert np.max(np.abs(msum + J[None] * out["_a_end"][:, N:])) < 1e-6 * np.max(g3.my_mem)
    # the inertial joint moment itself is small (undamped rotational modes, as in the OpenSees twin)
    assert np.max(np.abs(msum)) < 0.02 * np.max(g3.my_mem)
    E = out
    gap = E["E_I"] - (E["E_K"] + E["E_D"] + E["E_S"] + E["E_H"] + E["E_G"])
    assert np.max(np.abs(gap)) < 1e-6 * np.max(np.abs(E["E_I"]))
    assert np.all(E["E_H"][:, -1] > 0.0) and np.all(E["E_D"][:, -1] > 0.0)


def test_collapse_flag_and_returned_keys(g3, ref):
    """collapsed <=> some story IDR reached the cap during the record; residual = cap for collapsed records;
    public keys and shapes unchanged; single-record input returns scalars."""
    acc = ref["high_acc"]
    out = sg.frame_nltha_reference(g3, acc, float(ref["dt"]))
    keys = {"u", "v", "acc_tot", "E_I", "E_K", "E_D", "E_S", "E_H", "E_G", "story_idr", "max_idr", "mu_d",
            "collapsed", "peak_floor_accel_g", "base_shear_ratio", "residual_idr", "hysteretic_energy_ratio",
            "nan_collapse_count"}
    assert set(out) == keys
    np.testing.assert_array_equal(out["collapsed"], out["max_idr"] >= 0.08)
    assert np.all(out["residual_idr"][out["collapsed"]] == 0.08)
    assert out["u"].shape == (acc.shape[0], acc.shape[1], 3)
    one = sg.frame_nltha_reference(g3, acc[0], float(ref["dt"]))
    assert isinstance(one["mu_d"], float) and isinstance(one["collapsed"], bool)
    np.testing.assert_allclose(one["u"], out["u"][0], rtol=1e-9, atol=1e-12)


# JEPA models and JEPA-CVaR
# ============================================================================
"""Audit JEPA layer (F4, F5, F12, F19, F20, F22, F23, F24, F25) against independent truths:
quadrature CVaR, brute-force prior Monte Carlo, scipy numerical integration of HKJ06 Eq. 22,
simulate-and-recover ETAS, grid integration of the target density, closed forms."""
import math as _math
from datetime import datetime as _dt, timedelta as _td, timezone as _tz

import yaml as _yaml

# Quadrature truth of experiments/config_continuous.yaml at alpha = 0.99 (P(Y > v) = 1e-4 / nu).
CVAR_CONT = 0.215315


def _v2_kwargs():
    return dict(batch_size=300, cov_inflation=1.15, defensive_eps=0.1, jepa_train_every=16,
                enable_hierarchical=True, mixture_window=6, tilt_cap=1.0, eval_every=500)


def test_jepa_f4_v2_cvar_at_estimated_var_matches_quadrature():
    """F4: v2 drew Y | theta from one lognormal with GR-averaged (mu, sigma); CVaR_0.99 at its
    own estimated VaR was -10.0% +- 0.5% (5 seeds). It must match the quadrature truth."""
    from cvar_psha.methods.jepa_cvar import run_jepa_cvar_v2

    cs = []
    for s in range(5):
        env = ContinuousEpistemicEnv(spec=SPEC, rng=np.random.default_rng(42 + 1000 * (s + 1) + 3))
        with np.errstate(all="ignore"):
            res = run_jepa_cvar_v2(env, V_CONT, 20000, seed=s, enable_joint_tilt=True, use_psis=True, **_v2_kwargs())
        _v, c, _ = weighted_var_cvar(res.metrics["samples_y"], res.metrics["samples_w"], 0.99)
        cs.append(c)
    cs = np.asarray(cs)
    se = cs.std(ddof=1) / np.sqrt(len(cs))
    assert abs(cs.mean() - CVAR_CONT) < 4 * se + 0.005 * CVAR_CONT, (cs.mean(), se)
    assert abs(cs.mean() / CVAR_CONT - 1) < 0.03


def _v2_samples(seeds, budget, tilt):
    from cvar_psha.methods.jepa_cvar import run_jepa_cvar_v2

    out = []
    for s in seeds:
        env = ContinuousEpistemicEnv(spec=SPEC, rng=np.random.default_rng(5000 + s))
        with np.errstate(all="ignore"):
            res = run_jepa_cvar_v2(env, V_CONT, budget, seed=s, enable_joint_tilt=tilt, use_psis=False,
                                   log_samples=True, **_v2_kwargs())
        out.append((res.extras["thetas"], res.extras["ys"], res.extras["iws"]))
    return out


def test_jepa_f5_v2_theta_weights_are_unbiased(prior_truth):
    """F5: windowed DM weights (draw from q_b, divide by the window mixture) were -22.5% +- 1.8%
    biased on P(Y > v) (20 seeds x 3000). Rao-Blackwellised estimate vs brute-force prior MC."""
    p_true, _ = prior_truth
    est = []
    for th, _y, w in _v2_samples(range(20), 3000, tilt=False):
        thc = np.column_stack([np.clip(th[:, 0], SPEC.b_lo, SPEC.b_hi), np.clip(th[:, 1], SPEC.mmax_lo, SPEC.mmax_hi), th[:, 2:]])
        est.append(np.mean(w * _cond(thc, V_CONT)[0]))  # w = 0 off the support; clipping only avoids NaN
    est = np.asarray(est)
    se = est.std(ddof=1) / np.sqrt(len(est))
    assert abs(est.mean() - p_true) < 4 * se, (est.mean(), p_true, se)


def test_jepa_f4_f5_v2_joint_estimator_is_unbiased(prior_truth):
    """F4 + F5 with the joint (theta, ln Y) tilt: plain IS estimates of P(Y > v) and E[Y 1{Y>v}]
    (no Rao-Blackwellisation, no PSIS) against brute-force prior MC."""
    p_true, t_true = prior_truth
    ps, ts = [], []
    for _th, y, w in _v2_samples(range(10), 6000, tilt=True):
        ps.append(np.mean(w * (y > V_CONT)))
        ts.append(np.mean(w * y * (y > V_CONT)))
    for est, truth in ((np.asarray(ps), p_true), (np.asarray(ts), t_true)):
        se = est.std(ddof=1) / np.sqrt(len(est))
        assert abs(est.mean() - truth) < 4 * se, (est.mean(), truth, se)


def test_jepa_f22_background_draws_follow_bg_cell_probs():
    """F22: background scenarios were drawn uniformly in the disc/region while their weight assumes
    the bg_cell_probs density (P(top cell) 0.036 vs 0.254 in the disc). Weighted moments vs a
    0.005-degree grid integral of bg_cell_probs[cell(x)] (restricted to the disc)."""
    from cvar_psha.eq_jepa.model_hjepa import AnisotropicPointProcessHead, AnisotropicPPConfig

    cfg = AnisotropicPPConfig(n_components=3, bg_uniform_eps=1.0, dim_slow=4, dim_fast=4)
    torch.manual_seed(0)
    head = AnisotropicPointProcessHead(cfg)
    r0 = np.random.default_rng(1)
    lons = np.concatenate([r0.normal(-118.3, 0.3, 4000), r0.normal(-117.2, 0.2, 1500), r0.uniform(-125, -114, 500)])
    lats = np.concatenate([r0.normal(34.2, 0.3, 4000), r0.normal(33.6, 0.2, 1500), r0.uniform(32, 42, 500)])
    head.set_historical_spatial_prior(lons, lats, smoothing=0.5)
    K = 3
    par = {"logw": torch.zeros(1, K), "mu_lon": torch.tensor([[-120.0, -121.0, -122.0]]),
           "mu_lat": torch.tensor([[38.0, 39.0, 40.0]]), "ls_maj": torch.full((1, K), _math.log(0.3)),
           "ls_min": torch.full((1, K), _math.log(0.1)), "theta": torch.zeros(1, K),
           "mu_dep": torch.full((1, K), 8.0), "ls_dep": torch.full((1, K), _math.log(5.0)),
           "beta": torch.tensor([2.3]), "mmax": torch.tensor(7.5), "total": torch.tensor([10.0])}
    bgp = head.bg_cell_probs.numpy().astype(float)

    def cell_of(x, y):
        i = np.clip(((y - cfg.min_lat) / (cfg.max_lat - cfg.min_lat) * cfg.n_grid_lat).astype(int), 0, cfg.n_grid_lat - 1)
        j = np.clip(((x - cfg.min_lon) / (cfg.max_lon - cfg.min_lon) * cfg.n_grid_lon).astype(int), 0, cfg.n_grid_lon - 1)
        return i * cfg.n_grid_lon + j

    h = 0.005
    gx, gy = np.meshgrid(np.arange(cfg.min_lon + h / 2, cfg.max_lon, h), np.arange(cfg.min_lat + h / 2, cfg.max_lat, h))
    gx, gy = gx.ravel(), gy.ravel()
    site_lat, site_lon, R = 34.0, -118.0, 150.0
    cl = _math.cos(_math.radians(site_lat))
    top = int(np.argmax(bgp))
    for use_disc in (True, False):
        dens = bgp[cell_of(gx, gy)]
        if use_disc:
            dens = dens * (np.hypot((gx - site_lon) * 111.32 * cl, (gy - site_lat) * 110.57) <= R)
        dens /= dens.sum()
        truth = {"lon": (dens * gx).sum(), "lat": (dens * gy).sum(), "top": dens[cell_of(gx, gy) == top].sum()}
        kw = dict(site_lat=site_lat, site_lon=site_lon, local_radius_km=R) if use_disc else \
            dict(site_lat=None, site_lon=None, local_radius_km=None)
        outs = [head.sample_scenarios(par, 0, 20000, np.random.default_rng(100 + s), min_engineering_mag=None, **kw)
                for s in range(2)]
        x = np.concatenate([o["lon"] for o in outs])
        y = np.concatenate([o["lat"] for o in outs])
        w = np.concatenate([o["iw_scenario"] for o in outs])
        assert all(o["n_approx_fallback"] == 0 for o in outs)
        for key, f in (("lon", x), ("lat", y), ("top", (cell_of(x, y) == top).astype(float))):
            m = np.sum(w * f) / np.sum(w)
            se = np.sqrt(np.sum((w / w.sum()) ** 2 * (f - m) ** 2))
            assert abs(m - truth[key]) < 4 * se + 1e-4, (use_disc, key, m, truth[key], se)


_ETAS_GRID_KW = dict(min_lat=34.0, max_lat=36.0, min_lon=-118.0, max_lon=-116.0, n_lat=4, n_lon=4,
                     magnitude_edges=(2.8, 3.5, 4.5, 5.5, 8.5))


def test_jepa_f19_etaslite_matches_numerical_eq22():
    """F19: ETASLite put all offspring in the parent's magnitude bin, used rate x horizon instead
    of the Omori integral and an unnormalised kernel (total 12.6 vs 4.9 expected for one M6
    parent; bin [2.8, 3.5) got 0). Compare with scipy integration of HKJ06 Eq. 22."""
    from scipy import integrate
    from cvar_psha.eq_jepa.baselines import ETASLiteBaseline, powerlaw_rect_mass
    from cvar_psha.eq_jepa.catalog import EarthquakeEvent
    from cvar_psha.eq_jepa.data import RegionGrid

    grid = RegionGrid(**_ETAS_GRID_KW)
    K, ALPHA, P, C, B = 0.12, 0.8, 1.18, 0.0035, 1.0
    m_par, age, hor, lat_p, lon_p = 6.0, 1.0, 7.0, 35.1, -116.9
    issue = _dt(2000, 4, 10, tzinfo=_tz.utc)
    et = ETASLiteBaseline(grid, k=K, alpha=ALPHA, c_days=C, p=P, mu_s=0.0, b=B,
                          in_window_cascade=False, decluster_background=False)  # first generation (Eq. 22)
    out = et.fit_predict([EarthquakeEvent(issue - _td(days=age), lat_p, lon_p, 8.0, m_par)], hor, issue_time=issue)
    d = 0.5 + 0.006 * 0.01 * 10 ** (0.5 * m_par)
    cl = _math.cos(_math.radians(lat_p))
    tm = integrate.quad(lambda s: (P - 1) * C ** (P - 1) / (s + C) ** P, age, age + hor, epsabs=1e-14, epsrel=1e-12)[0]
    beta = B * _math.log(10)
    norm = 1 - _math.exp(-beta * (8.0 - 2.8))

    def f(yy, xx):
        return d / (2 * _math.pi * (xx * xx + yy * yy + d * d) ** 1.5)

    for cell in (10, 13, 14):
        i, j = divmod(cell, 4)
        x1, x2 = (-118 + 0.5 * j - lon_p) * 111.32 * cl, (-118 + 0.5 * (j + 1) - lon_p) * 111.32 * cl
        y1, y2 = (34 + 0.5 * i - lat_p) * 110.57, (34 + 0.5 * (i + 1) - lat_p) * 110.57
        xs = sorted([x1, x2] + ([0.0] if x1 < 0 < x2 else []))
        ys = sorted([y1, y2] + ([0.0] if y1 < 0 < y2 else []))
        space = sum(integrate.dblquad(f, a, b, c_, d_, epsabs=1e-13, epsrel=1e-11)[0]
                    for a, b in zip(xs[:-1], xs[1:]) for c_, d_ in zip(ys[:-1], ys[1:]))
        for mb, (lo, hi) in enumerate(zip(grid.magnitude_edges[:-1], grid.magnitude_edges[1:])):
            pm = (_math.exp(-beta * (lo - 2.8)) - _math.exp(-beta * (min(hi, 8.0) - 2.8))) / norm
            truth = K * 10 ** (ALPHA * (m_par - 2.8)) * tm * space * pm
            assert out[cell, mb] == pytest.approx(truth, rel=1e-6, abs=1e-12), (cell, mb)
    assert powerlaw_rect_mass(-1e7, 1e7, -1e7, 1e7, 0.7) == pytest.approx(1.0, abs=1e-6)


def _simulate_etas(seed, T, mu, K, mu0, alpha=0.8, p=1.18, c=0.0035, b=1.0, mmax=8.0, d0=0.5, fd=0.006):
    """Branching simulation of the ETES model on the 4 x 4 test grid (independent of baselines.py)."""
    rng = np.random.default_rng(seed)
    beta = b * _math.log(10)

    def gr(n):
        return 2.8 - np.log1p(-rng.random(n) * (1 - _math.exp(-beta * (mmax - 2.8)))) / beta

    n0 = rng.poisson(mu * T)
    cell = rng.choice(16, size=n0, p=mu0)
    ii, jj = np.divmod(cell, 4)
    t = rng.uniform(0, T, n0)
    la = 34 + 0.5 * (ii + rng.random(n0))
    lo = -118 + 0.5 * (jj + rng.random(n0))
    m = gr(n0)
    acc = [(t, la, lo, m)]
    while t.size:
        par = np.repeat(np.arange(t.size), rng.poisson(K * 10 ** (alpha * (m - 2.8))))
        if par.size == 0:
            break
        tk = t[par] + c * ((1 - rng.random(par.size)) ** (-1 / (p - 1)) - 1)
        d = d0 + fd * 0.01 * 10 ** (0.5 * m[par])
        r = d * np.sqrt(1 / (1 - rng.random(par.size)) ** 2 - 1)
        ang = 2 * _math.pi * rng.random(par.size)
        lak = la[par] + r * np.sin(ang) / 110.57
        lok = lo[par] + r * np.cos(ang) / (111.32 * np.cos(np.radians(la[par])))
        ok = tk < T
        t, la, lo, m = tk[ok], lak[ok], lok[ok], gr(int(ok.sum()))
        acc.append((t, la, lo, m))
    return [np.concatenate(z) for z in zip(*acc)]


def test_jepa_f19_etaslite_recovers_simulated_etas_parameters():
    """F19: K was a fixed constant. ML fit of (mu_s, k) on simulated ETES catalogues with known
    parameters (4 seeds, 1500 days): mean estimates within 3 pooled standard errors."""
    from cvar_psha.eq_jepa.baselines import ETASLiteBaseline
    from cvar_psha.eq_jepa.catalog import EarthquakeEvent
    from cvar_psha.eq_jepa.data import RegionGrid

    grid = RegionGrid(**_ETAS_GRID_KW)
    T0 = _dt(2000, 1, 1, tzinfo=_tz.utc)
    MU, K, T = 1.0, 0.12, 1500.0
    mu0 = np.array([4, 1, 1, 1, 1, 6, 1, 1, 1, 1, 3, 1, 1, 1, 1, 2], float)
    mu0 /= mu0.sum()
    ks, mus, sek, semu = [], [], [], []
    for seed in range(1, 5):
        t, la, lo, m = _simulate_etas(seed, T, MU, K, mu0)
        evs = [EarthquakeEvent(T0 + _td(days=float(a)), float(b_), float(c_), 8.0, float(d_))
               for a, b_, c_, d_ in zip(t, la, lo, m)]
        fi = ETASLiteBaseline(grid).fit(evs, T0, T0 + _td(days=T), background_probs=mu0)
        ks.append(fi["k"]); mus.append(fi["mu_s"]); sek.append(fi["se_k"]); semu.append(fi["se_mu_s"])
    n = len(ks)
    assert abs(np.mean(ks) - K) < 3 * np.sqrt(np.mean(np.square(sek)) / n), (ks, sek)
    assert abs(np.mean(mus) - MU) < 3 * np.sqrt(np.mean(np.square(semu)) / n), (mus, semu)


def test_jepa_f20_historical_rate_divides_by_window_length():
    """F20: the rate divided by the first-to-last event span (here 9 d instead of 100 d)."""
    from cvar_psha.eq_jepa.baselines import HistoricalRateBaseline
    from cvar_psha.eq_jepa.catalog import EarthquakeEvent
    from cvar_psha.eq_jepa.data import RegionGrid

    grid = RegionGrid(**_ETAS_GRID_KW)
    t_start = _dt(2010, 1, 1, tzinfo=_tz.utc)
    issue = t_start + _td(days=100)
    hist = [EarthquakeEvent(t_start + _td(days=90 + k), 34.2, -117.8, 5.0, 3.0) for k in range(10)]
    r = HistoricalRateBaseline(grid, smoothing=0.0).fit_predict(hist, 7.0, issue_time=issue, history_start=t_start)
    assert r[grid.cell_index(hist[0]), 0] == pytest.approx(10 / 100 * 7.0)
    assert r.sum() == pytest.approx(10 / 100 * 7.0)


def _months(y0, m0, n):
    return [_dt(y0 + (m0 - 1 + i) // 12, (m0 - 1 + i) % 12 + 1, 1, tzinfo=_tz.utc).isoformat() for i in range(n)]


def _write_train_setup(d, drop_after=None, seed=0):
    rng = np.random.default_rng(seed)
    t0 = _dt(2009, 1, 1, tzinfo=_tz.utc)
    rows = []
    for k in range(400):
        t = t0 + _td(days=float(rng.uniform(0, 3 * 365)))
        lat, lon, dep, mag = rng.uniform(33, 35), rng.uniform(-119, -117), rng.uniform(2, 15), 2.8 + rng.exponential(0.43)
        if drop_after is not None and t >= drop_after:
            continue
        rows.append(f"{t.isoformat()},{lat:.4f},{lon:.4f},{dep:.2f},{mag:.2f},e{k}")
    csv_p = d / "cat.csv"
    csv_p.write_text("time,latitude,longitude,depth_km,magnitude,event_id\n" + "\n".join(rows) + "\n")
    cfg = {"catalog": {"source": "local", "csv": str(csv_p)},
           "grid": {"min_lat": 33.0, "max_lat": 35.0, "min_lon": -119.0, "max_lon": -117.0, "n_lat": 2, "n_lon": 2,
                    "magnitude_edges": [2.8, 3.5, 4.5, 8.5]},
           "training": {"issue_times": _months(2010, 1, 12),
                        "windows": {"history_days": 30, "long_months": 12, "max_events": 32},
                        "batch_size": 4, "epochs": 2, "lr": 1e-3, "horizons": [1, 7], "seed": 3},
           "testing": {"issue_times": _months(2011, 1, 4)},
           "model": {"dim": 16}, "output_dir": str(d / "out")}
    cfg_p = d / "cfg.yaml"
    cfg_p.write_text(_yaml.safe_dump(cfg))
    return cfg_p, d / "out"


def test_jepa_f23_train_time_split_seeded_and_heldout_forecasts(tmp_path):
    """F23: train.py wrote an in-sample forecast averaged over a shuffled training batch, with no
    seed (two identical runs differed). Now: identical reruns, one file per held-out issue time
    and horizon, and events at or after a test issue time change neither the trained weights
    nor the forecasts issued up to that time (no leakage)."""
    from cvar_psha.eq_jepa import train as tr

    def run(sub, drop_after=None):
        d = tmp_path / sub
        d.mkdir()
        cfg_p, out = _write_train_setup(d, drop_after)
        tr.main(["--config", str(cfg_p)])
        files = {f.name: f.read_text() for f in sorted(out.glob("forecast_*.dat"))}
        sd = torch.load(out / "model.pt", weights_only=False)["state_dict"]
        return files, sd

    f1, sd1 = run("a")
    f2, sd2 = run("b")
    cut = _dt(2011, 3, 1, tzinfo=_tz.utc)
    f3, sd3 = run("c", drop_after=cut)
    assert len(f1) == 4 * 2 and all(n.startswith("forecast_2011") for n in f1)
    assert f1 == f2
    assert all(torch.equal(sd1[k], sd2[k]) and torch.equal(sd1[k], sd3[k]) for k in sd1)
    for name, txt in f1.items():
        if name[len("forecast_"):len("forecast_") + 13] <= cut.strftime("%Y%m%dT%H%M"):
            assert f3[name] == txt, name


def test_jepa_f12_target_encoder_eval_mode_and_byol_ema_schedule():
    """F12: target encoder ran with dropout (two target passes differed); EMA momentum constant.
    BYOL #L100: tau_k = 1 - (1 - tau_base)(cos(pi k / K) + 1) / 2."""
    from cvar_psha.eq_jepa.model import EQJEPA, EQJEPAConfig

    torch.manual_seed(0)
    model = EQJEPA(EQJEPAConfig(4, 3, dim=16))
    model.train()
    B = 3
    batch = {"events": torch.randn(B, 10, 5), "event_mask": torch.ones(B, 10, dtype=torch.bool),
             "long_history": torch.rand(B, 12, 2)}
    with torch.no_grad():
        assert torch.equal(model.encode(batch, target=True), model.encode(batch, target=True))
        assert not torch.equal(model.encode(batch), model.encode(batch))  # online dropout still active
    for p in model.parameters():
        p.data.add_(0.1 * torch.randn_like(p))
    online = [p.detach().clone() for p in model.events.parameters()]
    before = [q.detach().clone() for q in model.target_events.parameters()]
    k, Kt, tb = 30, 100, model.cfg.ema_tau
    model.update_target(k, Kt)
    tau = 1 - (1 - tb) * (np.cos(np.pi * k / Kt) + 1) / 2
    for o, b_, q in zip(online, before, model.target_events.parameters()):
        torch.testing.assert_close(q, tau * b_ + (1 - tau) * o)
    snap = [q.detach().clone() for q in model.target_events.parameters()]
    model.update_target(Kt, Kt)  # tau = 1 at the end of training
    assert all(torch.equal(a, q) for a, q in zip(snap, model.target_events.parameters()))


def test_jepa_f12_hjepa_target_branch_uses_ema_head():
    """F12: the H-JEPA target branch used the online pp_head anchors/kernel for comp_act."""
    from cvar_psha.eq_jepa.model_hjepa import AnisotropicPPConfig, TwoScaleHJEPA, TwoScaleHJEPAConfig

    torch.manual_seed(0)
    pp = AnisotropicPPConfig(dim_slow=8, dim_fast=16, n_components=6)
    model = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=8, dim_fast=16, heads=2, layers=1, pp=pp))
    model.train()
    B, E = 2, 12
    g = torch.Generator().manual_seed(1)
    ev = torch.stack([torch.rand(B, E, generator=g) * 20, 33 + 4 * torch.rand(B, E, generator=g),
                      -121 + 4 * torch.rand(B, E, generator=g), 10 * torch.rand(B, E, generator=g),
                      2.8 + 2 * torch.rand(B, E, generator=g)], -1)
    args = (ev, torch.ones(B, E, dtype=torch.bool), torch.rand(B, 120, 2, generator=g), torch.rand(B, 9, generator=g))
    with torch.no_grad():
        t1 = model.encode(*args, target=True)
        on1 = model.encode(*args)
        model.pp_head.mu_lon_param.add_(0.7)
        model.pp_head.raw_alpha_etas.add_(1.0)
        t2 = model.encode(*args, target=True)
        on2 = model.encode(*args)
    assert all(torch.equal(a, b) for a, b in zip(t1, t2))  # target: EMA copy, no dropout
    assert not torch.allclose(on1[1], on2[1])
    # old checkpoints (no tgt_pp_head) still load strictly; the target head starts as the online head
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("tgt_pp_head.")}
    fresh = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=8, dim_fast=16, heads=2, layers=1, pp=pp))
    fresh.load_state_dict(state)
    assert torch.equal(fresh.tgt_pp_head.mu_lon_param, model.pp_head.mu_lon_param)


def test_jepa_f24_collapse_diagnostics_keys_and_closed_forms():
    """F24: the degenerate branch returned 'mean_cosine', the main branch
    'mean_abs_centered_cosine', and the uncentred mean cosine of design note §10.2 was missing."""
    from cvar_psha.eq_jepa.model_hjepa import latent_collapse_diagnostics

    rng = np.random.default_rng(0)
    n, d = 400, 128
    iso = latent_collapse_diagnostics(rng.standard_normal((n, d)))
    assert set(iso) == set(latent_collapse_diagnostics(rng.standard_normal((2, d))))
    assert iso["mean_abs_centered_cosine"] == pytest.approx(np.sqrt(2 / (np.pi * d)), rel=0.05)
    assert iso["participation_ratio"] == pytest.approx(d / (1 + d / n), rel=0.05)  # Marchenko-Pastur
    a = 2.0
    shifted = latent_collapse_diagnostics(a + rng.standard_normal((n, d)))
    assert shifted["mean_cosine"] == pytest.approx(a * a / (a * a + 1), abs=0.01)


def test_jepa_f25_moment_target_is_training_period_release():
    """F25: the moment-rate target 1.26e19 was a full-catalogue (2000-2024) figure including the
    test years; the default must be the 2006-2018 training-period release."""
    import csv as _csv
    from cvar_psha.eq_jepa.model_hjepa import AnisotropicPPConfig, observed_moment_rate_nm_yr

    tot = 0.0
    with open(REPO / "results/l0_l3/data/california_catalog_declustered_vetted.csv", encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            yr, m = int(row["Time"][:4]), float(row["Magnitude"])
            lat, lon = float(row["Latitude"]), float(row["Longitude"])
            if 2006 <= yr <= 2018 and m >= 2.8 and 32 <= lat <= 42 and -125 <= lon <= -114:
                tot += 10 ** (1.5 * m + 9.1)
    assert AnisotropicPPConfig().target_moment_rate_nm_yr == pytest.approx(tot / 13.0, rel=0.005)
    assert observed_moment_rate_nm_yr([5.0, 6.0], 2.0) == pytest.approx((10 ** 16.6 + 10 ** 18.1) / 2)
