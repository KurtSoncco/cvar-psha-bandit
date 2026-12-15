"""Audit L4 (tail-risk estimation) regression tests against independent truths.

Findings covered: V1 (PSIS), V2 (clipped-proposal IS), V3 (ground-truth
leakage / CPO dual term), V16 (JEPA-CVaR NaN), L4 F3 (CEM-IS likelihood
ratio), L4 F4/F5 (oracle VaR, "estimator variance").
"""

from __future__ import annotations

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
