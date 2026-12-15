"""Audit tests for area l3l5 (asset response and decisions): V6, V7, V9, L5 F5, L5 F6.

Every test compares against an independent truth: a monotonic pushover of the spring law
(V9), brute-force Monte Carlo of the window loss (V7, F5), the constrained problem's
definition evaluated by enumeration (V6) and exhaustive enumeration of the knapsack (F6).
The metric helpers only use APIs that also exist in the pre-fix code, so the same helpers
give the "before" numbers reported in CHANGES_l3l5.md.
"""
from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
