"""Unit tests for GatedEvolutionaryAgent (L4), multi-step rollout MPC (L5), and Semantic Configurator."""
from __future__ import annotations

import json
import time
import unittest

import numpy as np

from cvar_psha.core.scoring import ElicitableRiskEstimate
from cvar_psha.envs.asset_pomdp import (
    ACTION_NAME_TO_ID,
    ACTIONS,
    ParticleBeliefState,
    SeismicAssetPOMDP,
)
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.methods.evolutionary_agent import (
    DiagnosticInspector,
    DiagnosticThresholds,
    GatedEvolutionaryAgent,
)
from cvar_psha.methods.hjepa_mpc import (
    HJEPAMPCConfig,
    HazardScenarioCache,
    TwoTimescaleHJEPAMPC,
)
from cvar_psha.methods.hjepa_pipeline_is import EpistemicHJEPAConfig
from cvar_psha.methods.llm_configurator import (
    JEVTwoModelCascadeConfigurator,
    OllamaConfiguratorClient,
    extract_json_payload,
)
from cvar_psha.mcp_server import handle_jsonrpc_message


def _synthetic_pipeline_result(
    cvar_alpha: float = 0.42,
    cvar_se: float = 0.04,
    fz_score: float = 0.35,
    ess_total: float = 240.0,
    ess_tail: float = 18.0,
    psis_k_hat: float = 0.28,
    hf_calls: int = 120,
    total_draws: int = 600,
    cost: float = 900.0,
) -> dict:
    rep = ElicitableRiskEstimate(
        alpha=0.99,
        var_alpha=0.28,
        cvar_alpha=cvar_alpha,
        prob_collapse=0.05,
        mean_loss=0.03,
        fz_score=fz_score,
        ess_total=ess_total,
        ess_tail=ess_tail,
        psis_k_hat=psis_k_hat,
        psis_reliable=psis_k_hat <= 0.50,
        cvar_se=cvar_se,
        ci95_low=cvar_alpha - 1.96 * cvar_se,
        ci95_high=cvar_alpha + 1.96 * cvar_se,
        collapse_pinned=False,
        compute_cost_units=cost,
    )
    return {
        "report": rep,
        "hf_calls": hf_calls,
        "total_draws": total_draws,
    }


class TestAgenticEvolutionAndRollout(unittest.TestCase):
    def test_diagnostic_inspector_flags_failure_modes(self) -> None:
        inspector = DiagnosticInspector(
            DiagnosticThresholds(min_ess_ratio=0.15, max_psis_k_hat=0.50, max_hf_fraction=0.55)
        )
        bad_res = _synthetic_pipeline_result(
            ess_total=40.0,   # 40 / 600 = 0.066 < 0.15 -> ESS_COLLAPSE
            ess_tail=4.0,     # < 8.0 -> LOW_TAIL_ESS
            psis_k_hat=0.68,  # > 0.50 -> PSIS_HEAVY_TAIL
            hf_calls=400,     # 400 / 600 = 0.666 > 0.55 -> HF_BUDGET_OVERUSE
            cvar_se=0.11,     # > 0.075 -> HIGH_CVAR_SE
        )
        diag = inspector.inspect(bad_res)
        self.assertFalse(diag.passed_hard_gates)
        self.assertIn("ESS_COLLAPSE", diag.failure_modes)
        self.assertIn("PSIS_HEAVY_TAIL", diag.failure_modes)
        self.assertIn("HF_BUDGET_OVERUSE", diag.failure_modes)
        self.assertIn("LOW_TAIL_ESS", diag.failure_modes)
        self.assertIn("HIGH_CVAR_SE", diag.failure_modes)

        good_res = _synthetic_pipeline_result()
        good_diag = inspector.inspect(good_res)
        self.assertTrue(good_diag.passed_hard_gates)
        self.assertEqual(good_diag.failure_modes, ())

    def test_gated_evolutionary_agent_recovers_from_heavy_tail_and_rejects_unsafe(self) -> None:
        # Synthetic evaluator: overly aggressive max_eps_tilt > 1.50 triggers PSIS k_hat > 0.50;
        # sharpening hf_prob_max lowers compute cost while keeping SE small.
        def mock_eval(cfg: EpistemicHJEPAConfig) -> dict:
            rng = np.random.default_rng(cfg.seed)
            over_tilted = cfg.max_eps_tilt > 1.50 and cfg.defensive_eps < 0.16
            k_hat = 0.62 if over_tilted else 0.24
            ess_tot = 55.0 if over_tilted else 260.0
            hf_frac = 0.5 * (cfg.hf_prob_floor + cfg.hf_prob_max)
            hf_calls = int(600 * hf_frac)
            cost = 600.0 + 8.0 * hf_calls
            cvar_val = 0.44 + float(rng.normal(0.0, 0.008))
            se_val = 0.032 + 0.005 * max(0.0, 0.35 - cfg.hf_prob_max)
            return _synthetic_pipeline_result(
                cvar_alpha=cvar_val,
                cvar_se=se_val,
                fz_score=0.31,
                ess_total=ess_tot,
                ess_tail=16.0,
                psis_k_hat=k_hat,
                hf_calls=hf_calls,
                total_draws=600,
                cost=cost,
            )

        unsafe_start = EpistemicHJEPAConfig(
            defensive_eps=0.08,
            max_eps_tilt=1.75,
            hf_prob_floor=0.06,
            hf_prob_max=0.65,
            seed=10,
        )
        agent = GatedEvolutionaryAgent(seed=42)
        summary = agent.evolve(unsafe_start, mock_eval, n_generations=2, max_candidates_per_gen=3)

        self.assertFalse(summary["baseline_diagnostic"]["passed_hard_gates"])
        self.assertTrue(summary["promoted_diagnostic"]["passed_hard_gates"])
        self.assertLessEqual(summary["promoted_diagnostic"]["psis_k_hat"], 0.50)
        self.assertGreaterEqual(summary["promoted_diagnostic"]["ess_ratio"], 0.15)
        self.assertNotEqual(summary["promoted_name"], "baseline_incumbent")

    def test_configurator_guardrails_clamp_adversarial_json(self) -> None:
        def adversarial_transport(prompt: str, json_mode: bool) -> str:
            if not json_mode:
                return "Certified situation summary."
            if "damage_mean" in prompt:
                return json.dumps({"damage_mean": 99.0, "damage_std": -5.0})
            if "macro_cvar_cap" in prompt:
                return json.dumps(
                    {
                        "alpha": 1.5,
                        "macro_cvar_cap": 0.12,
                        "meso_cvar_cap": 0.90,  # exceeds macro_cvar_cap!
                        "max_emergency_budget": -1.0,
                    }
                )
            return json.dumps(
                {
                    "candidates": [
                        {
                            "defensive_eps": 0.0001,
                            "max_eps_tilt": 50.0,
                            "max_zgm_tilt": -2.0,
                            "hf_prob_floor": 0.80,
                            "hf_prob_max": 0.10,
                            "apply_psis": True,
                        }
                    ]
                }
            )

        client = OllamaConfiguratorClient(transport_fn=adversarial_transport)
        prior = client.parse_inspection_note_to_prior("Severe spalling at bent cap.")
        self.assertEqual(prior["damage_mean"], 0.90)
        self.assertEqual(prior["damage_std"], 0.03)

        prof = client.parse_stakeholder_risk_profile("Zero tolerance hospital corridor.")
        self.assertEqual(prof["alpha"], 0.995)
        self.assertEqual(prof["macro_cvar_cap"], 0.12)
        self.assertLessEqual(prof["meso_cvar_cap"], prof["macro_cvar_cap"])
        self.assertEqual(prof["max_emergency_budget"], 0.02)

        hyps = client.propose_diagnostic_hypotheses({"ess_ratio": 0.08})
        self.assertEqual(len(hyps), 1)
        self.assertGreaterEqual(float(hyps[0]["defensive_eps"]), 0.05)
        self.assertLessEqual(float(hyps[0]["max_eps_tilt"]), 2.00)
        self.assertGreaterEqual(float(hyps[0]["hf_prob_max"]), float(hyps[0]["hf_prob_floor"]) + 0.05)

        offline_client = OllamaConfiguratorClient(endpoint="http://127.0.0.1:1/unreachable", timeout_s=0.05)
        rep_txt = offline_client.draft_situation_report({"cvar_alpha": 0.072, "selected_action": "minor_repair"})
        self.assertIn("0.072", rep_txt)
        self.assertIn("minor_repair", rep_txt)

    def test_multi_step_meso_rollout_prefers_persistent_repair_over_repeated_closure(self) -> None:
        l2 = LatentL2Generator()
        l3 = MultiFidelityL3(l2.periods, seed=0)
        ctrl = TwoTimescaleHJEPAMPC(
            l2,
            l3,
            HJEPAMPCConfig(alpha=0.99, meso_cvar_cap=0.08, dual_penalty_lambda=6.0, rollout_horizon=4),
        )
        # Sustained post-mainshock sequence cache where a damaged bridge violates CVaR_0.99 > 0.08 under noop
        swarm_cache = HazardScenarioCache.from_catastrophic_rupture(
            l2,
            mag_range=(6.2, 6.9),
            r_epi_range_km=(12.0, 35.0),
            expected_count=0.45,
            n_draws=160,
            seed=11,
        )
        belief = ParticleBeliefState(
            n_particles=32, eta_init=0.20, alpha_pv_init=-0.06, damage_mean=0.48, damage_std=0.05, seed=3
        )

        t_start = time.perf_counter()
        plan_3 = ctrl.plan_meso_rollout(belief, [swarm_cache] * 3, dt_days=30.0)
        elapsed_rollout = time.perf_counter() - t_start
        self.assertLess(elapsed_rollout, 0.25)

        plan_1 = ctrl.plan_meso_rollout(belief, swarm_cache, horizon=1)
        plan_4 = ctrl.plan_meso_rollout(belief, [swarm_cache] * 4, dt_days=30.0)
        plan_4_no_insp = ctrl.plan_meso_rollout(belief, [swarm_cache] * 4, dt_days=30.0, include_inspections=False)

        self.assertEqual(plan_1["rollout_horizon"], 1)
        self.assertEqual(plan_3["rollout_horizon"], 3)
        self.assertEqual(plan_4["rollout_horizon"], 4)
        self.assertNotIn("inspect_visual", plan_4_no_insp["candidates"])
        self.assertNotIn("inspect_shm_ndt", plan_4_no_insp["candidates"])
        self.assertAlmostEqual(
            plan_4["candidates"]["minor_repair"]["objective"],
            plan_4_no_insp["candidates"]["minor_repair"]["objective"],
            places=8,
        )
        # Exact transition invariance: noop and temporary_closure share identical next-step belief
        self.assertEqual(
            plan_4["candidates"]["noop"]["continuation_value"],
            plan_4["candidates"]["temporary_closure"]["continuation_value"],
        )
        self.assertIn(plan_4["selected_action"], [s.name for s in ACTIONS.values()])
        # Over 4 sustained swarm steps, temporary_closure's continuation cost accumulates while
        # minor_repair/seismic_retrofit lowers damage across all 3 continuation steps.
        close_cont = plan_4["candidates"]["temporary_closure"]["continuation_value"]
        repair_cont = plan_4["candidates"]["minor_repair"]["continuation_value"]
        self.assertLess(repair_cont, close_cont)

        # Closed-loop POMDP smoke check
        env = SeismicAssetPOMDP(
            true_initial_state=AssetCapacityState(eta=0.20, alpha_pv=-0.06, damage=0.45),
            belief_seed=5,
            env_seed=9,
        )
        act_id = plan_4["selected_action_id"]
        if act_id in (ACTION_NAME_TO_ID["inspect_visual"], ACTION_NAME_TO_ID["inspect_shm_ndt"]):
            obs = env.observe_inspection(act_id)
            self.assertIsNotNone(obs)

    def test_cloud_markdown_fences_model_normalization_and_mcp_server(self) -> None:
        # 1. Markdown fences (e.g. gemma4:cloud) and <think> traces parse cleanly
        fenced = "<think>Analyzing note...</think>\n```json\n{\"damage_mean\": 0.44, \"damage_std\": 0.11}\n```"
        parsed = extract_json_payload(fenced)
        self.assertEqual(parsed["damage_mean"], 0.44)
        self.assertEqual(parsed["damage_std"], 0.11)

        # 2. Direct ollama.com endpoint normalizes ':cloud' / '-cloud' suffixes
        direct_gemma = OllamaConfiguratorClient(model="gemma4:cloud", endpoint="https://ollama.com/api/chat")
        self.assertEqual(direct_gemma.resolve_model(), "gemma4:31b")
        direct_gpt = OllamaConfiguratorClient(model="gpt-oss:120b-cloud", endpoint="https://ollama.com/v1/chat/completions")
        self.assertEqual(direct_gpt.resolve_model(), "gpt-oss:120b")

        # 3. GatedEvolutionaryAgent evaluates semantic Configurator proposals alongside structural operators
        def fenced_transport(prompt: str, json_mode: bool) -> str:
            return (
                "```json\n"
                + json.dumps(
                    {
                        "candidates": [
                            {
                                "defensive_eps": 0.20,
                                "max_eps_tilt": 1.20,
                                "max_zgm_tilt": 0.24,
                                "hf_prob_floor": 0.03,
                                "hf_prob_max": 0.56,
                                "weight_aware_hf_gate": True,
                                "crossfit_cv_beta": True,
                                "k_tilt": 2,
                                "ridge_zgm": 2.0,
                            }
                        ]
                    }
                )
                + "\n```"
            )

        cfg_client = OllamaConfiguratorClient(model="gemma4:cloud", transport_fn=fenced_transport)
        evo_agent = GatedEvolutionaryAgent(seed=17, configurator=cfg_client)
        evo_res = evo_agent.evolve(
            EpistemicHJEPAConfig(seed=5),
            eval_fn=lambda c: _synthetic_pipeline_result(
                cvar_se=0.028 if c.weight_aware_hf_gate else 0.045,
                fz_score=0.29 if c.crossfit_cv_beta else 0.35,
            ),
            n_generations=1,
            max_candidates_per_gen=3,
        )
        self.assertGreaterEqual(evo_res["llm_proposals_evaluated"], 1)

        # 4. Certified MCP server JSON-RPC 2.0 round-trip
        init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init_resp)
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "eqjepa-certified-psha")

        tools_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert tools_resp is not None
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertIn("evaluate_site_pomdp_rollout", tool_names)
        self.assertIn("parse_inspection_memo", tool_names)

        call_resp = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "evaluate_site_pomdp_rollout", "arguments": {"site_index": 0, "damage_mean": 0.45}},
            }
        )
        assert call_resp is not None
        self.assertFalse(call_resp["result"]["isError"])
        rollout_out = json.loads(call_resp["result"]["content"][0]["text"])
        self.assertEqual(rollout_out["site"], "Ridgecrest_Hwy178_Overpass")
        self.assertIn(rollout_out["selected_action"], [s.name for s in ACTIONS.values()])

    def test_jev_two_model_cascade_accept_and_escalate(self) -> None:
        s2_calls = {"count": 0}

        def s1_transport(prompt: str, json_mode: bool) -> str:
            if "DRAFT_REPORT" in prompt:
                if "0.9999" in prompt:
                    return json.dumps({"verdict": "FAIL", "confidence": 0.95, "ungrounded_claims": ["0.9999"]})
                return json.dumps({"verdict": "PASS", "confidence": 0.93, "ungrounded_claims": []})
            if "routine intact" in prompt:
                return json.dumps(
                    {"damage_mean": 0.05, "damage_std": 0.05, "confidence": 0.94, "verdict": "ACCEPT", "ambiguity_flags": []}
                )
            return json.dumps(
                {
                    "damage_mean": 0.45,
                    "damage_std": 0.20,
                    "confidence": 0.58,
                    "verdict": "ESCALATE",
                    "ambiguity_flags": ["conflicting_sensor_vs_visual"],
                }
            )

        def s2_transport(prompt: str, json_mode: bool) -> str:
            s2_calls["count"] += 1
            if not json_mode:
                return "<think>Re-grounding sitrep...</think>- Grounded CVaR: 0.8917\n- Action: inspect_shm_ndt"
            return "<think>Deliberating over conflicting sensor cues...</think>" + json.dumps(
                {"damage_mean": 0.52, "damage_std": 0.18}
            )

        cascade = JEVTwoModelCascadeConfigurator(
            system1_model="gemma4:cloud",
            system2_model="kimi-k3.1-pro:cloud",
            accept_confidence_threshold=0.82,
            system1_transport_fn=s1_transport,
            system2_transport_fn=s2_transport,
        )

        # Case 1: High-confidence routine memo -> accepted by System-1 without invoking System-2
        p_easy = cascade.parse_inspection_note_to_prior("Bridge walkdown: routine intact deck and bearings.")
        self.assertEqual(p_easy["damage_mean"], 0.05)
        self.assertEqual(s2_calls["count"], 0)
        self.assertFalse(cascade.cascade_log[-1]["escalated"])

        # Case 2: Ambiguous memo -> escalated to System-2 with CoT saved
        p_hard = cascade.parse_inspection_note_to_prior("Conflicting acoustic spike vs surface pad.")
        self.assertEqual(p_hard["damage_mean"], 0.52)
        self.assertEqual(s2_calls["count"], 1)
        self.assertTrue(cascade.cascade_log[-1]["escalated"])
        self.assertIn("Deliberating", cascade.cascade_log[-1]["system2_thinking"])

        # Case 3: JEV sitrep verifier catches fabricated number 0.9999 and escalates to System-2
        summary = {"cvar_alpha": 0.8917, "selected_action": "inspect_shm_ndt"}
        ver_ok = cascade.verify_situation_report("- Certified CVaR: 0.8917 (inspect_shm_ndt)", summary)
        self.assertTrue(ver_ok["accepted_draft"])
        self.assertFalse(ver_ok["escalated"])

        ver_bad = cascade.verify_situation_report("- Fabricated CVaR: 0.9999 (inspect_shm_ndt)", summary)
        self.assertFalse(ver_bad["accepted_draft"])
        self.assertTrue(ver_bad["escalated"])
        self.assertIn("0.8917", ver_bad["final_report"])

    def test_clef_systemone_zero_token_decision_cascade(self) -> None:
        s2_calls = {"count": 0}

        def mock_systemone(state: object, questions: dict) -> dict:
            st_str = json.dumps(state)
            if "intact" in st_str:
                return {
                    "model": "clef",
                    "answers": {
                        "damage_severity": {"type": "score", "probabilities": {"0": 0.94, "1": 0.05, "2": 0.01, "3": 0.0, "4": 0.0}},
                        "hidden_or_conflicting": {"type": "noul", "noul": 0.03},
                        "triage_route": {"type": "choice", "choice": "accept", "probabilities": {"accept": 0.97, "escalate": 0.03}},
                    },
                    "usage": {"input_tokens": 180, "output_tokens": 0},
                }
            return {
                "model": "clef",
                "answers": {
                    "damage_severity": {"type": "score", "probabilities": {"0": 0.03, "1": 0.27, "2": 0.67, "3": 0.02, "4": 0.01}},
                    "hidden_or_conflicting": {"type": "noul", "noul": 0.987},
                    "triage_route": {"type": "choice", "choice": "escalate", "probabilities": {"accept": 0.01, "escalate": 0.99}},
                },
                "usage": {"input_tokens": 220, "output_tokens": 0},
            }

        def mock_s2(prompt: str, json_mode: bool) -> str:
            s2_calls["count"] += 1
            return "<think>Resolving conflicting 0.58g drift vs visual...</think>" + json.dumps(
                {"damage_mean": 0.48, "damage_std": 0.19}
            )

        cascade = JEVTwoModelCascadeConfigurator(
            system1_model="clef:cloud",
            system2_model="kimi-k3.1-pro:cloud",
            systemone_transport_fn=mock_systemone,
            system2_transport_fn=mock_s2,
        )
        self.assertTrue(cascade.use_systemone_api)

        p_intact = cascade.parse_inspection_note_to_prior("Bridge columns completely intact.")
        self.assertLess(p_intact["damage_mean"], 0.08)
        self.assertEqual(s2_calls["count"], 0)
        self.assertEqual(cascade.cascade_log[-1]["system1_output_tokens"], 0)

        p_conflict = cascade.parse_inspection_note_to_prior("Conflicting 0.58g sensor spike and hidden PT.")
        self.assertEqual(p_conflict["damage_mean"], 0.48)
        self.assertEqual(s2_calls["count"], 1)
        self.assertTrue(cascade.cascade_log[-1]["escalated"])
        self.assertIn("noul_conflict", ",".join(cascade.cascade_log[-1]["escalation_reasons"]))


if __name__ == "__main__":
    unittest.main()
