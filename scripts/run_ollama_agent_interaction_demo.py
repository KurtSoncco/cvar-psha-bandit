"""End-to-End Live Verification of Ollama Cloud LLM <-> Certified H-JEPA PSHA Stack.

Demonstrates all four LeCun Configurator & Closed-Loop Evolutionary interactions
across installed Ollama Cloud models (e.g. ``gemma4:cloud``, ``deepseek-v4.1-flash:cloud``,
``kimi-k3.1-pro:cloud``, ``gpt-oss:120b-cloud``) while preserving Invariants I1--I5:

  1. **Unstructured Field Inspection Memo -> Bayesian Particle Belief Prior**
     (``parse_inspection_note_to_prior`` -> ``ParticleBeliefState``)
  2. **Natural-Language Stakeholder Risk Directive -> Bounded L5 POMDP-MPC Rollout**
     (``parse_stakeholder_risk_profile`` -> ``TwoTimescaleHJEPAMPC.plan_meso_rollout``)
  3. **Closed-Loop L4 Diagnostic Telemetry -> Bounded Evolutionary Hypothesis & Gatekeeper**
     (``GatedEvolutionaryAgent`` + ``OllamaConfiguratorClient`` audited by PSIS k_hat <= 0.50 & ESS >= 0.15)
  4. **Certified Metrics JSON -> Engineering Situation Report**
     (``draft_situation_report`` + numerical grounding verification)
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import torch
import yaml

from cvar_psha.envs.asset_pomdp import CALIFORNIA_10SITE_PORTFOLIO, ParticleBeliefState
from cvar_psha.eq_jepa.l2_generator import NeuralL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
from cvar_psha.eq_jepa.model_hjepa import (
    AnisotropicPPConfig,
    MultiScaleCatalogDataset,
    TwoScaleHJEPA,
    TwoScaleHJEPAConfig,
    load_california_catalog_csv,
)
from cvar_psha.methods.evolutionary_agent import GatedEvolutionaryAgent
from cvar_psha.methods.hjepa_mpc import HJEPAMPCConfig, HazardScenarioCache, TwoTimescaleHJEPAMPC
from cvar_psha.methods.hjepa_pipeline_is import EpistemicHJEPAConfig, run_hjepa_mfis_pipeline
from cvar_psha.methods.llm_configurator import OllamaConfiguratorClient


FIELD_INSPECTION_NOTE = (
    "Post-M6.4 foreshock bridge walkdown at Ridgecrest Hwy 178 Overpass (Bent 3): "
    "Observed diagonal shear cracking up to 2.5 mm width and localized concrete cover "
    "spalling at upper column plastic-hinge zone; longitudinal rebar visible without "
    "buckling. Internal core state uncertain pending ultrasonic NDT."
)

STAKEHOLDER_DIRECTIVE = (
    "Caltrans District 9 Emergency Lifeline Directive: Hwy 178 serves as the primary "
    "hospital evacuation corridor to China Lake. Enforce strict 99.5% tail-risk protection, "
    "cap annual macro CVaR at 0.22 and 30-day operational window CVaR at 0.065, and "
    "authorize up to 11% emergency portfolio budget."
)


def _load_stack(cfg: dict[str, Any], out_dir: Path):
    raw_events = load_california_catalog_csv(cfg["catalog_csv"], declustered_only=False)
    pp_cfg = AnisotropicPPConfig(
        dim_slow=int(cfg["phase1_l0"]["dim_slow"]),
        dim_fast=int(cfg["phase1_l0"]["dim_fast"]),
        n_components=int(cfg["phase1_l0"]["n_components"]),
        bg_uniform_eps=0.14,
    )
    hj = TwoScaleHJEPA(TwoScaleHJEPAConfig(dim_slow=pp_cfg.dim_slow, dim_fast=pp_cfg.dim_fast, pp=pp_cfg))
    ckpt = out_dir / "checkpoints" / "l0_hjepa_v4.pt"
    hj.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    hj.eval()

    seed = int(cfg["seed"])
    l2 = NeuralL2Generator(spectra_npz_path=cfg["spectra_npz"], seed=seed)
    l3 = MultiFidelityL3(l2.periods, seed=seed)
    l3.calibrate_lf_surrogate(l2, n_calib=320, epochs=180, target_fidelity=2, seed=seed + 10)

    crisis_dates = [
        datetime(2019, 6, 25, 0, 0, tzinfo=timezone.utc),
        datetime(2019, 7, 5, 0, 0, tzinfo=timezone.utc),
        datetime(2019, 7, 7, 0, 0, tzinfo=timezone.utc),
    ]
    ds = MultiScaleCatalogDataset(raw_events, crisis_dates, horizons_days=7.0, max_events=256)
    with torch.no_grad():
        par_quiet = hj.decode_intensity({k: v.unsqueeze(0) for k, v in ds[0].items()})
        par_jul5 = hj.decode_intensity({k: v.unsqueeze(0) for k, v in ds[1].items()})
        par_jul7 = hj.decode_intensity({k: v.unsqueeze(0) for k, v in ds[2].items()})
    return hj, l2, l3, par_quiet, par_jul5, par_jul7


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    cfg = yaml.safe_load(Path("experiments/agentic_psha/config.yaml").read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])

    from cvar_psha.methods.llm_configurator import PREFERRED_CLOUD_MODELS

    probe_client = OllamaConfiguratorClient()
    available_models = probe_client.list_available_models()
    cloud_models = [
        m for m in available_models
        if (m.endswith(":cloud") or m.endswith("-cloud")) and not m.lower().startswith("clef")
    ]
    models_to_benchmark = cloud_models[:4] if cloud_models else list(PREFERRED_CLOUD_MODELS[:4])
    print(f"[1/4] Discovered Ollama Cloud models: {models_to_benchmark}", flush=True)

    print("[2/4] Loading certified California H-JEPA L0-L3 physical world model...", flush=True)
    hj, l2, l3, par_quiet, par_jul5, par_jul7 = _load_stack(cfg, out_dir)
    rc_site = CALIFORNIA_10SITE_PORTFOLIO[0]

    cache_jul5 = HazardScenarioCache.from_l0_l2(
        hj.pp_head, par_jul5, l2, rc_site.lat, rc_site.lon, n_draws=240, seed=seed
    )
    cache_jul7 = HazardScenarioCache.from_l0_l2(
        hj.pp_head, par_jul7, l2, rc_site.lat, rc_site.lon, n_draws=240, seed=seed + 10
    )
    cache_quiet = HazardScenarioCache.from_l0_l2(
        hj.pp_head, par_quiet, l2, rc_site.lat, rc_site.lon, n_draws=240, seed=seed + 20
    )

    print("[3/4] Benchmarking multi-model Configurator -> Bayesian Belief & H=4 POMDP-MPC...", flush=True)
    per_model_results: dict[str, Any] = {}
    for m_name in models_to_benchmark:
        t_m = time.perf_counter()
        # Test both native /api/chat and OpenAI-compatible /v1/chat/completions on gemma4:cloud
        ep = (
            "http://127.0.0.1:11434/v1/chat/completions"
            if m_name == models_to_benchmark[-1] and len(models_to_benchmark) > 1
            else "http://127.0.0.1:11434/api/chat"
        )
        client = OllamaConfiguratorClient(model=m_name, endpoint=ep, think=True)
        prior = client.parse_inspection_note_to_prior(FIELD_INSPECTION_NOTE)
        prior_cot = client.last_call_metadata.get("thinking", "")
        risk_prof = client.parse_stakeholder_risk_profile(STAKEHOLDER_DIRECTIVE)
        risk_cot = client.last_call_metadata.get("thinking", "")

        belief = ParticleBeliefState(
            n_particles=36,
            eta_init=rc_site.true_state.eta,
            alpha_pv_init=rc_site.true_state.alpha_pv,
            damage_mean=prior["damage_mean"],
            damage_std=prior["damage_std"],
            T1=rc_site.true_state.T1,
            seed=seed,
        )
        mpc = TwoTimescaleHJEPAMPC(
            l2,
            l3,
            HJEPAMPCConfig(
                alpha=risk_prof["alpha"],
                macro_cvar_cap=risk_prof["macro_cvar_cap"],
                meso_cvar_cap=risk_prof["meso_cvar_cap"],
                dual_penalty_lambda=6.0,
                rollout_horizon=4,
                retrofit_lead_steps=1,
            ),
        )
        rollout = mpc.plan_meso_rollout(
            belief, [cache_jul5, cache_jul7, cache_jul7, cache_quiet], dt_days=30.0
        )
        per_model_results[m_name] = {
            "endpoint_tested": ep,
            "latency_sec": round(time.perf_counter() - t_m, 3),
            "parsed_prior": prior,
            "inspection_note_thinking": prior_cot,
            "parsed_risk_profile": risk_prof,
            "risk_directive_thinking": risk_cot,
            "mpc_selected_action": rollout["selected_action"],
            "mpc_selected_objective": round(float(rollout["selected_objective"]), 4),
            "noop_immediate_cvar": round(float(rollout["candidates"]["noop"]["cvar_alpha"]), 4),
            "call_history": client.call_history,
        }
        print(
            f"  -> {m_name} ({ep.split('11434')[-1]}): prior={prior}, "
            f"caps=({risk_prof['alpha']}, {risk_prof['meso_cvar_cap']}), "
            f"MPC_action={rollout['selected_action']} ({per_model_results[m_name]['latency_sec']}s)",
            flush=True,
        )

    primary_model = models_to_benchmark[0]
    print(f"[4/4] Running closed-loop GatedEvolutionaryAgent with live {primary_model} Configurator (think=True)...", flush=True)
    evo_client = OllamaConfiguratorClient(model=primary_model, think=True)
    asset = AssetCapacityState(eta=0.31, alpha_pv=-0.045, damage=0.12, T1=0.60)
    # Canonical L4 Ridgecrest post-foreshock configuration reconciled with evolution_benchmark_summary.json
    challenging_base_cfg = EpistemicHJEPAConfig(
        alpha=0.99,
        batch_size=150,
        n_batches=5,
        site_lat=rc_site.lat,
        site_lon=rc_site.lon,
        use_finite_fault=True,
        seed=seed,
    )
    evo_agent = GatedEvolutionaryAgent(seed=seed + 7, configurator=evo_client)
    evo_summary = evo_agent.evolve(
        challenging_base_cfg,
        eval_fn=lambda c: run_hjepa_mfis_pipeline(hj.pp_head, par_jul5, l2, l3, asset, c),
        n_generations=2,
        max_candidates_per_gen=3,
        seed_offsets=(0, 41, 82, 123),
    )

    certified_summary = {
        "site": rc_site.name,
        "cvar_alpha": round(float(evo_summary["promoted_diagnostic"]["cvar_alpha"]), 4),
        "psis_k_hat": round(float(evo_summary["promoted_diagnostic"]["psis_k_hat"]), 4),
        "ess_ratio": round(float(evo_summary["promoted_diagnostic"]["ess_ratio"]), 4),
        "selected_action": per_model_results[primary_model]["mpc_selected_action"],
        "total_spend": round(float(per_model_results[primary_model]["parsed_risk_profile"]["max_emergency_budget"]), 4),
    }
    sitrep = evo_client.draft_situation_report(certified_summary, offline_fallback=True)

    elapsed = round(time.perf_counter() - t0, 2)
    trace_payload = {
        "runtime_sec": elapsed,
        "models_verified": models_to_benchmark,
        "multi_model_configurator_results": per_model_results,
        "closed_loop_evolution": {
            "configurator_model": primary_model,
            "llm_proposals_evaluated": evo_summary["llm_proposals_evaluated"],
            "promoted_name": evo_summary["promoted_name"],
            "promoted_source": evo_summary["promoted_source"],
            "baseline_diagnostic": evo_summary["baseline_diagnostic"],
            "promoted_diagnostic": evo_summary["promoted_diagnostic"],
            "archive_summary": evo_summary["archive_summary"],
        },
        "certified_summary_input": certified_summary,
        "situation_report": sitrep,
        "evolution_and_sitrep_call_history": evo_client.call_history,
    }
    trace_path = out_dir / "ollama_agent_interaction_trace.json"
    trace_path.write_text(json.dumps(trace_payload, indent=2), encoding="utf-8")

    cot_md = [
        "# Saved Reasoning Traces (`thinking` / CoT) from Ollama Cloud Models",
        "",
        f"- **Source Trace JSON**: [`ollama_agent_interaction_trace.json`](ollama_agent_interaction_trace.json)",
        "",
        "## 1. Inspection Memo & Risk Directive CoT Across Cloud Models",
        "",
    ]
    for m_name, r in per_model_results.items():
        cot_md.extend(
            [
                f"### `{m_name}` (`{r['endpoint_tested']}`)",
                "",
                "**Task A — Field Inspection Memo -> Bayesian Damage Prior**",
                f"- Parsed Output: `{json.dumps(r['parsed_prior'])}`",
                "```text",
                r["inspection_note_thinking"] or "(Model did not emit a separate thinking trace)",
                "```",
                "",
                "**Task B — Caltrans Lifeline Directive -> L5 CVaR Risk Caps**",
                f"- Parsed Output: `{json.dumps(r['parsed_risk_profile'])}`",
                "```text",
                r["risk_directive_thinking"] or "(Model did not emit a separate thinking trace)",
                "```",
                "",
            ]
        )

    cot_md.extend(
        [
            f"## 2. Closed-Loop L4 Evolutionary Proposal & Situation Report CoT (`{primary_model}`)",
            "",
        ]
    )
    for idx_c, call_rec in enumerate(evo_client.call_history, start=1):
        cot_md.extend(
            [
                f"### Call {idx_c} (`json_mode={call_rec.get('json_mode')}`, `{call_rec.get('total_duration_ms', 'N/A')} ms`)",
                "",
                "**Prompt:**",
                "```text",
                str(call_rec.get("prompt", "")),
                "```",
                "**Saved Model CoT (`thinking`):**",
                "```text",
                str(call_rec.get("thinking") or "(No separate thinking trace)"),
                "```",
                "**Model Final Output:**",
                "```text",
                str(call_rec.get("response", "")),
                "```",
                "",
            ]
        )
    cot_path = out_dir / "OLLAMA_CLOUD_COT_TRACES.md"
    cot_path.write_text("\n".join(cot_md) + "\n", encoding="utf-8")

    md = [
        "# Live Ollama Cloud <-> Certified H-JEPA PSHA Interaction Report",
        "",
        f"- **Runtime**: `{elapsed} s` | **Models Verified**: `{', '.join(models_to_benchmark)}`",
        f"- **Machine-Readable Trace**: [`ollama_agent_interaction_trace.json`](ollama_agent_interaction_trace.json)",
        "",
        "## 1. Multi-Model Semantic Configurator -> Bayesian Belief & H=4 POMDP-MPC",
        "",
        "| Cloud Model | Endpoint | Damage Prior `(mean, std)` | Risk Caps `(alpha, macro, meso, budget)` | Selected H=4 MPC Action | Latency |",
        "|---|---|---|---|---|---|",
    ]
    for m_name, r in per_model_results.items():
        pr = r["parsed_prior"]
        rk = r["parsed_risk_profile"]
        ep_short = r["endpoint_tested"].replace("http://127.0.0.1:11434", "")
        md.append(
            f"| `{m_name}` | `{ep_short}` | `({pr['damage_mean']:.3f}, {pr['damage_std']:.3f})` | "
            f"`({rk['alpha']:.3f}, {rk['macro_cvar_cap']:.3f}, {rk['meso_cvar_cap']:.3f}, {rk['max_emergency_budget']:.3f})` | "
            f"`{r['mpc_selected_action']}` | `{r['latency_sec']:.2f} s` |"
        )

    md.extend(
        [
            "",
            f"## 2. Closed-Loop L4 Evolutionary Audit (`{primary_model}` + `ParetoCertificationGatekeeper`)",
            "",
            f"- **Promoted Candidate**: `{evo_summary['promoted_name']}` (`{evo_summary['promoted_source']}`)",
            f"- **LLM Proposals Audited**: `{evo_summary['llm_proposals_evaluated']}`",
            "",
            "| Gen | Candidate | Source | Hard Gates | ESS/N | PSIS `k_hat` | HF Frac | `CVaR_0.99` | `CVaR_SE` | Promoted |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in evo_summary["archive_summary"]:
        md.append(
            f"| `{row['generation']}` | `{row['name']}` | `{row['source']}` | "
            f"`{'PASS' if row['passed_hard_gates'] else 'REJECT'}` | `{row['ess_ratio']:.3f}` | "
            f"`{row['psis_k_hat']:.3f}` | `{row['hf_fraction']:.3f}` | `{row['cvar_alpha']:.4f}` | "
            f"`{row['cvar_se']:.4f}` | `{'YES' if row['promoted'] else 'no'}` |"
        )

    md.extend(
        [
            "",
            f"## 3. Grounded Engineering Situation Report (`{primary_model}`)",
            "",
            sitrep,
        ]
    )
    rep_path = out_dir / "OLLAMA_AGENT_INTERACTION_REPORT.md"
    rep_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Done in {elapsed}s -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
