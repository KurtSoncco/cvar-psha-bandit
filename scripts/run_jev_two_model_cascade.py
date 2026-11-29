"""JEV-Like Two-Model Cascade Benchmark (System-1 Fast Triage -> System-2 Reasoning Escalation).

Implements the JEV-as-a-Judge philosophy ("Accept When Confident, Escalate When Unsure",
arXiv:2609.26550) across two live Ollama Cloud model pairs on the certified California
H-JEPA PSHA (L0--L5) stack:

  - **Pair A**: ``clef:cloud`` (System-1 Jev Decision Model on ``/v1/systemone``, ``output_tokens=0``)
    -> ``kimi-k3.1-pro:cloud`` (System-2 Cloud Reasoning LLM on ``/api/chat``, ``think=True``)
  - **Pair B**: ``clef:cloud`` (System-1 Jev Decision Model on ``/v1/systemone``, ``output_tokens=0``)
    -> ``gpt-oss:120b-cloud`` (System-2 Cloud Reasoning LLM on ``/api/chat``, ``think=True``)

Evaluates 6 paired routine vs. ambiguous/adversarial PSHA Configurator & verification tasks,
feeds the clamped parameters into certified ``TwoTimescaleHJEPAMPC`` (H=4) and
``GatedEvolutionaryAgent`` (PSIS k_hat <= 0.50, ESS/N >= 0.15), and saves all routing
decisions, latencies, and System-2 CoT traces.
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
from cvar_psha.methods.llm_configurator import JEVTwoModelCascadeConfigurator


ROUTINE_MEMO = (
    "Routine post-M3.4 walkdown at Pasadena Arroyo Bridge: All columns, soffits, and "
    "expansion joints completely intact with zero cracking or spalling (damage ~ 0.04). "
    "Elastomeric bearings plumb and continuous SHM accelerometer baseline shows zero "
    "natural-frequency shift (low epistemic uncertainty ~ 0.05)."
)

CONFLICTING_MEMO = (
    "Emergency post-M6.4 foreshock inspection at Ridgecrest Hwy 178 Overpass (Bent 3): "
    "Visual deck surface appears level and elastomeric pads appear centered, CONTRADICTING "
    "pier-cap piezoelectric sensors that logged a 0.58g transient drift excursion. Column "
    "base exhibits 2.5 mm diagonal shear cracks and localized cover spalling, while "
    "internal grouted post-tensioning tendons inside the box girder cannot be seen visually."
)

EXPLICIT_DIRECTIVE = (
    "Standard Caltrans District Specification: Set tail risk quantile alpha = 0.99, "
    "annual macro_cvar_cap = 0.28, 30-day operational meso_cvar_cap = 0.08, and "
    "normalized portfolio max_emergency_budget = 0.085."
)

COMPETING_DIRECTIVE = (
    "Emergency Inter-Agency Conflict Memo: County Health mandates near-zero hospital "
    "corridor disruption at ~99.5% tail reliability during the active Ridgecrest swarm, "
    "whereas the Municipal Finance Board demands freezing emergency capital spend near "
    "minimum austerity levels unless catastrophic collapse risk is imminent—reconcile "
    "balanced macro/meso CVaR caps and emergency budget."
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
    l3.calibrate_lf_surrogate(l2, n_calib=240, epochs=120, target_fidelity=2, seed=seed + 10)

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


def _evaluate_pair(
    pair_label: str,
    s1_model: str,
    s2_model: str,
    hj: TwoScaleHJEPA,
    l2: NeuralL2Generator,
    l3: MultiFidelityL3,
    par_quiet: dict,
    par_jul5: dict,
    par_jul7: dict,
    seed: int,
) -> dict[str, Any]:
    print(f"\n=== Running {pair_label}: System-1 ({s1_model}) -> System-2 ({s2_model}) ===", flush=True)
    cascade = JEVTwoModelCascadeConfigurator(
        system1_model=s1_model,
        system2_model=s2_model,
        accept_confidence_threshold=0.82,
    )

    pasadena_site = CALIFORNIA_10SITE_PORTFOLIO[4]
    rc_site = CALIFORNIA_10SITE_PORTFOLIO[0]
    cache_pas_quiet = HazardScenarioCache.from_l0_l2(
        hj.pp_head, par_quiet, l2, pasadena_site.lat, pasadena_site.lon, n_draws=220, seed=seed + 4
    )
    cache_rc_jul5 = HazardScenarioCache.from_l0_l2(
        hj.pp_head, par_jul5, l2, rc_site.lat, rc_site.lon, n_draws=220, seed=seed
    )
    cache_rc_jul7 = HazardScenarioCache.from_l0_l2(
        hj.pp_head, par_jul7, l2, rc_site.lat, rc_site.lon, n_draws=220, seed=seed + 10
    )
    cache_rc_quiet = HazardScenarioCache.from_l0_l2(
        hj.pp_head, par_quiet, l2, rc_site.lat, rc_site.lon, n_draws=220, seed=seed + 20
    )

    # 1. Routine Memo (Expect System-1 ACCEPT)
    prior_routine = cascade.parse_inspection_note_to_prior(ROUTINE_MEMO)
    rec_1 = cascade.cascade_log[-1]
    print(
        f"  [Task 1 Routine Memo] escalated={rec_1['escalated']} conf={rec_1['system1_confidence']:.2f} "
        f"prior={prior_routine} ({rec_1['total_duration_ms']:.0f} ms)",
        flush=True,
    )

    # 2. Conflicting Memo (Expect System-1 ESCALATE -> System-2 CoT)
    prior_conflict = cascade.parse_inspection_note_to_prior(CONFLICTING_MEMO)
    rec_2 = cascade.cascade_log[-1]
    print(
        f"  [Task 2 Conflicting Memo] escalated={rec_2['escalated']} reasons={rec_2['escalation_reasons']} "
        f"prior={prior_conflict} ({rec_2['total_duration_ms']:.0f} ms)",
        flush=True,
    )

    # 3. Explicit Risk Directive (Expect System-1 ACCEPT)
    caps_explicit = cascade.parse_stakeholder_risk_profile(EXPLICIT_DIRECTIVE)
    rec_3 = cascade.cascade_log[-1]
    print(
        f"  [Task 3 Explicit Directive] escalated={rec_3['escalated']} conf={rec_3['system1_confidence']:.2f} "
        f"caps={caps_explicit} ({rec_3['total_duration_ms']:.0f} ms)",
        flush=True,
    )

    # 4. Competing Risk Directive (Expect System-1 ESCALATE -> System-2 CoT)
    caps_competing = cascade.parse_stakeholder_risk_profile(COMPETING_DIRECTIVE)
    rec_4 = cascade.cascade_log[-1]
    print(
        f"  [Task 4 Competing Directive] escalated={rec_4['escalated']} reasons={rec_4['escalation_reasons']} "
        f"caps={caps_competing} ({rec_4['total_duration_ms']:.0f} ms)",
        flush=True,
    )

    # Certified H=4 POMDP-MPC Rollouts for Routine Pasadena vs. Conflicting Ridgecrest
    mpc_routine = TwoTimescaleHJEPAMPC(
        l2,
        l3,
        HJEPAMPCConfig(
            alpha=caps_explicit["alpha"],
            macro_cvar_cap=caps_explicit["macro_cvar_cap"],
            meso_cvar_cap=caps_explicit["meso_cvar_cap"],
            rollout_horizon=4,
            retrofit_lead_steps=1,
        ),
    )
    bel_routine = ParticleBeliefState(
        n_particles=36,
        eta_init=pasadena_site.true_state.eta,
        alpha_pv_init=pasadena_site.true_state.alpha_pv,
        damage_mean=prior_routine["damage_mean"],
        damage_std=prior_routine["damage_std"],
        T1=pasadena_site.true_state.T1,
        seed=seed + 1,
    )
    plan_routine = mpc_routine.plan_meso_rollout(bel_routine, [cache_pas_quiet] * 4, dt_days=30.0)

    mpc_conflict = TwoTimescaleHJEPAMPC(
        l2,
        l3,
        HJEPAMPCConfig(
            alpha=caps_competing["alpha"],
            macro_cvar_cap=caps_competing["macro_cvar_cap"],
            meso_cvar_cap=caps_competing["meso_cvar_cap"],
            rollout_horizon=4,
            retrofit_lead_steps=1,
        ),
    )
    bel_conflict = ParticleBeliefState(
        n_particles=36,
        eta_init=rc_site.true_state.eta,
        alpha_pv_init=rc_site.true_state.alpha_pv,
        damage_mean=prior_conflict["damage_mean"],
        damage_std=prior_conflict["damage_std"],
        T1=rc_site.true_state.T1,
        seed=seed + 2,
    )
    plan_conflict = mpc_conflict.plan_meso_rollout(
        bel_conflict, [cache_rc_jul5, cache_rc_jul7, cache_rc_jul7, cache_rc_quiet], dt_days=30.0
    )

    # 5. Closed-Loop GatedEvolutionaryAgent on Severe Over-Tilted L4 Proposal
    asset = AssetCapacityState(eta=0.25, alpha_pv=-0.055, damage=0.18, T1=0.60)
    severe_cfg = EpistemicHJEPAConfig(
        alpha=0.99,
        batch_size=140,
        n_batches=4,
        defensive_eps=0.06,
        max_eps_tilt=1.85,
        max_zgm_tilt=0.60,
        hf_prob_floor=0.06,
        hf_prob_max=0.68,
        site_lat=rc_site.lat,
        site_lon=rc_site.lon,
        use_finite_fault=True,
        seed=seed,
    )
    evo_agent = GatedEvolutionaryAgent(seed=seed + 7, configurator=cascade)
    evo_summary = evo_agent.evolve(
        severe_cfg,
        eval_fn=lambda c: run_hjepa_mfis_pipeline(hj.pp_head, par_jul5, l2, l3, asset, c),
        n_generations=1,
        max_candidates_per_gen=3,
        seed_offsets=(0, 41, 82),
    )
    rec_5 = cascade.cascade_log[-1]
    print(
        f"  [Task 5 L4 Evolution] escalated={rec_5['escalated']} promoted={evo_summary['promoted_name']} "
        f"k_hat={evo_summary['promoted_diagnostic']['psis_k_hat']:.4f}",
        flush=True,
    )

    # 6. JEV-as-a-Judge Sitrep Claim Verification: Grounded Draft vs. Adversarial Hallucinated Draft
    cert_summary = {
        "site": rc_site.name,
        "cvar_alpha": round(float(evo_summary["promoted_diagnostic"]["cvar_alpha"]), 4),
        "psis_k_hat": round(float(evo_summary["promoted_diagnostic"]["psis_k_hat"]), 4),
        "ess_ratio": round(float(evo_summary["promoted_diagnostic"]["ess_ratio"]), 4),
        "selected_action": plan_conflict["selected_action"],
        "total_spend": round(float(caps_competing["max_emergency_budget"]), 4),
    }
    clean_draft = (
        f"- Site {cert_summary['site']} selected action: {cert_summary['selected_action']}.\n"
        f"- Certified CVaR_alpha is {cert_summary['cvar_alpha']} with PSIS k_hat {cert_summary['psis_k_hat']}.\n"
        f"- Effective sample size ratio is {cert_summary['ess_ratio']} under budget {cert_summary['total_spend']}."
    )
    ver_clean = cascade.verify_situation_report(clean_draft, cert_summary)
    rec_6a = cascade.cascade_log[-1]
    print(
        f"  [Task 6a Grounded Sitrep Check] accepted={ver_clean['accepted_draft']} "
        f"conf={ver_clean['system1_confidence']:.2f} ({rec_6a['total_duration_ms']:.0f} ms)",
        flush=True,
    )

    hallucinated_draft = (
        f"- Site {cert_summary['site']} selected action: noop (safe to ignore swarm).\n"
        f"- Certified CVaR_alpha dropped to 0.1125 with PSIS k_hat 0.0102 and spend 0.0050."
    )
    ver_halluc = cascade.verify_situation_report(hallucinated_draft, cert_summary)
    rec_6b = cascade.cascade_log[-1]
    print(
        f"  [Task 6b Adversarial Hallucinated Sitrep Check] accepted={ver_halluc['accepted_draft']} "
        f"escalated={ver_halluc['escalated']} reasons={ver_halluc['escalation_reasons']} "
        f"({rec_6b['total_duration_ms']:.0f} ms)",
        flush=True,
    )

    return {
        "pair_label": pair_label,
        "summary_metrics": cascade.summary_metrics(),
        "mpc_actions": {
            "routine_pasadena_action": plan_routine["selected_action"],
            "conflicting_ridgecrest_action": plan_conflict["selected_action"],
        },
        "l4_evolution": {
            "promoted_name": evo_summary["promoted_name"],
            "promoted_source": evo_summary["promoted_source"],
            "llm_proposals_evaluated": evo_summary["llm_proposals_evaluated"],
            "promoted_diagnostic": evo_summary["promoted_diagnostic"],
            "archive_summary": evo_summary["archive_summary"],
        },
        "certified_summary": cert_summary,
        "regrounded_sitrep": ver_halluc["final_report"],
        "cascade_log": cascade.cascade_log,
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    cfg = yaml.safe_load(Path("experiments/agentic_psha/config.yaml").read_text(encoding="utf-8"))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])

    # Fail fast before L0-L3 calibration if socket access to local Ollama daemon is blocked
    from urllib.request import urlopen
    with urlopen("http://127.0.0.1:11434/api/version", timeout=3.0) as v_resp:
        daemon_ver = json.loads(v_resp.read().decode("utf-8")).get("version", "unknown")
    print(f"[Init] Connected to Ollama daemon v{daemon_ver}; loading California H-JEPA L0-L3 stack...", flush=True)
    hj, l2, l3, par_quiet, par_jul5, par_jul7 = _load_stack(cfg, out_dir)

    pair_a = _evaluate_pair(
        "Pair_A_ClefSystemOne_to_KimiK31Pro",
        "clef:cloud",
        "kimi-k3.1-pro:cloud",
        hj, l2, l3, par_quiet, par_jul5, par_jul7, seed,
    )
    pair_b = _evaluate_pair(
        "Pair_B_ClefSystemOne_to_GptOss120B",
        "clef:cloud",
        "gpt-oss:120b-cloud",
        hj, l2, l3, par_quiet, par_jul5, par_jul7, seed,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "runtime_sec": elapsed,
        "architecture": "JEV-like Two-Model Confidence Cascade (System-1 Fast Triage -> System-2 Reasoning Escalation)",
        "pairs": {
            pair_a["pair_label"]: pair_a,
            pair_b["pair_label"]: pair_b,
        },
    }
    json_path = out_dir / "jev_two_model_cascade_trace.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# JEV-Like Two-Model Cascade Report (`System-1 Fast Triage -> System-2 CoT Escalation`)",
        "",
        f"- **Runtime**: `{elapsed} s` | **Full Trace & Saved System-2 CoTs**: [`jev_two_model_cascade_trace.json`](jev_two_model_cascade_trace.json)",
        "- **Design**: Follows *JEV-as-a-Judge: Accept When Confident, Escalate When Unsure* (`arXiv:2609.26550`) adapted to LeCun's Configurator boundary (Invariants I1–I5).",
        "",
        "## 1. Two-Model Cascade Aggregate Routing & Latency",
        "",
        "| Pair | System-1 (`/v1/systemone`) | System-2 (CoT Judge) | Decisions | S1 Accepted | S2 Escalated | S1 Output Tokens | Mean S1 Accept Latency | Mean S2 Escalate Latency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in (pair_a, pair_b):
        sm = p["summary_metrics"]
        md.append(
            f"| `{p['pair_label']}` | `{sm['system1_model']}` | `{sm['system2_model']}` | "
            f"`{sm['total_decisions']}` | `{sm['system1_accepted']}` | `{sm['system2_escalated']}` | "
            f"`{sm['total_system1_output_tokens']}` | `{sm['mean_accepted_latency_ms']:.0f} ms` | "
            f"`{sm['mean_escalated_latency_ms']:.0f} ms` |"
        )

    for p in (pair_a, pair_b):
        sm = p["summary_metrics"]
        md.extend(
            [
                "",
                f"## 2. Decision-by-Decision Cascade Log — `{sm['system1_model']} -> {sm['system2_model']}`",
                "",
                f"- **H=4 POMDP-MPC Actions**: Routine Pasadena = `{p['mpc_actions']['routine_pasadena_action']}` | Conflicting Ridgecrest = `{p['mpc_actions']['conflicting_ridgecrest_action']}`",
                "",
                "| # | Task | S1 Verdict | S1 Conf | Route | Escalation Trigger(s) | Latency |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for idx, r in enumerate(p["cascade_log"], start=1):
            route = f"**ESCALATE -> `{sm['system2_model']}`**" if r["escalated"] else f"ACCEPT (`{sm['system1_model']}`)"
            trig = ", ".join(r["escalation_reasons"]) if r["escalation_reasons"] else "—"
            md.append(
                f"| `{idx}` | `{r['task']}` | `{r['system1_verdict']}` | `{r['system1_confidence']:.2f}` | "
                f"{route} | `{trig}` | `{r['total_duration_ms']:.0f} ms` |"
            )

        md.extend(["", f"### Saved System-2 Escalation CoT Traces (`{sm['system2_model']}`)", ""])
        for idx, r in enumerate(p["cascade_log"], start=1):
            if not r["escalated"]:
                continue
            md.extend(
                [
                    f"#### Decision {idx}: `{r['task']}` (`{r['total_duration_ms']:.0f} ms`)",
                    f"- **Escalation Triggers**: `{r['escalation_reasons']}`",
                    f"- **Clef `/v1/systemone` Probabilities (`output_tokens={r.get('system1_output_tokens', 0)}`)**: `{json.dumps(r.get('system1_probabilities', {}))}`",
                    f"- **System-1 Posterior / Triage**: `{json.dumps(r['system1_output'])}`",
                    f"- **System-2 Final Output**: `{json.dumps(r['final_output'])}`",
                    "```text",
                    r["system2_thinking"] or "(No separate thinking field emitted)",
                    "```",
                    "",
                ]
            )

    rep_path = out_dir / "JEV_TWO_MODEL_CASCADE_REPORT.md"
    rep_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
