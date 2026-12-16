"""Certified Stdio MCP Server for Agentic H-JEPA PSHA (``cvar_psha.mcp_server``).

Exposes safe, invariant-preserving tools over Model Context Protocol (JSON-RPC 2.0
over stdio, protocol ``2025-03-26`` / ``2024-11-05``) so external LLM agents
(Antigravity, Claude Desktop, Ollama tool-calling agents) can query the certified
PyTorch/NumPy L0--L5 stack and Ollama Cloud Configurator without ever computing
unverified probabilities, importance weights, or CVaR values directly.

Usage:
  .venv\\Scripts\\python.exe -m cvar_psha.mcp_server
  .venv\\Scripts\\python.exe -m cvar_psha.mcp_server --self-test
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from cvar_psha.envs.asset_pomdp import CALIFORNIA_10SITE_PORTFOLIO, ParticleBeliefState
from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
from cvar_psha.eq_jepa.l3_multifidelity import MultiFidelityL3
from cvar_psha.methods.hjepa_mpc import HJEPAMPCConfig, HazardScenarioCache, TwoTimescaleHJEPAMPC
from cvar_psha.methods.llm_configurator import JEVTwoModelCascadeConfigurator, OllamaConfiguratorClient


SERVER_INFO = {
    "name": "eqjepa-certified-psha",
    "version": "1.0.0",
}

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_ollama_models",
        "description": "List available local and ':cloud' Ollama models on the configured Ollama daemon and show the resolved Configurator model.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "endpoint": {
                    "type": "string",
                    "description": "Optional Ollama endpoint URL (defaults to http://127.0.0.1:11434/api/chat).",
                }
            },
        },
    },
    {
        "name": "parse_inspection_memo",
        "description": "Translate an unstructured structural engineering inspection memo into clamped Bayesian belief priors (damage_mean in [0, 0.90], damage_std in [0.03, 0.30]) via OllamaConfiguratorClient.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "note_text": {"type": "string", "description": "Field inspection walkdown memo."},
                "model": {"type": "string", "description": "Ollama model tag (e.g. 'gemma4:cloud' or 'auto')."},
            },
            "required": ["note_text"],
        },
    },
    {
        "name": "translate_risk_directive",
        "description": "Translate natural-language stakeholder risk governance into invariant-clamped (alpha, macro_cvar_cap, meso_cvar_cap, max_emergency_budget).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "directive_text": {"type": "string", "description": "Stakeholder risk directive."},
                "model": {"type": "string", "description": "Ollama model tag (e.g. 'gemma4:cloud' or 'auto')."},
            },
            "required": ["directive_text"],
        },
    },
    {
        "name": "evaluate_site_pomdp_rollout",
        "description": "Run certified TwoTimescaleHJEPAMPC H=4 receding-horizon POMDP-MPC rollout for a California lifeline site under bounded belief & CVaR caps (Invariants I1, I3).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "site_index": {
                    "type": "integer",
                    "description": "Index into CALIFORNIA_10SITE_PORTFOLIO (0=Ridgecrest_Hwy178_Overpass .. 9=SantaBarbara_Coastal_Bridge).",
                },
                "damage_mean": {"type": "number", "description": "Prior mean structural damage [0.0, 0.90]."},
                "damage_std": {"type": "number", "description": "Prior epistemic std of structural damage [0.03, 0.30]."},
                "alpha": {"type": "number", "description": "Tail quantile alpha [0.90, 0.995]."},
                "meso_cvar_cap": {"type": "number", "description": "Operational window CVaR cap [0.03, 0.25]."},
                "expected_swarm_events": {"type": "number", "description": "Expected M5+ swarm events in 30-day window."},
            },
        },
    },
    {
        "name": "read_certified_benchmark_summary",
        "description": "Read certified California L0-L5 evolution_benchmark_summary.json gate statuses, PSIS k_hat, ESS ratios, and portfolio DDMAC allocations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "summary_path": {
                    "type": "string",
                    "description": "Path to evolution_benchmark_summary.json (defaults to results/agentic_psha/evolution_benchmark_summary.json).",
                }
            },
        },
    },
    {
        "name": "jev_cascade_triage",
        "description": "Run JEV-like System-1 -> System-2 two-model confidence cascade on an inspection memo or risk directive (accepts fast System-1 when confident, escalates to System-2 with CoT when unsure).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["inspection_memo", "risk_directive"]},
                "text": {"type": "string"},
                "system1_model": {"type": "string", "description": "Fast System-1 decision model (default clef:cloud on /v1/systemone)."},
                "system2_model": {"type": "string", "description": "Reasoning System-2 model (default kimi-k3.1-pro:cloud)."},
                "confidence_threshold": {"type": "number", "description": "Acceptance confidence threshold [0.5, 0.99]."},
            },
            "required": ["mode", "text"],
        },
    },
]


_CACHED_L2_L3: tuple[LatentL2Generator, MultiFidelityL3] | None = None


def _get_calibrated_l2_l3() -> tuple[LatentL2Generator, MultiFidelityL3]:
    """Return cached ``(LatentL2Generator, calibrated MultiFidelityL3)`` (D14 fix)."""
    import inspect as _inspect
    global _CACHED_L2_L3
    if _CACHED_L2_L3 is None:
        l2 = LatentL2Generator()
        l3_kwargs: dict[str, Any] = {"seed": 2026}
        if "use_operator_split" in _inspect.signature(MultiFidelityL3.__init__).parameters:
            l3_kwargs["use_operator_split"] = True
        l3 = MultiFidelityL3(l2.periods, **l3_kwargs)
        if hasattr(l3, "pretrain_pijepa_label_free"):
            l3.pretrain_pijepa_label_free(l2, n_unlabeled=192, pretrain_epochs=10, seed=2026)
        cal_kwargs: dict[str, Any] = {"n_calib": 36, "epochs": 45, "target_fidelity": 2, "seed": 2026}
        if "use_pijepa_pretrain" in _inspect.signature(l3.calibrate_lf_surrogate).parameters:
            cal_kwargs["use_pijepa_pretrain"] = False
        l3.calibrate_lf_surrogate(l2, **cal_kwargs)
        _CACHED_L2_L3 = (l2, l3)
    return _CACHED_L2_L3


def dispatch_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute one certified MCP tool and return structured JSON output."""
    args = arguments or {}

    if name == "list_ollama_models":
        ep = str(args.get("endpoint") or "http://127.0.0.1:11434/api/chat")
        client = OllamaConfiguratorClient(endpoint=ep)
        try:
            models = client.list_available_models()
        except Exception as exc:
            return {"reachable": False, "endpoint": ep, "error": str(exc), "models": []}
        return {
            "reachable": True,
            "endpoint": ep,
            "resolved_default_model": client.resolve_model(),
            "cloud_models": [m for m in models if m.endswith(":cloud") or m.endswith("-cloud")],
            "all_models": models,
        }

    if name == "parse_inspection_memo":
        client = OllamaConfiguratorClient(model=str(args.get("model") or "auto"))
        prior = client.parse_inspection_note_to_prior(str(args.get("note_text", "")))
        return {"model": client.resolve_model(), "prior": prior, "metadata": client.last_call_metadata}

    if name == "translate_risk_directive":
        client = OllamaConfiguratorClient(model=str(args.get("model") or "auto"))
        caps = client.parse_stakeholder_risk_profile(str(args.get("directive_text", "")))
        return {"model": client.resolve_model(), "risk_caps": caps, "metadata": client.last_call_metadata}

    if name == "evaluate_site_pomdp_rollout":
        idx = max(0, min(int(args.get("site_index", 0)), len(CALIFORNIA_10SITE_PORTFOLIO) - 1))
        site = CALIFORNIA_10SITE_PORTFOLIO[idx]
        d_mean = max(0.0, min(float(args.get("damage_mean", site.true_state.damage)), 0.90))
        d_std = max(0.03, min(float(args.get("damage_std", 0.12)), 0.30))
        alpha = max(0.90, min(float(args.get("alpha", 0.99)), 0.995))
        meso_cap = max(0.03, min(float(args.get("meso_cvar_cap", 0.08)), 0.25))
        exp_cnt = max(0.01, min(float(args.get("expected_swarm_events", 0.40)), 5.0))

        import inspect as _inspect
        l2, l3 = _get_calibrated_l2_l3()
        mpc_kwargs: dict[str, Any] = {
            "alpha": alpha,
            "meso_cvar_cap": meso_cap,
            "dual_penalty_lambda": 6.0,
            "rollout_horizon": 4,
            "retrofit_lead_steps": 1,
        }
        if "use_pijepa_damage_step" in _inspect.signature(HJEPAMPCConfig.__init__).parameters:
            mpc_kwargs["use_pijepa_damage_step"] = True
        ctrl = TwoTimescaleHJEPAMPC(l2, l3, HJEPAMPCConfig(**mpc_kwargs))
        # D14 fix: Multi-step Omori-decaying sequence caches + site-specific Vs30 & FrameStructureGraph
        swarm_caches = [
            HazardScenarioCache.from_catastrophic_rupture(
                l2,
                mag_range=(6.0, 7.1),
                r_epi_range_km=(10.0, 40.0),
                vs30=site.vs30_mps,
                expected_count=exp_cnt * ((1.0 + float(step_k)) ** (-1.08)),
                n_draws=180,
                seed=2026 + idx + 31 * step_k,
            )
            for step_k in range(4)
        ]
        belief = ParticleBeliefState(
            n_particles=36,
            eta_init=site.true_state.eta,
            alpha_pv_init=site.true_state.alpha_pv,
            damage_mean=d_mean,
            damage_std=d_std,
            T1=site.true_state.T1,
            seed=2026 + idx,
        )
        roll_kwargs: dict[str, Any] = {"dt_days": 30.0}
        if hasattr(site, "get_frame_graph") and "frame_graph" in _inspect.signature(ctrl.plan_meso_rollout).parameters:
            roll_kwargs["frame_graph"] = site.get_frame_graph()
        plan = ctrl.plan_meso_rollout(belief, swarm_caches, **roll_kwargs)
        return {
            "site": site.name,
            "lat": site.lat,
            "lon": site.lon,
            "vs30_mps": site.vs30_mps,
            "n_stories": site.n_stories,
            "selected_action": plan["selected_action"],
            "selected_objective": round(float(plan["selected_objective"]), 5),
            "rollout_horizon": plan["rollout_horizon"],
            "step_expected_counts": [round(float(c.expected_count), 5) for c in swarm_caches],
            "candidates": {
                k: {
                    "objective": round(float(v.get("objective", v.get("expected_objective_with_inspection", 0.0))), 5),
                    "cvar_alpha": round(float(v["cvar_alpha"]), 5) if "cvar_alpha" in v else None,
                    "continuation_value": round(float(v["continuation_value"]), 5) if "continuation_value" in v else None,
                    "gross_voi": round(float(v["gross_voi"]), 5) if "gross_voi" in v else None,
                    "net_voi": round(float(v["net_voi"]), 5) if "net_voi" in v else None,
                    "signed_gross_voi": round(float(v["signed_gross_voi"]), 5) if "signed_gross_voi" in v else None,
                    "voi_gain": round(float(v["net_voi"]), 5) if "net_voi" in v else None,
                }
                for k, v in plan["candidates"].items()
            },
        }

    if name == "read_certified_benchmark_summary":
        p = Path(str(args.get("summary_path") or "results/agentic_psha/evolution_benchmark_summary.json"))
        if not p.exists():
            return {"exists": False, "path": str(p)}
        payload = json.loads(p.read_text(encoding="utf-8"))
        return {
            "exists": True,
            "path": str(p),
            "all_gates_passed": payload.get("all_gates_passed"),
            "gates": payload.get("gates"),
            "l4_evolution_trace": {
                k: v for k, v in payload.get("l4_evolution_trace", {}).items() if k != "archive_summary"
            },
            "l4_california_oos": payload.get("l4_california_oos"),
            "ddmac_total_spend": payload.get("ddmac_california_10site", {}).get("total_spend"),
            "situation_report": payload.get("situation_report"),
        }

    if name == "jev_cascade_triage":
        cascade = JEVTwoModelCascadeConfigurator(
            system1_model=str(args.get("system1_model") or "clef:cloud"),
            system2_model=str(args.get("system2_model") or "kimi-k3.1-pro:cloud"),
            accept_confidence_threshold=float(args.get("confidence_threshold", 0.80)),
        )
        mode = str(args.get("mode", "inspection_memo"))
        txt = str(args.get("text", ""))
        out = (
            cascade.parse_stakeholder_risk_profile(txt)
            if mode == "risk_directive"
            else cascade.parse_inspection_note_to_prior(txt)
        )
        return {"result": out, "cascade_trace": cascade.cascade_log[-1], "summary": cascade.summary_metrics()}

    raise ValueError(f"Unknown MCP tool: {name}")


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request/notification and return response dict (or None for notifications)."""
    method = msg.get("method", "")
    req_id = msg.get("id")

    if req_id is None:
        # Notification (e.g. notifications/initialized)
        return None

    try:
        if method == "initialize":
            params = msg.get("params") or {}
            client_proto = params.get("protocolVersion", "2025-03-26")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
        if method == "tools/call":
            params = msg.get("params") or {}
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") or {}
            result_obj = dispatch_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result_obj, indent=2)}],
                    "isError": False,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                "isError": True,
            },
        }


def serve_stdio() -> None:
    """Run newline-delimited JSON-RPC 2.0 MCP stdio loop."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


def main() -> None:
    if "--self-test" in sys.argv:
        init_r = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        list_r = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        mpc_r = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "evaluate_site_pomdp_rollout", "arguments": {"site_index": 0, "damage_mean": 0.42}},
            }
        )
        print(
            json.dumps(
                {
                    "server": init_r["result"]["serverInfo"] if init_r else {},
                    "n_tools": len(list_r["result"]["tools"]) if list_r else 0,
                    "sample_rollout": json.loads(mpc_r["result"]["content"][0]["text"]) if mpc_r else {},
                },
                indent=2,
            )
        )
        return
    serve_stdio()


if __name__ == "__main__":
    main()
