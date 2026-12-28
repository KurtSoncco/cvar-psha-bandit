---
name: eqjepa-agentic-psha
description: >-
  Run, audit, and integrate the Agentic H-JEPA PSHA (L0-L5) world-model pipeline,
  Ollama Cloud Semantic Configurator (gemma4:cloud, deepseek-v4.1-flash:cloud,
  kimi-k3.1-pro:cloud, gpt-oss:120b-cloud), GatedEvolutionaryAgent, and certified
  MCP server (cvar_psha.mcp_server). Use when testing LLM-agent interactions,
  running California seismic risk benchmarks, or configuring MCP tools for eqjepa.
---

# Agentic H-JEPA PSHA & Ollama Cloud Workflow

> Before running or reporting any experiment, follow the research-integrity protocol in section 0 of `AGENTS.md` (pre-registration, one look at the test years, controls, full-strength baselines, independent checker).

## 1. Verify Ollama Daemon & Cloud Models

1. Check signed-in cloud models on the local Ollama daemon (`127.0.0.1:11434`):
   ```powershell
   ollama list
   ```
2. Supported cloud tags via local daemon (`ollama signin`):
   - `gemma4:cloud` (fast default structured Configurator)
   - `deepseek-v4.1-flash:cloud`
   - `kimi-k3.1-pro:cloud`
   - `gpt-oss:120b-cloud`

## 2. Run Live Multi-Model LLM <-> World-Model Interaction Demo

Execute [run_ollama_agent_interaction_demo.py](../../../scripts/run_ollama_agent_interaction_demo.py) to verify all four Configurator & closed-loop evolutionary touchpoints end-to-end (~20–30s):

```powershell
.venv\Scripts\python.exe scripts/run_ollama_agent_interaction_demo.py
```

Inspect generated artifacts:
- `results/agentic_psha/OLLAMA_AGENT_INTERACTION_REPORT.md`
- `results/agentic_psha/ollama_agent_interaction_trace.json`

## 3. Run Full or L4-Incremental California Evolution Benchmark

- **Fast L4 + Configurator refresh (~20s, reuses verified Check 0 & L5 lifecycle)**:
  ```powershell
  .venv\Scripts\python.exe scripts/run_agentic_evolution_benchmark.py --update-l4-only --ollama-model gemma4:cloud
  ```
- **Full 4-check California audit (~5 min)**:
  ```powershell
  .venv\Scripts\python.exe scripts/run_agentic_evolution_benchmark.py --ollama-model auto
  ```
- Verify `"all_gates_passed": true` in `results/agentic_psha/evolution_benchmark_summary.json`.

## 4. Certified MCP Server (`cvar_psha.mcp_server`)

To expose certified H-JEPA PSHA tools (`list_ollama_models`, `parse_inspection_memo`, `translate_risk_directive`, `evaluate_site_pomdp_rollout`, `read_certified_benchmark_summary`) to Antigravity or any MCP client:

1. **Smoke-test stdio JSON-RPC server locally**:
   ```powershell
   .venv\Scripts\python.exe -m cvar_psha.mcp_server --self-test
   ```
2. **Register in `~/.gemini/config/mcp_config.json`** (see [mcp_config.example.json](../../mcp_config.example.json)):
   ```json
   {
     "mcpServers": {
       "eqjepa-certified-psha": {
         "command": "c:\\Users\\kurt-\\Desktop\\eqjepa\\.venv\\Scripts\\python.exe",
         "args": ["-m", "cvar_psha.mcp_server"],
         "env": {
           "PYTHONPATH": "c:\\Users\\kurt-\\Desktop\\eqjepa\\src",
           "OLLAMA_MODEL": "gemma4:cloud"
         }
       }
     }
   }
   ```
