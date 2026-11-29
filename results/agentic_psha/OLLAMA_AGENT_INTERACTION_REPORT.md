# Live Ollama Cloud <-> Certified H-JEPA PSHA Interaction Report

- **Runtime**: `144.75 s` | **Models Verified**: `gemma4:cloud, deepseek-v4.1-flash:cloud, kimi-k3.1-pro:cloud, gpt-oss:120b-cloud`
- **Machine-Readable Trace**: [`ollama_agent_interaction_trace.json`](ollama_agent_interaction_trace.json)

## 1. Multi-Model Semantic Configurator -> Bayesian Belief & H=4 POMDP-MPC

| Cloud Model | Endpoint | Damage Prior `(mean, std)` | Risk Caps `(alpha, macro, meso, budget)` | Selected H=4 MPC Action | Latency |
|---|---|---|---|---|---|
| `gemma4:cloud` | `/api/chat` | `(0.500, 0.220)` | `(0.995, 0.220, 0.065, 0.110)` | `minor_repair` | `3.51 s` |
| `deepseek-v4.1-flash:cloud` | `/api/chat` | `(0.520, 0.130)` | `(0.995, 0.220, 0.065, 0.110)` | `minor_repair` | `1.74 s` |
| `kimi-k3.1-pro:cloud` | `/api/chat` | `(0.550, 0.180)` | `(0.995, 0.220, 0.065, 0.110)` | `minor_repair` | `4.62 s` |
| `gpt-oss:120b-cloud` | `/v1/chat/completions` | `(0.520, 0.220)` | `(0.995, 0.220, 0.065, 0.110)` | `minor_repair` | `2.18 s` |

## 2. Closed-Loop L4 Evolutionary Audit (`gemma4:cloud` + `ParetoCertificationGatekeeper`)

- **Promoted Candidate**: `gen1_ht_weight_aware_crossfit` (`structural_ht_crossfit`)
- **LLM Proposals Audited**: `1`

| Gen | Candidate | Source | Hard Gates | ESS/N | PSIS `k_hat` | HF Frac | `CVaR_0.99` | `CVaR_SE` | Promoted |
|---|---|---|---|---|---|---|---|---|---|
| `0` | `baseline_incumbent` | `baseline` | `PASS` | `0.173` | `-0.184` | `0.291` | `0.6233` | `0.0771` | `YES` |
| `1` | `gen1_ht_weight_aware_crossfit` | `structural_ht_crossfit` | `PASS` | `0.169` | `-0.176` | `0.203` | `0.6243` | `0.0831` | `YES` |
| `1` | `gen1_variance_pareto_rank4` | `structural_variance_pareto` | `PASS` | `0.169` | `-0.155` | `0.259` | `0.6069` | `0.0738` | `no` |
| `1` | `gen1_llm_cfg_0` | `llm_configurator` | `PASS` | `0.172` | `-0.177` | `0.232` | `0.5948` | `0.0764` | `no` |
| `2` | `gen2_ht_weight_aware_crossfit` | `structural_ht_crossfit` | `PASS` | `0.169` | `-0.176` | `0.203` | `0.6243` | `0.0831` | `no` |
| `2` | `gen2_evo_mutation` | `evolutionary_mutator` | `PASS` | `0.168` | `-0.181` | `0.202` | `0.6377` | `0.0860` | `no` |
| `2` | `gen2_variance_pareto_rank4` | `structural_variance_pareto` | `PASS` | `0.170` | `-0.151` | `0.258` | `0.6153` | `0.0754` | `no` |

## 3. Grounded Engineering Situation Report (`gemma4:cloud`)

• Site: Ridgecrest_Hwy178_Overpass; Action: minor_repair
• PSIS k_hat: -0.1764
• ESS ratio: 0.1689
• CVaR alpha: 0.6243; Total spend: 0.11
