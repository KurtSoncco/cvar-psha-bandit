# Agentic H-JEPA PSHA (`eqjepa`) — Workspace Rules & Context Engineering

## 1. Strict LeCun Configurator Boundary & Certified Invariants (I1–I5)

When modifying, extending, or interacting with this repository, **strictly preserve** the boundary between semantic LLM agents (`OllamaConfiguratorClient`, MCP tools) and the certified PyTorch/NumPy physical-statistical stack:

- **No Direct LLM Risk Computation**: An LLM must **never** synthesize or alter probabilities, Girsanov importance weights, CSEP forecasts, ground-motion spectra, or $(\text{VaR}_\alpha, \text{CVaR}_\alpha)$ values directly.
- **Permitted Semantic Configurator Roles** (`src/cvar_psha/methods/llm_configurator.py`):
  1. Parsing unstructured engineering field inspection notes into clamped Bayesian priors `damage_mean in [0.0, 0.90]`, `damage_std in [0.03, 0.30]`.
  2. Translating natural-language stakeholder governance into clamped risk caps `alpha in [0.90, 0.995]`, `macro_cvar_cap in [0.10, 0.50]`, `meso_cvar_cap <= min(0.25, macro_cvar_cap)`, `max_emergency_budget in [0.02, 0.30]`.
  3. Proposing bounded `EpistemicHJEPAConfig` mutations from diagnostic telemetry, which **must** pass `ParetoCertificationGatekeeper` (`psis_k_hat <= 0.50`, `ess_ratio >= 0.15`, no SE inflation, strictly proper Fissler–Ziegel gain) before promotion.
  4. Drafting human-readable engineering situation reports strictly grounded in certified JSON numbers.
- **Five Hard Invariants**:
  - **I1 (Exogenous Hazard Separation)**: Asset interventions/inspections only update capacity $\theta_a$ or belief $b_t(\theta_a)$, never L0 seismicity intensity $\Lambda(z_{\text{eq}})$.
  - **I2 (Prospective Seismicity Calibration)**: Preserve endogenous Negative-Binomial dispersion and Helmstetter STAI $M_c(t)$ handling.
  - **I3 (Jointly Elicitable Tail Scoring)**: Evaluate tail risk via jointly proper Fissler–Ziegel (2016) scoring on $(\text{VaR}_\alpha, \text{CVaR}_\alpha)$.
  - **I4 (Multi-Fidelity Physical Consistency)**: Keep `fidelity=0` surrogate unit elastic slope aligned with `fidelity=2` 3-story MDOF NLTHA.
  - **I5 (Unbiasedness & Tail Stability)**: Maintain exact Girsanov likelihood ratios + 2-fold cross-fitted Horvitz–Thompson control variates with $\hat{k}_{\text{PSIS}} \le 0.50$ and $\text{ESS}/N \ge 0.15$.

---

## 2. Ollama Cloud-Only Conventions (Zero Local Model Downloads)

- **Cloud-Only Policy**: Do **not** pull multi-gigabyte local models onto disk (`ollama pull` local weights). Use **Ollama Cloud** models exclusively (`clef:cloud`, `gemma4:cloud`, `deepseek-v4.1-flash:cloud`, `kimi-k3.1-pro:cloud`, `gpt-oss:120b-cloud`).
- **System-1 Decision Model (`clef:cloud` on `/v1/systemone`)**:
  - Endpoint: `http://127.0.0.1:11434/v1/systemone` (`ClefSystemOneClient` in `llm_configurator.py`).
  - `clef:cloud` is a non-autoregressive System-1 decision model (`output_tokens = 0`) that evaluates `score`, `noul`, and `choice` schemas in a single forward pass—used as the JEV triage & claim-verification gate inside `JEVTwoModelCascadeConfigurator`.
- **System-2 Generative / Reasoning Models (`/api/chat`)**:
  - Preferred Local Daemon Endpoint: `http://127.0.0.1:11434/api/chat` (use `127.0.0.1` rather than `localhost` on Windows to avoid IPv6 loopback SYN delays; OpenAI-compatible tools may also use `http://127.0.0.1:11434/v1/chat/completions`).
  - Cloud tags via local daemon (`ollama signin`): `kimi-k3.1-pro:cloud`, `gpt-oss:120b-cloud`, `deepseek-v4.1-flash:cloud`, `gemma4:cloud`.
  - Always parse structured LLM outputs through `extract_json_payload()` in `llm_configurator.py`.
