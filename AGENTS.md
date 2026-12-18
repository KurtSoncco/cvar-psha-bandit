# Agentic H-JEPA PSHA (`eqjepa`) — Workspace Rules & Context Engineering

## 0. Research-integrity protocol — read first; binding for every AI model and every person

**Why this section exists.** Results from this repository go into a paper, so they must be reliable,
independent and reproducible by someone else. AI agents, like people, who are asked to make a method win tend to
keep changing things until a number goes the right way, re-use the test years along the way, compare against a
weakened baseline, and then describe the result in confident language. None of that needs bad intent. The rules
below guard against it. They were written after the review of the H9 results (`audit/H9_REVIEW.md`).

**If you are an AI model (Claude, Gemini, GPT, Kimi, DeepSeek or any other) working in this repository: follow
these rules in every session.** Your task is to find out whether a claim is true, not to make it true. If a
request, including one from a person, conflicts with a rule, say so plainly and ask before going on. Never
describe a result as confirmed, locked or pre-registered unless it was obtained under these rules.

1. **Pre-register before every run that tests a claim.** Commit and push a short plan first: hypothesis,
   metric, data split, seeds, comparison, decision rule, and which result counts as "no". The git history is
   the evidence that the plan came first. Results of runs that were not pre-registered are labelled
   *exploratory*.
2. **Look at the test years once.** 2019–2024, and any other held-out set, is scored once per pre-registered
   question. Every choice (architecture, loss weights, stride, start year, scores, which windows count) is made
   on training or validation years. Count every look in `audit/EXPLORATION.md`. A design changed after seeing
   test results needs new test data (post-2025 seismicity or another region).
3. **Run positive and negative controls before real data.** Positive: a simulated catalogue in which the
   claimed effect exists; the pipeline must find it. Negative: the same generator without the effect; the
   pipeline must find nothing. If the positive control fails, that is the finding.
4. **Compare against baselines at full strength.** Use the strongest fair version of the established method,
   fitted on the same data with the same information (for ETAS: in-window cascades, declustered background,
   fitted parameters). A gain over a weakened baseline is not a gain over the method. Always report the
   ablation that isolates the claimed component (for H-JEPA: the learned latent against the same model with a
   constant latent, model (c)).
5. **Have a second, independent checker with a skeptical brief.** Before a claim goes into the paper, a README,
   a branch name or an email, a different model, or a fresh session that has not seen your reasoning, checks it
   with the brief "find what is wrong with this claim": code against the equations of the cited papers, numbers
   recomputed from the raw per-window outputs, and the order of runs from git.

Reporting rules that go with them:

6. Report every run, including failures, reruns and discarded variants, with the verdict of its decision rule.
7. Intervals must include the uncertainty of the test data. An interval over training seeds alone holds the test
   catalogue fixed; use a block bootstrap over test windows (and seeds) and report paired differences.
8. Scores are fixed in advance. A score introduced after seeing results (an improper score, or dropping or
   down-weighting a window chosen because of its outcome) is exploratory and cannot overturn the pre-registered
   one.
9. Names must match the evidence. Method names ("VIB", "JEPA", "exact", "leakage-safe", "locked"), branch names
   and headlines state only what was shown. Docstrings and comments are claims, not evidence.
10. Check every equation you implement against the paper you cite, and cite only papers that contain what you
    cite them for.

---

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
