# World-Model-Grounded, Risk-Sensitive Agentic H-JEPA vs. AgenticSciML & ATHENA

## 1. Executive Summary

Recent agentic frameworks for Scientific Machine Learning (SciML) and Scientific Computing (SciC)—most notably **AgenticSciML** ([arXiv:2511.07262](https://arxiv.org/abs/2511.07262)) and **ATHENA** ([arXiv:2512.03476](https://arxiv.org/abs/2512.03476))—use collaborative Large Language Model (LLM) teams, evolutionary search, and contextual bandits (`HENA`) to automate PDE solver construction, PINN loss engineering, and neural operator design.

While effective for **design-time average-case surrogate fitting**, LLM-centric SciML frameworks fail in **high-consequence rare-event physical risk management** (such as Probabilistic Seismic Hazard Analysis [PSHA] and civil infrastructure protection) for four structural reasons:
1. **No Physical World Model**: Decisions are proposed by LLMs inspecting logs/plots rather than rolling out a calibrated multi-scale latent world model.
2. **Risk-Neutral Optimization**: Minimizing mean $L_2$ PDE residuals ignores heavy-tailed catastrophic outcomes ($\text{VaR}_\alpha, \text{CVaR}_\alpha$ at $\alpha = 0.99$) governed by rare fault ruptures, pulse-like ground motions, and structural collapse instabilities.
3. **No Partial Observability or Value of Information (VoI)**: They cannot maintain a Bayesian belief $b(\theta_a)$ over hidden structural degradation or compute the preposterior value of paying for physical inspections (`inspect_visual`, `inspect_shm_ndt`) prior to intervention.
4. **Unverified Statistical Weights**: Allowing LLMs to synthesize or alter numerical estimators directly risks breaking likelihood-ratio unbiasedness, importance-sampling tail stability (PSIS $\hat{k}$), and CSEP forecasting calibration.

**Agentic H-JEPA PSHA** unifies the best of both worlds:
- **Certified World-Model & Risk Core (L0–L5)**: A two-scale Hierarchical JEPA (`z_slow`, `z_fast`) seismicity forecaster, conditional neural wavelet-packet ground-motion generator (`NeuralL2Generator`), 3-fidelity nonlinear structural solver (`MultiFidelityL3`), 4-level Girsanov + Multi-Fidelity Importance Sampling (`hjepa_pipeline_is.py`), and multi-step CVaR-constrained POMDP-MPC (`TwoTimescaleHJEPAMPC`).
- **Invariant-Gated Evolutionary Self-Refinement (`GatedEvolutionaryAgent`)**: Adopts ATHENA's closed-loop diagnostic-and-evolutionary philosophy over L4 proposal families and multi-fidelity acquisition rules, but subjects every candidate to **hard statistical and physical gates** (PSIS $\hat{k} \le 0.50$, $\text{ESS}/N \ge 0.15$, exact Peherstorfer–Willcox unbiasedness, and strictly proper Fissler–Ziegel scoring).
- **Strict Semantic Configurator Boundary (`OllamaConfiguratorClient`)**: Confines LLMs strictly to LeCun's Configurator role—translating unstructured inspection memos into bounded belief priors, stakeholder tolerances into CVaR caps/budgets, and telemetry into bounded candidate hypotheses that must still pass the numerical gatekeeper.

---

## 2. Architectural Comparison

| Dimension | AgenticSciML (2511.07262) | ATHENA (2512.03476) | Agentic H-JEPA PSHA (`eqjepa`) |
|---|---|---|---|
| **Primary Paradigm** | Multi-agent LLM debate + evolutionary search over PINN/operator architectures | Contextual bandit (`HENA`) + LLM Strategy/Implementation/Inspector teams | Certified Two-Scale H-JEPA World Model + Gated Evolutionary MFIS + Multi-Step POMDP-MPC |
| **Latent Dynamics** | None (code/hyperparameter space only) | None (discrete blueprint/code actions) | `TwoScaleHJEPA` (`z_slow` tectonic, `z_fast` sequence) + `ParticleBeliefState` $b(\theta_a)$ |
| **Risk Criterion** | Mean validation / $L_2$ PDE error | Mean solver residual / stability | Jointly elicitable $(\text{VaR}_{0.99}, \text{CVaR}_{0.99})$ via Fissler–Ziegel (2016) & compound-Poisson window peak |
| **Rare-Event Guarantees** | None | Empirical convergence checks | Exact Girsanov likelihood ratios + unbiased MFIS control variate + PSIS $\hat{k} < 0.50$ gate |
| **Partial Observability & VoI** | Not modeled | Human-in-the-loop hints only | Bayesian particle filter + Gauss–Hermite preposterior multi-step VoI (`inspect_visual`, `inspect_shm_ndt`) |
| **Planning Horizon** | Offline training iterations | Offline iterative code refinement | Two-timescale online control: annual Macro subgoals + multi-step receding-horizon Meso belief rollouts + 10-site DDMAC dual coordination |
| **Self-Evolution Loop** | Open-ended LLM mutation + ensemble score | Contextual bandit over solver blueprints | `GatedEvolutionaryAgent`: failure-mode diagnostics (`ESS_COLLAPSE`, `PSIS_HEAVY_TAIL`, `HF_BUDGET_OVERUSE`) -> targeted/UCB/LLM mutations -> multi-seed invariant gatekeeper |
| **LLM Safety Boundary** | LLM edits losses & training code directly | LLM writes/refactors numerical solvers | LLM confined to `OllamaConfiguratorClient` with hard numerical clamping; zero direct probability/CVaR computation |

---

## 3. System Architecture & Certified Invariants

```mermaid
flowchart TB
    subgraph SEM ["Semantic Configurator Boundary (llm_configurator.py)"]
        CFG["OllamaConfiguratorClient\n• Inspection memo -> (damage_mean, damage_std)\n• Stakeholder profile -> (alpha, macro/meso CVaR caps, budget)\n• Diagnostic telemetry -> bounded L4 hypotheses"]
    end

    subgraph EVO ["Closed-Loop Diagnostic & Evolutionary Layer (evolutionary_agent.py)"]
        INSP["DiagnosticInspector\nFlags: ESS_COLLAPSE, PSIS_HEAVY_TAIL,\nHF_BUDGET_OVERUSE, LOW_TAIL_ESS"]
        PROP["Hypothesis Proposer\nFailure-targeted + UCB + bounded Configurator"]
        GATE["Multi-Seed Invariant Gatekeeper\n• PSIS k_hat <= 0.50\n• ESS ratio >= 0.15\n• Work-normalized SE + Fissler-Ziegel gain"]
        INSP --> PROP --> GATE
    end

    subgraph CORE ["Certified Physical & Statistical Stack (L0 -> L5)"]
        L0["L0/L1: TwoScaleHJEPA + Anisotropic NB Point Process\n(CSEP S-test & PIT calibrated)"]
        L2["L2: NeuralL2Generator\n(3D Finite-Fault R_rup/R_JB/R_x/Z_TOR + 3-Comp Spatial + Wavelet Accelerograms)"]
        L3["L3: MultiFidelityL3\n(f=0 Band-Factored LF, f=1 SDOF, f=2 3-Story MDOF)"]
        L4["L4: 4-Level Epistemic H-JEPA + MFIS\n(Exact Girsanov + 2-Fold Cross-Fitted HT Control Variate)"]
        L5["L5: TwoTimescaleHJEPAMPC + SeismicAssetPOMDP\n(Macro subgoal + Lead-Time H=4 Meso Rollout + VoI + 10-Site DDMAC)"]
        L0 --> L2 --> L3 --> L4 --> L5
    end

    CFG -->|Clamped JSON| PROP
    CFG -->|Risk Caps & Priors| L5
    GATE -->|Promoted EpistemicHJEPAConfig| L4
    L4 -->|ElicitableRiskEstimate Telemetry| INSP
```

### The Five Enforced Invariants
- **Invariant I1 (Exogenous Hazard Separation)**: Physical actions (`minor_repair`, `seismic_retrofit`, `temporary_closure`) and inspections modify only asset capacity $\theta_a$ or belief $b_t(\theta_a)$, never altering L0 seismicity intensity $\Lambda(z_{\text{eq}})$.
- **Invariant I2 (Prospective Seismicity Calibration)**: L0 forecasts carry endogenous Negative-Binomial dispersion $r(z_t)$ validated by randomized PIT uniformity and clustered ETAS CSEP $S$-tests.
- **Invariant I3 (Jointly Elicitable Tail Scoring)**: Tail-risk estimates are evaluated strictly via the jointly proper Fissler–Ziegel (2016) score on $(\text{VaR}_\alpha, \text{CVaR}_\alpha)$, respecting point masses at $Y=0$ and collapse $Y=1$.
- **Invariant I4 (Multi-Fidelity Physical Consistency)**: The `fidelity=0` `BandFactoredEncoder` + `AdditiveElasticHead` surrogate preserves unit elastic slope as $S_a \to 0$ and aligns with 3-story MDOF collapse-onset boundaries.
- **Invariant I5 (Unbiasedness & Tail-Weight Stability)**: Proposal evolution in `GatedEvolutionaryAgent` can change *where* samples and high-fidelity solver calls are concentrated, but every candidate retains exact Girsanov likelihood ratios and unbiased difference control variates, gated by $\hat{k}_{\text{PSIS}} \le 0.50$ and $\text{ESS}/N \ge 0.15$.

---

## 4. Resolving the Nature, Distance & Agentic Critiques on California

Full empirical verification is reported in [`results/agentic_psha/BEFORE_AFTER_COMPARISON.md`](../../results/agentic_psha/BEFORE_AFTER_COMPARISON.md), [`results/agentic_psha/EVOLUTION_BENCHMARK_REPORT.md`](../../results/agentic_psha/EVOLUTION_BENCHMARK_REPORT.md), [`results/agentic_psha/NATURE_ABLATIONS_REPORT.md`](../../results/agentic_psha/NATURE_ABLATIONS_REPORT.md), and [`results/agentic_psha/DEEP_AUDIT_REPORT.md`](../../results/agentic_psha/DEEP_AUDIT_REPORT.md):

1. **Analytical 3D Finite-Fault Distance Physics ($R_{\text{rup}}, R_{JB}, R_x, Z_{\text{TOR}}$) & 3-Component Spatial Correlation**:
   - Point-source hypocentral distance $R_{\text{hyp}}$ severely underpredicts near-fault shaking along extended M6.5–M7.8 ruptures (e.g., 2019 M7.1 Ridgecrest station `CI.CCC` recorded `0.506 g` at $R_{\text{hyp}} = 35.39\text{ km}$ where point-source GMMs predict `0.090 g`). Analytical 3D inclined fault-patch geometry aligned with L0's learned fault-segment strike $\theta_k$ yields $R_{JB} = R_{\text{rup}} = 1.01\text{ km}$ and `0.615 g` (`6.82x` amplification), increasing 7-day Ridgecrest window $\text{CVaR}_{0.99}$ by `+40.7%` (`0.6541 -> 0.9206`).
   - Upgrading portfolio ground-motion simulation to the 3-component Al Atik et al. (2010) residual partition ($\tau\eta_e + \phi_{S2S}\delta S_s + \phi_{SS}\varepsilon_{es}$) with Jayaram & Baker (2009) period-dependent correlation and site-specific $V_{S30}$ increases 10-site California portfolio $\text{CVaR}_{0.99}$ by `+178%` over independent sites (`0.0741 -> 0.2059`).
2. **Breaking the L5 Two-Timescale vs. Single-Timescale & Myopic Tie (`retrofit_lead_steps = 1`, `H = 4` Rollout)**:
   - Under realistic 1-step capital construction mobilization lead-time (`retrofit_lead_steps = 1`), multi-step belief-hazard rollout (`plan_meso_rollout`, `H = 4`) initiates capital retrofit on the foreshock ramp while bridging the construction lag via temporary evacuation/closure, achieving **`0.0%` safety violations** and beating both 1-step `two_timescale_myopic_mpc` (`8.3%` violations) and `single_timescale_meso_only` (`8.3%` violations, higher $\text{CVaR}_{0.95}$ tail cost).
3. **Strict L4 Pareto Dominance via 3-Role Gated Evolution (`DiagnosticInspector` -> `StructuralStrategyProposer` -> `ParetoCertificationGatekeeper`)**:
   - Combining tail-conditional importance-weight-aware acquisition (`weight_aware_hf_gate`), quantile-aligned 2-fold cross-fitted Horvitz–Thompson control variates (`crossfit_cv_beta`), and regularized finite-fault spectral tilts (`k_tilt = 2, ridge_zgm = 2.5`) eliminates RMSE inflation on finite-fault California scenarios—simultaneously achieving the lowest RMSE, lowest compute cost, lowest $\text{Work} \times \text{MSE}$, and lowest PSIS $\hat{k} < 0.20$.
