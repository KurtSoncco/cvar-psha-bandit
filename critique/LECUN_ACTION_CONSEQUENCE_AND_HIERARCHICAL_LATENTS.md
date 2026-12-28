# LeCun H-JEPA World-Model Protocol: How an Agent Sees Action Consequences & Hierarchical Latent Interpretation

**Companion to:** [`PR5_CRITIQUE_AND_PREREGISTRATION.md`](PR5_CRITIQUE_AND_PREREGISTRATION.md) and [`../AGENTS.md`](../AGENTS.md) (`§0` & `§1`)

---

## 1. Why Pure `L0` Seismicity Scoring Cannot Measure Action Consequences (`Invariant I1`)

In Yann LeCun's (2022) **Hierarchical Joint-Embedding Predictive Architecture (H-JEPA)** (*Actor + World Model + Cost/Critic + Configurator*), an autonomous agent plans by rolling out candidate action sequences $a_{t:t+H-1}$ inside a latent world model and evaluating downstream tail costs.

In seismic risk and infrastructure resilience (`EQ-JEPA`, `L0–L5`), the latent world state factorizes strictly into two physically distinct subspaces:

$$
S_t \;=\; \bigl(\, Z^{\text{exo}}_t,\; Z^{\text{endo}}_t \,\bigr), \qquad Z^{\text{exo}}_t = \bigl(z_{\text{slow},t},\, z_{\text{fast},t},\, z_{\text{reg},t},\, z_{\text{cell},t},\, z_{\text{seq},t}\bigr), \quad Z^{\text{endo}}_t = \bigl(b_t(\theta_a),\, \phi^{\text{IS}}_t\bigr)
$$

1. **Exogenous Tectonic & Sequence Subspace $Z^{\text{exo}}_t$ (`L0–L2`)**:
   - By **Hard Invariant `I1` (Exogenous Hazard Separation)**, human engineering interventions $a_t \in \{\text{noop}, \text{inspect\_visual}, \text{inspect\_shm\_ndt}, \text{temporary\_closure}, \text{minor\_repair}, \text{seismic\_retrofit}\}$ **cannot** influence earthquake occurrence:
     $$
     \left\| \frac{\partial \Lambda_{\text{L0}}(Z^{\text{exo}}_{t+\Delta})}{\partial a_t} \right\|_\infty = 0.
     $$
   - Consequently, testing `L0` CSEP log-likelihood alone tests only the **exogenous environment predictor**, never whether the agent sees the consequences of its actions.
2. **Endogenous Action-Conditioned Structural, Epistemic & Proposal Subspace $Z^{\text{endo}}_t$ (`L3–L5`)**:
   - Physical actions transform structural capacity parameters $\theta_a = (\eta, \alpha_{\text{pv}}, D, T_1, \zeta, \text{closed})$ ([`asset_pomdp.py`](../src/cvar_psha/envs/asset_pomdp.py)):
     - `temporary_closure` sets `closed = True` for step $t$ *only* (resetting `closed = False` at $t+1$ while leaving Park–Ang damage $D_t$ and post-yield softening $\alpha_{\text{pv}}$ unmitigated).
     - `minor_repair` reduces accumulated damage $D_{t+1} = 0.25 D_t$ without upgrading base-shear strength $\eta$ or post-yield slope $\alpha_{\text{pv}}$.
     - `seismic_retrofit` permanently shifts capacity $(\eta, \alpha_{\text{pv}}, D) \mapsto (\max(\eta, 0.38), \max(\alpha_{\text{pv}}, 0.02), 0.02)$.
   - Epistemic inspection actions (`inspect_shm_ndt`) leave physical state unchanged ($\mathcal{T}_{\text{phys}}(\theta_a, a_t) = \theta_a$) while emitting modal-frequency observations $o_{t+1} \sim p(f_1 \mid \theta_a)$ that collapse future particle-belief entropy $H(b_{t+1}(\theta_a))$ via Liu–West filtering.
   - Algorithmic proposal actions $\phi^{\text{IS}}_t$ (`ActionConditionedLightweightJEPA` in [`jepa.py`](../src/cvar_psha/jepa.py)) shift the `L4` multi-fidelity importance-sampling distribution and change $(\hat{k}_{\text{PSIS}}, \text{ESS}/N, \text{SE}_{\text{CVaR}})$.

**Key Principle:** An agent *"sees the consequences of its actions"* if and only if its **action-conditioned multi-step latent rollout** accurately predicts the **interaction** between multi-horizon exogenous hazard predictions $\hat{Z}^{\text{exo}}_{t+\Delta_1 : t+\Delta_H}$ and endogenous state/belief transitions $b_{t+1:t+H}(\theta_a \mid a_{t:t+H-1})$, causing it to select actions with provably lower realized multi-step tail loss (`Fissler–Ziegel` score on $(\text{VaR}_\alpha, \text{CVaR}_\alpha)$) than myopic or non-JEPA baselines.

---

## 2. Four Falsifiable Probes to Test Whether the Agent Sees Action Consequences (`AC-1`–`AC-4`)

### Probe `AC-1`: Counterfactual Multi-Horizon Action Divergence (`Myopic H=1` vs. `Bellman H=4`)
- **Mechanism**: In [`hjepa_mpc.py`](../src/cvar_psha/methods/hjepa_mpc.py), define the counterfactual $k$-step tail-risk consequence tensor for action $a_0$ at issue time $t$:
  $$
  \Delta \mathcal{R}_k(a_0, a_{\text{ref}} \mid Z^{\text{exo}}_t, b_t) \;=\; \text{CVaR}_\alpha\!\left(W_{t+k} \;\middle|\; \hat{Z}^{\text{exo}}_{t+k},\, \hat{b}_{t+k}(a_0)\right) - \text{CVaR}_\alpha\!\left(W_{t+k} \;\middle|\; \hat{Z}^{\text{exo}}_{t+k},\, \hat{b}_{t+k}(a_{\text{ref}})\right).
  $$
- **Diagnostic**: Compare `a_0 = temporary_closure` vs. `a_ref = seismic_retrofit` during an active swarm/aftershock sequence:
  - At $k = 0$ (immediate window), both satisfy $\text{CVaR}_{0.99} \le \bar{r}_{\text{op}}$, and `temporary_closure` costs `0.018` vs. `0.180`. A myopic (`H = 1`) agent is blind to $k \ge 1$ consequences and chooses `temporary_closure` (`6/6` episodes in `Agent-3`).
  - At $k \in \{1, 2, 3\}$ (subsequent windows predicted by $\hat{Z}^{\text{exo}}_{t+k}$), `temporary_closure` expires while degraded capacity $D_t = 0.48$ persists, so $\Delta \mathcal{R}_k(\text{closure}, \text{retrofit}) \gg 0$. An agent that sees multi-step consequences switches at $t = 0$ to `seismic_retrofit` *specifically when* $\sum_{k=1}^{H-1} \gamma^k \hat{\Lambda}(\hat{Z}^{\text{exo}}_{t+k})$ exceeds the retrofit breakeven threshold, and *refrains* from unnecessary capital expenditure when $\hat{Z}^{\text{exo}}_{t+1:t+H}$ predicts rapid Omori decay back to tectonic background!

### Probe `AC-2`: Epistemic Consequence Phase Plane (`Inspect-Then-Act` Rockafellar–Uryasev VoI)
- **Mechanism**: Because `inspect_shm_ndt` changes zero physical parameters at $t$, an agent only chooses it if its world model foresees how a future sensor reading $\hat{o}_{t+1}$ will alter its *own* second-stage recourse action $a^*_2(b_{t+1}(\theta \mid \hat{o}_{t+1}))$:
  $$
  \text{VoI}_{\text{CVaR}}(Z^{\text{exo}}_t, b_t) \;=\; \min_{a \in \mathcal{A}_{\text{act}}} J_{\text{CVaR}}(a \mid Z^{\text{exo}}_t, b_t) \;-\; J_{\text{CVaR}}\!\left(\text{inspect} \to a^*_2(\hat{b}_{t+1}) \;\middle|\; Z^{\text{exo}}_t, b_t\right).
  $$
- **Diagnostic**: Sweep the 2D phase plane of `(predicted L0 hazard intensity Λ(Z_exo), belief damage spread σ_D(b_t))`:
  - **Low hazard** or **tight belief** ($\sigma_D \to 0$, far from collapse cap): $\text{VoI}_{\text{CVaR}} = 0$ (inspection cannot flip $a^*_2$).
  - **Elevated sequence hazard $\Lambda(Z^{\text{exo}}_t)$ $\times$ high epistemic uncertainty straddling the $\bar{r}_{\text{op}}$ boundary**: $\text{VoI}_{\text{CVaR}} > c_{\text{inspect}} = 0.012$. Plotting the empirical decision-switch probability $P(a^*_2(\hat{b}_{t+1}) \neq a^*_1(b_t))$ directly visualizes the agent foreseeing the informational consequence of inspecting.

### Probe `AC-3`: Algorithmic Proposal-Action Consequence (`ActionConditionedLightweightJEPA` in `L4`)
- **Mechanism**: Before running expensive `Fid-2` 3-story NLTHA time-histories, `LatentArchiveCriticJEPA` embeds `(current IS telemetry, candidate mutation action Δφ)` and predicts whether the mutation will trigger `PSIS_HEAVY_TAIL` ($\hat{k}_{\text{PSIS}} > 0.50$) or `ESS_COLLAPSE` ($\text{ESS}/N < 0.15$).
- **Diagnostic**: Evaluate **out-of-sample counterfactual ranking accuracy** (Spearman $\rho$ and safety-violation precision/recall between predicted and realized $\hat{k}_{\text{PSIS}}, \text{SE}_{\text{CVaR}}$ across held-out site-crisis pairs) and **tight-budget Fissler–Ziegel error** at `30–50` `Fid-2` calls (where `Track 3` at `92–103` `Fid-2` calls saturated near the UCB ceiling).

### Probe `AC-4`: End-to-End Decision Regret of `H-JEPA` vs. Full-Strength `ETAS` (`B0`/`B1`)
- **Why this is the decisive `AGENTS.md §0` test**: Even when `L0` regional cell-count Poisson IG differences are modest, two downstream physical channels enter `L2–L5` decision-making that standard isotropic Poisson ETAS omits:
  1. **Directional Fault-Strike Anisotropy (`z_seq -> Q_1, Q_2`) $\to$ Site-Specific `L2` $R_{\text{rup}}$ Ground-Motion Tails**: Along a strike-slip rupture corridor, an isotropic Cauchy kernel and a `4:1` strike-aligned kernel with identical regional event counts assign up to `2–4x` different near-source exceedance rates at infrastructure assets positioned along strike vs. off strike.
  2. **Endogenous Sequence Overdispersion (`z -> r_disp`) $\to$ Compound-Burst Window $\text{CVaR}_\alpha$**: In `compound_poisson_window_cvar` (`hjepa_mpc.py` lines 111–115), Gamma-Poisson clustering $F_W(y) = (1 + \Lambda P(Y > y)/r(z))^{-r(z)}$ raises extreme window tail risk relative to independent Poisson $\exp(-\Lambda P(Y > y))$ during bursty swarms.
- **Pre-Registered Decision Metric**: Drive two identical `TwoTimescaleHJEPAMPC` controllers over unseen sequences—one conditioned on **true self-supervised H-JEPA** and one on **full-strength `M >= 2.0` ETAS (`B1`)**—and compare **realized cumulative Fissler–Ziegel tail loss and hard-cap violation rate** across the 10-site portfolio with block-bootstrap CIs.

---

## 3. Hierarchical Information & Latent Interpretation Framework

To comply with `AGENTS.md §0` Rules 9 & 10 and fulfill LeCun's H-JEPA design, each hierarchical latent level must (a) be trained via **genuine target-encoder latent prediction** $\mathcal{L}^{(l)} = \|\mathcal{P}^{(l)}(z^{(l)}_t, \Delta_l) - \text{sg}(f^{(l)}_{\text{EMA}}(x_{t:t+\Delta_l}))\|_2^2 + \mathcal{R}_{\text{VICReg/SIGReg}}(z^{(l)}_t)$ (replacing the current fixed future-count linear anchors `reg_tgt_anchor`, `cell_tgt_anchor`, `seq_tgt_anchor`), and (b) pass three quantitative interpretability checks:

| Hierarchy Level | Latent Tensor & Horizon | Physical Information Encoded | Downstream Controller Role (`L4–L5`) | Quantitative Interpretation Probe |
| :--- | :--- | :--- | :--- | :--- |
| **Macro (Slow Tectonic)** | $z_{\text{slow}} \in \mathbb{R}^{d_s}$ (`90–365 d`) | Regional moment-rate deficit, multi-month swarm loading, secular background shift | Sets Macro `seismic_retrofit` & top-down operational cap $\bar{r}_{\text{op}}(z_{\text{slow}})$ | Held-out linear probe $R^2$ on 90–365 d declustered background rate & $\partial \bar{r}_{\text{op}} / \partial z_{\text{slow}}$ |
| **Meso (Spatial Field)** | $z_{\text{cell}} \in \mathbb{R}^{440 \times d_c}$ (`7–28 d`, `24 km`) | Sub-threshold `M 2.0–2.8` microseismic swarm nucleation & local $b$-value stress shift | Triggers Meso `inspect_shm_ndt` preposterior VoI & targeted shoring | Cell-wise ROC-AUC / probe $R^2$ on spontaneous `M >= 2.8` nucleation in zero-`M>=2.8`-parent cells |
| **Fast (Sequence Corridor)** | $z_{\text{seq}} \in \mathbb{R}^{P \times d_q}$ (`1–7 d`, per-parent) | Empirical-Bayes sequence vitality, centroid migration dipole, fault-strike tensor $(Q_1, Q_2)$ | Steers directional `L2` site hazard, `L4` IS proposal tilt, & immediate `temporary_closure` | Cosine alignment $\cos(2\hat{\theta}(z_{\text{seq}}), 2\theta_{\text{fault}})$ & counterfactual clamping $\Delta a^*(z_{\text{seq}} \leftarrow 0)$ |

### Three Non-Redundancy & Causal Attribution Checks
1. **Conditional Information Gain Across Scales**: Measure incremental predictive skill when unfreezing levels one by one: `(c) constant latent` $\to$ `+ z_slow` $\to$ `+ z_cell` $\to$ `+ z_seq`, verifying each timescale adds non-redundant information on validation data before any blind look.
2. **Counterfactual Latent Clamping (`Ablation-at-Inference`)**: On active crisis episodes, clamp one level at a time to its stationary mean ($z_{\text{slow}} \leftarrow \bar{z}_{\text{slow}}$, $z_{\text{cell}} \leftarrow 0$, $z_{\text{seq}} \leftarrow 0$) and record **Action Flip Rate**:
   - Clamping $z_{\text{slow}}$ must selectively perturb Macro `seismic_retrofit` / $\bar{r}_{\text{op}}$;
   - Clamping $z_{\text{cell}}$ must selectively perturb Meso pre-mainshock/swarm `inspect_shm_ndt` VoI;
   - Clamping $z_{\text{seq}}$ must selectively perturb along-strike site `temporary_closure` and `L4` directional IS tilting.
3. **Pre-Push Gate (Why `git push` Remains Held)**:
   - Per your directive and `AGENTS.md §0`, `git push` is held until a genuinely self-supervised EMA-target H-JEPA `(a_ssl)` passes positive/negative/completeness-drift synthetic controls and beats both full-strength `M >= 2.0` ETAS (`B1`) and likelihood-only `(a_0)` on untouched blind data (or pre-registered `AC-4` downstream portfolio Fissler–Ziegel decision regret).

---

## 4. Empirical Stage 2 Verdict on `HP-1..3` & `AC-1..4` (`results/stage2_lambda/stage2_lecun_probes_summary.json`)

Executing all seven pre-registered probes on the genuine stop-gradient EMA-target model `(a_ssl)` (`true_ema_jepa_targets=True`, zero future-count anchors) yielded four clear scientific findings:

1. **Frozen Stage-1 Self-Supervised Latents Linearly Encode Post-$t_0$ Meso Nucleation & Fault-Strike Anisotropy (`HP-2` PASS on Meso & Fast; FAIL on 60d Macro)**:
   - Without ever seeing target `M >= 2.8` count labels during Stage 1, frozen meso cell latents $z_{\text{cell}}(t_0)$ predict strictly post-$t_0$ spontaneous `M >= 2.8` nucleation in zero-`M>=2.8`-parent cells with **ROC-AUC = `0.8582`** (`Pos-C3+`, `65,984` cells) and **`0.8480`** (`2016–2018` CA, `64,651` cells).
   - Frozen fast sequence latents $z_{\text{seq}}(t_0)$ recover the unobserved generator corridor strike tensor with **cosine alignment = `0.9079`** (`Pos-C3+`, `4,290` active parents) and predict strictly post-$t_0$ `[t_0, t_0+7 d)` California aftershock strike orientation with **cosine alignment = `0.5827`** (`1,902` active parents).
   - Conversely, macro $z_{\text{slow}}(t_0)$ has negative held-out linear $R^2$ (`-0.2337` `Pos-C3+`, `-0.2121` `CA`) for 60-day ahead declustered regional background rate, functioning instead as a global sequence-gain modulator (`+0.0289` IG in `HP-1` on CA, whereas `z_seq` subtracts `-0.0111` on 7-day CA cell counts).
2. **Forensic Audit of Stage-2 `AC-1` & `AC-2` (`AC-1` PARTIAL / Cap-Infeasibility Artifact; `AC-2` FAIL)**:
   - **`AC-1` (`PARTIAL — Infeasible-Cap Q-Values & Quiescent Closures Disclosed`)**: On sustained 4-window swarms (`[1.00, 0.96, 0.92, 0.88]`), `H = 4` Bellman rollout switched at $t = 0$ from myopic `temporary_closure` to permanent `seismic_retrofit`, *however* Stage-2's `from_catastrophic_rupture` hazard cache (`Λ = 0.18`) exceeded `cvar_cap = 0.11` under every action (producing `10^6`-penalized Q-values `240,435` vs `356,298` and `126,855` on rapid Omori decay) and selected `temporary_closure` (`0.0713` vs `0.1821`) rather than `noop` even during `0.05×` `quiescent_tectonic_background`.
   - **`AC-2` (`FAIL — 21-Node 17.4σ GL Quadrature × Infeasible-Cap Penalty Residual`)**: Post-run verification of `stage2_lecun_probes_summary.json` found **`decision_switch_prob = 0.0` at all 20 grid points**; spanning `17.37 σ` across `21` fixed Gauss–Legendre nodes left a `2.2e-5` per-particle discrete Bayes integral residual that multiplied the `10^6` infeasible-cap penalty (`cvar_cap = 0.085`) at `σ_D = 0.23, Λ >= 0.04`, creating `+0.0231` to `+0.0485` numerical-residual `net_voi` without any genuine posterior action switch.
3. **`L4` Proposal Critic Predicts Counterfactual IS Stability Before `Fid-2` NLTHA (`AC-3` PARTIAL)**:
   - `LatentArchiveCriticJEPA` achieves statistically significant out-of-sample counterfactual ranking across `65` candidate proposal mutations (`Spearman ρ = +0.3613, p = 0.0031`, hard-gate `ROC-AUC = 0.6097`) and outperforms matched Crude MC at `N = 144` (`OOS FZ 0.1565 vs 0.1953`), though `no_jepa_ucb` remains stronger at `1` generation (`OOS FZ 0.1537`, `CVaR RMSE 0.1311 vs 0.2216`).
4. **7-Day `α = 0.99` Discrete Portfolio Decisions Saturate at `noop`, While Proper Window Tail Scoring (`FZ`) Mirrors Directional vs Regional `L0` Skill (`HP-3` & `AC-4`)**:
   - Because single-week (`H = 7 d`) site-local `M >= 4.5` rates (`Λ_125km < 0.05/wk`) sit below the `1 - α = 0.01` weekly exceedance cap (`0.085`), discrete 7-day portfolio actions do not flip in `HP-3` (`0.0000`) or `AC-4` (`Δcost = 0.0`).
   - Evaluated via jointly proper window `Fissler–Ziegel` $(\text{VaR}_{0.99}, \text{CVaR}_{0.99})$ scoring, `(a_ssl)` significantly beats `B1` ETAS on fault-corridor anisotropic `Pos-C3+` (**`ΔFZ = -0.002205 [-0.003155, -0.001332]`**), while `B1` ETAS achieves slightly better window FZ on `2016–2018` CA (**`ΔFZ = +0.000216 [+0.000106, +0.000295]`**), confirming that `git push` remains rightly held until either (a) `L0` continuous-point `M >= 2.0` neural Hawkes-JEPA surpasses `B1_ml` on validation + a fresh blind region, or (b) the manuscript claims are reframed strictly around `L2–L5` certified multi-fidelity tail-risk & action-consequence world modeling with `L0` reported as statistically tied with full-strength `M >= 2.0` ML ETAS.

---

## 5. Stage 3 From-Scratch Empirical Reconciliation & Remaining Open Items (`28 Dec 2026`)

Stage 3 (`scripts/run_stage3_from_scratch_benchmark.py`, `results/stage3_l2l5_physics_and_probes.json`, `results/stage3_exploratory_rolling_and_gatec_eval.json`; `8` seeds, `40` Stage-1 SSL + `32` readout epochs, `(a_0)` compute-matched at `52` epochs/horizon, `0` new external data) implemented two structural repairs:
1. **`L0` Disjoint-Block Causal Temporal JEPA + `float64`-Exact `B1_ml` Continuous-Parent Nesting:** Eliminated `78%–90%` pre-$t_0$ target overlap (`0.0%` overlap across `12×60 d` macro, `13×28 d` meso, `6×7 d` fast causal past-block stacks predicting stop-gradient EMA future representations with `~98.2%` EMA turnover and `0` raw post-$t_0$ count shortcuts), enforced `max |(c_m20) - B1_ml| <= 1.15e-14` in `float64` via active continuous parent ruptures plus isotropic remainder `lambda_rem_64`, and upgraded `B1_ml` with symmetric 365-day causal rolling completeness thinning and two-stage `Powell -> L-BFGS-B` ML optimization.
2. **`L2–L5` Martingale Quadrature, Feasible MPC, Real-Rollout Proposal Critic, and Zero-Shot Real-Spectrum IDA:** Replaced fixed 21-node GL quadrature normalization with adaptive GL quadrature-differential transition normalization $P_{k,i} = M_{k,i}/\sum_{k'} M_{k',i}$ (preserving `f5_policy_vs_bruteforce` while guaranteeing `|gross_voi| < 1e-13` whenever `decision_switch_prob == 0.0` under `VIOLATION_SCALE = 10^6`), calibrated feasible `AC-1` risk caps (`cvar_cap = 0.14`), pretrained `LatentArchiveCriticJEPA` exclusively on real `MFIS` rollouts (`0` `spectra.npz` leakage), and evaluated zero-shot `CrossLayerTailJEPA` transfer on all `752` real California IDA rows.

### 5.1 Verified Stage-3 Wins
- **All `6` Contiguous 3-Year California Rolling-Origin Folds (`1998–2015`, `0` Cherry-Picking):** At `H = 7 d` (`13,878` target events, `930` windows), `(a_ssl) - B1_ml = +0.0448 [+0.0133, +0.0768]` nats/event (`6/6` folds positive, two-sided Rhoades $W$-test $p = 9.91 \times 10^{-100}$), positive in both the causal `B1`-active quartile (`+0.0420 [+0.0022, +0.0761]`) and quiet quartiles (`+0.0466 [+0.0106, +0.0883]`), and `+0.0727 [+0.0373, +0.1104]` over `B0_ml`. At `H = 1 d` (`3,872` events), `(a_ssl) - B1_ml = +0.0475 [-0.0128, +0.1190]` (`4/6` folds positive, unresolved by block CI; `+0.0486 [+0.0171, +0.0786]` vs `B0_ml`).
- **Quiet `2016–2018` California Parity & `Exploratory Look #2` CSEP Italy Disambiguation:** On quiet `2016–2018` CA, the `7 d` `B1_ml` gap shrank `8×` (`-0.0293 -> -0.0037 [-0.0261, +0.0122]`; `1 d`: `-0.0045 [-0.0400, +0.0310]`). On `Exploratory Look #2` CSEP Italy (`2005–2017 -> 2018–2025`, resolving `Look R2`'s supercritical fixed-HKJ06 `no_verdict`), `(a_ssl) - B1_ml = +0.0315 [+0.0017, +0.0625]` (`1 d`, `697` ev) and `+0.0546 [+0.0388, +0.0707]` (`7 d`, `2,308` ev); Prospective CA `2024-04 -> 2026-03` gave `+0.0426 [-0.0138, +0.0934]` (`1 d`) and `+0.0256 [-0.0069, +0.0565]` (`7 d`, both unresolved).
- **Hierarchical Probes & `L2–L5` Physics:** `HP-2` `CA 2016–2018` macro 60-day rank correlation flipped from `-0.133` to `Spearman ρ = +0.2657 (p = 0.00106)` with $R^2_{\text{OOS}}(\bar{y}_{\text{train}}) = +0.5943$ (`Pos-C3+` $R^2_{\text{test}} = +0.0871$, `ρ = +0.3484`), and meso spontaneous nucleation reached ROC-AUC `0.8519` (`CA`) / `0.9014` (`Pos-C3+`). `AC-1` selects `noop` on quiet background (`0` false closures) and `minor_repair` (`-15.3%` cost) on persistent swarms; `AC-2` achieves `1.11e-16` martingale error (`+0.001135` visual `net_voi` at `32.3%` switching); `AC-3` real-rollout critic achieves **Safety-Gate ROC-AUC `0.8773`** (`ρ = +0.4976`) and cuts `CVaR_0.99` RMSE to `0.0485` (`N = 256` `tail1_critic0`) and `0.0454` (`N = 384` `tail0_critic1`) vs `0.1037` / `0.0888` (`no_jepa_ucb`); and `752`-row zero-shot real-spectrum IDA RMSE drops `-52.4%` (`0.3590 -> 0.1710` vs uncalibrated `Sa/eta`, `0.1771 -> 0.1710` vs raw-context ridge).

### 5.2 Disclosed Negative / Unresolved Findings & Open Next Steps (`AGENTS.md §0`)
1. **`PLAN_GATE_C_AMENDMENT.md §4` Zero-Effect Control Shrinkage (`all_sec4_controls_passed: false`):** `B1_ml` nesting reduced `Neg-M20` and `Drift-M20` residual drift by `~83%–90%` to `-0.0062 [-0.0134, -0.0002]` and `-0.0086 [-0.0152, -0.0036]`, still narrowly below zero due to unshrunk Stage-2 linear readout variance; cross-validated L1/group-lasso gate thresholding is required before a blind test.
2. **Dense-Supervision Attribution (`(a_ssl)` vs `B1_ml`-Nested `(a_0)`):** Once `(a_0)` shares `B1_ml` zero-initialization and causal `M >= 2.0` block encoders, `(a_0)` severely overfits noisy/stationary controls (`-0.0687` on `Neg-M20`, `-0.0572` on `Drift-M20`), whereas on dense catalogs (`Pos-C3+`: `-0.0330`; `1998–2015` CA 7d: `-0.0071 [-0.0189, +0.0046]`; Italy 7d: `-0.0126 [-0.0298, +0.0045]`) `(a_0)` ties or slightly leads frozen `(a_ssl)`. Thus dense-catalog `L0` gains over `B1_ml` stem from the `B1_ml`-nested multi-scale representation + anisotropic parent readout, while self-supervised `JEPA` provides low-signal/stationary variance protection.
3. **STAI $M_c(t)$ in `B1_ml` & `>1,024` Active-Parent Cap:** Full-catalog `B1_ml` hits the `n = 0.985` cap (`kernel_opt_converged = false`) from unmodeled short-term aftershock incompleteness, and `max_active_parents = 1024` captures `45.7%–61.3%` of active M6+/M7+ triggered mass (remainder exact via `lambda_rem_64`).
4. **Blind Confirmation Gate (`PLAN_GATE_C_AMENDMENT.md §8`):** Requires co-author sign-off (Kurt, Sreenath, Filippo), pushed SHA-256 pre-registration, and a single look at an untouched CSEP region (e.g., GeoNet New Zealand) or post-`2026-04` prospective California seismicity.
