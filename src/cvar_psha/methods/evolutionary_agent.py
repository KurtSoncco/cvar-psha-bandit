"""Outer Closed-Loop 3-Role Structural & Parametric Evolutionary Agent (L0->L4).

Surpasses LLM-only SciML frameworks (AgenticSciML, ATHENA) by organizing three
collaborative mathematical roles around a certified physical world model:
  1. ``DiagnosticInspector``: Audits L4 MFIS telemetry for ESS collapse, PSIS heavy
     tails (``k_hat > 0.50``), low tail-ESS, high-fidelity budget overuse, and
     elevated ``CVaR_alpha`` standard error.
  2. ``StructuralStrategyProposer``: Searches over combinatorial **structural
     operators** (Horvitz-Thompson weight-aware acquisition, 2-fold cross-fitted
     optimal control-variate ``beta*``, spectral-shape readout rank ``k_tilt``,
     ridge regularization, and defensive mixture bounds) plus optional bounded
     ``OllamaConfiguratorClient`` semantic hypotheses.
  3. ``ParetoCertificationGatekeeper``: Enforces Invariant I3/I5 hard tail gates
     (``ess_ratio >= 0.15``, ``psis_k_hat <= 0.50``, ``ess_tail >= min_tail_ess``)
     AND a Pareto non-degradation variance guard (``cvar_se <= max_se_inflation * incumbent_se``)
     so cheap low-fidelity draws can never be promoted at the expense of tail RMSE.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
import math
from typing import Any

import numpy as np

from cvar_psha.core.scoring import ElicitableRiskEstimate
from cvar_psha.jepa import ActionConditionedLightweightJEPA
from cvar_psha.methods.hjepa_pipeline_is import CANONICAL_PARETO_L4_KWARGS, EpistemicHJEPAConfig
from cvar_psha.methods.llm_configurator import OllamaConfiguratorClient


@dataclass(frozen=True)
class DiagnosticThresholds:
    """Hard statistical gates and diagnostic triggers for L4 tail-risk estimation."""

    min_ess_ratio: float = 0.15
    max_psis_k_hat: float = 0.50
    max_hf_fraction: float = 0.55
    min_tail_ess: float = 9.0
    max_cvar_se: float = 0.075


@dataclass(frozen=True)
class DiagnosticReport:
    """Structured diagnostic audit of a single or multi-seed L4 MFIS execution."""

    ess_ratio: float
    ess_tail: float
    psis_k_hat: float
    hf_fraction: float
    cvar_alpha: float
    cvar_se: float
    fz_score: float
    compute_cost_units: float
    failure_modes: tuple[str, ...]
    passed_hard_gates: bool
    composite_objective: float


class DiagnosticInspector:
    """Role 1: Audits L4 ``run_hjepa_mfis_pipeline`` outputs against Invariant I3 & I5 gates."""

    def __init__(self, thresholds: DiagnosticThresholds | None = None, fz_weight: float = 0.25):
        self.thresholds = thresholds or DiagnosticThresholds()
        self.fz_weight = float(fz_weight)

    def compute_objective(self, cvar_se: float, compute_cost_units: float, fz_score: float) -> float:
        """Work-normalized standard error + strictly proper Fissler-Ziegel anchor (lower is better)."""
        if not (math.isfinite(cvar_se) and math.isfinite(compute_cost_units) and math.isfinite(fz_score)):
            return float("inf")
        work_se = float(cvar_se) * math.sqrt(max(float(compute_cost_units), 1.0))
        return work_se + self.fz_weight * float(fz_score)

    def inspect(self, pipeline_result: dict[str, Any]) -> DiagnosticReport:
        """Inspect a single L4 pipeline output dict."""
        rep: ElicitableRiskEstimate = pipeline_result["report"]
        total_draws = max(int(pipeline_result.get("total_draws", 1)), 1)
        hf_calls = int(pipeline_result.get("hf_calls", 0))
        ess_ratio = float(rep.ess_total) / float(total_draws)
        hf_fraction = float(hf_calls) / float(total_draws)

        modes: list[str] = []
        finite_ok = (
            math.isfinite(rep.cvar_alpha)
            and math.isfinite(rep.cvar_se)
            and math.isfinite(rep.fz_score)
            and math.isfinite(rep.psis_k_hat)
        )
        if not finite_ok:
            modes.append("NONFINITE_ESTIMATE")
        if ess_ratio < self.thresholds.min_ess_ratio:
            modes.append("ESS_COLLAPSE")
        if not math.isfinite(rep.psis_k_hat) or rep.psis_k_hat > self.thresholds.max_psis_k_hat:
            modes.append("PSIS_HEAVY_TAIL")
        if hf_fraction > self.thresholds.max_hf_fraction:
            modes.append("HF_BUDGET_OVERUSE")
        if rep.ess_tail < self.thresholds.min_tail_ess:
            modes.append("LOW_TAIL_ESS")
        if math.isfinite(rep.cvar_se) and rep.cvar_se > self.thresholds.max_cvar_se:
            modes.append("HIGH_CVAR_SE")

        passed = (
            finite_ok
            and ess_ratio >= self.thresholds.min_ess_ratio
            and rep.psis_k_hat <= self.thresholds.max_psis_k_hat
            and hf_fraction <= self.thresholds.max_hf_fraction
            and rep.ess_tail >= self.thresholds.min_tail_ess
        )
        obj = self.compute_objective(rep.cvar_se, rep.compute_cost_units, rep.fz_score)
        return DiagnosticReport(
            ess_ratio=ess_ratio,
            ess_tail=float(rep.ess_tail),
            psis_k_hat=float(rep.psis_k_hat),
            hf_fraction=hf_fraction,
            cvar_alpha=float(rep.cvar_alpha),
            cvar_se=float(rep.cvar_se),
            fz_score=float(rep.fz_score),
            compute_cost_units=float(rep.compute_cost_units),
            failure_modes=tuple(modes),
            passed_hard_gates=passed,
            composite_objective=obj,
        )

    def aggregate_reports(self, reports: Sequence[DiagnosticReport]) -> DiagnosticReport:
        """Aggregate multi-seed diagnostics using worst-case safety gates (min ESS, max k_hat)."""
        if not reports:
            raise ValueError("reports must be non-empty")
        min_ess_ratio = min(r.ess_ratio for r in reports)
        mean_ess_tail = float(np.mean([r.ess_tail for r in reports]))
        max_k_hat = max(r.psis_k_hat for r in reports)
        mean_hf = float(np.mean([r.hf_fraction for r in reports]))
        mean_cvar = float(np.mean([r.cvar_alpha for r in reports]))
        inter_sd = float(np.std([r.cvar_alpha for r in reports], ddof=1)) if len(reports) > 1 else 0.0
        mean_boot_se = float(np.mean([r.cvar_se for r in reports]))
        eff_se = 0.80 * mean_boot_se + 0.20 * (inter_sd if inter_sd > 0.0 else mean_boot_se)
        mean_fz = float(np.mean([r.fz_score for r in reports]))
        mean_cost = float(np.mean([r.compute_cost_units for r in reports]))

        all_modes: list[str] = []
        for r in reports:
            for m in r.failure_modes:
                if m not in all_modes:
                    all_modes.append(m)

        passed = (
            all(math.isfinite(r.cvar_alpha) and math.isfinite(r.fz_score) for r in reports)
            and min_ess_ratio >= self.thresholds.min_ess_ratio
            and max_k_hat <= self.thresholds.max_psis_k_hat
            and mean_hf <= self.thresholds.max_hf_fraction
            and mean_ess_tail >= self.thresholds.min_tail_ess
        )
        obj = self.compute_objective(eff_se, mean_cost, mean_fz)
        return DiagnosticReport(
            ess_ratio=min_ess_ratio,
            ess_tail=mean_ess_tail,
            psis_k_hat=max_k_hat,
            hf_fraction=mean_hf,
            cvar_alpha=mean_cvar,
            cvar_se=eff_se,
            fz_score=mean_fz,
            compute_cost_units=mean_cost,
            failure_modes=tuple(all_modes),
            passed_hard_gates=passed,
            composite_objective=obj,
        )


@dataclass(frozen=True)
class ProposalHypothesis:
    """A candidate L4 structural operator & multi-fidelity gatekeeper configuration."""

    name: str
    config: EpistemicHJEPAConfig
    source: str
    rationale: str


@dataclass
class ArchiveEntry:
    """Evaluated hypothesis record stored in the evolutionary memory."""

    generation: int
    hypothesis: ProposalHypothesis
    diagnostic: DiagnosticReport
    promoted: bool


class ParetoCertificationGatekeeper:
    """Role 3: Enforces hard tail-stability gates plus Pareto non-degradation on CVaR SE."""

    def __init__(self, max_se_inflation: float = 1.12, min_rel_gain: float = 0.06):
        self.max_se_inflation = float(max_se_inflation)
        self.min_rel_gain = float(min_rel_gain)

    def should_promote(self, incumbent: DiagnosticReport, candidate: DiagnosticReport) -> bool:
        if not candidate.passed_hard_gates:
            return False
        if not incumbent.passed_hard_gates:
            return True
        # Never allow compute-saving mutations to inflate CVaR RMSE/SE beyond max_se_inflation
        if candidate.cvar_se > incumbent.cvar_se * self.max_se_inflation:
            return False
        return candidate.composite_objective <= incumbent.composite_objective * (1.0 - self.min_rel_gain) - 1e-6


class StructuralStrategyProposer:
    """Role 2: Proposes combinatorial structural operators & parametric refinements."""

    def __init__(
        self,
        rng: np.random.Generator,
        configurator: OllamaConfiguratorClient | None = None,
        allow_tail_jepa_proposals: bool = True,
    ):
        self.rng = rng
        self.configurator = configurator
        self.allow_tail_jepa_proposals = bool(allow_tail_jepa_proposals)

    @staticmethod
    def clamp_config(cfg: EpistemicHJEPAConfig, allow_tail_jepa: bool = True) -> EpistemicHJEPAConfig:
        hf_floor = float(np.clip(cfg.hf_prob_floor, 0.02, 0.25))
        hf_max = float(np.clip(cfg.hf_prob_max, max(0.32, hf_floor + 0.08), 0.85))
        lf_lvl = 3 if int(getattr(cfg, "low_fidelity_level", 0)) == 3 else 0
        use_ac = bool(cfg.use_action_conditioned_jepa) and bool(allow_tail_jepa)
        use_cl = bool(getattr(cfg, "use_pretrained_cross_layer_jepa", False)) and bool(allow_tail_jepa)
        return replace(
            cfg,
            defensive_eps=float(np.clip(cfg.defensive_eps, 0.05, 0.35)),
            max_eps_tilt=float(np.clip(cfg.max_eps_tilt, 0.60, 2.00)),
            max_zgm_tilt=float(np.clip(cfg.max_zgm_tilt, 0.15, 0.85)),
            max_zdur_tilt=float(np.clip(cfg.max_zdur_tilt, 0.10, 0.80)),
            hf_prob_floor=hf_floor,
            hf_prob_max=hf_max,
            max_hh_leverage=float(np.clip(getattr(cfg, "max_hh_leverage", 4.0), 1.5, 10.0)),
            low_fidelity_level=lf_lvl,
            k_tilt=int(np.clip(cfg.k_tilt, 1, 6)),
            ridge_zgm=float(np.clip(cfg.ridge_zgm, 0.20, 4.0)),
            fault_focus=float(np.clip(cfg.fault_focus, 0.0, 1.0)),
            fault_focus_scale=float(np.clip(cfg.fault_focus_scale, 0.18, 1.0)),
            use_action_conditioned_jepa=use_ac,
            use_pretrained_cross_layer_jepa=use_cl,
            use_dm_amis=bool(getattr(cfg, "use_dm_amis", True)),
        )

    def generate(
        self,
        diag: DiagnosticReport,
        base_cfg: EpistemicHJEPAConfig,
        generation: int = 0,
    ) -> list[ProposalHypothesis]:
        candidates: list[ProposalHypothesis] = []
        modes = set(diag.failure_modes)
        allow_tj = self.allow_tail_jepa_proposals

        # 1. Canonical Structural Operator: Near-Site Fault Focus + Collapse-Contour Ridge + Weight-Aware HT + Cross-Fitted Beta*
        ht_kw = dict(CANONICAL_PARETO_L4_KWARGS)
        if not allow_tj:
            ht_kw["use_action_conditioned_jepa"] = False
            ht_kw["use_pretrained_cross_layer_jepa"] = False
        candidates.append(
            ProposalHypothesis(
                name=f"gen{generation}_ht_weight_aware_crossfit",
                config=self.clamp_config(replace(base_cfg, **ht_kw), allow_tail_jepa=allow_tj),  # type: ignore[arg-type]
                source="structural_ht_crossfit",
                rationale="Activate canonical Pareto-certified weight-aware HT gating, 2-fold cross-fitted beta*, and sharpened near-fault focus.",
            )
        )

        # 2. Structural Operator: Variance-Minimizing High-Rank Spectral Readout
        candidates.append(
            ProposalHypothesis(
                name=f"gen{generation}_variance_pareto_rank4",
                config=self.clamp_config(
                    replace(
                        base_cfg,
                        weight_aware_hf_gate=True,
                        crossfit_cv_beta=True,
                        k_tilt=4,
                        ridge_zgm=0.45,
                        defensive_eps=max(0.14, base_cfg.defensive_eps),
                        hf_prob_floor=0.032,
                        hf_prob_max=0.60,
                    ),
                    allow_tail_jepa=allow_tj,
                ),
                source="structural_variance_pareto",
                rationale="Combine rank-4 spectral-shape Girsanov tilt with cross-fitted beta* and tail-protected HF allocation.",
            )
        )

        # 2b. Structural Operator: Agentic-JEPA Action-Conditioned & Cross-Layer Tail-JEPA Proposal Lookahead
        if allow_tj:
            jepa_pareto_kw = dict(CANONICAL_PARETO_L4_KWARGS)
            jepa_pareto_kw["use_action_conditioned_jepa"] = True
            jepa_pareto_kw["use_pretrained_cross_layer_jepa"] = True
            candidates.append(
                ProposalHypothesis(
                    name=f"gen{generation}_agentic_jepa_pareto",
                    config=self.clamp_config(
                        replace(
                            base_cfg,
                            **jepa_pareto_kw,  # type: ignore[arg-type]
                        ),
                        allow_tail_jepa=True,
                    ),
                    source="agentic_jepa_lookahead",
                    rationale="Enable action-conditioned Agentic-JEPA proposal lookahead over Girsanov tilts and weight-aware HT gating.",
                )
            )

        # 3. Tail-weight stabilization when ESS collapses or PSIS k_hat > 0.50
        if "ESS_COLLAPSE" in modes or "PSIS_HEAVY_TAIL" in modes:
            candidates.append(
                ProposalHypothesis(
                    name=f"gen{generation}_stabilize_defensive_mix",
                    config=self.clamp_config(
                        replace(
                            base_cfg,
                            defensive_eps=max(0.18, base_cfg.defensive_eps + 0.08),
                            max_eps_tilt=min(1.22, base_cfg.max_eps_tilt * 0.80),
                            max_zgm_tilt=min(0.42, base_cfg.max_zgm_tilt * 0.80),
                            weight_aware_hf_gate=True,
                            crossfit_cv_beta=True,
                            use_action_conditioned_jepa=allow_tj,
                            use_pretrained_cross_layer_jepa=allow_tj,
                            use_dm_amis=True,
                        ),
                        allow_tail_jepa=allow_tj,
                    ),
                    source="tail_stabilizer",
                    rationale="Increase defensive prior mixture and damp Girsanov shift norms to restore ESS and PSIS k_hat <= 0.50.",
                )
            )
            candidates.append(
                ProposalHypothesis(
                    name=f"gen{generation}_psis_damped_tilt",
                    config=self.clamp_config(
                        replace(
                            base_cfg,
                            defensive_eps=max(base_cfg.defensive_eps, 0.18),
                            max_eps_tilt=min(base_cfg.max_eps_tilt, 1.25),
                            apply_psis=True,
                            crossfit_cv_beta=True,
                        ),
                        allow_tail_jepa=allow_tj,
                    ),
                    source="psis_regularizer",
                    rationale="Enable Pareto-smoothed importance weights alongside conservative epsilon shift.",
                )
            )

        # 4. Tail-ESS recovery if HF queries were too sparse in the tail
        if "LOW_TAIL_ESS" in modes:
            candidates.append(
                ProposalHypothesis(
                    name=f"gen{generation}_boost_tail_hf_coverage",
                    config=self.clamp_config(
                        replace(
                            base_cfg,
                            weight_aware_hf_gate=True,
                            crossfit_cv_beta=True,
                            hf_prob_floor=max(0.035, base_cfg.hf_prob_floor),
                            hf_prob_max=min(0.75, max(0.58, base_cfg.hf_prob_max * 1.15)),
                        ),
                        allow_tail_jepa=allow_tj,
                    ),
                    source="tail_ess_booster",
                    rationale="Raise tail HF query ceiling under weight-aware gating to eliminate Horvitz-Thompson variance spikes.",
                )
            )

        # 5. Safe MFIS gate sharpener (never drops hf_prob_max below 0.48)
        if "HF_BUDGET_OVERUSE" in modes:
            candidates.append(
                ProposalHypothesis(
                    name=f"gen{generation}_safe_ht_gate_trim",
                    config=self.clamp_config(
                        replace(
                            base_cfg,
                            weight_aware_hf_gate=True,
                            crossfit_cv_beta=True,
                            hf_prob_floor=max(0.025, base_cfg.hf_prob_floor * 0.72),
                            hf_prob_max=max(0.48, base_cfg.hf_prob_max * 0.80),
                        ),
                        allow_tail_jepa=allow_tj,
                    ),
                    source="mfis_gate_sharpener",
                    rationale="Trim bulk LF-region HF calls via weight-aware gating while keeping collapse-boundary HF ceiling >= 0.48.",
                )
            )

        # 6. Local evolutionary perturbation around current incumbent
        candidates.append(
            ProposalHypothesis(
                name=f"gen{generation}_evo_mutation",
                config=self.clamp_config(
                    replace(
                        base_cfg,
                        weight_aware_hf_gate=True,
                        crossfit_cv_beta=True,
                        defensive_eps=base_cfg.defensive_eps + float(self.rng.normal(0.0, 0.015)),
                        max_eps_tilt=base_cfg.max_eps_tilt * float(self.rng.uniform(0.94, 1.06)),
                        max_zgm_tilt=base_cfg.max_zgm_tilt * float(self.rng.uniform(0.92, 1.12)),
                        hf_prob_max=max(0.48, base_cfg.hf_prob_max * float(self.rng.uniform(0.88, 1.04))),
                    ),
                    allow_tail_jepa=allow_tj,
                ),
                source="evolutionary_mutator",
                rationale="Local evolutionary exploration of the Pareto-guarded work-variance frontier.",
            )
        )

        # 7. Optional semantic Configurator hypotheses
        if self.configurator is not None:
            telemetry = {
                "ess_ratio": round(diag.ess_ratio, 4),
                "ess_tail": round(diag.ess_tail, 3),
                "psis_k_hat": round(diag.psis_k_hat, 4),
                "hf_fraction": round(diag.hf_fraction, 4),
                "cvar_se": round(diag.cvar_se, 5),
                "fz_score": round(diag.fz_score, 5),
                "failure_modes": list(diag.failure_modes),
                "incumbent_config": {
                    "defensive_eps": round(base_cfg.defensive_eps, 4),
                    "max_eps_tilt": round(base_cfg.max_eps_tilt, 4),
                    "max_zgm_tilt": round(base_cfg.max_zgm_tilt, 4),
                    "hf_prob_floor": round(base_cfg.hf_prob_floor, 4),
                    "hf_prob_max": round(base_cfg.hf_prob_max, 4),
                    "k_tilt": int(base_cfg.k_tilt),
                    "ridge_zgm": round(base_cfg.ridge_zgm, 4),
                    "weight_aware_hf_gate": bool(base_cfg.weight_aware_hf_gate),
                    "crossfit_cv_beta": bool(base_cfg.crossfit_cv_beta),
                    "use_action_conditioned_jepa": bool(base_cfg.use_action_conditioned_jepa),
                    "apply_psis": bool(base_cfg.apply_psis),
                },
            }
            try:
                llm_dicts = self.configurator.propose_diagnostic_hypotheses(telemetry)
                model_tag = getattr(self.configurator, "_resolved_model", None) or self.configurator.model
                for idx, d_cand in enumerate(llm_dicts):
                    candidates.append(
                        ProposalHypothesis(
                            name=f"gen{generation}_llm_cfg_{idx}",
                            config=self.clamp_config(replace(base_cfg, **d_cand), allow_tail_jepa=allow_tj),  # type: ignore[arg-type]
                            source="llm_configurator",
                            rationale=f"Bounded semantic Configurator ({model_tag}) hypothesis from diagnostic telemetry.",
                        )
                    )
            except Exception:
                pass

        return candidates


class LatentArchiveCriticJEPA:
    """Agentic-JEPA zero-simulation pre-screener over evolutionary diagnostic transitions.

    Learns ``(diag_state_t, candidate_config_action) -> outcome_diag_embedding_{t+1}``
    online from ``ArchiveEntry`` evaluations so ``GatedEvolutionaryAgent`` can pre-rank
    candidate mutations in sub-millisecond latent space while keeping
    ``ParetoCertificationGatekeeper`` strictly non-bypassable.
    """

    def __init__(self, seed: int = 91, pretrain: bool = False, n_pretrain: int = 240):
        # D8 fix: enable rolling replay buffer (n >= 16) so VICReg variance regularization is genuinely active!
        self.jepa = ActionConditionedLightweightJEPA(
            theta_dim=6,
            action_dim=7,
            feat_dim=5,
            embed_dim=6,
            lr=0.05,
            seed=seed,
            use_replay=True,
            replay_capacity=96,
        )
        self.n_updates = 0
        if pretrain:
            self.pretrain_offline(n_transitions=n_pretrain, seed=seed + 700)

    def pretrain_offline(self, n_transitions: int = 240, seed: int = 202611) -> dict[str, float]:
        """Pretrain Proposal-Critic JEPA offline on synthetic importance-sampling stability transitions.

        Learns the latent geometry separating heavy-tailed Girsanov proposals (low defensive_eps,
        aggressive max_eps_tilt -> PSIS k_hat > 0.50, ESS collapse) from Invariant-I5-safe,
        cross-fitted control-variate proposals prior to spending any Fid-2 OpenSees NLTHA calls.
        """
        rng = np.random.default_rng(seed)
        s_list, a_list, f_list, gw_list = [], [], [], []
        for _ in range(max(int(n_transitions), 32)):
            # Sample diverse prior diagnostic states (from degraded heavy-tail to healthy)
            ess0 = float(rng.uniform(0.04, 0.55))
            tail0 = float(rng.uniform(3.0, 26.0))
            k0 = float(rng.uniform(0.18, 0.92))
            hf0 = float(rng.uniform(0.12, 0.65))
            se0 = float(rng.uniform(0.022, 0.14))
            obj0 = se0 * math.sqrt(600.0 + 4800.0 * hf0) + 0.08
            s_vec = np.array(
                [ess0, math.tanh(tail0 / 20.0), math.tanh(k0), hf0, math.tanh(se0 * 10.0), math.tanh(obj0 / 4.0)],
                dtype=np.float64,
            )

            # Sample candidate EpistemicHJEPAConfig action parameters
            def_eps = float(rng.uniform(0.05, 0.32))
            eps_tilt = float(rng.uniform(0.65, 1.95))
            zgm_tilt = float(rng.uniform(0.15, 0.82))
            hf_max = float(rng.uniform(0.34, 0.80))
            k_tilt = int(rng.integers(1, 6))
            ht_cf = float(rng.random() < 0.65)
            act_j = float(rng.random() < 0.55)
            a_vec = np.array(
                [def_eps / 0.35, eps_tilt / 2.0, zgm_tilt / 0.85, hf_max / 0.85, k_tilt / 6.0, ht_cf, act_j],
                dtype=np.float64,
            )

            # Physical IS stability surrogate law (Hesterberg defensive mixture + Girsanov chi^2 divergence):
            tilt_sq = (eps_tilt ** 2) + 0.85 * k_tilt * ((zgm_tilt / 1.4) ** 2)
            k_next = max(
                0.10,
                0.22 + 0.24 * tilt_sq - 1.55 * def_eps - 0.09 * act_j + 0.18 * max(k0 - 0.50, 0.0) + float(rng.normal(0.0, 0.03)),
            )
            ess_next = float(
                np.clip(0.58 * math.exp(-0.35 * tilt_sq) + 0.55 * def_eps + 0.05 * act_j + rng.normal(0.0, 0.02), 0.03, 0.92)
            )
            tail_ess_next = max(2.0, 22.0 * ess_next * (0.45 + 0.75 * hf_max) * (1.0 + 0.20 * min(eps_tilt, 1.35)))
            se_next = max(
                0.015,
                0.078
                * (1.0 - 0.28 * ht_cf - 0.14 * act_j)
                * (1.0 + 0.45 * max(k_next - 0.42, 0.0))
                / math.sqrt(max(hf_max, 0.20) / 0.45)
                + float(rng.normal(0.0, 0.003)),
            )
            hf_frac_next = float(np.clip(0.42 * hf_max + 0.03, 0.08, 0.75))
            passed = (ess_next >= 0.15) and (k_next <= 0.50) and (tail_ess_next >= 9.0) and (hf_frac_next <= 0.55) and (se_next <= 0.075)
            obj_next = se_next * math.sqrt(600.0 + 4800.0 * hf_frac_next) + 0.075

            f_vec = np.array(
                [
                    1.0 if passed else -1.0,
                    math.tanh(2.0 / max(obj_next, 0.1)),
                    math.tanh(0.05 / max(se_next, 1e-3)),
                    math.tanh(2.0 * (0.50 - k_next)),
                    math.tanh(2.5 * (ess_next - 0.15)),
                ],
                dtype=np.float64,
            )
            gw = (1.0 / max(obj_next, 0.05)) if passed else 0.0
            s_list.append(s_vec)
            a_list.append(a_vec)
            f_list.append(f_vec)
            gw_list.append(gw)

        S = np.vstack(s_list)
        A = np.vstack(a_list)
        F_mat = np.vstack(f_list)
        GW = np.asarray(gw_list, dtype=np.float64)
        last_stats = {"loss_pred": 0.0, "loss_var": 0.0}
        for _ in range(12):
            perm = rng.permutation(len(S))
            for i0 in range(0, len(S), 32):
                sl = perm[i0 : i0 + 32]
                if sl.size >= 16:
                    last_stats = self.jepa.train_step(S[sl], A[sl], F_mat[sl], goal_weights=GW[sl])
                    self.n_updates += 1
        return last_stats

    def clone(self) -> "LatentArchiveCriticJEPA":
        """Deep-copy critic weights and replay buffer so offline-pretrained critic can be forked per episode."""
        import copy

        return copy.deepcopy(self)

    def pretrain_from_real_mfis_rollouts(
        self,
        pp_head,
        par_l0: dict[str, Any],
        l2_gen=None,
        l3_eval=None,
        inspector: DiagnosticInspector | None = None,
        n_episodes: int = 24,
        batch_size: int = 64,
        n_batches: int = 4,
        seed: int = 202631,
    ) -> dict[str, Any]:
        """Pretrain Proposal-Critic JEPA offline strictly from actual ``run_hjepa_mfis_pipeline`` rollouts.

        Eliminates hand-coded synthetic reward surrogates (zero ``-0.14 * act_j`` algebraic formula)
        and enforces ``LatentL2Generator(spectra_npz_path=None)`` (zero ``spectra.npz`` post-2018 records).
        """
        from cvar_psha.eq_jepa.l2_generator import LatentL2Generator
        from cvar_psha.eq_jepa.l3_multifidelity import AssetCapacityState, MultiFidelityL3
        from cvar_psha.methods.hjepa_pipeline_is import run_hjepa_mfis_pipeline

        if l2_gen is None:
            l2_gen = LatentL2Generator(spectra_npz_path=None)
        elif len(getattr(l2_gen, "record_ids", ())) > 0:
            raise ValueError(
                "pretrain_from_real_mfis_rollouts requires LatentL2Generator(spectra_npz_path=None) "
                "with zero spectra.npz bank records to prevent post-2018 ground-motion leakage."
            )
        if l3_eval is None:
            l3_eval = MultiFidelityL3(l2_gen.periods, seed=seed)
        insp = inspector or DiagnosticInspector()
        rng = np.random.default_rng(seed)

        s_list, a_list, f_list, gw_list = [], [], [], []
        n_ep = max(int(n_episodes), 8)
        n_passed = 0
        archetype_pool = (
            AssetCapacityState(eta=0.19, alpha_pv=-0.07, damage=0.28),
            AssetCapacityState(eta=0.21, alpha_pv=-0.06, damage=0.32),
            AssetCapacityState(eta=0.23, alpha_pv=-0.05, damage=0.36),
            AssetCapacityState(eta=0.20, alpha_pv=-0.06, damage=0.40),
            AssetCapacityState(eta=0.22, alpha_pv=-0.05, damage=0.26),
            AssetCapacityState(eta=0.24, alpha_pv=-0.07, damage=0.34),
        )
        for ep_i in range(n_ep):
            ep_seed = int(seed + 1009 * (ep_i + 1))
            site_lat = float(rng.uniform(33.6, 38.6))
            site_lon = float(rng.uniform(-122.4, -116.4))
            asset = archetype_pool[ep_i % len(archetype_pool)]
            init_cfg = EpistemicHJEPAConfig(
                alpha=0.99,
                batch_size=int(batch_size),
                n_batches=int(n_batches),
                defensive_eps=float(rng.uniform(0.05, 0.20)),
                max_eps_tilt=float(rng.uniform(1.10, 1.85)),
                max_zgm_tilt=float(rng.uniform(0.30, 0.75)),
                hf_prob_floor=float(rng.uniform(0.03, 0.08)),
                hf_prob_max=float(rng.uniform(0.32, 0.65)),
                weight_aware_hf_gate=bool(rng.random() < 0.45),
                crossfit_cv_beta=bool(rng.random() < 0.45),
                use_action_conditioned_jepa=False,
                use_pretrained_cross_layer_jepa=False,
                site_lat=site_lat,
                site_lon=site_lon,
                seed=ep_seed,
            )
            prev_diag = insp.inspect(run_hjepa_mfis_pipeline(pp_head, par_l0, l2_gen, l3_eval, asset, init_cfg))
            s_vec = self.encode_diag_state(prev_diag)

            # Evaluate a diverse subset of real proposer candidates + exploratory random mutation
            prop = StructuralStrategyProposer(np.random.default_rng(ep_seed + 17), allow_tail_jepa_proposals=True)
            cand_hyps = prop.generate(prev_diag, init_cfg, generation=1)
            # Add an intentionally aggressive / under-defended config so the critic also observes real PSIS/ESS failures
            bad_cfg = StructuralStrategyProposer.clamp_config(
                replace(
                    init_cfg,
                    defensive_eps=float(rng.uniform(0.05, 0.08)),
                    max_eps_tilt=float(rng.uniform(1.70, 1.98)),
                    max_zgm_tilt=float(rng.uniform(0.65, 0.84)),
                    hf_prob_max=float(rng.uniform(0.32, 0.42)),
                    weight_aware_hf_gate=False,
                    crossfit_cv_beta=False,
                    use_action_conditioned_jepa=False,
                    use_pretrained_cross_layer_jepa=False,
                )
            )
            cand_cfgs = [h.config for h in cand_hyps[:3]] + [bad_cfg]
            for c_idx, c_cand in enumerate(cand_cfgs):
                c_run = replace(c_cand, seed=ep_seed + 37 * (c_idx + 1))
                next_diag = insp.inspect(run_hjepa_mfis_pipeline(pp_head, par_l0, l2_gen, l3_eval, asset, c_run))
                a_vec = self.encode_config_action(c_run)
                f_vec = self.encode_outcome_features(next_diag)
                gw = (
                    (1.0 / max(next_diag.composite_objective, 0.05))
                    if (next_diag.passed_hard_gates and math.isfinite(next_diag.composite_objective))
                    else 0.0
                )
                n_passed += int(next_diag.passed_hard_gates)
                s_list.append(s_vec)
                a_list.append(a_vec)
                f_list.append(f_vec)
                gw_list.append(gw)

        S = np.vstack(s_list)
        A = np.vstack(a_list)
        F_mat = np.vstack(f_list)
        GW = np.asarray(gw_list, dtype=np.float64)
        last_stats = {"loss_pred": 0.0, "loss_var": 0.0}
        n_bs = min(32, len(S))
        for _ in range(16):
            perm = rng.permutation(len(S))
            for i0 in range(0, len(S), n_bs):
                sl = perm[i0 : i0 + n_bs]
                if sl.size >= min(16, len(S)):
                    last_stats = self.jepa.train_step(S[sl], A[sl], F_mat[sl], goal_weights=GW[sl])
                    self.n_updates += 1
        return {
            "n_real_transitions": int(len(S)),
            "hard_gate_pass_fraction": float(n_passed / max(len(S), 1)),
            "spectra_bank_records_used": int(len(getattr(l2_gen, "record_ids", ()))),
            "loss_pred": float(last_stats["loss_pred"]),
            "loss_var": float(last_stats["loss_var"]),
        }

    @staticmethod
    def encode_diag_state(diag: DiagnosticReport) -> np.ndarray:
        obj_s = math.tanh(diag.composite_objective / 4.0) if math.isfinite(diag.composite_objective) else 1.0
        k_s = math.tanh(diag.psis_k_hat) if math.isfinite(diag.psis_k_hat) else 1.0
        se_s = math.tanh(diag.cvar_se * 10.0) if math.isfinite(diag.cvar_se) else 1.0
        return np.array(
            [
                float(np.clip(diag.ess_ratio, 0.0, 1.0)),
                math.tanh(diag.ess_tail / 20.0),
                k_s,
                float(np.clip(diag.hf_fraction, 0.0, 1.0)),
                se_s,
                obj_s,
            ],
            dtype=np.float64,
        )

    @staticmethod
    def encode_config_action(cfg: EpistemicHJEPAConfig) -> np.ndarray:
        return np.array(
            [
                cfg.defensive_eps / 0.35,
                cfg.max_eps_tilt / 2.0,
                cfg.max_zgm_tilt / 0.85,
                cfg.hf_prob_max / 0.85,
                cfg.k_tilt / 6.0,
                float(cfg.weight_aware_hf_gate and cfg.crossfit_cv_beta),
                0.5 * (float(cfg.use_pretrained_cross_layer_jepa) + float(cfg.use_action_conditioned_jepa)),
            ],
            dtype=np.float64,
        )

    @staticmethod
    def encode_outcome_features(diag: DiagnosticReport) -> np.ndarray:
        gate_ok = 1.0 if diag.passed_hard_gates else -1.0
        inv_obj = math.tanh(2.0 / max(diag.composite_objective, 0.1)) if math.isfinite(diag.composite_objective) else -1.0
        inv_se = math.tanh(0.05 / max(diag.cvar_se, 1e-3)) if math.isfinite(diag.cvar_se) else -1.0
        k_margin = math.tanh(2.0 * (0.50 - diag.psis_k_hat)) if math.isfinite(diag.psis_k_hat) else -1.0
        ess_m = math.tanh(2.5 * (diag.ess_ratio - 0.15))
        return np.array([gate_ok, inv_obj, inv_se, k_margin, ess_m], dtype=np.float64)

    def update(self, prev_diag: DiagnosticReport, cfg: EpistemicHJEPAConfig, next_diag: DiagnosticReport) -> dict[str, float]:
        s_vec = self.encode_diag_state(prev_diag)[None, :]
        a_vec = self.encode_config_action(cfg)[None, :]
        f_vec = self.encode_outcome_features(next_diag)[None, :]
        gw = np.array(
            [
                (1.0 / max(next_diag.composite_objective, 0.05))
                if (next_diag.passed_hard_gates and math.isfinite(next_diag.composite_objective))
                else 0.0
            ],
            dtype=np.float64,
        )
        res = self.jepa.train_step(s_vec, a_vec, f_vec, goal_weights=gw)
        self.n_updates += 1
        return res

    def score_hypotheses(self, curr_diag: DiagnosticReport, hyps: Sequence[ProposalHypothesis]) -> np.ndarray:
        if not hyps or not self.jepa.has_goal or self.n_updates < 1:
            return np.zeros(len(hyps), dtype=np.float64)
        s_vec = self.encode_diag_state(curr_diag)[None, :]
        a_mat = np.vstack([self.encode_config_action(h.config) for h in hyps])
        return self.jepa.score_candidate_actions(s_vec, a_mat, trust_l2=0.0)


class GatedEvolutionaryAgent:
    """Orchestrates DiagnosticInspector, StructuralStrategyProposer & ParetoCertificationGatekeeper."""

    def __init__(
        self,
        inspector: DiagnosticInspector | None = None,
        configurator: OllamaConfiguratorClient | None = None,
        gatekeeper: ParetoCertificationGatekeeper | None = None,
        ucb_exploration: float = 0.08,
        use_jepa_critic: bool = True,
        pretrain_critic: bool = True,
        jepa_critic_weight: float = 0.14,
        seed: int = 0,
        critic: LatentArchiveCriticJEPA | None = None,
        allow_tail_jepa_proposals: bool = True,
    ):
        self.inspector = inspector or DiagnosticInspector()
        self.configurator = configurator
        self.gatekeeper = gatekeeper or ParetoCertificationGatekeeper()
        self.ucb_exploration = float(ucb_exploration)
        self.use_jepa_critic = bool(use_jepa_critic)
        self.pretrain_critic = bool(pretrain_critic and use_jepa_critic and critic is None)
        self.jepa_critic_weight = float(jepa_critic_weight)
        self.allow_tail_jepa_proposals = bool(allow_tail_jepa_proposals)
        self.rng = np.random.default_rng(seed)
        self.proposer = StructuralStrategyProposer(
            self.rng,
            configurator=configurator,
            allow_tail_jepa_proposals=self.allow_tail_jepa_proposals,
        )
        self.critic = critic.clone() if critic is not None else LatentArchiveCriticJEPA(seed=seed + 91, pretrain=self.pretrain_critic)
        self.archive: list[ArchiveEntry] = []
        self.family_counts: dict[str, int] = {}
        self.family_gains: dict[str, float] = {}

    def _ucb_rank(
        self,
        hyps: list[ProposalHypothesis],
        max_keep: int,
        curr_diag: DiagnosticReport | None = None,
    ) -> list[ProposalHypothesis]:
        total_n = sum(self.family_counts.values()) + 1
        jepa_bonuses = (
            self.critic.score_hypotheses(curr_diag, hyps)
            if (self.use_jepa_critic and curr_diag is not None)
            else np.zeros(len(hyps), dtype=np.float64)
        )
        scored: list[tuple[float, int, ProposalHypothesis]] = []
        for idx, h in enumerate(hyps):
            n_f = self.family_counts.get(h.source, 0)
            mean_gain = self.family_gains.get(h.source, 0.05) / max(n_f, 1)
            bonus = self.ucb_exploration * math.sqrt(math.log(total_n + 1.0) / (n_f + 1.0))
            j_bonus = self.jepa_critic_weight * float(jepa_bonuses[idx])
            scored.append((mean_gain + bonus + j_bonus, -idx, h))
        scored.sort(reverse=True)
        selected = [item[2] for item in scored[:max_keep]]
        # Never slice off tail-stabilizing operators when DiagnosticInspector flags heavy PSIS tails or ESS collapse!
        if (
            curr_diag is not None
            and max_keep >= 2
            and ("PSIS_HEAVY_TAIL" in curr_diag.failure_modes or "ESS_COLLAPSE" in curr_diag.failure_modes)
            and not any(h.source in ("tail_stabilizer", "psis_regularizer") for h in selected)
        ):
            stab_scored = [item for item in scored if item[2].source in ("tail_stabilizer", "psis_regularizer")]
            if stab_scored:
                selected[-1] = stab_scored[0][2]
        if (
            self.configurator is not None
            and max_keep >= 2
            and self.family_counts.get("llm_configurator", 0) == 0
            and not any(h.source == "llm_configurator" for h in selected)
        ):
            llm_hyps = [h for h in hyps if h.source == "llm_configurator"]
            if llm_hyps:
                rep_idx = -2 if (max_keep >= 3 and selected[-1].source in ("tail_stabilizer", "psis_regularizer")) else -1
                selected[rep_idx] = llm_hyps[0]
        return selected

    def propose_candidates(
        self,
        diag: DiagnosticReport,
        base_cfg: EpistemicHJEPAConfig,
        generation: int = 0,
        max_candidates: int = 4,
    ) -> list[ProposalHypothesis]:
        raw = self.proposer.generate(diag, base_cfg, generation=generation)
        return self._ucb_rank(raw, max_keep=max_candidates, curr_diag=diag)

    def evaluate_config_multiseed(
        self,
        cfg: EpistemicHJEPAConfig,
        eval_fn: Callable[[EpistemicHJEPAConfig], dict[str, Any]],
        seed_offsets: Sequence[int] = (0, 41, 82),
    ) -> DiagnosticReport:
        """Evaluate ``cfg`` across ``seed_offsets`` and aggregate worst-case gates."""
        per_seed = []
        for off in seed_offsets:
            res = eval_fn(replace(cfg, seed=int(cfg.seed) + int(off)))
            per_seed.append(self.inspector.inspect(res))
        return self.inspector.aggregate_reports(per_seed)

    def evolve(
        self,
        base_cfg: EpistemicHJEPAConfig,
        eval_fn: Callable[[EpistemicHJEPAConfig], dict[str, Any]],
        n_generations: int = 2,
        max_candidates_per_gen: int = 3,
        seed_offsets: Sequence[int] = (0, 41, 82),
    ) -> dict[str, Any]:
        """Run closed-loop Pareto-gated structural evolution."""
        incumbent_cfg = base_cfg
        baseline_diag = self.evaluate_config_multiseed(incumbent_cfg, eval_fn, seed_offsets=seed_offsets)
        incumbent_diag = baseline_diag
        incumbent_hyp = ProposalHypothesis(
            name="baseline_incumbent",
            config=incumbent_cfg,
            source="baseline",
            rationale="Initial EpistemicHJEPAConfig prior to structural evolutionary refinement.",
        )
        self.archive.append(
            ArchiveEntry(generation=0, hypothesis=incumbent_hyp, diagnostic=baseline_diag, promoted=baseline_diag.passed_hard_gates)
        )
        # D8 fix: no dummy self-transition (baseline_diag, incumbent_cfg, baseline_diag); train strictly on real transitions!

        for gen in range(1, n_generations + 1):
            hyps = self.propose_candidates(
                incumbent_diag, incumbent_cfg, generation=gen, max_candidates=max_candidates_per_gen
            )
            for hyp in hyps:
                prev_for_critic = incumbent_diag
                diag = self.evaluate_config_multiseed(hyp.config, eval_fn, seed_offsets=seed_offsets)
                if self.use_jepa_critic:
                    self.critic.update(prev_for_critic, hyp.config, diag)
                if self.gatekeeper.should_promote(incumbent_diag, diag):
                    gain = (
                        max(0.0, incumbent_diag.composite_objective - diag.composite_objective)
                        if math.isfinite(incumbent_diag.composite_objective)
                        else 1.0
                    )
                    incumbent_cfg = hyp.config
                    incumbent_diag = diag
                    incumbent_hyp = hyp
                    promoted = True
                else:
                    gain = 0.0
                    promoted = False

                self.family_counts[hyp.source] = self.family_counts.get(hyp.source, 0) + 1
                self.family_gains[hyp.source] = self.family_gains.get(hyp.source, 0.0) + gain
                self.archive.append(
                    ArchiveEntry(generation=gen, hypothesis=hyp, diagnostic=diag, promoted=promoted)
                )

        return {
            "baseline_diagnostic": asdict(baseline_diag),
            "promoted_name": incumbent_hyp.name,
            "promoted_source": incumbent_hyp.source,
            "promoted_config": incumbent_cfg,
            "promoted_diagnostic": asdict(incumbent_diag),
            "n_evaluated": len(self.archive),
            "n_rejected_by_gates": sum(1 for e in self.archive[1:] if not e.diagnostic.passed_hard_gates),
            "llm_proposals_evaluated": sum(1 for e in self.archive if e.hypothesis.source == "llm_configurator"),
            "archive_summary": [
                {
                    "generation": e.generation,
                    "name": e.hypothesis.name,
                    "source": e.hypothesis.source,
                    "rationale": e.hypothesis.rationale,
                    "passed_hard_gates": e.diagnostic.passed_hard_gates,
                    "ess_ratio": e.diagnostic.ess_ratio,
                    "ess_tail": e.diagnostic.ess_tail,
                    "psis_k_hat": e.diagnostic.psis_k_hat,
                    "hf_fraction": e.diagnostic.hf_fraction,
                    "cvar_alpha": e.diagnostic.cvar_alpha,
                    "cvar_se": e.diagnostic.cvar_se,
                    "compute_cost_units": e.diagnostic.compute_cost_units,
                    "composite_objective": e.diagnostic.composite_objective,
                    "promoted": e.promoted,
                }
                for e in self.archive
            ],
        }
