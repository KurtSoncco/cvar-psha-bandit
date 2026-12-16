"""LLM / Ollama Local & Cloud Configurator Bridge for Agentic H-JEPA PSHA.

Follows LeCun's Configurator separation strictly:
- An LLM (via local Ollama daemon ``http://127.0.0.1:11434`` routing local or
  ``:cloud`` models, direct Ollama Cloud ``https://ollama.com/api/chat``, or any
  OpenAI-compatible ``/v1/chat/completions`` endpoint) may ONLY operate at the
  **semantic Configurator boundary**:
    1. Parsing unstructured engineering field inspection notes into prior belief
       ``(damage_mean, damage_std)``.
    2. Translating stakeholder risk-governance directives into bounded caps
       ``(alpha, macro_cvar_cap, meso_cvar_cap, max_emergency_budget)``.
    3. Proposing bounded L4 MFIS hyperparameter & structural-operator hypotheses
       for ``GatedEvolutionaryAgent`` from diagnostic telemetry.
    4. Drafting human-readable post-event situation reports strictly grounded in
       certified JSON metrics.
- An LLM NEVER computes probabilities, importance weights, wavefields, CSEP gates,
  or CVaR values directly -- all numerical control remains in the certified
  PyTorch/NumPy H-JEPA + MFIS + POMDP-MPC stack (Invariants I1--I5).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import math
import os
import re
import time
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


CONFIGURATOR_SYSTEM_PROMPT = (
    "You are the Semantic Configurator for Agentic H-JEPA PSHA (eqjepa), operating "
    "strictly under LeCun's world-model Configurator boundary and Invariants I1-I5.\n"
    "Domain mechanics for L4 4-Level Girsanov + Multi-Fidelity Importance Sampling (MFIS):\n"
    "- Hard statistical gates require PSIS k_hat <= 0.50 and ESS_ratio >= 0.15.\n"
    "- If PSIS_HEAVY_TAIL (k_hat > 0.50) or ESS_COLLAPSE (ess_ratio < 0.15): increase "
    "defensive_eps (0.16-0.28), damp max_eps_tilt (0.95-1.30) and max_zgm_tilt (0.18-0.28), "
    "increase ridge_zgm (1.5-3.0), or enable apply_psis=true.\n"
    "- If HIGH_CVAR_SE or finite-fault variance spikes: enable weight_aware_hf_gate=true "
    "and crossfit_cv_beta=true, use regularized spectral rank k_tilt=2..4 with ridge_zgm=0.5..2.5.\n"
    "- If HF_BUDGET_OVERUSE (hf_fraction high): lower hf_prob_floor (0.025-0.035) and trim "
    "hf_prob_max (0.48-0.60) while keeping weight_aware_hf_gate=true so collapse-boundary "
    "queries are preserved.\n"
    "- If LOW_TAIL_ESS: raise hf_prob_max (0.60-0.75) with weight_aware_hf_gate=true.\n"
    "Never invent numerical risk metrics; when asked for JSON, output ONLY valid JSON."
)

PREFERRED_CLOUD_MODELS: tuple[str, ...] = (
    "gemma4:cloud",
    "deepseek-v4.1-flash:cloud",
    "kimi-k3.1-pro:cloud",
    "gpt-oss:120b-cloud",
    "glm-5.3:cloud",
    "mistral-large-4:cloud",
)

DIRECT_CLOUD_TAG_ALIASES: dict[str, str] = {
    "gemma4:cloud": "gemma4:31b",
    "gemma4": "gemma4:31b",
}

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _clamp(val: Any, low: float, high: float, default: float) -> float:
    if isinstance(val, bool):
        return default
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    if not (v == v):  # NaN check
        return default
    return min(max(v, low), high)


def _clamp_int(val: Any, low: int, high: int, default: int) -> int:
    if isinstance(val, bool):
        return default
    try:
        v = int(round(float(val)))
    except (TypeError, ValueError):
        return default
    return min(max(v, low), high)


def extract_json_payload(raw_text: str) -> Any:
    """Robustly parse JSON from local or cloud LLM responses (strips fences & <think>)."""
    if not raw_text:
        return {}
    cleaned = _THINK_RE.sub("", raw_text).strip()
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fallback: locate outermost JSON object or array in mixed prose
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    return {}


def _base_origin(endpoint: str) -> str:
    parsed = urlparse(endpoint)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return "http://127.0.0.1:11434"


def _is_direct_ollama_cloud(endpoint: str) -> bool:
    host = (urlparse(endpoint).hostname or "").lower()
    return host in ("ollama.com", "www.ollama.com", "api.ollama.com")


@dataclass
class OllamaConfiguratorClient:
    """Zero-dependency Ollama (Local Daemon, Cloud Tag & OpenAI-v1) Configurator client.

    Supports three endpoint shapes automatically:
      - ``http://127.0.0.1:11434/api/chat`` (default; supports system context & ``think=False``)
      - ``http://127.0.0.1:11434/api/generate`` (Ollama generate API)
      - ``http://127.0.0.1:11434/v1/chat/completions`` or ``https://ollama.com/v1/chat/completions``
    """

    model: str = field(default_factory=lambda: os.environ.get("OLLAMA_MODEL", "auto"))
    endpoint: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_ENDPOINT", "http://127.0.0.1:11434/api/chat")
    )
    api_key: str | None = field(default_factory=lambda: os.environ.get("OLLAMA_API_KEY"))
    timeout_s: float = 45.0
    think: bool = False
    system_prompt: str = CONFIGURATOR_SYSTEM_PROMPT
    transport_fn: Callable[[str, bool], str] | None = None
    _resolved_model: str | None = field(default=None, init=False, repr=False)
    last_call_metadata: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    call_history: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def list_available_models(self) -> list[str]:
        """Query ``/api/tags`` on the configured Ollama host and return model names."""
        tags_url = f"{_base_origin(self.endpoint)}/api/tags"
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = Request(tags_url, headers=headers)
        try:
            with urlopen(req, timeout=min(self.timeout_s, 3.0)) as resp:  # nosec B310: explicit Ollama host
                data = json.loads(resp.read().decode("utf-8"))
        except (URLError, TimeoutError, OSError, ValueError):
            return []
        models = data.get("models", [])
        return [str(m["name"]) for m in models if isinstance(m, dict) and "name" in m]

    def resolve_model(self) -> str:
        """Resolve ``model='auto'`` or normalize local ``:cloud`` vs direct ``ollama.com`` tags."""
        if self._resolved_model is not None:
            return self._resolved_model

        direct_cloud = _is_direct_ollama_cloud(self.endpoint)
        requested = (self.model or "auto").strip()

        if direct_cloud:
            if requested == "auto":
                self._resolved_model = "gemma4:31b"
                return self._resolved_model
            if requested in DIRECT_CLOUD_TAG_ALIASES:
                self._resolved_model = DIRECT_CLOUD_TAG_ALIASES[requested]
            elif requested.endswith(":cloud"):
                self._resolved_model = requested[: -len(":cloud")]
            elif requested.endswith("-cloud"):
                self._resolved_model = requested[: -len("-cloud")]
            else:
                self._resolved_model = requested
            return self._resolved_model

        # Local Ollama daemon (routes both `:cloud` and local GGUF models)
        available: list[str] = []
        try:
            available = self.list_available_models()
        except Exception:
            available = []

        if requested == "auto":
            sys2_avail = [m for m in available if not m.lower().startswith("clef")]
            for pref in PREFERRED_CLOUD_MODELS:
                if pref in sys2_avail:
                    self._resolved_model = pref
                    return self._resolved_model
            cloud_installed = [m for m in sys2_avail if m.endswith(":cloud") or m.endswith("-cloud")]
            if cloud_installed:
                self._resolved_model = cloud_installed[0]
            elif sys2_avail:
                self._resolved_model = sys2_avail[0]
            else:
                self._resolved_model = "gemma4:cloud"
            return self._resolved_model

        if available and requested not in available:
            # Automatically match bare family/tag names to installed `:cloud` / `-cloud` variants
            for candidate in (f"{requested}:cloud", f"{requested}-cloud"):
                if candidate in available:
                    self._resolved_model = candidate
                    return self._resolved_model
            prefix_matches = [m for m in available if m.startswith(f"{requested}:") or m.startswith(f"{requested}-")]
            if prefix_matches:
                self._resolved_model = prefix_matches[0]
                return self._resolved_model

        self._resolved_model = requested
        return self._resolved_model

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _record_call(self, prompt: str, raw_response: str, meta: dict[str, Any]) -> None:
        inline_thinks = _THINK_RE.findall(raw_response or "")
        thinking_txt = str(meta.get("thinking") or "").strip()
        if not thinking_txt and inline_thinks:
            thinking_txt = "\n".join(
                re.sub(r"^<think>|</think>$", "", blk, flags=re.IGNORECASE).strip() for blk in inline_thinks
            ).strip()
        meta["thinking"] = thinking_txt
        self.last_call_metadata = meta
        self.call_history.append(
            {
                **meta,
                "prompt": prompt,
                "thinking": thinking_txt,
                "response": raw_response,
            }
        )

    def _post_json_with_think_fallback(self, url: str, payload_dict: dict[str, Any]) -> dict[str, Any]:
        req = Request(url, data=json.dumps(payload_dict).encode("utf-8"), headers=self._build_headers())
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:  # nosec B310: explicit Ollama/OpenAI endpoint
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 400 and "think" in payload_dict:
                fallback_payload = {k: v for k, v in payload_dict.items() if k != "think"}
                req2 = Request(
                    url, data=json.dumps(fallback_payload).encode("utf-8"), headers=self._build_headers()
                )
                with urlopen(req2, timeout=self.timeout_s) as resp2:  # nosec B310: explicit Ollama/OpenAI endpoint
                    return json.loads(resp2.read().decode("utf-8"))
            raise

    def _invoke(self, prompt: str, json_mode: bool = True) -> str:
        """Send prompt to local/cloud Ollama endpoint or injected test transport."""
        if self.transport_fn is not None:
            raw_out = self.transport_fn(prompt, json_mode)
            self._record_call(prompt, raw_out, {"model": self.model, "transport": "injected", "json_mode": json_mode})
            return raw_out

        target_model = self.resolve_model()
        ep_lower = self.endpoint.rstrip("/").lower()

        if ep_lower.endswith("/v1/chat/completions") or ep_lower.endswith("/v1"):
            url = self.endpoint if ep_lower.endswith("/completions") else f"{self.endpoint.rstrip('/')}/chat/completions"
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            payload_dict: dict[str, Any] = {
                "model": target_model,
                "messages": messages,
                "stream": False,
                "temperature": 0.1,
            }
            if json_mode:
                payload_dict["response_format"] = {"type": "json_object"}
            body = self._post_json_with_think_fallback(url, payload_dict)
            choices = body.get("choices", [])
            msg = choices[0].get("message", {}) if choices else {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning") or msg.get("reasoning_content") or msg.get("thinking") or "")
            self._record_call(
                prompt,
                content,
                {
                    "model": body.get("model", target_model),
                    "endpoint": url,
                    "json_mode": json_mode,
                    "usage": body.get("usage", {}),
                    "thinking": reasoning,
                },
            )
            return content

        if ep_lower.endswith("/api/generate"):
            payload_dict = {
                "model": target_model,
                "prompt": prompt,
                "stream": False,
                "think": self.think,
                "options": {"temperature": 0.1},
            }
            if self.system_prompt:
                payload_dict["system"] = self.system_prompt
            if json_mode:
                payload_dict["format"] = "json"
            body = self._post_json_with_think_fallback(self.endpoint, payload_dict)
            raw_resp = str(body.get("response", "{}"))
            self._record_call(
                prompt,
                raw_resp,
                {
                    "model": body.get("model", target_model),
                    "endpoint": self.endpoint,
                    "json_mode": json_mode,
                    "total_duration_ms": round(float(body.get("total_duration", 0)) / 1e6, 2),
                    "eval_count": body.get("eval_count", 0),
                    "thinking": str(body.get("thinking") or ""),
                },
            )
            return raw_resp

        # Default: Ollama `/api/chat`
        chat_url = self.endpoint if ep_lower.endswith("/api/chat") else f"{_base_origin(self.endpoint)}/api/chat"
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload_dict = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "options": {"temperature": 0.1},
        }
        if json_mode:
            payload_dict["format"] = "json"
        body = self._post_json_with_think_fallback(chat_url, payload_dict)
        msg = body.get("message", {}) if isinstance(body.get("message"), dict) else {}
        raw_resp = str(msg.get("content", "{}"))
        self._record_call(
            prompt,
            raw_resp,
            {
                "model": body.get("model", target_model),
                "endpoint": chat_url,
                "json_mode": json_mode,
                "total_duration_ms": round(float(body.get("total_duration", 0)) / 1e6, 2),
                "eval_count": body.get("eval_count", 0),
                "thinking": str(msg.get("thinking") or body.get("thinking") or ""),
            },
        )
        return raw_resp

    def _query_json(self, prompt: str) -> Any:
        raw = self._invoke(prompt, json_mode=True)
        return extract_json_payload(raw)

    def parse_inspection_note_to_prior(self, note_text: str) -> dict[str, float]:
        """Parse an unstructured bridge/building field memo into bounded belief priors."""
        prompt = (
            "Extract seismic structural damage belief parameters as JSON with exact keys "
            "'damage_mean' (float in 0.0 to 0.9, where 0.0=undamaged, 0.2= hairline cracking, "
            "0.5=moderate cover spalling/hinging, 0.8=severe core crushing) and "
            "'damage_std' (epistemic uncertainty float in 0.03 to 0.30) from this "
            f"engineering inspection note:\n{note_text}"
        )
        parsed = self._query_json(prompt)
        if not isinstance(parsed, dict):
            parsed = {}
        # Hard numerical safety bounds (Configurator guardrail)
        d_mean = _clamp(parsed.get("damage_mean", 0.25), 0.0, 0.90, 0.25)
        d_std = _clamp(parsed.get("damage_std", 0.15), 0.03, 0.30, 0.15)
        return {"damage_mean": d_mean, "damage_std": d_std}

    def parse_stakeholder_risk_profile(self, directive_text: str) -> dict[str, float]:
        """Translate natural-language stakeholder risk directives into bounded L4/L5 caps."""
        prompt = (
            "Translate this infrastructure risk-governance directive into JSON with exact keys "
            "'alpha' (tail quantile 0.90 to 0.995), 'macro_cvar_cap' (annual CVaR ceiling 0.10 to 0.50), "
            "'meso_cvar_cap' (operational window CVaR ceiling 0.03 to 0.25, must not exceed macro_cvar_cap), "
            "and 'max_emergency_budget' (normalized portfolio budget 0.02 to 0.30):\n"
            f"{directive_text}"
        )
        parsed = self._query_json(prompt)
        if not isinstance(parsed, dict):
            parsed = {}
        alpha = _clamp(parsed.get("alpha", 0.99), 0.90, 0.995, 0.99)
        macro_cap = _clamp(parsed.get("macro_cvar_cap", 0.28), 0.10, 0.50, 0.28)
        meso_cap = _clamp(parsed.get("meso_cvar_cap", 0.08), 0.03, min(0.25, macro_cap), 0.08)
        budget = _clamp(parsed.get("max_emergency_budget", 0.085), 0.02, 0.30, 0.085)
        return {
            "alpha": alpha,
            "macro_cvar_cap": macro_cap,
            "meso_cvar_cap": meso_cap,
            "max_emergency_budget": budget,
        }

    def propose_diagnostic_hypotheses(self, telemetry: dict[str, Any]) -> list[dict[str, float | int | bool]]:
        """Propose bounded L4 MFIS hyperparameter & structural mutations from diagnostic telemetry.

        Every returned candidate is strictly clamped to invariant-safe proposal bounds
        and must still pass ``GatedEvolutionaryAgent`` numerical verification before use.
        """
        prompt = (
            "Given this L4 Multi-Fidelity Importance Sampling diagnostic telemetry JSON:\n"
            f"{json.dumps(telemetry, sort_keys=True)}\n"
            "Return JSON with key 'candidates' containing a list of 2 distinct dicts with keys: "
            "'defensive_eps' (0.05..0.35), 'max_eps_tilt' (0.60..2.00), "
            "'max_zgm_tilt' (0.15..0.85), 'max_zdur_tilt' (0.10..0.80), "
            "'hf_prob_floor' (0.02..0.25), 'hf_prob_max' (0.32..0.85), "
            "'apply_psis' (bool), 'weight_aware_hf_gate' (bool), "
            "'crossfit_cv_beta' (bool), 'k_tilt' (int 1..6), 'ridge_zgm' (0.20..4.0), "
            "'use_action_conditioned_jepa' (bool), 'use_dm_amis' (bool), "
            "'max_hh_leverage' (1.5..10.0), 'low_fidelity_level' (int 0 or 3)."
        )
        parsed = self._query_json(prompt)
        raw_list: list[Any] = []
        if isinstance(parsed, dict) and isinstance(parsed.get("candidates"), list):
            raw_list = parsed["candidates"]
        elif isinstance(parsed, list):
            raw_list = parsed

        return _clamp_candidates_list(raw_list)

    def draft_situation_report(self, summary: dict[str, Any], offline_fallback: bool = True) -> str:
        """Draft a concise engineering situation report strictly grounded in certified metrics."""
        prompt = (
            "Write a concise 4-bullet seismic risk & portfolio operations situation report "
            "using ONLY the exact numbers in this certified JSON summary (do not invent or alter "
            "any numerical value):\n"
            f"{json.dumps(summary, sort_keys=True)}"
        )
        try:
            text = _THINK_RE.sub("", self._invoke(prompt, json_mode=False)).strip()
            if text:
                return text
        except Exception:
            if not offline_fallback:
                raise
        # Deterministic certified fallback when no local/cloud Ollama server is reachable
        cvar_v = summary.get("cvar_alpha", "N/A")
        act_v = summary.get("selected_action", summary.get("recommended_action", "N/A"))
        k_v = summary.get("psis_k_hat", "N/A")
        spend_v = summary.get("total_spend", "N/A")
        return (
            f"- Certified Tail Risk (CVaR): {cvar_v}\n"
            f"- PSIS Tail Stability (k_hat): {k_v}\n"
            f"- Selected POMDP-MPC Action: {act_v}\n"
            f"- Portfolio Emergency Spend: {spend_v}"
        )


def _clamp_candidates_list(raw_list: list[Any]) -> list[dict[str, float | int | bool]]:
    safe_candidates: list[dict[str, float | int | bool]] = []
    for item in raw_list[:4]:
        if not isinstance(item, dict):
            continue
        hf_floor = _clamp(item.get("hf_prob_floor", 0.04), 0.02, 0.25, 0.04)
        hf_max = _clamp(item.get("hf_prob_max", 0.65), max(0.25, hf_floor + 0.05), 0.85, 0.65)
        cand: dict[str, float | int | bool] = {
            "defensive_eps": _clamp(item.get("defensive_eps", 0.14), 0.05, 0.35, 0.14),
            "max_eps_tilt": _clamp(item.get("max_eps_tilt", 1.45), 0.60, 2.00, 1.45),
            "max_zgm_tilt": _clamp(item.get("max_zgm_tilt", 0.35), 0.15, 0.85, 0.35),
            "max_zdur_tilt": _clamp(item.get("max_zdur_tilt", 0.45), 0.10, 0.80, 0.45),
            "hf_prob_floor": hf_floor,
            "hf_prob_max": hf_max,
            "apply_psis": bool(item.get("apply_psis", False)),
        }
        if "weight_aware_hf_gate" in item:
            cand["weight_aware_hf_gate"] = bool(item["weight_aware_hf_gate"])
        if "crossfit_cv_beta" in item:
            cand["crossfit_cv_beta"] = bool(item["crossfit_cv_beta"])
        if "k_tilt" in item:
            cand["k_tilt"] = _clamp_int(item["k_tilt"], 1, 6, 2)
        if "ridge_zgm" in item:
            cand["ridge_zgm"] = _clamp(item["ridge_zgm"], 0.20, 4.0, 1.0)
        if "use_action_conditioned_jepa" in item:
            cand["use_action_conditioned_jepa"] = bool(item["use_action_conditioned_jepa"])
        if "use_dm_amis" in item:
            cand["use_dm_amis"] = bool(item["use_dm_amis"])
        if "max_hh_leverage" in item:
            cand["max_hh_leverage"] = _clamp(item["max_hh_leverage"], 1.5, 10.0, 4.0)
        if "low_fidelity_level" in item:
            lf_raw = _clamp_int(item["low_fidelity_level"], 0, 3, 0)
            cand["low_fidelity_level"] = 3 if lf_raw == 3 else 0
        safe_candidates.append(cand)
    return safe_candidates


def _find_ungrounded_decimals(text: str, summary: dict[str, Any], tol: float = 1.5e-3) -> list[str]:
    """Check 2+ decimal precision floats in ``text`` against numbers present in ``summary``."""
    allowed: list[float] = []
    for v in summary.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            allowed.append(float(v))
            allowed.append(float(v) * 100.0)  # percentage rendering (e.g., 0.11 -> 11.00%)
    ungrounded: list[str] = []
    for tok in re.findall(r"(?<![A-Za-z0-9_])-?\d+\.\d{2,}(?![A-Za-z0-9_])", text):
        try:
            val = float(tok)
        except ValueError:
            continue
        if not any(abs(val - a) <= tol for a in allowed):
            ungrounded.append(tok)
    return ungrounded


JEV_SYSTEM1_PROMPT = (
    "You are a fast JEV-style System-1 typed decision & verification gate for Agentic H-JEPA PSHA. "
    "Evaluate inputs conservatively without prose: output ONLY valid JSON containing the requested "
    "typed fields PLUS 'confidence' (calibrated float 0.0 to 1.0) and 'verdict' ('ACCEPT' if "
    "unambiguous, consistent, and routine; 'ESCALATE' if observations conflict, internal structural "
    "state is hidden/uncertain, governance constraints compete, or multiple failure modes interact)."
)

SYSTEMONE_DECISION_PREFIXES: tuple[str, ...] = ("clef",)

_DAMAGE_ANCHORS: tuple[float, ...] = (0.04, 0.20, 0.48, 0.70, 0.88)
_ALPHA_ANCHORS: tuple[float, ...] = (0.90, 0.95, 0.99, 0.995)
_MACRO_CAP_ANCHORS: tuple[float, ...] = (0.12, 0.20, 0.28, 0.42)
_MESO_CAP_ANCHORS: tuple[float, ...] = (0.035, 0.065, 0.08, 0.16)
_BUDGET_ANCHORS: tuple[float, ...] = (0.025, 0.06, 0.085, 0.12, 0.22)

_SYSTEMONE_L4_OPERATOR_LIBRARY: dict[str, dict[str, float | int | bool]] = {
    "variance_pareto_rank4": {
        "defensive_eps": 0.14,
        "max_eps_tilt": 1.35,
        "max_zgm_tilt": 0.28,
        "max_zdur_tilt": 0.35,
        "hf_prob_floor": 0.032,
        "hf_prob_max": 0.60,
        "apply_psis": False,
        "weight_aware_hf_gate": True,
        "crossfit_cv_beta": True,
        "k_tilt": 4,
        "ridge_zgm": 0.65,
        "use_action_conditioned_jepa": True,
        "use_dm_amis": True,
        "max_hh_leverage": 4.0,
    },
    "ht_weight_aware_crossfit": {
        "defensive_eps": 0.16,
        "max_eps_tilt": 1.30,
        "max_zgm_tilt": 0.22,
        "max_zdur_tilt": 0.35,
        "hf_prob_floor": 0.030,
        "hf_prob_max": 0.62,
        "apply_psis": False,
        "weight_aware_hf_gate": True,
        "crossfit_cv_beta": True,
        "k_tilt": 2,
        "ridge_zgm": 2.20,
        "use_action_conditioned_jepa": True,
        "use_dm_amis": True,
        "max_hh_leverage": 4.0,
    },
    "psis_tail_stabilizer": {
        "defensive_eps": 0.22,
        "max_eps_tilt": 1.15,
        "max_zgm_tilt": 0.20,
        "max_zdur_tilt": 0.30,
        "hf_prob_floor": 0.040,
        "hf_prob_max": 0.64,
        "apply_psis": True,
        "weight_aware_hf_gate": True,
        "crossfit_cv_beta": True,
        "k_tilt": 2,
        "ridge_zgm": 2.40,
        "use_action_conditioned_jepa": True,
        "use_dm_amis": True,
        "max_hh_leverage": 3.5,
    },
    "tail_ess_booster": {
        "defensive_eps": 0.15,
        "max_eps_tilt": 1.40,
        "max_zgm_tilt": 0.28,
        "max_zdur_tilt": 0.40,
        "hf_prob_floor": 0.040,
        "hf_prob_max": 0.70,
        "apply_psis": False,
        "weight_aware_hf_gate": True,
        "crossfit_cv_beta": True,
        "k_tilt": 3,
        "ridge_zgm": 1.10,
        "use_action_conditioned_jepa": True,
        "use_dm_amis": True,
        "max_hh_leverage": 4.0,
    },
    "seisgno_tier_abc_mfis": {
        "defensive_eps": 0.16,
        "max_eps_tilt": 1.30,
        "max_zgm_tilt": 0.26,
        "max_zdur_tilt": 0.35,
        "hf_prob_floor": 0.040,
        "hf_prob_max": 0.62,
        "apply_psis": False,
        "weight_aware_hf_gate": True,
        "crossfit_cv_beta": True,
        "k_tilt": 3,
        "ridge_zgm": 1.20,
        "use_action_conditioned_jepa": True,
        "use_dm_amis": True,
        "max_hh_leverage": 4.0,
        "low_fidelity_level": 3,
    },
}


def _score_posterior_moments(
    score_ans: dict[str, Any],
    anchors: tuple[float, ...],
    std_floor: float = 0.045,
) -> tuple[float, float, dict[str, float]]:
    """Compute exact Bayesian categorical mean and std from ``/v1/systemone`` score probabilities."""
    probs_raw = score_ans.get("probabilities") if isinstance(score_ans, dict) else None
    probs: list[float] = []
    prob_map: dict[str, float] = {}
    if isinstance(probs_raw, dict) and probs_raw:
        for idx in range(len(anchors)):
            p_i = float(probs_raw.get(str(idx), probs_raw.get(idx, 0.0)))
            probs.append(max(0.0, p_i))
            prob_map[str(idx)] = round(max(0.0, p_i), 4)
    tot = sum(probs)
    if tot <= 1e-12:
        raw_sc = float(score_ans.get("score", 1.0)) if isinstance(score_ans, dict) else 1.0
        pos = min(max(raw_sc, 0.0), float(len(anchors) - 1))
        lo = int(math.floor(pos))
        hi = min(lo + 1, len(anchors) - 1)
        w = pos - lo
        mean_v = (1.0 - w) * anchors[lo] + w * anchors[hi]
        return mean_v, std_floor, prob_map

    p_norm = [p / tot for p in probs]
    mean_v = sum(p * a for p, a in zip(p_norm, anchors))
    var_v = sum(p * ((a - mean_v) ** 2) for p, a in zip(p_norm, anchors))
    std_v = math.sqrt(var_v + std_floor**2)
    return mean_v, std_v, prob_map


def _is_systemone_decision_model(model_name: str) -> bool:
    m = (model_name or "").strip().lower()
    return any(m == pref or m.startswith(f"{pref}:") or m.startswith(f"{pref}-") for pref in SYSTEMONE_DECISION_PREFIXES)


@dataclass
class ClefSystemOneClient:
    """Zero-generation Jev-compatible Decision Client for ``clef:cloud`` via ``/v1/systemone``.

    Evaluates text/JSON state against up to 64 typed ``choice``, ``noul`` (boolean probability),
    and ``score`` (ordered rubric distribution) questions in a single forward pass
    (``output_tokens = 0``), returning calibrated softmax probabilities without prose generation.
    """

    model: str = "clef:cloud"
    endpoint: str = field(
        default_factory=lambda: f"{_base_origin(os.environ.get('OLLAMA_ENDPOINT', 'http://127.0.0.1:11434'))}/v1/systemone"
    )
    api_key: str | None = field(default_factory=lambda: os.environ.get("OLLAMA_API_KEY"))
    timeout_s: float = 20.0
    transport_fn: Callable[[Any, dict[str, Any]], dict[str, Any]] | None = None
    last_call_metadata: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    call_history: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def resolve_model(self) -> str:
        return self.model

    def decide(self, state: Any, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Execute a single-pass ``/v1/systemone`` decision evaluation."""
        t0 = time.perf_counter()
        if self.transport_fn is not None:
            body = self.transport_fn(state, questions)
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            url = (
                self.endpoint
                if self.endpoint.rstrip("/").lower().endswith("/v1/systemone")
                else f"{_base_origin(self.endpoint)}/v1/systemone"
            )
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            payload = {"model": self.model, "state": state, "questions": questions}
            req = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
            with urlopen(req, timeout=self.timeout_s) as resp:  # nosec B310: explicit /v1/systemone endpoint
                body = json.loads(resp.read().decode("utf-8"))
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        usage = body.get("usage", {}) if isinstance(body.get("usage"), dict) else {}
        answers = body.get("answers", {}) if isinstance(body.get("answers"), dict) else {}
        meta = {
            "model": body.get("model", self.model),
            "configured_model": self.model,
            "endpoint": "/v1/systemone",
            "total_duration_ms": dur_ms,
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "answers": answers,
        }
        self.last_call_metadata = meta
        self.call_history.append({**meta, "state": state, "questions": questions})
        return body

    def triage_inspection_note(self, note_text: str) -> dict[str, Any]:
        body = self.decide(
            state={"inspection_memo": note_text},
            questions={
                "damage_severity": {
                    "type": "score",
                    "instructions": "Rate the structural seismic damage severity described in the inspection memo.",
                    "criteria": [
                        "Undamaged intact structure with zero cracking or spalling",
                        "Minor hairline surface cracking only without spalling",
                        "Moderate diagonal shear cracking and localized concrete cover spalling",
                        "Severe plastic hinging, wide cracks, or longitudinal rebar buckling",
                        "Concrete core crushing or near-collapse instability",
                    ],
                },
                "hidden_or_conflicting": {
                    "type": "noul",
                    "instructions": "Does the memo report conflicting sensor vs visual measurements or uninspected hidden internal elements (such as grouted tendons or internal core)?",
                },
                "triage_route": {
                    "type": "choice",
                    "instructions": "Should this inspection be accepted directly as an unambiguous routine assessment or escalated to deep deliberative structural reasoning?",
                    "criteria": {
                        "accept": "Unambiguous, consistent visual and sensor evidence with no hidden structural ambiguity",
                        "escalate": "Conflicting sensor vs visual cues, hidden internal elements, or post-earthquake ambiguity",
                    },
                },
            },
        )
        ans = body.get("answers", {})
        sev_ans = ans.get("damage_severity", {})
        d_mean, d_std, sev_probs = _score_posterior_moments(sev_ans, _DAMAGE_ANCHORS, std_floor=0.045)
        noul_conflict = _clamp(ans.get("hidden_or_conflicting", {}).get("noul", 0.5), 0.0, 1.0, 0.5)
        route_ans = ans.get("triage_route", {})
        route_probs = route_ans.get("probabilities", {}) if isinstance(route_ans.get("probabilities"), dict) else {}
        choice = str(route_ans.get("choice", "escalate")).upper()
        p_accept = _clamp(route_probs.get("accept", 1.0 - noul_conflict), 0.0, 1.0, 0.0)
        return {
            "prior": {
                "damage_mean": round(_clamp(d_mean, 0.0, 0.90, 0.25), 4),
                "damage_std": round(_clamp(d_std, 0.03, 0.30, 0.15), 4),
            },
            "verdict": choice,
            "p_accept": round(p_accept, 4),
            "noul_conflict": round(noul_conflict, 4),
            "severity_probabilities": sev_probs,
            "route_probabilities": route_probs,
            "duration_ms": float(self.last_call_metadata.get("total_duration_ms", 0.0)),
            "usage": {"input_tokens": self.last_call_metadata.get("input_tokens", 0), "output_tokens": self.last_call_metadata.get("output_tokens", 0)},
        }

    def triage_stakeholder_risk(self, directive_text: str) -> dict[str, Any]:
        body = self.decide(
            state={"governance_directive": directive_text},
            questions={
                "alpha_tier": {
                    "type": "score",
                    "instructions": "Select the tail-risk protection quantile alpha specified by the directive.",
                    "criteria": [
                        "Standard 90% tail quantile (alpha = 0.90)",
                        "Elevated 95% tail quantile (alpha = 0.95)",
                        "High 99% standard lifeline quantile (alpha = 0.99)",
                        "Extreme 99.5% critical hospital/lifeline quantile (alpha = 0.995)",
                    ],
                },
                "macro_cap_tier": {
                    "type": "score",
                    "instructions": "Select the annual macro CVaR risk ceiling permitted by the directive.",
                    "criteria": [
                        "Strict low ceiling (~0.12)",
                        "Moderate-tight ceiling (~0.20)",
                        "Standard Caltrans ceiling (~0.28)",
                        "Permissive ceiling (~0.42)",
                    ],
                },
                "meso_cap_tier": {
                    "type": "score",
                    "instructions": "Select the 30-day operational window meso CVaR ceiling permitted by the directive.",
                    "criteria": [
                        "Near-zero disruption hospital ceiling (~0.035)",
                        "Tight corridor ceiling (~0.065)",
                        "Standard operational ceiling (~0.08)",
                        "Relaxed operational ceiling (~0.16)",
                    ],
                },
                "budget_tier": {
                    "type": "score",
                    "instructions": "Select the authorized normalized emergency portfolio budget level.",
                    "criteria": [
                        "Minimum fiscal austerity freeze (~0.025)",
                        "Constrained budget (~0.06)",
                        "Standard emergency budget (~0.085)",
                        "Expanded emergency authorization (~0.12)",
                        "Surge emergency mobilization (~0.22)",
                    ],
                },
                "competing_mandates": {
                    "type": "noul",
                    "instructions": "Does this directive contain competing inter-agency mandates or qualitative policy trade-offs requiring deliberative reconciliation?",
                },
                "triage_route": {
                    "type": "choice",
                    "instructions": "Are the numerical governance parameters explicit (accept) or do competing qualitative mandates require escalation?",
                    "criteria": {
                        "accept": "Explicit numerical risk caps and budget without inter-agency conflict",
                        "escalate": "Competing mandates, austerity vs safety trade-offs, or qualitative ambiguity",
                    },
                },
            },
        )
        ans = body.get("answers", {})
        alpha_m, _, _ = _score_posterior_moments(ans.get("alpha_tier", {}), _ALPHA_ANCHORS, std_floor=0.002)
        macro_m, _, _ = _score_posterior_moments(ans.get("macro_cap_tier", {}), _MACRO_CAP_ANCHORS, std_floor=0.01)
        meso_m, _, _ = _score_posterior_moments(ans.get("meso_cap_tier", {}), _MESO_CAP_ANCHORS, std_floor=0.005)
        budg_m, _, _ = _score_posterior_moments(ans.get("budget_tier", {}), _BUDGET_ANCHORS, std_floor=0.005)

        alpha = round(_clamp(alpha_m, 0.90, 0.995, 0.99), 4)
        macro_cap = round(_clamp(macro_m, 0.10, 0.50, 0.28), 4)
        meso_cap = round(_clamp(meso_m, 0.03, min(0.25, macro_cap), 0.08), 4)
        budget = round(_clamp(budg_m, 0.02, 0.30, 0.085), 4)

        noul_comp = _clamp(ans.get("competing_mandates", {}).get("noul", 0.5), 0.0, 1.0, 0.5)
        route_ans = ans.get("triage_route", {})
        route_probs = route_ans.get("probabilities", {}) if isinstance(route_ans.get("probabilities"), dict) else {}
        choice = str(route_ans.get("choice", "escalate")).upper()
        p_accept = _clamp(route_probs.get("accept", 1.0 - noul_comp), 0.0, 1.0, 0.0)
        return {
            "caps": {
                "alpha": alpha,
                "macro_cvar_cap": macro_cap,
                "meso_cvar_cap": meso_cap,
                "max_emergency_budget": budget,
            },
            "verdict": choice,
            "p_accept": round(p_accept, 4),
            "noul_competing": round(noul_comp, 4),
            "route_probabilities": route_probs,
            "duration_ms": float(self.last_call_metadata.get("total_duration_ms", 0.0)),
            "usage": {"input_tokens": self.last_call_metadata.get("input_tokens", 0), "output_tokens": self.last_call_metadata.get("output_tokens", 0)},
        }

    def triage_diagnostic_telemetry(self, telemetry: dict[str, Any]) -> dict[str, Any]:
        body = self.decide(
            state=telemetry,
            questions={
                "primary_operator": {
                    "type": "choice",
                    "instructions": "Select the best L4 Multi-Fidelity Importance Sampling structural operator for this telemetry.",
                    "criteria": {
                        "variance_pareto_rank4": "High CVaR standard error with healthy PSIS k_hat <= 0.50: rank-4 spectral tilt + cross-fitted control variate",
                        "ht_weight_aware_crossfit": "Finite-fault spectral variance: regularized rank-2 ridge + tail-weight-aware HF gate",
                        "psis_tail_stabilizer": "Heavy tail PSIS k_hat > 0.50 or ESS collapse < 0.15: damp Girsanov tilt + raise defensive_eps + enable PSIS",
                        "tail_ess_booster": "Low tail ESS: boost hf_prob_max ceiling under weight-aware HF gating",
                        "seisgno_tier_abc_mfis": "Topology-generalizing SeisGNO (fidelity=3) Tier-A/B/C MFIS with 16-D DM-AMIS and leverage cap",
                    },
                },
                "severe_or_compound": {
                    "type": "noul",
                    "instructions": "Does this telemetry exhibit PSIS_HEAVY_TAIL, ESS_COLLAPSE, or two or more simultaneous failure modes?",
                },
            },
        )
        ans = body.get("answers", {})
        op_ans = ans.get("primary_operator", {})
        op_probs = op_ans.get("probabilities", {}) if isinstance(op_ans.get("probabilities"), dict) else {}
        ranked_ops = sorted(
            _SYSTEMONE_L4_OPERATOR_LIBRARY.keys(),
            key=lambda k: float(op_probs.get(k, 0.0)),
            reverse=True,
        )
        cands = [dict(_SYSTEMONE_L4_OPERATOR_LIBRARY[k]) for k in ranked_ops[:2]]
        noul_sev = _clamp(ans.get("severe_or_compound", {}).get("noul", 0.5), 0.0, 1.0, 0.5)
        conf = _clamp(op_ans.get("confidence", 1.0 - noul_sev), 0.0, 1.0, 0.5)
        return {
            "candidates": cands,
            "selected_operator": str(op_ans.get("choice", ranked_ops[0])),
            "operator_probabilities": op_probs,
            "confidence": round(conf, 4),
            "noul_severe": round(noul_sev, 4),
            "verdict": "ESCALATE" if noul_sev >= 0.50 else "ACCEPT",
            "duration_ms": float(self.last_call_metadata.get("total_duration_ms", 0.0)),
            "usage": {"input_tokens": self.last_call_metadata.get("input_tokens", 0), "output_tokens": self.last_call_metadata.get("output_tokens", 0)},
        }

    def verify_report_grounding(self, draft_text: str, summary: dict[str, Any]) -> dict[str, Any]:
        body = self.decide(
            state={"certified_json": summary, "draft_report": draft_text},
            questions={
                "strictly_grounded": {
                    "type": "noul",
                    "instructions": "Is every single numerical metric and selected action in draft_report strictly supported by certified_json without any fabricated or altered numbers?",
                },
                "verification_verdict": {
                    "type": "choice",
                    "instructions": "Should this situation report pass claim-grounding verification or fail due to ungrounded claims/numbers?",
                    "criteria": {
                        "pass": "Every number and action in draft_report matches certified_json",
                        "fail": "Contains fabricated numbers, altered metrics, or contradicted action claims",
                    },
                },
            },
        )
        ans = body.get("answers", {})
        noul_ok = _clamp(ans.get("strictly_grounded", {}).get("noul", 0.0), 0.0, 1.0, 0.0)
        v_ans = ans.get("verification_verdict", {})
        v_probs = v_ans.get("probabilities", {}) if isinstance(v_ans.get("probabilities"), dict) else {}
        choice = str(v_ans.get("choice", "fail")).upper()
        p_pass = _clamp(v_probs.get("pass", noul_ok), 0.0, 1.0, 0.0)
        return {
            "verdict": choice,
            "p_pass": round(p_pass, 4),
            "noul_grounded": round(noul_ok, 4),
            "probabilities": v_probs,
            "duration_ms": float(self.last_call_metadata.get("total_duration_ms", 0.0)),
            "usage": {"input_tokens": self.last_call_metadata.get("input_tokens", 0), "output_tokens": self.last_call_metadata.get("output_tokens", 0)},
        }


@dataclass
class JEVTwoModelCascadeConfigurator:
    """JEV System-1 / System-2 Two-Model Confidence Cascade (``clef:cloud`` -> Cloud Reasoning LLM).

    - **System-1 (``clef:cloud`` on ``/v1/systemone``, ``output_tokens=0``)**: Evaluates typed
      ``score``, ``noul``, and ``choice`` schemas in a single forward pass, returning exact
      categorical softmax probabilities and calibrated confidence without prose generation.
    - **System-2 (Cloud Reasoning Judge, ``think=True``)**: Invoked ONLY when System-1
      probability/confidence falls below ``accept_confidence_threshold``, ``noul`` flags
      conflict/competing mandates, or claim-grounding verification fails. Saves full
      System-2 CoT (``thinking``) whenever escalated.
    """

    system1_model: str = "clef:cloud"
    system2_model: str = "kimi-k3.1-pro:cloud"
    endpoint: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_ENDPOINT", "http://127.0.0.1:11434/api/chat")
    )
    accept_confidence_threshold: float = 0.80
    max_system1_damage_std_accept: float = 0.15
    timeout_s: float = 45.0
    systemone_transport_fn: Callable[[Any, dict[str, Any]], dict[str, Any]] | None = None
    system1_transport_fn: Callable[[str, bool], str] | None = None
    system2_transport_fn: Callable[[str, bool], str] | None = None
    use_systemone_api: bool = field(init=False)
    system1_decision: ClefSystemOneClient | None = field(init=False, default=None)
    system1: OllamaConfiguratorClient = field(init=False)
    system2: OllamaConfiguratorClient = field(init=False)
    cascade_log: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.use_systemone_api = (
            self.systemone_transport_fn is not None
            or (self.system1_transport_fn is None and _is_systemone_decision_model(self.system1_model))
        )
        if self.use_systemone_api:
            self.system1_decision = ClefSystemOneClient(
                model=self.system1_model,
                endpoint=f"{_base_origin(self.endpoint)}/v1/systemone",
                timeout_s=min(self.timeout_s, 20.0),
                transport_fn=self.systemone_transport_fn,
            )
        self.system1 = OllamaConfiguratorClient(
            model=self.system1_model,
            endpoint=self.endpoint,
            timeout_s=min(self.timeout_s, 20.0),
            think=False,
            system_prompt=JEV_SYSTEM1_PROMPT + "\n" + CONFIGURATOR_SYSTEM_PROMPT,
            transport_fn=self.system1_transport_fn,
        )
        self.system2 = OllamaConfiguratorClient(
            model=self.system2_model,
            endpoint=self.endpoint,
            timeout_s=self.timeout_s,
            think=True,
            system_prompt=CONFIGURATOR_SYSTEM_PROMPT,
            transport_fn=self.system2_transport_fn,
        )

    def _s1_name(self) -> str:
        if self.use_systemone_api and self.system1_decision is not None:
            return self.system1_decision.resolve_model()
        return self.system1.resolve_model()

    @property
    def model(self) -> str:
        return f"JEV({self._s1_name()}->{self.system2.resolve_model()})"

    @property
    def _resolved_model(self) -> str:
        return self.model

    def summary_metrics(self) -> dict[str, Any]:
        total = len(self.cascade_log)
        n_esc = sum(1 for r in self.cascade_log if r["escalated"])
        n_acc = total - n_esc
        return {
            "system1_model": self._s1_name(),
            "system1_mode": "/v1/systemone" if self.use_systemone_api else "/api/chat",
            "system2_model": self.system2.resolve_model(),
            "accept_confidence_threshold": self.accept_confidence_threshold,
            "total_decisions": total,
            "system1_accepted": n_acc,
            "system2_escalated": n_esc,
            "system1_acceptance_rate": round(n_acc / max(total, 1), 4),
            "total_system1_output_tokens": sum(int(r.get("system1_output_tokens", 0)) for r in self.cascade_log),
            "mean_accepted_latency_ms": round(
                sum(r["total_duration_ms"] for r in self.cascade_log if not r["escalated"]) / max(n_acc, 1), 2
            ),
            "mean_escalated_latency_ms": round(
                sum(r["total_duration_ms"] for r in self.cascade_log if r["escalated"]) / max(n_esc, 1), 2
            ),
        }

    def parse_inspection_note_to_prior(self, note_text: str) -> dict[str, float]:
        """System-1 fast triage on inspection memo; escalate to System-2 CoT if uncertain/conflicting."""
        if self.use_systemone_api and self.system1_decision is not None:
            triage = self.system1_decision.triage_inspection_note(note_text)
            s1_prior = triage["prior"]
            conf = float(triage["p_accept"])
            verdict = str(triage["verdict"])
            noul_conf = float(triage["noul_conflict"])
            s1_dur = float(triage["duration_ms"])
            s1_probs = {
                "severity_probabilities": triage["severity_probabilities"],
                "route_probabilities": triage["route_probabilities"],
                "noul_conflict": noul_conf,
            }
            s1_out_tok = int(triage["usage"]["output_tokens"])
            flags = ["noul_conflict_high"] if noul_conf >= 0.40 else []
        else:
            s1_prompt = (
                "Triage this structural inspection memo into JSON with exact keys: "
                "'damage_mean' (0.0..0.9), 'damage_std' (0.03..0.30), 'confidence' (0.0..1.0), "
                "'verdict' ('ACCEPT' if clear/unambiguous, 'ESCALATE' if conflicting cues or hidden internal damage), "
                "and 'ambiguity_flags' (list of short strings):\n"
                f"{note_text}"
            )
            s1_parsed = self.system1._query_json(s1_prompt)
            if not isinstance(s1_parsed, dict):
                s1_parsed = {}
            s1_meta = dict(self.system1.last_call_metadata)
            s1_dur = float(s1_meta.get("total_duration_ms", 0.0))
            s1_prior = {
                "damage_mean": _clamp(s1_parsed.get("damage_mean", 0.25), 0.0, 0.90, 0.25),
                "damage_std": _clamp(s1_parsed.get("damage_std", 0.15), 0.03, 0.30, 0.15),
            }
            conf = _clamp(s1_parsed.get("confidence", 0.0), 0.0, 1.0, 0.0)
            verdict = str(s1_parsed.get("verdict", "ESCALATE")).upper()
            noul_conf = 0.0
            s1_probs = {}
            s1_out_tok = int(s1_meta.get("eval_count", 0))
            flags = s1_parsed.get("ambiguity_flags") if isinstance(s1_parsed.get("ambiguity_flags"), list) else []

        reasons: list[str] = []
        if conf < self.accept_confidence_threshold:
            reasons.append(f"low_p_accept({conf:.2f}<{self.accept_confidence_threshold:.2f})")
        if verdict != "ACCEPT":
            reasons.append(f"system1_verdict={verdict}")
        if noul_conf >= 0.40:
            reasons.append(f"noul_conflict={noul_conf:.2f}")
        if s1_prior["damage_std"] > self.max_system1_damage_std_accept:
            reasons.append(f"high_epistemic_std({s1_prior['damage_std']:.2f}>{self.max_system1_damage_std_accept:.2f})")

        if not reasons:
            self.cascade_log.append(
                {
                    "task": "parse_inspection_note",
                    "system1_model": self._s1_name(),
                    "system2_model": self.system2.resolve_model(),
                    "system1_confidence": conf,
                    "system1_verdict": verdict,
                    "system1_probabilities": s1_probs,
                    "system1_output_tokens": s1_out_tok,
                    "ambiguity_flags": flags,
                    "escalated": False,
                    "escalation_reasons": [],
                    "system1_duration_ms": s1_dur,
                    "system2_duration_ms": 0.0,
                    "total_duration_ms": s1_dur,
                    "system1_output": s1_prior,
                    "final_output": s1_prior,
                    "system2_thinking": "",
                }
            )
            return s1_prior

        s2_prior = self.system2.parse_inspection_note_to_prior(note_text)
        s2_meta = dict(self.system2.last_call_metadata)
        s2_dur = float(s2_meta.get("total_duration_ms", 0.0))
        self.cascade_log.append(
            {
                "task": "parse_inspection_note",
                "system1_model": self._s1_name(),
                "system2_model": self.system2.resolve_model(),
                "system1_confidence": conf,
                "system1_verdict": verdict,
                "system1_probabilities": s1_probs,
                "system1_output_tokens": s1_out_tok,
                "ambiguity_flags": flags,
                "escalated": True,
                "escalation_reasons": reasons,
                "system1_duration_ms": s1_dur,
                "system2_duration_ms": s2_dur,
                "total_duration_ms": round(s1_dur + s2_dur, 2),
                "system1_output": s1_prior,
                "final_output": s2_prior,
                "system2_thinking": str(s2_meta.get("thinking", "")),
            }
        )
        return s2_prior

    def parse_stakeholder_risk_profile(self, directive_text: str) -> dict[str, float]:
        """System-1 fast triage on risk directive; escalate to System-2 CoT if competing mandates."""
        if self.use_systemone_api and self.system1_decision is not None:
            triage = self.system1_decision.triage_stakeholder_risk(directive_text)
            s1_caps = triage["caps"]
            conf = float(triage["p_accept"])
            verdict = str(triage["verdict"])
            noul_comp = float(triage["noul_competing"])
            s1_dur = float(triage["duration_ms"])
            s1_probs = {"route_probabilities": triage["route_probabilities"], "noul_competing": noul_comp}
            s1_out_tok = int(triage["usage"]["output_tokens"])
        else:
            s1_prompt = (
                "Triage this stakeholder risk-governance directive into JSON with exact keys: "
                "'alpha' (0.90..0.995), 'macro_cvar_cap' (0.10..0.50), 'meso_cvar_cap' (0.03..0.25), "
                "'max_emergency_budget' (0.02..0.30), 'confidence' (0.0..1.0), and "
                "'verdict' ('ACCEPT' if numbers/mandate are explicit, 'ESCALATE' if qualitative or competing mandates):\n"
                f"{directive_text}"
            )
            s1_parsed = self.system1._query_json(s1_prompt)
            if not isinstance(s1_parsed, dict):
                s1_parsed = {}
            s1_meta = dict(self.system1.last_call_metadata)
            s1_dur = float(s1_meta.get("total_duration_ms", 0.0))
            alpha = _clamp(s1_parsed.get("alpha", 0.99), 0.90, 0.995, 0.99)
            macro_cap = _clamp(s1_parsed.get("macro_cvar_cap", 0.28), 0.10, 0.50, 0.28)
            meso_cap = _clamp(s1_parsed.get("meso_cvar_cap", 0.08), 0.03, min(0.25, macro_cap), 0.08)
            budget = _clamp(s1_parsed.get("max_emergency_budget", 0.085), 0.02, 0.30, 0.085)
            s1_caps = {
                "alpha": alpha,
                "macro_cvar_cap": macro_cap,
                "meso_cvar_cap": meso_cap,
                "max_emergency_budget": budget,
            }
            conf = _clamp(s1_parsed.get("confidence", 0.0), 0.0, 1.0, 0.0)
            verdict = str(s1_parsed.get("verdict", "ESCALATE")).upper()
            noul_comp = 0.0
            s1_probs = {}
            s1_out_tok = int(s1_meta.get("eval_count", 0))

        reasons: list[str] = []
        if conf < self.accept_confidence_threshold:
            reasons.append(f"low_p_accept({conf:.2f}<{self.accept_confidence_threshold:.2f})")
        if verdict != "ACCEPT":
            reasons.append(f"system1_verdict={verdict}")
        if noul_comp >= 0.45:
            reasons.append(f"noul_competing={noul_comp:.2f}")

        if not reasons:
            self.cascade_log.append(
                {
                    "task": "parse_stakeholder_risk",
                    "system1_model": self._s1_name(),
                    "system2_model": self.system2.resolve_model(),
                    "system1_confidence": conf,
                    "system1_verdict": verdict,
                    "system1_probabilities": s1_probs,
                    "system1_output_tokens": s1_out_tok,
                    "escalated": False,
                    "escalation_reasons": [],
                    "system1_duration_ms": s1_dur,
                    "system2_duration_ms": 0.0,
                    "total_duration_ms": s1_dur,
                    "system1_output": s1_caps,
                    "final_output": s1_caps,
                    "system2_thinking": "",
                }
            )
            return s1_caps

        s2_caps = self.system2.parse_stakeholder_risk_profile(directive_text)
        s2_meta = dict(self.system2.last_call_metadata)
        s2_dur = float(s2_meta.get("total_duration_ms", 0.0))
        self.cascade_log.append(
            {
                "task": "parse_stakeholder_risk",
                "system1_model": self._s1_name(),
                "system2_model": self.system2.resolve_model(),
                "system1_confidence": conf,
                "system1_verdict": verdict,
                "system1_probabilities": s1_probs,
                "system1_output_tokens": s1_out_tok,
                "escalated": True,
                "escalation_reasons": reasons,
                "system1_duration_ms": s1_dur,
                "system2_duration_ms": s2_dur,
                "total_duration_ms": round(s1_dur + s2_dur, 2),
                "system1_output": s1_caps,
                "final_output": s2_caps,
                "system2_thinking": str(s2_meta.get("thinking", "")),
            }
        )
        return s2_caps

    def propose_diagnostic_hypotheses(self, telemetry: dict[str, Any]) -> list[dict[str, float | int | bool]]:
        """System-1 fast proposal for mild single-mode telemetry; escalate to System-2 on compound/severe tail modes."""
        failure_modes = list(telemetry.get("failure_modes") or [])
        if self.use_systemone_api and self.system1_decision is not None:
            triage = self.system1_decision.triage_diagnostic_telemetry(telemetry)
            s1_cands = triage["candidates"]
            conf = float(triage["confidence"])
            verdict = str(triage["verdict"])
            noul_sev = float(triage["noul_severe"])
            s1_dur = float(triage["duration_ms"])
            s1_probs = {
                "selected_operator": triage["selected_operator"],
                "operator_probabilities": triage["operator_probabilities"],
                "noul_severe": noul_sev,
            }
            s1_out_tok = int(triage["usage"]["output_tokens"])
        else:
            s1_prompt = (
                "Triage this L4 MFIS diagnostic telemetry JSON and return JSON with keys: "
                "'confidence' (0.0..1.0), 'verdict' ('ACCEPT' if single mild failure mode, 'ESCALATE' if "
                "PSIS_HEAVY_TAIL, ESS_COLLAPSE, or >=2 failure modes interact), and 'candidates' (list of 2 dicts "
                "with 'defensive_eps', 'max_eps_tilt', 'max_zgm_tilt', 'max_zdur_tilt', 'hf_prob_floor', "
                "'hf_prob_max', 'apply_psis', 'weight_aware_hf_gate', 'crossfit_cv_beta', 'k_tilt', 'ridge_zgm'):\n"
                f"{json.dumps(telemetry, sort_keys=True)}"
            )
            s1_parsed = self.system1._query_json(s1_prompt)
            if not isinstance(s1_parsed, dict):
                s1_parsed = {}
            s1_meta = dict(self.system1.last_call_metadata)
            s1_dur = float(s1_meta.get("total_duration_ms", 0.0))
            raw_list = s1_parsed.get("candidates") if isinstance(s1_parsed.get("candidates"), list) else []
            s1_cands = _clamp_candidates_list(raw_list)
            conf = _clamp(s1_parsed.get("confidence", 0.0), 0.0, 1.0, 0.0)
            verdict = str(s1_parsed.get("verdict", "ESCALATE")).upper()
            s1_probs = {}
            s1_out_tok = int(s1_meta.get("eval_count", 0))

        reasons: list[str] = []
        if not s1_cands:
            reasons.append("empty_system1_candidates")
        # For /v1/systemone 4-way operator selection, accept when single mild mode & verdict==ACCEPT
        min_op_conf = 0.20 if self.use_systemone_api else self.accept_confidence_threshold
        if conf < min_op_conf:
            reasons.append(f"low_confidence({conf:.2f}<{min_op_conf:.2f})")
        if verdict != "ACCEPT":
            reasons.append(f"system1_verdict={verdict}")
        if "PSIS_HEAVY_TAIL" in failure_modes or "ESS_COLLAPSE" in failure_modes or len(failure_modes) >= 2:
            reasons.append(f"severe_or_compound_modes({failure_modes})")

        if not reasons:
            self.cascade_log.append(
                {
                    "task": "propose_diagnostic_hypotheses",
                    "system1_model": self._s1_name(),
                    "system2_model": self.system2.resolve_model(),
                    "system1_confidence": conf,
                    "system1_verdict": verdict,
                    "system1_probabilities": s1_probs,
                    "system1_output_tokens": s1_out_tok,
                    "escalated": False,
                    "escalation_reasons": [],
                    "system1_duration_ms": s1_dur,
                    "system2_duration_ms": 0.0,
                    "total_duration_ms": s1_dur,
                    "system1_output": s1_cands,
                    "final_output": s1_cands,
                    "system2_thinking": "",
                }
            )
            return s1_cands

        s2_cands = self.system2.propose_diagnostic_hypotheses(telemetry)
        s2_meta = dict(self.system2.last_call_metadata)
        s2_dur = float(s2_meta.get("total_duration_ms", 0.0))
        final_cands = s2_cands if s2_cands else s1_cands
        self.cascade_log.append(
            {
                "task": "propose_diagnostic_hypotheses",
                "system1_model": self._s1_name(),
                "system2_model": self.system2.resolve_model(),
                "system1_confidence": conf,
                "system1_verdict": verdict,
                "system1_probabilities": s1_probs,
                "system1_output_tokens": s1_out_tok,
                "escalated": True,
                "escalation_reasons": reasons,
                "system1_duration_ms": s1_dur,
                "system2_duration_ms": s2_dur,
                "total_duration_ms": round(s1_dur + s2_dur, 2),
                "system1_output": s1_cands,
                "final_output": final_cands,
                "system2_thinking": str(s2_meta.get("thinking", "")),
            }
        )
        return final_cands

    def verify_situation_report(self, draft_text: str, summary: dict[str, Any]) -> dict[str, Any]:
        """JEV-as-a-Judge claim verification: System-1 checks grounding; escalates to System-2 if unsure or ungrounded."""
        ungrounded_nums = _find_ungrounded_decimals(draft_text, summary)
        if self.use_systemone_api and self.system1_decision is not None:
            triage = self.system1_decision.verify_report_grounding(draft_text, summary)
            verdict = str(triage["verdict"])
            conf = float(triage["p_pass"])
            noul_ok = float(triage["noul_grounded"])
            s1_dur = float(triage["duration_ms"])
            claims: list[str] = [] if noul_ok >= 0.50 else ["clef_noul_ungrounded"]
            s1_probs = {"probabilities": triage["probabilities"], "noul_grounded": noul_ok}
            s1_out_tok = int(triage["usage"]["output_tokens"])
        else:
            v_prompt = (
                "Verify whether every numerical metric and action claim in DRAFT_REPORT is strictly "
                "supported by CERTIFIED_JSON. Return JSON with exact keys: "
                "'verdict' ('PASS' or 'FAIL'), 'confidence' (0.0..1.0), and 'ungrounded_claims' (list of strings).\n"
                f"CERTIFIED_JSON:\n{json.dumps(summary, sort_keys=True)}\n"
                f"DRAFT_REPORT:\n{draft_text}"
            )
            v_parsed = self.system1._query_json(v_prompt)
            if not isinstance(v_parsed, dict):
                v_parsed = {}
            s1_meta = dict(self.system1.last_call_metadata)
            s1_dur = float(s1_meta.get("total_duration_ms", 0.0))
            verdict = str(v_parsed.get("verdict", "FAIL")).upper()
            conf = _clamp(v_parsed.get("confidence", 0.0), 0.0, 1.0, 0.0)
            claims = v_parsed.get("ungrounded_claims") if isinstance(v_parsed.get("ungrounded_claims"), list) else []
            s1_probs = {}
            s1_out_tok = int(s1_meta.get("eval_count", 0))

        reasons: list[str] = []
        if ungrounded_nums:
            reasons.append(f"ungrounded_decimals({ungrounded_nums})")
        if verdict not in ("PASS", "ACCEPT"):
            reasons.append(f"system1_judge={verdict}")
        if conf < self.accept_confidence_threshold:
            reasons.append(f"low_judge_confidence({conf:.2f}<{self.accept_confidence_threshold:.2f})")

        if not reasons:
            res = {
                "accepted_draft": True,
                "escalated": False,
                "escalation_reasons": [],
                "system1_verdict": verdict,
                "system1_confidence": conf,
                "system1_probabilities": s1_probs,
                "ungrounded_claims": claims,
                "final_report": draft_text,
                "system2_thinking": "",
            }
            self.cascade_log.append(
                {
                    "task": "verify_situation_report",
                    "system1_model": self._s1_name(),
                    "system2_model": self.system2.resolve_model(),
                    "system1_confidence": conf,
                    "system1_verdict": verdict,
                    "system1_probabilities": s1_probs,
                    "system1_output_tokens": s1_out_tok,
                    "escalated": False,
                    "escalation_reasons": [],
                    "system1_duration_ms": s1_dur,
                    "system2_duration_ms": 0.0,
                    "total_duration_ms": s1_dur,
                    "system1_output": {"verdict": verdict, "ungrounded_claims": claims},
                    "final_output": draft_text,
                    "system2_thinking": "",
                }
            )
            return res

        corrected = self.system2.draft_situation_report(summary, offline_fallback=True)
        s2_meta = dict(self.system2.last_call_metadata)
        s2_dur = float(s2_meta.get("total_duration_ms", 0.0))
        res = {
            "accepted_draft": False,
            "escalated": True,
            "escalation_reasons": reasons,
            "system1_verdict": verdict,
            "system1_confidence": conf,
            "system1_probabilities": s1_probs,
            "ungrounded_claims": claims + ungrounded_nums,
            "final_report": corrected,
            "system2_thinking": str(s2_meta.get("thinking", "")),
        }
        self.cascade_log.append(
            {
                "task": "verify_situation_report",
                "system1_model": self._s1_name(),
                "system2_model": self.system2.resolve_model(),
                "system1_confidence": conf,
                "system1_verdict": verdict,
                "system1_probabilities": s1_probs,
                "system1_output_tokens": s1_out_tok,
                "escalated": True,
                "escalation_reasons": reasons,
                "system1_duration_ms": s1_dur,
                "system2_duration_ms": s2_dur,
                "total_duration_ms": round(s1_dur + s2_dur, 2),
                "system1_output": {"verdict": verdict, "ungrounded_claims": claims + ungrounded_nums},
                "final_output": corrected,
                "system2_thinking": str(s2_meta.get("thinking", "")),
            }
        )
        return res

    def draft_situation_report(self, summary: dict[str, Any], offline_fallback: bool = True) -> str:
        """Draft deterministic/System-1 template, verify via System-1 JEV Judge, escalate to System-2 if needed."""
        if self.use_systemone_api:
            # Non-generative System-1 (`clef:cloud`) verifies deterministic template; escalates only if ungrounded
            cvar_v = summary.get("cvar_alpha", "N/A")
            act_v = summary.get("selected_action", summary.get("recommended_action", "N/A"))
            k_v = summary.get("psis_k_hat", "N/A")
            spend_v = summary.get("total_spend", "N/A")
            fast_draft = (
                f"- Certified Tail Risk (CVaR): {cvar_v}\n"
                f"- PSIS Tail Stability (k_hat): {k_v}\n"
                f"- Selected POMDP-MPC Action: {act_v}\n"
                f"- Portfolio Emergency Spend: {spend_v}"
            )
            ver = self.verify_situation_report(fast_draft, summary)
            return str(ver["final_report"])
        try:
            s1_draft = self.system1.draft_situation_report(summary, offline_fallback=False)
            ver = self.verify_situation_report(s1_draft, summary)
            return str(ver["final_report"])
        except Exception:
            return self.system2.draft_situation_report(summary, offline_fallback=offline_fallback)
