"""Optional LLM / Ollama / Cloud Configurator Bridge for Agentic H-JEPA PSHA.

Follows LeCun's Configurator separation strictly:
- An LLM (local via Ollama ``http://localhost:11434`` or cloud API) mayONLY operate
  at the **semantic Configurator boundary**: parsing unstructured engineering field
  inspection notes into prior belief ``(damage_mean, damage_std)``, translating
  stakeholder risk tolerance into ``(alpha, macro_cvar_cap, meso_cvar_cap)``, or
  drafting human-readable post-event situation reports from ``summary.json``.
- An LLM NEVER computes probabilities, importance weights, wavefields, CSEP gates,
  or CVaR values directly -- all numerical control remains in the certified
  PyTorch/NumPy H-JEPA + MFIS + POMDP-MPC stack.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from urllib.request import Request, urlopen


@dataclass
class OllamaConfiguratorClient:
    """Zero-dependency local Ollama JSON-mode client for the semantic Configurator."""

    model: str = "qwen2.5:7b"
    endpoint: str = "http://localhost:11434/api/generate"
    timeout_s: float = 20.0

    def parse_inspection_note_to_prior(self, note_text: str) -> dict[str, float]:
        """Parse an unstructured bridge/building field memo into bounded belief priors."""
        prompt = (
            "Extract seismic structural damage belief parameters as JSON with keys "
            "'damage_mean' (0.0 to 0.9) and 'damage_std' (0.03 to 0.30) from this "
            f"engineering inspection note:\n{note_text}"
        )
        payload = json.dumps(
            {"model": self.model, "prompt": prompt, "format": "json", "stream": False}
        ).encode("utf-8")
        req = Request(self.endpoint, data=payload, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=self.timeout_s) as resp:  # nosec B310: explicit local Ollama endpoint
            body = json.loads(resp.read().decode("utf-8"))
        parsed = json.loads(body.get("response", "{}"))
        # Hard numerical safety bounds (Configurator guardrail)
        d_mean = min(max(float(parsed.get("damage_mean", 0.25)), 0.0), 0.90)
        d_std = min(max(float(parsed.get("damage_std", 0.15)), 0.03), 0.30)
        return {"damage_mean": d_mean, "damage_std": d_std}
