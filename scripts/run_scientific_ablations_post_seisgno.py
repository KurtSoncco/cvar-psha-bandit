#!/usr/bin/env python3
"""Post-SeisGNO hook delegating to the H9 JEPA Approach & Multi-Agent Interaction Ablation Suite."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = root / "results" / "agentic_psha" / "jepa_and_agent_ablations.json"
    if out.exists() and out.stat().st_size > 500:
        print(f"[AblationHook] {out} already complete; skipping duplicate run.", flush=True)
        return
    subprocess.run(
        [sys.executable, "-u", str(root / "scripts" / "run_jepa_and_agent_ablations.py"), "--pillar", "all", "--device", "cuda"],
        cwd=str(root),
        check=True,
    )


if __name__ == "__main__":
    main()
