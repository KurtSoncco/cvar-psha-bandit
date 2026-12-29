"""Freeze & Hash Final Stage 4 Track A Models for Post-2026-04-07 Prospective Testing (§11).

Fits the locked Track A backbone and ``a_jepa_arm_i`` strictly on historical California data
clamped to ``t < 2026-04-01T00:00:00Z`` (never fetching or reading anything ``>= 2026-04-01``,
leaving post-``2026-04-07`` seismicity completely untouched for future prospective evaluation),
and writes an immutable SHA-256 checkpoint & git-blob provenance manifest.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
for p_add in (ROOT / "src", ROOT / "scripts", ROOT / "audit" / "experiments"):
    if str(p_add) not in sys.path:
        sys.path.insert(0, str(p_add))

from run_stage2_true_jepa_and_action_consequence import CA_BOX, MAG_EDGES, load_csv_events_strict_cutoff  # type: ignore[import-not-found]
from cvar_psha.eq_jepa.data import RegionGrid
from cvar_psha.eq_jepa.provenance_lock import (
    FUTURE_BLIND_CLAMP_UTC,
    compute_track_a_provenance,
    enforce_track_a_catalog_cutoff,
)
from run_stage4_track_a_benchmark import make_backbone_etas, make_track_a_hjepa_model


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_track_a_prospective_bundle(
    catalog_path: Path,
    out_dir: Path,
    backbone_candidate: str = "1A",
    active_scales: tuple[str, ...] = ("macro", "meso", "fast"),
    seed: int = 202604,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Hard < 2026-04-01T00:00:00Z clamp (§2, §11)
    raw_evs = load_csv_events_strict_cutoff(
        catalog_path,
        cutoff_utc=FUTURE_BLIND_CLAMP_UTC,
        min_mag=2.0,
        box=CA_BOX,
    )
    evs = enforce_track_a_catalog_cutoff(raw_evs, forbid_post2018=False)
    evs = [e for e in evs if e.depth_km <= 60.0]
    if not evs:
        raise RuntimeError("No events < 2026-04-01 found in catalog_path")

    tr_start = evs[0].time
    tr_end = min(FUTURE_BLIND_CLAMP_UTC, evs[-1].time)
    grid = RegionGrid(**CA_BOX, n_lat=20, n_lon=22, magnitude_edges=MAG_EDGES)
    backbone = make_backbone_etas(grid, backbone_candidate, m_d=2.0, n_opt_starts=4)
    fit_info = backbone.fit(evs, tr_start, tr_end)

    torch.manual_seed(int(seed))
    model = make_track_a_hjepa_model(CA_BOX, active_scales=active_scales)
    ckpt_path = out_dir / "track_a_frozen_prospective_model.pt"
    torch.save(
        {
            "backbone_candidate": backbone_candidate,
            "backbone_fit_info": fit_info,
            "active_scales": list(active_scales),
            "model_state_dict": model.state_dict(),
            "clamped_before_utc": FUTURE_BLIND_CLAMP_UTC.isoformat(),
            "prospective_window_opens_after_utc": "2026-04-07T00:00:00+00:00",
        },
        ckpt_path,
    )
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "clamped_before_utc": FUTURE_BLIND_CLAMP_UTC.isoformat(),
        "prospective_window_opens_after_utc": "2026-04-07T00:00:00+00:00",
        "max_event_time_seen_utc": evs[-1].time.isoformat(),
        "n_events_seen": len(evs),
        "backbone_candidate": backbone_candidate,
        "active_scales": list(active_scales),
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": sha256_file(ckpt_path),
        "provenance": compute_track_a_provenance("post_push_ba_locked", require_clean_tree=False),
    }
    man_path = out_dir / "track_a_prospective_freeze_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Freeze & hash Track A models for post-2026-04-07 prospective test")
    p.add_argument(
        "--catalog",
        default=str(ROOT / "experiments" / "iter3" / "california_1981_2024_m2_catalog.csv"),
        type=str,
    )
    p.add_argument("--backbone-candidate", default="1A", choices=["1A", "1B", "1C"])
    p.add_argument("--active-scales", default="macro,meso,fast", type=str)
    p.add_argument("--out-dir", required=True, type=str)
    args = p.parse_args(argv)

    scales = tuple(s.strip() for s in args.active_scales.split(",") if s.strip())
    man = freeze_track_a_prospective_bundle(
        Path(args.catalog),
        Path(args.out_dir),
        backbone_candidate=args.backbone_candidate,
        active_scales=scales,
    )
    print(json.dumps(man, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
