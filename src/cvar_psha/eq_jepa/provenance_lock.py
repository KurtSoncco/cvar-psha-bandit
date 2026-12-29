"""Canonical git-blob provenance hashing and Track A data-role split guards.

Implements Sections 2, 8, 9, and 11 of ``critique/STAGE4_TRACK_A_PREREGISTRATION.md``:
1. LF-normalized canonical git-blob SHA-1 and SHA-256 digests invariant to Windows ``core.autocrlf=true``.
2. Hard runtime guards enforcing Track A data boundaries:
   - Blocks 1998-2009 retrospective folds during ``pre_push_ba_dev`` (Steps A1-A3).
   - Blocks 2010-2015 reserved Track B folds from training labels and evaluation scores throughout Track A.
   - Blocks retired post-2018 datasets (2019-2024 CA, 2024-04..2026-03 CA, 2018-2025 Italy) in Track A.
   - Blocks any timestamp >= 2026-04-01T00:00:00Z (preserving post-2026-04-07 prospective blind testing).
3. Verifies the out-of-repository external confirmation simulator SHA-256 and physical isolation before Step A5.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import subprocess
from typing import Any, Iterable

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".yaml",
        ".yml",
        ".json",
        ".jsonl",
        ".md",
        ".tex",
        ".bib",
        ".sty",
        ".csv",
        ".tsv",
        ".sh",
        ".slurm",
        ".toml",
        ".txt",
        ".gitattributes",
        ".gitignore",
    }
)

UTC_1998 = datetime(1998, 1, 1, tzinfo=timezone.utc)
UTC_2010 = datetime(2010, 1, 1, tzinfo=timezone.utc)
UTC_2016 = datetime(2016, 1, 1, tzinfo=timezone.utc)
UTC_2019 = datetime(2019, 1, 1, tzinfo=timezone.utc)
UTC_2026_CLAMP = datetime(2026, 4, 1, tzinfo=timezone.utc)

TRACK_A_PRE2019_CUTOFF_UTC = UTC_2019
FUTURE_BLIND_CLAMP_UTC = UTC_2026_CLAMP
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]

TRACK_A_RETROSPECTIVE_FOLDS: tuple[tuple[str, int, int], ...] = (
    ("fold_1998_2000", 1998, 2001),
    ("fold_2001_2003", 2001, 2004),
    ("fold_2004_2006", 2004, 2007),
    ("fold_2007_2009", 2007, 2010),
)


class DataRoleViolationError(PermissionError):
    """Raised when a script attempts to touch a blocked fold, retired set, or unverified external asset."""


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_canonical_lf_text_path(path: Path) -> bool:
    name = path.name
    if name in ("Makefile", ".gitattributes", ".gitignore"):
        return True
    return path.suffix.lower() in TEXT_EXTENSIONS


def canonical_lf_bytes(raw_bytes: bytes, is_text: bool = True) -> bytes:
    """Normalize CRLF -> LF for text blobs so Windows and Linux yield bit-identical digests."""
    if not is_text:
        return raw_bytes
    return raw_bytes.replace(b"\r\n", b"\n")


def git_blob_digests_from_bytes(
    raw_bytes: bytes,
    is_text: bool = True,
    normalize_lf: bool | None = None,
) -> dict[str, Any]:
    """Compute canonical git ``blob <len>\\0<content>`` SHA-1/SHA-256 and content SHA-256."""
    use_lf = is_text if normalize_lf is None else bool(normalize_lf)
    norm = canonical_lf_bytes(raw_bytes, is_text=use_lf)
    header = f"blob {len(norm)}\x00".encode("ascii")
    git_sha1 = hashlib.sha1(header + norm).hexdigest()
    git_blob_sha256 = hashlib.sha256(header + norm).hexdigest()
    content_sha256 = hashlib.sha256(norm).hexdigest()
    return {
        "git_blob_sha1": git_sha1,
        "git_blob_sha256": git_blob_sha256,
        "canonical_lf_sha256": content_sha256,
        "size_lf_bytes": len(norm),
    }


git_blob_digests_for_bytes = git_blob_digests_from_bytes


def git_blob_digests_for_file(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return git_blob_digests_from_bytes(raw, is_text=is_canonical_lf_text_path(path))


def _intervals_overlap(a0: datetime, a1: datetime, b0: datetime, b1: datetime) -> bool:
    """Check strict half-open interval overlap ``[a0, a1) cap [b0, b1) != empty``."""
    return max(_ensure_utc(a0), _ensure_utc(b0)) < min(_ensure_utc(a1), _ensure_utc(b1))


def enforce_track_a_catalog_cutoff(
    events_or_max_time: datetime | Iterable[Any],
    forbid_post2018: bool = False,
) -> Any:
    """Hard-clamp Track A/B timestamps strictly < 2026-04-01T00:00:00Z (and < 2019-01-01 when forbid_post2018)."""
    if isinstance(events_or_max_time, datetime):
        t_utc = _ensure_utc(events_or_max_time)
        if t_utc >= UTC_2026_CLAMP:
            raise DataRoleViolationError(
                f"Event/request timestamp {t_utc.isoformat()} violates the < 2026-04-01T00:00:00Z "
                "prospective blind clamp (STAGE4_TRACK_A_PREREGISTRATION.md §2, §11)."
            )
        if forbid_post2018 and t_utc >= UTC_2019:
            raise DataRoleViolationError(
                f"Event/request timestamp {t_utc.isoformat()} touches retired >= 2019-01-01 data in Track A."
            )
        return None

    ev_list = list(events_or_max_time)
    for ev in ev_list:
        t_ev = _ensure_utc(ev.time)
        if t_ev >= UTC_2026_CLAMP:
            raise DataRoleViolationError(
                f"Catalogue event at {t_ev.isoformat()} violates the < 2026-04-01T00:00:00Z prospective blind clamp."
            )
        if forbid_post2018 and t_ev >= UTC_2019:
            raise DataRoleViolationError(
                f"Catalogue event at {t_ev.isoformat()} touches retired >= 2019-01-01 data blocked in Track A."
            )
    return ev_list


def enforce_track_a_path_guard(path: Path | str, allow_retired_exploratory: bool = False) -> None:
    """Refuse to open retired blind_2026 or Italy/2019-2024 result files in Track A."""
    norm_str = str(path).replace("\\", "/").lower()
    if not allow_retired_exploratory:
        forbidden_tokens = (
            "blind_2026",
            "italy_ingv",
            "prospective_blind",
            "2019_2024",
            "gate_c_first_look",
        )
        for tok in forbidden_tokens:
            if tok in norm_str:
                raise DataRoleViolationError(
                    f"Path {path} contains retired/blind token {tok!r} blocked in Track A "
                    "(STAGE4_TRACK_A_PREREGISTRATION.md §2, §11)."
                )


def enforce_track_a_training_label_guard(
    train_start: datetime,
    train_end: datetime,
    forbid_track_b_folds: bool = True,
    forbid_post2018: bool = True,
) -> None:
    """Ensure training target spans never use 2010-2015 (Track B reserved) or >=2019 as labels."""
    ts = _ensure_utc(train_start)
    te = _ensure_utc(train_end)
    if te <= ts:
        raise ValueError(f"train_end ({te}) must exceed train_start ({ts})")
    enforce_track_a_catalog_cutoff(te)
    if forbid_post2018 and te > UTC_2019:
        raise DataRoleViolationError(
            f"Training span [{ts.isoformat()}, {te.isoformat()}) extends beyond 2019-01-01 into retired years."
        )
    if forbid_track_b_folds and _intervals_overlap(ts, te, UTC_2010, UTC_2016):
        raise DataRoleViolationError(
            f"Training target span [{ts.isoformat()}, {te.isoformat()}) overlaps reserved Track B years "
            "[2010-01-01, 2016-01-01). Track A fits must stop at <= 2010-01-01 (STAGE4_TRACK_A_PREREGISTRATION.md §2)."
        )


def enforce_track_a_window_guard(
    eval_dates: Iterable[datetime],
    horizon_days: float,
    phase: str = "pre_push_ba_dev",
    forbid_track_b_folds: bool = True,
    forbid_post2018: bool = True,
) -> None:
    """Enforce Track A evaluation window guards across dev vs post-Push-B_A phases."""
    if phase not in ("pre_push_ba_dev", "post_push_ba_locked"):
        raise ValueError(f"Unknown phase {phase!r}; expected 'pre_push_ba_dev' or 'post_push_ba_locked'")
    h_td = timedelta(days=float(horizon_days))
    for t0_raw in eval_dates:
        t0 = _ensure_utc(t0_raw)
        t1 = t0 + h_td
        enforce_track_a_catalog_cutoff(t1)
        if forbid_post2018 and t1 > UTC_2019:
            raise DataRoleViolationError(
                f"Evaluation window [{t0.isoformat()}, {t1.isoformat()}) touches retired >=2019 data."
            )
        if forbid_track_b_folds and _intervals_overlap(t0, t1, UTC_2010, UTC_2016):
            raise DataRoleViolationError(
                f"Evaluation window [{t0.isoformat()}, {t1.isoformat()}) overlaps reserved Track B folds "
                "[2010-01-01, 2016-01-01)."
            )
        if phase == "pre_push_ba_dev" and _intervals_overlap(t0, t1, UTC_1998, UTC_2010):
            raise DataRoleViolationError(
                f"Evaluation window [{t0.isoformat()}, {t1.isoformat()}) overlaps Step A4 1998-2009 folds "
                "prior to Push B_A lock (phase='pre_push_ba_dev')."
            )


def verify_external_simulator_outside_repo(
    archive_or_simulator_path: Path | str,
    expected_sha256_or_archive: str | Path,
    expected_sha256: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Verify external Step A5 simulator sits strictly outside ``repo_root`` and matches locked SHA-256."""
    root_res = (DEFAULT_REPO_ROOT if repo_root is None else repo_root).resolve()
    p1 = Path(archive_or_simulator_path).resolve()
    if expected_sha256 is None:
        hash_target = p1
        exp_clean = str(expected_sha256_or_archive).strip().lower()
        paths_to_check = (p1,)
    else:
        hash_target = Path(expected_sha256_or_archive).resolve()
        exp_clean = str(expected_sha256).strip().lower()
        paths_to_check = (p1, hash_target)

    for p_chk in paths_to_check:
        try:
            inside = p_chk.is_relative_to(root_res)
        except AttributeError:
            inside = str(p_chk).startswith(str(root_res))
        if inside:
            raise DataRoleViolationError(
                f"External simulator asset {p_chk} must remain OUTSIDE repository {root_res} "
                "until Step A5 finishes (STAGE4_TRACK_A_PREREGISTRATION.md §9)."
            )
    actual_sha256 = hashlib.sha256(hash_target.read_bytes()).hexdigest().lower()
    if actual_sha256 != exp_clean:
        raise DataRoleViolationError(
            f"External simulator SHA-256 mismatch: expected {exp_clean} (from Push B_A), got {actual_sha256}."
        )
    return {
        "outside_repository_verified": True,
        "archive_path": str(hash_target),
        "sha256": actual_sha256,
    }


DEFAULT_TRACK_A_HASHED_FILES: tuple[str, ...] = (
    ".gitattributes",
    "astra.yaml",
    "critique/STAGE4_TRACK_A_PREREGISTRATION.md",
    "src/cvar_psha/eq_jepa/provenance_lock.py",
    "src/cvar_psha/eq_jepa/baselines.py",
    "src/cvar_psha/eq_jepa/model_hjepa.py",
    "src/cvar_psha/eq_jepa/sim_non_etas_parametric.py",
    "scripts/run_stage2_true_jepa_and_action_consequence.py",
    "scripts/run_stage4_track_a_benchmark.py",
    "audit/experiments/recompute_stage4_audit.py",
)


def compute_track_a_provenance(
    repo_root_or_phase: Path | str = DEFAULT_REPO_ROOT,
    tracked_rel_paths: Iterable[str] = DEFAULT_TRACK_A_HASHED_FILES,
    require_clean_git: bool = False,
    require_clean_tree: bool | None = None,
    expected_lock_manifest: dict[str, Any] | None = None,
    expected_blob_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compute canonical git-blob provenance record and optionally enforce Push B_A lock parity."""
    if isinstance(repo_root_or_phase, str):
        phase_tag = repo_root_or_phase
        root = DEFAULT_REPO_ROOT.resolve()
    else:
        phase_tag = "unspecified"
        root = repo_root_or_phase.resolve()
    clean_req = require_clean_git if require_clean_tree is None else bool(require_clean_tree)
    git_commit = "unknown"
    git_branch = "unknown"
    git_dirty = None
    marker_file = root / ".stage4_git_head"
    if marker_file.exists():
        git_commit = marker_file.read_text(encoding="utf-8").strip()
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL, text=True
        ).strip()
        git_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL, text=True
        ).strip()
        rc = subprocess.call(
            [
                "git",
                "diff",
                "--quiet",
                "HEAD",
                "--",
                ".gitattributes",
                "astra.yaml",
                "critique/",
                "src/cvar_psha/eq_jepa/",
                "scripts/",
                "audit/experiments/recompute_stage4_audit.py",
            ],
            cwd=str(root),
        )
        git_dirty = rc != 0
    except Exception:
        pass

    if clean_req and git_dirty:
        raise DataRoleViolationError(
            "Working tree has uncommitted changes in src/, scripts/, critique/, or astra.yaml; "
            "locked execution requires a clean git tree."
        )

    blobs: dict[str, dict[str, Any]] = {}
    for rel in tracked_rel_paths:
        p = root / rel
        if p.exists():
            blobs[rel.replace("\\", "/")] = git_blob_digests_for_file(p)

    if expected_lock_manifest is not None:
        exp_blobs = expected_lock_manifest.get("blobs", {})
        for rel_k, exp_rec in exp_blobs.items():
            cur_rec = blobs.get(rel_k)
            if cur_rec is None:
                raise DataRoleViolationError(f"Locked file {rel_k} missing from workspace.")
            if cur_rec["git_blob_sha256"] != exp_rec["git_blob_sha256"]:
                raise DataRoleViolationError(
                    f"Locked git-blob SHA-256 mismatch for {rel_k}: "
                    f"expected {exp_rec['git_blob_sha256']}, got {cur_rec['git_blob_sha256']}."
                )
    if expected_blob_sha256 is not None:
        for rel_k, exp_sha in expected_blob_sha256.items():
            cur_rec = blobs.get(rel_k)
            if cur_rec is None:
                raise DataRoleViolationError(f"Locked file {rel_k} missing from workspace.")
            if cur_rec["git_blob_sha256"] != exp_sha:
                raise DataRoleViolationError(
                    f"Locked git-blob SHA-256 mismatch for {rel_k}: expected {exp_sha}, got {cur_rec['git_blob_sha256']}."
                )

    return {
        "phase": phase_tag,
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_dirty_tracked_code": git_dirty,
        "blobs": blobs,
    }
