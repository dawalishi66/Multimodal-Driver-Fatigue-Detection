"""Build an auditable DCPT video/audio fusion-cohort candidate.

The committed pairing handoff records declared feature hashes and coverage but
does not contain the feature binaries.  This module therefore validates the
handoff structurally, retains every exclusion, locks test out of the generated
train/validation manifest, and never claims that feature bytes or P04 playback
were independently verified.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from driver_state.constants import (
    DCPT_FORMAL_CLASSES,
    DCPT_FORMAL_TASK_IDS,
    DCPT_LABEL_SCHEME,
    dcpt_formal_label,
)

SHA256_RE = re.compile(r"[0-9A-Fa-f]{64}")
PAIR_AUDIT_FIELDS = (
    "sample_id",
    "subject_id",
    "session_id",
    "split",
    "task_id",
    "label_id",
    "label_class",
    "label_scheme",
    "video_feature_path",
    "video_feature_sha256",
    "video_feature_shape",
    "video_coverage_ratio",
    "video_valid_tokens",
    "audio_feature_path",
    "audio_feature_sha256",
    "audio_feature_shape",
    "audio_coverage_ratio",
    "audio_valid_tokens",
    "feature_pair_valid",
    "exclusion_reason",
    "sync_status",
)
TRAIN_VAL_FIELDS = tuple(
    field for field in PAIR_AUDIT_FIELDS if field not in {"exclusion_reason"}
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_relative(value: object, *, field: str) -> str:
    text = str(value).replace("\\", "/").strip()
    path = Path(text)
    if not text or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field} must be a safe relative path: {value!r}")
    return text


def _read_video_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    indexed: dict[str, dict[str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        sample_id = str(row.get("sample_id", "")).strip()
        if not sample_id:
            raise ValueError(f"video metadata row {row_number} has no sample_id")
        if sample_id in indexed:
            raise ValueError(f"duplicate video sample_id: {sample_id}")
        indexed[sample_id] = row
    if not indexed:
        raise ValueError("video metadata is empty")
    return indexed


def _read_pairing_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for row_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id", "")).strip()
            if not sample_id:
                raise ValueError(f"pairing row {row_number} has no sample_id")
            if sample_id in indexed:
                raise ValueError(f"duplicate pairing sample_id: {sample_id}")
            indexed[sample_id] = row
    if not indexed:
        raise ValueError("pairing handoff is empty")
    return indexed


def _as_ratio(value: object, *, field: str, sample_id: str) -> float:
    ratio = float(value)
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError(f"{sample_id}: {field} must be finite and in [0,1]")
    return ratio


def _as_positive_int(value: object, *, field: str, sample_id: str) -> int:
    number = int(value)
    if number <= 0:
        raise ValueError(f"{sample_id}: {field} must be positive")
    return number


def _validate_hash(value: object, *, field: str, sample_id: str) -> str:
    text = str(value).strip().lower()
    if SHA256_RE.fullmatch(text) is None:
        raise ValueError(f"{sample_id}: {field} is not a SHA-256 digest")
    return text


def build_candidate_rows(
    video_metadata: Path | str,
    pairing_handoff: Path | str,
    *,
    min_valid_ratio: float = 0.95,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return all audit rows and a machine-readable gate report."""
    if not math.isfinite(min_valid_ratio) or not 0 <= min_valid_ratio <= 1:
        raise ValueError("min_valid_ratio must be finite and in [0,1]")
    video_path = Path(video_metadata)
    pairing_path = Path(pairing_handoff)
    video = _read_video_csv(video_path)
    pairing = _read_pairing_jsonl(pairing_path)
    if set(video) != set(pairing):
        raise ValueError(
            "video metadata and pairing handoff sample sets differ: "
            f"video_only={len(set(video) - set(pairing))}, "
            f"pairing_only={len(set(pairing) - set(video))}"
        )

    audit_rows: list[dict[str, Any]] = []
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    subjects: dict[str, set[str]] = defaultdict(set)
    for sample_id in sorted(video):
        meta = video[sample_id]
        pair = pairing[sample_id]
        task_id = str(pair.get("task", "")).zfill(2)
        if task_id not in DCPT_FORMAL_TASK_IDS or not sample_id.startswith(f"{task_id}_"):
            raise ValueError(f"{sample_id}: invalid formal task identity")
        expected_id, expected_class = dcpt_formal_label(task_id)
        label_id = int(pair["label_id"])
        if label_id != expected_id:
            raise ValueError(f"{sample_id}: pairing label_id disagrees with the formal contract")
        identity = {
            "subject_id": str(pair["subject_id"]),
            "session_id": str(pair["session_id"]),
            "split": str(pair["split"]),
        }
        for field, expected in identity.items():
            if str(meta.get(field, "")) != expected:
                raise ValueError(f"{sample_id}: {field} differs between video and pairing handoff")
        if int(meta["label_id"]) != label_id or meta["label_class"] != expected_class:
            raise ValueError(f"{sample_id}: video label differs from the formal contract")
        if meta.get("label_scheme") != DCPT_LABEL_SCHEME:
            raise ValueError(f"{sample_id}: video label_scheme is not {DCPT_LABEL_SCHEME}")
        if identity["split"] not in {"train", "val", "test"}:
            raise ValueError(f"{sample_id}: invalid split {identity['split']!r}")

        video_path_value = _safe_relative(
            pair["video_feature_path"], field="video_feature_path"
        )
        audio_path_value = _safe_relative(
            pair["audio_feature_path"], field="audio_feature_path"
        )
        if Path(video_path_value).stem != sample_id or Path(audio_path_value).stem != sample_id:
            raise ValueError(f"{sample_id}: feature filename stem must equal sample_id")
        video_hash = _validate_hash(
            pair["video_feature_sha256"], field="video_feature_sha256", sample_id=sample_id
        )
        audio_hash = _validate_hash(
            pair["audio_feature_sha256"], field="audio_feature_sha256", sample_id=sample_id
        )
        video_ratio = _as_ratio(
            pair["video_coverage_ratio"], field="video_coverage_ratio", sample_id=sample_id
        )
        audio_ratio = _as_ratio(
            pair["audio_coverage_ratio"], field="audio_coverage_ratio", sample_id=sample_id
        )
        video_tokens = _as_positive_int(
            pair["video_valid_tokens"], field="video_valid_tokens", sample_id=sample_id
        )
        audio_tokens = _as_positive_int(
            pair["audio_valid_tokens"], field="audio_valid_tokens", sample_id=sample_id
        )
        if pair.get("video_feature_sha256_match") is not True:
            raise ValueError(f"{sample_id}: declared video feature hash does not match")
        if pair.get("audio_feature_sha256_match") is not True:
            raise ValueError(f"{sample_id}: declared audio feature hash does not match")
        video_meta_valid = str(meta["valid"]).strip().lower() in {"true", "1"}
        meta_ratio = float(meta["valid_ratio"])
        if not math.isclose(meta_ratio, video_ratio, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"{sample_id}: video coverage differs between handoffs")

        reasons: list[str] = []
        if not video_meta_valid or video_ratio < min_valid_ratio:
            reasons.append("VIDEO_BELOW_VALID_THRESHOLD")
        if audio_ratio < min_valid_ratio:
            reasons.append("AUDIO_BELOW_VALID_THRESHOLD")
        feature_pair_valid = not reasons
        split = identity["split"]
        counts[split]["total"] += 1
        counts[split]["valid" if feature_pair_valid else "invalid"] += 1
        counts[split][f"class_total_{label_id}"] += 1
        if feature_pair_valid:
            counts[split][f"class_valid_{label_id}"] += 1
        subjects[split].add(identity["subject_id"])
        audit_rows.append(
            {
                "sample_id": sample_id,
                **identity,
                "task_id": task_id,
                "label_id": label_id,
                "label_class": expected_class,
                "label_scheme": DCPT_LABEL_SCHEME,
                "video_feature_path": video_path_value,
                "video_feature_sha256": video_hash,
                "video_feature_shape": "[10,512]",
                "video_coverage_ratio": format(video_ratio, ".6f"),
                "video_valid_tokens": video_tokens,
                "audio_feature_path": audio_path_value,
                "audio_feature_sha256": audio_hash,
                "audio_feature_shape": "[5,2048]",
                "audio_coverage_ratio": format(audio_ratio, ".6f"),
                "audio_valid_tokens": audio_tokens,
                "feature_pair_valid": str(feature_pair_valid).lower(),
                "exclusion_reason": ";".join(reasons),
                "sync_status": "pending_p04_manual_signoff",
            }
        )

    report = {
        "status": "PASS",
        "cohort_status": "candidate_pending_split_owner_and_p04_signoff",
        "formal_result": False,
        "label_scheme": DCPT_LABEL_SCHEME,
        "classes": list(DCPT_FORMAL_CLASSES),
        "min_valid_ratio": min_valid_ratio,
        "source": {
            "video_metadata": video_path.as_posix(),
            "video_metadata_sha256": file_sha256(video_path),
            "pairing_handoff": pairing_path.as_posix(),
            "pairing_handoff_sha256": file_sha256(pairing_path),
        },
        "counts": {
            split: {
                **dict(counts[split]),
                "subjects": len(subjects[split]),
            }
            for split in ("train", "val", "test")
        },
        "total_pairs": len(audit_rows),
        "feature_valid_pairs": sum(
            row["feature_pair_valid"] == "true" for row in audit_rows
        ),
        "train_val_candidate_pairs": sum(
            row["feature_pair_valid"] == "true" and row["split"] in {"train", "val"}
            for row in audit_rows
        ),
        "test_candidate_pairs_locked": sum(
            row["feature_pair_valid"] == "true" and row["split"] == "test"
            for row in audit_rows
        ),
        "test_metadata_accessed_for_cohort_audit": True,
        "test_features_loaded": False,
        "test_predictions_generated": False,
        "feature_binaries_opened": False,
        "feature_hashes_recomputed": False,
        "p04_manual_sync_complete": False,
        "split_owner_signoff_complete": False,
        "limitations": [
            "Feature hashes are provider-declared values; binaries were not available for rehashing.",
            "P04 audio/video playback review is pending.",
            "The subject split remains a candidate until project-lead signoff.",
            "Test identity/label metadata was audited, but no test feature binary or prediction was accessed.",
            "The generated train/validation manifest excludes test identities from model access.",
        ],
    }
    return audit_rows, report


def _write_csv(path: Path, fields: Iterable[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def write_candidate_package(
    video_metadata: Path | str,
    pairing_handoff: Path | str,
    output_root: Path | str,
    *,
    min_valid_ratio: float = 0.95,
) -> dict[str, Any]:
    output = Path(output_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    rows, report = build_candidate_rows(
        video_metadata, pairing_handoff, min_valid_ratio=min_valid_ratio
    )
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output / "dcpt_video_audio_pair_audit_v1.csv"
    train_val_path = output / "dcpt_video_audio_train_val_candidate_v1.csv"
    report_path = output / "preflight_report_v1.json"
    _write_csv(audit_path, PAIR_AUDIT_FIELDS, rows)
    train_val_rows = [
        {field: row[field] for field in TRAIN_VAL_FIELDS}
        for row in rows
        if row["feature_pair_valid"] == "true" and row["split"] in {"train", "val"}
    ]
    _write_csv(train_val_path, TRAIN_VAL_FIELDS, train_val_rows)
    report["outputs"] = {
        "audit_manifest": audit_path.name,
        "audit_manifest_sha256": file_sha256(audit_path),
        "train_val_manifest": train_val_path.name,
        "train_val_manifest_sha256": file_sha256(train_val_path),
        "test_manifest_written": False,
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
