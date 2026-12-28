"""Synthetic checks for the DCPT video/audio cohort candidate builder."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from driver_state.data.distraction_pairing import (
    PAIR_AUDIT_FIELDS,
    TRAIN_VAL_FIELDS,
    build_candidate_rows,
    write_candidate_package,
)


def _sample(
    sample_id: str,
    *,
    subject: str,
    split: str,
    video_ratio: float = 1.0,
    audio_ratio: float = 1.0,
) -> tuple[dict[str, str], dict[str, object]]:
    task = sample_id[:2]
    session = f"{subject}_20260101_1200_00"
    video_valid = video_ratio >= 0.95
    metadata = {
        "sample_id": sample_id,
        "subject_id": subject,
        "session_id": session,
        "split": split,
        "label_id": "0",
        "label_class": "No task",
        "label_scheme": "dcpt_video_6c_v1",
        "valid": str(video_valid).lower(),
        "valid_ratio": str(video_ratio),
    }
    pair = {
        "sample_id": sample_id,
        "subject_id": subject,
        "session_id": session,
        "task": task,
        "label_id": 0,
        "split": split,
        "video_feature_path": f"processed/video_features_v1/{sample_id}.npz",
        "video_feature_sha256": "a" * 64,
        "video_feature_sha256_match": True,
        "audio_feature_path": f"audio_features_v1/{sample_id}.npz",
        "audio_feature_sha256": "b" * 64,
        "audio_feature_sha256_match": True,
        "video_coverage_ratio": video_ratio,
        "video_valid_tokens": 10,
        "audio_coverage_ratio": audio_ratio,
        "audio_valid_tokens": 5,
    }
    return metadata, pair


def _write_inputs(
    root: Path,
    rows: list[tuple[dict[str, str], dict[str, object]]],
    *,
    duplicate_pair: bool = False,
) -> tuple[Path, Path]:
    video_path = root / "video.csv"
    pair_path = root / "pairing.jsonl"
    video_fields = tuple(rows[0][0])
    with video_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=video_fields)
        writer.writeheader()
        writer.writerows(row[0] for row in rows)
    pairs = [row[1] for row in rows]
    if duplicate_pair:
        pairs.append(dict(pairs[0]))
    pair_path.write_text(
        "".join(json.dumps(row) + "\n" for row in pairs), encoding="utf-8"
    )
    return video_path, pair_path


def test_candidate_retains_exclusions_and_locks_test(tmp_path: Path) -> None:
    rows = [
        _sample("01_P01_train", subject="P01", split="train"),
        _sample("01_P02_invalid", subject="P02", split="train", video_ratio=0.9),
        _sample("01_P03_val", subject="P03", split="val"),
        _sample("01_P04_test", subject="P04", split="test"),
    ]
    video, pairing = _write_inputs(tmp_path, rows)
    audit, report = build_candidate_rows(video, pairing)

    assert len(audit) == 4
    excluded = {row["sample_id"]: row["exclusion_reason"] for row in audit}
    assert excluded["01_P02_invalid"] == "VIDEO_BELOW_VALID_THRESHOLD"
    assert report["feature_valid_pairs"] == 3
    assert report["train_val_candidate_pairs"] == 2
    assert report["test_candidate_pairs_locked"] == 1
    assert report["test_metadata_accessed_for_cohort_audit"] is True
    assert report["feature_binaries_opened"] is False
    assert report["p04_manual_sync_complete"] is False

    output = tmp_path / "out"
    write_candidate_package(video, pairing, output)
    with (output / "dcpt_video_audio_pair_audit_v1.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        audit_rows = list(csv.DictReader(stream))
        assert tuple(audit_rows[0]) == PAIR_AUDIT_FIELDS
    with (output / "dcpt_video_audio_train_val_candidate_v1.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        train_val = list(csv.DictReader(stream))
        assert tuple(train_val[0]) == TRAIN_VAL_FIELDS
    assert {row["sample_id"] for row in train_val} == {
        "01_P01_train",
        "01_P03_val",
    }
    assert all(row["split"] != "test" for row in train_val)


def test_duplicate_pairing_id_is_rejected(tmp_path: Path) -> None:
    video, pairing = _write_inputs(
        tmp_path,
        [_sample("01_P01_train", subject="P01", split="train")],
        duplicate_pair=True,
    )
    with pytest.raises(ValueError, match="duplicate pairing sample_id"):
        build_candidate_rows(video, pairing)


def test_identity_or_declared_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    metadata, pair = _sample("01_P01_train", subject="P01", split="train")
    pair["session_id"] = "P01_wrong"
    video, pairing = _write_inputs(tmp_path, [(metadata, pair)])
    with pytest.raises(ValueError, match="session_id differs"):
        build_candidate_rows(video, pairing)

    metadata, pair = _sample("01_P01_train", subject="P01", split="train")
    pair["audio_feature_sha256_match"] = False
    video, pairing = _write_inputs(tmp_path, [(metadata, pair)])
    with pytest.raises(ValueError, match="audio feature hash does not match"):
        build_candidate_rows(video, pairing)
