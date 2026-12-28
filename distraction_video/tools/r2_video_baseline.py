"""R2 DCPT video-only baseline preparation, preflight, and gated training.

The R1 frozen manifest is the single source of sample identity and split.  This
module deliberately reads only the video feature paths; audio files and test
features are never opened.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


CLASS_NAMES = (
    "No task",
    "Playing game",
    "Messaging",
    "Phone call",
    "Reading",
    "Eating",
)
CLASS_IDS = tuple(range(6))
ARRAY_FIELDS = ("x", "time_s", "valid_mask", "support_s", "observed_fraction")
EXPECTED_FEATURE_SHAPE = (10, 512)
EXPECTED_COUNTS = {"train": 411, "val": 145}
REQUIRED_GATES = ("R1_PASS", "R2_VIDEO_CONFIG_CONFIRMED")
NUMERIC_TOLERANCES = {
    "dtype": "float32",
    "logits": {"absolute": 1e-5, "relative": 1e-4},
    "probabilities": {"absolute": 1e-6, "relative": 1e-4},
    "selection_value_absolute": 1e-8,
}
ENTRY_PATH = Path(__file__).resolve()
REPO_ROOT = ENTRY_PATH.parents[2]
MODEL_SOURCE_PATH = ENTRY_PATH.with_name("train_distraction_video_baseline.py")
TEST_SOURCE_PATH = (
    REPO_ROOT / "tests" / "distraction_video" / "test_r2_video_baseline.py"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _code_binding(
    config: Mapping[str, Any],
    manifest_sha256: str,
) -> dict[str, str]:
    code_config = config.get("code", {})
    base_commit = str(code_config.get("base_commit", "")).strip()
    revision_label = str(code_config.get("revision_label", "")).strip()
    _require(bool(base_commit), "code.base_commit must be configured")
    _require(bool(revision_label), "code.revision_label must be configured")
    for path in (ENTRY_PATH, MODEL_SOURCE_PATH, TEST_SOURCE_PATH):
        _require(path.is_file(), f"code source file missing: {path}")
    return {
        "base_commit": base_commit,
        "revision_label": revision_label,
        "entry_sha256": sha256_file(ENTRY_PATH),
        "model_source_sha256": sha256_file(MODEL_SOURCE_PATH),
        "test_source_sha256": sha256_file(TEST_SOURCE_PATH),
        "manifest_sha256": manifest_sha256,
    }


def _expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, str):
        expanded = os.path.expandvars(value)
        if "${" in expanded:
            raise ValueError(f"unresolved environment variable in config value: {value!r}")
        return expanded
    return value


def load_config(path: Path | str) -> tuple[dict[str, Any], str, str]:
    """Return the expanded config, raw config SHA-256, and canonical SHA-256."""
    config_path = Path(path)
    raw = config_path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    config = _expand_environment(json.loads(raw.decode("utf-8")))
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    canonical_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return config, raw_sha, canonical_sha


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        _require(
            isinstance(value, dict),
            f"{path.name}:{line_number} is not a JSON object",
        )
        records.append(value)
    return records


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _safe_feature_path(root: Path, relative_value: str) -> Path:
    relative = Path(relative_value.replace("\\", "/"))
    _require(
        bool(relative_value) and not relative.is_absolute() and ".." not in relative.parts,
        f"unsafe video feature path: {relative_value!r}",
    )
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"video feature path escapes root: {relative_value!r}") from exc
    return resolved


def _read_manifest_rows(manifest_path: Path, release_path: Path) -> list[dict[str, str]]:
    manifest_sha = sha256_file(manifest_path)
    release = json.loads(release_path.read_text(encoding="utf-8-sig"))
    _require(release.get("status") == "R1_DATA_FROZEN", "release record is not R1_DATA_FROZEN")
    _require(
        str(release.get("train_val_manifest_sha256", "")).lower() == manifest_sha.lower(),
        "manifest hash does not match R1_DATA_FROZEN.json",
    )

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    _require(rows, "manifest is empty")
    required = {
        "sample_id",
        "subject_id",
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
        "feature_pair_valid",
        "sync_status",
    }
    _require(required.issubset(rows[0]), "manifest is missing required columns")

    seen: set[str] = set()
    subject_split: dict[str, str] = {}
    for row in rows:
        sample_id = row["sample_id"].strip()
        subject_id = row["subject_id"].strip()
        _require(bool(sample_id and subject_id), "empty sample or subject id")
        _require(sample_id not in seen, f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        _require(row["split"] in {"train", "val"}, f"test or unknown split in manifest: {row['split']}")
        previous = subject_split.setdefault(subject_id, row["split"])
        _require(previous == row["split"], f"subject crosses splits: {subject_id}")
        _require(row["feature_pair_valid"].lower() == "true", f"invalid pair leaked: {sample_id}")
        _require(row["sync_status"] == "publisher_tor_clip_verified", f"bad sync status: {sample_id}")
        _require(
            row["label_scheme"] == "dcpt_video_6c_v1",
            f"unexpected label scheme: {row['label_scheme']}",
        )
        _require(
            (int(row["task_id"]), int(row["label_id"]), row["label_class"])
            in {
                (1, 0, CLASS_NAMES[0]),
                (3, 1, CLASS_NAMES[1]),
                (4, 2, CLASS_NAMES[2]),
                (5, 3, CLASS_NAMES[3]),
                (7, 4, CLASS_NAMES[4]),
                (8, 5, CLASS_NAMES[5]),
            }
            or (row["task_id"].zfill(2), int(row["label_id"]), row["label_class"])
            in {
                ("01", 0, CLASS_NAMES[0]),
                ("03", 1, CLASS_NAMES[1]),
                ("04", 2, CLASS_NAMES[2]),
                ("05", 3, CLASS_NAMES[3]),
                ("07", 4, CLASS_NAMES[4]),
                ("08", 5, CLASS_NAMES[5]),
            },
            f"task/label mismatch: {sample_id}",
        )
    return rows


def _load_video_feature(path: Path, row: Mapping[str, str]) -> dict[str, np.ndarray]:
    _require(sha256_file(path).lower() == row["video_feature_sha256"].lower(), f"hash mismatch: {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        _require(set(archive.files) == set(ARRAY_FIELDS), f"wrong NPZ arrays: {path.name}")
        arrays = {name: np.asarray(archive[name]).copy() for name in ARRAY_FIELDS}

    _require(arrays["x"].dtype == np.float32, f"x must be float32: {path.name}")
    _require(arrays["x"].shape == EXPECTED_FEATURE_SHAPE, f"x must be [10,512]: {path.name}")
    _require(arrays["time_s"].dtype == np.float64 and arrays["time_s"].shape == (10,), f"bad time_s: {path.name}")
    _require(arrays["valid_mask"].dtype == np.bool_ and arrays["valid_mask"].shape == (10,), f"bad mask: {path.name}")
    _require(arrays["support_s"].dtype == np.float64 and arrays["support_s"].shape == (10, 2), f"bad support_s: {path.name}")
    _require(
        arrays["observed_fraction"].dtype == np.float32
        and arrays["observed_fraction"].shape == (10,),
        f"bad observed_fraction: {path.name}",
    )
    for name, value in arrays.items():
        if value.dtype.kind == "f":
            _require(np.isfinite(value).all(), f"non-finite {name}: {path.name}")
    _require(arrays["valid_mask"].any(), f"no valid video token: {path.name}")
    _require(np.all(np.diff(arrays["time_s"]) > 0), f"time_s must increase: {path.name}")
    support = arrays["support_s"]
    _require(
        np.all(support[:, 0] >= 0)
        and np.all(support[:, 1] <= 10)
        and np.all(support[:, 1] > support[:, 0])
        and np.all(arrays["time_s"] > support[:, 0])
        and np.all(arrays["time_s"] < support[:, 1]),
        f"time/support outside clip: {path.name}",
    )
    _require(
        np.all((arrays["observed_fraction"] >= 0) & (arrays["observed_fraction"] <= 1)),
        f"observed_fraction outside [0,1]: {path.name}",
    )
    coverage = float(arrays["valid_mask"].mean())
    _require(abs(coverage - float(row["video_coverage_ratio"])) <= 1e-5, f"coverage mismatch: {path.name}")
    _require(
        int(arrays["valid_mask"].sum()) == int(row["video_valid_tokens"]),
        f"valid token count mismatch: {path.name}",
    )
    return arrays


def _fit_train_standardizer(
    rows: Sequence[Mapping[str, str]],
    video_root: Path,
) -> dict[str, Any]:
    count = 0
    value_sum = np.zeros(512, dtype=np.float64)
    value_sq_sum = np.zeros(512, dtype=np.float64)
    for row in rows:
        if row["split"] != "train":
            continue
        arrays = _load_video_feature(_safe_feature_path(video_root, row["video_feature_path"]), row)
        valid = arrays["valid_mask"]
        values = arrays["x"][valid].astype(np.float64)
        count += int(values.shape[0])
        value_sum += values.sum(axis=0)
        value_sq_sum += np.square(values).sum(axis=0)
    _require(count > 0, "no valid train positions for normalization")
    mean = value_sum / count
    variance = np.maximum(value_sq_sum / count - np.square(mean), 0.0)
    std = np.sqrt(variance)
    std = np.maximum(std, 1e-6)
    _require(np.isfinite(mean).all() and np.isfinite(std).all(), "non-finite normalization parameters")
    return {
        "scope": "train_valid_positions_only",
        "valid_position_count": count,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "epsilon": 1e-6,
    }


def _check_gates(
    config: Mapping[str, Any],
    raw_config_sha: str,
    manifest_sha256: str,
    code_binding: Mapping[str, str],
) -> tuple[list[str], dict[str, Any]]:
    reasons: list[str] = []
    gates = config.get("gates", {})
    r1_path_value = gates.get("r1_pass_file")
    confirm_path_value = gates.get("config_confirmation_file")
    if not r1_path_value:
        reasons.append("gates.r1_pass_file is not configured")
        r1_path = None
    else:
        r1_path = Path(r1_path_value)
        if not r1_path.exists():
            reasons.append(f"R1_PASS evidence not found: {r1_path}")
        else:
            text = r1_path.read_text(encoding="utf-8-sig").strip()
            try:
                value = json.loads(text)
                status = value.get("status") if isinstance(value, dict) else None
            except json.JSONDecodeError:
                status = text
            if status != "R1_PASS":
                reasons.append("R1 evidence does not contain status R1_PASS")

    if not confirm_path_value:
        reasons.append("gates.config_confirmation_file is not configured")
        confirm_path = None
    else:
        confirm_path = Path(confirm_path_value)
        if not confirm_path.exists():
            reasons.append(f"R2 config confirmation not found: {confirm_path}")
        else:
            try:
                confirmation = json.loads(confirm_path.read_text(encoding="utf-8-sig"))
            except json.JSONDecodeError:
                confirmation = {}
            if confirmation.get("status") != "R2_VIDEO_CONFIG_CONFIRMED":
                reasons.append("config confirmation status is not R2_VIDEO_CONFIG_CONFIRMED")
            if confirmation.get("config_sha256", "").lower() != raw_config_sha.lower():
                reasons.append("config confirmation hash does not match the raw config file")
            if confirmation.get("approved_by") != "李坤洋":
                reasons.append("config confirmation must be approved by 李坤洋")
            expected_confirmation = {
                "frozen_manifest_sha256": manifest_sha256,
                "base_commit": code_binding["base_commit"],
                "entry_sha256": code_binding["entry_sha256"],
                "model_source_sha256": code_binding["model_source_sha256"],
                "test_source_sha256": code_binding["test_source_sha256"],
            }
            for field, expected in expected_confirmation.items():
                actual = str(confirmation.get(field, ""))
                if field.endswith("sha256"):
                    actual = actual.lower()
                    expected = expected.lower()
                if actual != expected:
                    reasons.append(
                        f"config confirmation {field} does not match current runtime"
                    )

    seed11_path_value = gates.get("seed11_pass_file")
    seed11_path = Path(seed11_path_value) if seed11_path_value else None
    return reasons, {
        "r1_pass_path": str(r1_path) if r1_path is not None else None,
        "config_confirmation_path": str(confirm_path) if confirm_path is not None else None,
        "seed11_pass_path": str(seed11_path) if seed11_path is not None else None,
        "seed11_pass_present": bool(seed11_path and seed11_path.exists()),
        "raw_config_sha256": raw_config_sha,
        "manifest_sha256": manifest_sha256,
        "code_binding": dict(code_binding),
    }


def _check_seed11_gate(
    config: Mapping[str, Any],
    raw_config_sha: str,
    manifest_sha256: str,
    code_binding: Mapping[str, str],
) -> tuple[list[str], dict[str, Any]]:
    reasons: list[str] = []
    path_value = config.get("gates", {}).get("seed11_pass_file")
    path = Path(path_value) if path_value else None
    if path is None:
        reasons.append("gates.seed11_pass_file is not configured")
    elif not path.exists():
        reasons.append(f"SEED11_PASS evidence not found: {path}")
    else:
        try:
            evidence = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError:
            evidence = {}
            reasons.append("SEED11_PASS evidence must be valid JSON")
        if evidence.get("status") != "SEED11_PASS":
            reasons.append("seed-11 evidence status is not SEED11_PASS")
        if evidence.get("approved_by") != "李坤洋":
            reasons.append("SEED11_PASS must be approved by 李坤洋")
        if int(evidence.get("seed", -1)) != 11:
            reasons.append("SEED11_PASS evidence must refer to seed 11")
        if str(evidence.get("config_sha256", "")).lower() != raw_config_sha.lower():
            reasons.append("SEED11_PASS config hash does not match the raw config file")
        expected_binding = {
            "frozen_manifest_sha256": manifest_sha256,
            "base_commit": code_binding["base_commit"],
            "entry_sha256": code_binding["entry_sha256"],
            "model_source_sha256": code_binding["model_source_sha256"],
            "test_source_sha256": code_binding["test_source_sha256"],
        }
        for field, expected in expected_binding.items():
            actual = str(evidence.get(field, ""))
            if field.endswith("sha256"):
                actual = actual.lower()
                expected = expected.lower()
            if actual != expected:
                reasons.append(f"SEED11_PASS {field} does not match current runtime")

        output_root = Path(config["output_root"])
        expected_paths = {
            "metrics_sha256": output_root / "seed_11" / "metrics.json",
            "checkpoint_sha256": output_root / "seed_11" / "best.pt",
            "normalization_sha256": output_root / "seed_11" / "normalization.json",
            "best_val_predictions_sha256": (
                output_root / "seed_11" / "best_val_predictions.jsonl"
            ),
            "reload_sha256": output_root / "seed_11" / "reload.json",
            "resolved_config_sha256": (
                output_root / "seed_11" / "resolved_config.json"
            ),
            "coverage_record_sha256": (
                output_root / "seed_11" / "coverage_record.json"
            ),
            "run_manifest_sha256": (
                output_root / "seed_11" / "run_manifest.json"
            ),
        }
        for field, artifact_path in expected_paths.items():
            expected = str(evidence.get(field, "")).lower()
            if not expected:
                reasons.append(f"SEED11_PASS is missing {field}")
                continue
            if not artifact_path.exists():
                reasons.append(f"seed-11 artifact not found: {artifact_path}")
                continue
            if sha256_file(artifact_path).lower() != expected:
                reasons.append(f"SEED11_PASS {field} mismatch")

    return reasons, {
        "seed11_pass_path": str(path) if path is not None else None,
        "approved_by": "李坤洋",
        "required_seed": 11,
    }


def run_preflight(config_path: Path | str) -> dict[str, Any]:
    config, raw_sha, canonical_sha = load_config(config_path)
    _require(config.get("task") == "distraction", "task must be distraction")
    _require(config.get("modalities") == ["video"], "only video modality is allowed")
    _require(tuple(config.get("class_names", ())) == CLASS_NAMES, "fixed six-class order mismatch")
    _require(config.get("feature_shape") == [10, 512], "feature_shape must be [10,512]")
    _require(config.get("expected_counts") == EXPECTED_COUNTS, "expected_counts must be train=411, val=145")
    _require(config.get("test_access") == "forbidden", "test access must be forbidden")
    _require(config.get("training", {}).get("seeds") == [11, 22, 33], "seeds must be [11,22,33]")
    _require(
        config.get("training", {}).get("selection_metric") == "val_clip_macro_f1",
        "selection metric must be val_clip_macro_f1",
    )
    training = config.get("training", {})
    _require(training.get("optimizer") == "AdamW", "optimizer must be AdamW")
    _require(training.get("loss") == "CrossEntropyLoss", "loss must be CrossEntropyLoss")
    weight_decay = float(training.get("weight_decay", 1e-4))
    _require(
        math.isclose(weight_decay, 1e-4, rel_tol=0.0, abs_tol=1e-12),
        "weight_decay must be the R2 default 0.0001",
    )
    model = config.get("model", {})
    _require(model.get("version") == "v4", "model version must be v4")
    _require(model.get("hidden_dim") == 192, "hidden_dim must be 192")
    _require(model.get("dropout") == 0.25, "dropout must be 0.25")
    _require(model.get("bidirectional") is True, "model must be bidirectional")
    _require(model.get("pooling") == "mean_max_last", "pooling must be mean_max_last")

    data = config["data"]
    manifest_path = Path(data["manifest_path"])
    release_path = Path(data["release_record_path"])
    video_root = Path(data["video_feature_root"])
    release_record = json.loads(release_path.read_text(encoding="utf-8-sig"))
    rows = _read_manifest_rows(manifest_path, release_path)
    manifest_sha = sha256_file(manifest_path)
    code_binding = _code_binding(config, manifest_sha)
    split_counts = Counter(row["split"] for row in rows)
    _require(dict(split_counts) == EXPECTED_COUNTS, f"unexpected split counts: {dict(split_counts)}")
    class_counts_by_split = {
        split: dict(sorted(Counter(int(row["label_id"]) for row in rows if row["split"] == split).items()))
        for split in ("train", "val")
    }
    for row in rows:
        _load_video_feature(_safe_feature_path(video_root, row["video_feature_path"]), row)
    normalization = _fit_train_standardizer(rows, video_root)

    gate_reasons, gate_info = _check_gates(
        config,
        raw_sha,
        manifest_sha,
        code_binding,
    )
    output_dir = Path(config["output_root"])
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "READY" if not gate_reasons else "BLOCKED_GATES",
        "technical_status": "PASS",
        "gate_status": "PASS" if not gate_reasons else "BLOCKED",
        "task": "distraction",
        "modalities": ["video"],
        "label_scheme": "dcpt_video_6c_v1",
        "class_names": list(CLASS_NAMES),
        "feature_shape": [10, 512],
        "train_samples": split_counts["train"],
        "val_samples": split_counts["val"],
        "class_counts_by_split": class_counts_by_split,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "video_feature_root": str(video_root),
        "features_checked": len(rows),
        "normalization": normalization,
        "normalization_fit_split": "train",
        "normalization_uses_valid_mask": True,
        "code_binding": code_binding,
        "gru_masking_contract": {
            "valid_tokens_only": True,
            "tail_padding_ignored": True,
            "internal_invalid_positions_ignored": True,
            "last_pool_index": "last_true_mask_position",
        },
        "training_config": {
            "optimizer": training["optimizer"],
            "loss": training["loss"],
            "learning_rate": float(training["learning_rate"]),
            "weight_decay": weight_decay,
            "batch_size": int(training["batch_size"]),
            "selection_metric": training["selection_metric"],
        },
        "checkpoint_reproducibility_contract": {
            "checkpoint_hash_recorded": True,
            "config_hashes_recorded": True,
            "manifest_hash_recorded": True,
            "normalization_hash_recorded": True,
            "runtime_versions_recorded": True,
            "validation_and_reload_batch_size_unified": True,
            "numeric_tolerances_explicit": dict(NUMERIC_TOLERANCES),
            "reload_probability_difference_recorded": True,
            "reload_prediction_agreement_recorded": True,
            "selection_value_recomputed": True,
        },
        "test_manifest_accessed": False,
        "test_features_loaded": False,
        "formal_training_started": False,
        "release_record_formal_training_allowed": release_record.get(
            "formal_training_allowed"
        ),
        "gates": gate_info,
        "blocking_reasons": gate_reasons,
        "raw_config_sha256": raw_sha,
        "canonical_config_sha256": canonical_sha,
    }
    report_path = output_dir / "R2_VIDEO_PREFLIGHT.json"
    report["report_path"] = str(report_path)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    normalization_path = output_dir / "normalization_preflight.json"
    normalization_path.write_text(json.dumps(normalization, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _class_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    confusion = np.zeros((6, 6), dtype=np.int64)
    for truth, prediction in zip(labels, predictions):
        confusion[int(truth), int(prediction)] += 1
    precision = np.zeros(6, dtype=np.float64)
    recall = np.zeros(6, dtype=np.float64)
    f1 = np.zeros(6, dtype=np.float64)
    for class_id in CLASS_IDS:
        tp = float(confusion[class_id, class_id])
        fp = float(confusion[:, class_id].sum() - tp)
        fn = float(confusion[class_id, :].sum() - tp)
        precision[class_id] = tp / (tp + fp) if tp + fp else 0.0
        recall[class_id] = tp / (tp + fn) if tp + fn else 0.0
        f1[class_id] = (
            2.0 * precision[class_id] * recall[class_id]
            / (precision[class_id] + recall[class_id])
            if precision[class_id] + recall[class_id]
            else 0.0
        )
    support = np.bincount(labels, minlength=6)
    supported_classes = np.where(support > 0)[0]
    balanced_accuracy = (
        float(recall[supported_classes].mean())
        if supported_classes.size
        else 0.0
    )
    return {
        "accuracy": float(np.mean(predictions == labels)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": balanced_accuracy,
        "per_class_precision": precision.tolist(),
        "per_class_recall": recall.tolist(),
        "per_class_f1": f1.tolist(),
        "class_support": support.tolist(),
        "confusion_matrix": confusion.tolist(),
    }


def _load_rows_for_training(
    rows: Sequence[Mapping[str, str]],
    video_root: Path,
    normalization: Mapping[str, Any],
    splits: Sequence[str] = ("train", "val"),
) -> dict[str, dict[str, Any]]:
    mean = np.asarray(normalization["mean"], dtype=np.float32)
    std = np.asarray(normalization["std"], dtype=np.float32)
    result: dict[str, dict[str, Any]] = {split: {} for split in splits}
    for split in splits:
        split_rows = [row for row in rows if row["split"] == split]
        result[split] = {
            "x": [],
            "valid_mask": [],
            "time_s": [],
            "labels": [],
            "sample_ids": [],
            "subject_ids": [],
        }
        for row in split_rows:
            arrays = _load_video_feature(
                _safe_feature_path(video_root, row["video_feature_path"]),
                row,
            )
            result[split]["x"].append((arrays["x"] - mean) / std)
            result[split]["valid_mask"].append(arrays["valid_mask"])
            result[split]["time_s"].append(arrays["time_s"])
            result[split]["labels"].append(int(row["label_id"]))
            result[split]["sample_ids"].append(row["sample_id"])
            result[split]["subject_ids"].append(row["subject_id"])
        result[split]["x"] = np.stack(result[split]["x"])
        result[split]["valid_mask"] = np.stack(result[split]["valid_mask"])
        result[split]["time_s"] = np.stack(result[split]["time_s"])
        result[split]["labels"] = np.asarray(result[split]["labels"], dtype=np.int64)
    return result


def _build_optimizer(model: Any, config: Mapping[str, Any]) -> Any:
    import torch

    training = config["training"]
    _require(training.get("optimizer") == "AdamW", "optimizer must be AdamW")
    _require(training.get("loss") == "CrossEntropyLoss", "loss must be CrossEntropyLoss")
    weight_decay = float(training.get("weight_decay", 1e-4))
    _require(
        math.isclose(weight_decay, 1e-4, rel_tol=0.0, abs_tol=1e-12),
        "weight_decay must be the R2 default 0.0001",
    )
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=weight_decay,
    )


def _checkpoint_payload(
    *,
    model: Any,
    optimizer: Any,
    config: Mapping[str, Any],
    normalization: Mapping[str, Any],
    seed: int,
    epoch: int,
    selection_value: float,
    raw_config_sha256: str,
    canonical_config_sha256: str,
    manifest_sha256: str,
) -> dict[str, Any]:
    import platform
    import torch

    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "seed": seed,
        "epoch": epoch,
        "selection_metric": "val_clip_macro_f1",
        "selection_value": selection_value,
        "validation_batch_size": int(
            config.get("training", {}).get("batch_size", 1)
        ),
        "class_names": list(CLASS_NAMES),
        "normalization": dict(normalization),
        "config": dict(config),
        "raw_config_sha256": raw_config_sha256,
        "canonical_config_sha256": canonical_config_sha256,
        "manifest_sha256": manifest_sha256,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "cudnn_version": torch.backends.cudnn.version(),
        "deterministic_algorithms": True,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def _atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    import torch

    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def _assert_finite_forward(loss: Any, logits: Any) -> None:
    import torch

    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError("TRAINING_NONFINITE_LOGITS")
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("TRAINING_NONFINITE_LOSS")


def _validate_finite_gradients(model: Any) -> dict[str, Any]:
    import torch

    nonfinite = []
    squared_sum = 0.0
    tensor_count = 0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        tensor_count += 1
        if not bool(torch.isfinite(gradient).all()):
            nonfinite.append(name)
            continue
        squared_sum += float(gradient.float().pow(2).sum().cpu())
    if nonfinite:
        raise RuntimeError(
            "TRAINING_NONFINITE_GRADIENTS: " + ",".join(nonfinite)
        )
    return {
        "gradient_tensor_count": tensor_count,
        "gradient_norm": math.sqrt(squared_sum),
    }


def _numeric_summary(values: Iterable[float]) -> dict[str, float] | None:
    array = np.asarray(list(values), dtype=np.float64)
    if not array.size:
        return None
    return {
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def _coverage_record(
    rows: Sequence[Mapping[str, str]],
    manifest_sha256: str,
    release_path: Path,
) -> dict[str, Any]:
    split_rows = {
        split: [row for row in rows if row["split"] == split]
        for split in ("train", "val")
    }
    class_counts = {
        split: {
            str(class_id): int(
                sum(int(row["label_id"]) == class_id for row in split_rows[split])
            )
            for class_id in CLASS_IDS
        }
        for split in ("train", "val")
    }
    subject_counts = {
        split: dict(
            sorted(Counter(row["subject_id"] for row in split_rows[split]).items())
        )
        for split in ("train", "val")
    }
    feature_paths = {row["video_feature_path"] for row in rows}
    _require(
        all(
            int(row["video_valid_tokens"]) > 0
            and bool(row["video_feature_sha256"].strip())
            for row in rows
        ),
        "coverage record encountered an unverified feature",
    )
    return {
        "status": "PASS",
        "manifest_sha256": manifest_sha256,
        "release_record_path": str(release_path),
        "release_record_sha256": sha256_file(release_path),
        "sample_counts": {
            split: len(split_rows[split])
            for split in ("train", "val")
        },
        "expected_sample_counts": dict(EXPECTED_COUNTS),
        "counts_match": {
            split: len(split_rows[split]) == EXPECTED_COUNTS[split]
            for split in ("train", "val")
        },
        "feature_file_count": len(feature_paths),
        "feature_hash_verified_count": len(rows),
        "invalid_pair_count": sum(
            row["feature_pair_valid"].lower() != "true" for row in rows
        ),
        "class_counts": class_counts,
        "subject_counts": subject_counts,
        "subject_count": {
            split: len(subject_counts[split])
            for split in ("train", "val")
        },
        "video_coverage_ratio": _numeric_summary(
            float(row["video_coverage_ratio"]) for row in rows
        ),
        "video_valid_tokens": _numeric_summary(
            float(row["video_valid_tokens"]) for row in rows
        ),
        "all_feature_paths_relative": all(
            not Path(row["video_feature_path"]).is_absolute()
            for row in rows
        ),
        "test_access": False,
    }


def _resolved_config_document(
    config: Mapping[str, Any],
    raw_config_sha256: str,
    canonical_config_sha256: str,
    manifest_sha256: str,
    code_binding: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "status": "RESOLVED",
        "config": dict(config),
        "raw_config_sha256": raw_config_sha256,
        "canonical_config_sha256": canonical_config_sha256,
        "frozen_manifest_sha256": manifest_sha256,
        "code_binding": dict(code_binding),
        "test_access": False,
    }


def _artifact_hashes(output_dir: Path, names: Sequence[str]) -> dict[str, str]:
    result = {}
    for name in names:
        path = output_dir / name
        _require(path.is_file(), f"required run artifact is missing: {path}")
        result[name] = sha256_file(path)
    return result


def _validate_prediction_file(
    path: Path,
    *,
    expected_rows: Mapping[str, Mapping[str, str]],
    expected_batch_size: int,
) -> list[dict[str, Any]]:
    records = _read_jsonl(path)
    _require(
        len(records) == len(expected_rows),
        f"{path.name} row count mismatch",
    )
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        sample_id = str(record.get("sample_id", ""))
        _require(sample_id in expected_rows, f"{path.name} has unexpected sample_id")
        _require(sample_id not in by_id, f"{path.name} has duplicate sample_id")
        expected = expected_rows[sample_id]
        _require(
            str(record.get("subject_id", "")) == expected["subject_id"],
            f"{path.name} subject mismatch: {sample_id}",
        )
        _require(
            int(record.get("label", -1)) == int(expected["label_id"]),
            f"{path.name} label mismatch: {sample_id}",
        )
        _require(
            int(record.get("batch_size", -1)) == expected_batch_size,
            f"{path.name} batch size mismatch: {sample_id}",
        )
        logits = np.asarray(record.get("logits"), dtype=np.float64)
        probabilities = np.asarray(
            record.get("probabilities"),
            dtype=np.float64,
        )
        _require(logits.shape == (6,), f"{path.name} logits shape mismatch")
        _require(
            probabilities.shape == (6,),
            f"{path.name} probabilities shape mismatch",
        )
        _require(
            np.isfinite(logits).all() and np.isfinite(probabilities).all(),
            f"{path.name} has non-finite values: {sample_id}",
        )
        _require(
            abs(float(probabilities.sum()) - 1.0) <= 1e-5,
            f"{path.name} probabilities do not sum to one: {sample_id}",
        )
        _require(
            int(record.get("prediction", -1)) == int(probabilities.argmax()),
            f"{path.name} prediction does not match probabilities: {sample_id}",
        )
        by_id[sample_id] = record
    _require(
        set(by_id) == set(expected_rows),
        f"{path.name} sample_id coverage mismatch",
    )
    return sorted(records, key=lambda record: record["sample_id"])


def _validate_seed_run_package(
    *,
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, str]],
    output_root: Path,
    seed: int,
    raw_config_sha256: str,
    manifest_sha256: str,
    code_binding: Mapping[str, str],
) -> dict[str, Any]:
    output_dir = output_root / f"seed_{seed}"
    required = (
        "metrics.json",
        "reload.json",
        "coverage_record.json",
        "run_manifest.json",
        "resolved_config.json",
        "best_val_predictions.jsonl",
        "predictions_val.jsonl",
        "normalization.json",
        "best.pt",
    )
    for name in required:
        _require((output_dir / name).is_file(), f"missing run artifact: {name}")

    metrics = json.loads(
        (output_dir / "metrics.json").read_text(encoding="utf-8")
    )
    reload_report = json.loads(
        (output_dir / "reload.json").read_text(encoding="utf-8")
    )
    coverage = json.loads(
        (output_dir / "coverage_record.json").read_text(encoding="utf-8")
    )
    run_manifest = json.loads(
        (output_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    validation_batch_size = int(config["training"]["batch_size"])
    rows_val = {
        row["sample_id"]: row for row in rows if row["split"] == "val"
    }
    expected_val_count = int(EXPECTED_COUNTS["val"])
    _require(
        len(rows_val) == expected_val_count,
        f"validation coverage is not {expected_val_count}",
    )

    best_records = _validate_prediction_file(
        output_dir / "best_val_predictions.jsonl",
        expected_rows=rows_val,
        expected_batch_size=validation_batch_size,
    )
    predictions = _validate_prediction_file(
        output_dir / "predictions_val.jsonl",
        expected_rows=rows_val,
        expected_batch_size=validation_batch_size,
    )
    best_by_id = {record["sample_id"]: record for record in best_records}
    prediction_by_id = {record["sample_id"]: record for record in predictions}
    numeric_comparisons = {
        "logits": {"all_close": True, "mismatched_elements": 0},
        "probabilities": {"all_close": True, "mismatched_elements": 0},
    }
    max_logit_difference = 0.0
    max_probability_difference = 0.0
    for sample_id in sorted(rows_val):
        best = best_by_id[sample_id]
        final = prediction_by_id[sample_id]
        _require(
            int(best["prediction"]) == int(final["prediction"]),
            f"prediction class mismatch: {sample_id}",
        )
        logit_comparison = _compare_numeric_values(
            best["logits"],
            final["logits"],
            absolute_tolerance=NUMERIC_TOLERANCES["logits"]["absolute"],
            relative_tolerance=NUMERIC_TOLERANCES["logits"]["relative"],
        )
        probability_comparison = _compare_numeric_values(
            best["probabilities"],
            final["probabilities"],
            absolute_tolerance=NUMERIC_TOLERANCES["probabilities"]["absolute"],
            relative_tolerance=NUMERIC_TOLERANCES["probabilities"]["relative"],
        )
        _require(
            logit_comparison["all_close"],
            f"logit reproduction mismatch: {sample_id}",
        )
        _require(
            probability_comparison["all_close"],
            f"probability reproduction mismatch: {sample_id}",
        )
        max_logit_difference = max(
            max_logit_difference,
            logit_comparison["max_abs_difference"],
        )
        max_probability_difference = max(
            max_probability_difference,
            probability_comparison["max_abs_difference"],
        )
        numeric_comparisons["logits"]["mismatched_elements"] += (
            logit_comparison["mismatched_elements"]
        )
        numeric_comparisons["probabilities"]["mismatched_elements"] += (
            probability_comparison["mismatched_elements"]
        )

    labels = np.asarray(
        [int(record["label"]) for record in predictions],
        dtype=np.int64,
    )
    predicted_classes = np.asarray(
        [int(record["prediction"]) for record in predictions],
        dtype=np.int64,
    )
    recomputed_metrics = _class_metrics(labels, predicted_classes)
    _require(metrics.get("status") == "SEED_READY_FOR_REVIEW", "bad metrics status")
    _require(int(metrics.get("seed", -1)) == seed, "metrics seed mismatch")
    _require(
        int(metrics.get("val_samples", -1)) == expected_val_count,
        "metrics val count mismatch",
    )
    _require(metrics.get("reload_status") == "PASS", "metrics reload status is not PASS")
    _require(
        str(metrics.get("raw_config_sha256", "")).lower()
        == raw_config_sha256.lower(),
        "metrics raw config hash mismatch",
    )
    _require(
        str(metrics.get("manifest_sha256", "")).lower()
        == manifest_sha256.lower(),
        "metrics manifest hash mismatch",
    )
    _require(
        abs(float(metrics["val_metrics"]["macro_f1"]) - recomputed_metrics["macro_f1"])
        <= NUMERIC_TOLERANCES["selection_value_absolute"],
        "metrics macro-F1 does not match predictions",
    )
    _require(reload_report.get("status") == "PASS", "reload report is not PASS")
    _require(
        int(reload_report.get("validation_samples", -1)) == expected_val_count,
        "reload report val count mismatch",
    )
    _require(
        int(reload_report.get("batch_size", -1)) == validation_batch_size,
        "reload batch size mismatch",
    )
    _require(
        run_manifest.get("status") == "SEED_READY_FOR_REVIEW",
        "run manifest status mismatch",
    )
    _require(run_manifest.get("test_access") is False, "run manifest test access is not false")
    _require(
        run_manifest.get("code_binding") == dict(code_binding),
        "run manifest code binding mismatch",
    )
    for name, expected_hash in run_manifest.get("artifact_hashes", {}).items():
        artifact = output_dir / name
        _require(artifact.is_file(), f"run manifest artifact missing: {name}")
        _require(
            sha256_file(artifact).lower() == str(expected_hash).lower(),
            f"run manifest artifact hash mismatch: {name}",
        )
    _require(
        str(metrics.get("run_manifest_sha256", "")).lower()
        == sha256_file(output_dir / "run_manifest.json").lower(),
        "metrics run manifest hash mismatch",
    )
    _require(coverage.get("status") == "PASS", "coverage record is not PASS")
    _require(
        int(coverage["sample_counts"]["val"]) == expected_val_count,
        "coverage record validation count mismatch",
    )
    report = {
        "status": "PASS",
        "seed": seed,
        "validation_sample_count": expected_val_count,
        "best_prediction_rows": len(best_records),
        "final_prediction_rows": len(predictions),
        "validation_batch_size": validation_batch_size,
        "ids_exact_set_equality": True,
        "classes_identical": True,
        "max_abs_logit_difference": max_logit_difference,
        "max_abs_probability_difference": max_probability_difference,
        "numeric_tolerances": dict(NUMERIC_TOLERANCES),
        "numeric_comparisons": numeric_comparisons,
        "metrics_recomputed_macro_f1": recomputed_metrics["macro_f1"],
        "run_manifest_artifact_hashes_verified": True,
        "test_access": False,
        "formal_result": False,
    }
    _write_json_atomic(output_dir / "run_package_validation.json", report)
    return report


def _runtime_metadata() -> dict[str, Any]:
    import platform
    import torch

    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
    }


def _model_parameter_count(model: Any) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _compare_numeric_values(
    expected: Any,
    actual: Any,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> dict[str, Any]:
    expected_array = np.asarray(expected, dtype=np.float64)
    actual_array = np.asarray(actual, dtype=np.float64)
    shape_matches = expected_array.shape == actual_array.shape
    finite = bool(
        np.isfinite(expected_array).all() and np.isfinite(actual_array).all()
    )
    if not shape_matches:
        return {
            "shape_matches": False,
            "expected_shape": list(expected_array.shape),
            "actual_shape": list(actual_array.shape),
            "finite": finite,
            "all_close": False,
            "mismatched_elements": None,
            "max_abs_difference": None,
            "max_relative_difference": None,
            "absolute_tolerance": absolute_tolerance,
            "relative_tolerance": relative_tolerance,
        }
    differences = np.abs(expected_array - actual_array)
    scale = np.maximum(np.abs(expected_array), 1e-12)
    relative_differences = differences / scale
    close = np.isclose(
        expected_array,
        actual_array,
        rtol=relative_tolerance,
        atol=absolute_tolerance,
        equal_nan=False,
    )
    return {
        "shape_matches": True,
        "expected_shape": list(expected_array.shape),
        "actual_shape": list(actual_array.shape),
        "finite": finite,
        "all_close": bool(finite and close.all()),
        "mismatched_elements": int((~close).sum()),
        "max_abs_difference": float(differences.max()) if differences.size else 0.0,
        "max_relative_difference": (
            float(relative_differences.max())
            if relative_differences.size
            else 0.0
        ),
        "absolute_tolerance": absolute_tolerance,
        "relative_tolerance": relative_tolerance,
    }


def _predict_validation_records(
    model: Any,
    payload: Mapping[str, Any],
    *,
    device: Any,
    batch_size: int,
    epoch: int,
) -> list[dict[str, Any]]:
    import torch

    _require(batch_size > 0, "validation batch size must be positive")
    records: list[dict[str, Any]] = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(payload["x"]), batch_size):
            stop = min(start + batch_size, len(payload["x"]))
            x = torch.from_numpy(payload["x"][start:stop]).to(device)
            valid_mask = torch.from_numpy(
                payload["valid_mask"][start:stop].astype(bool)
            ).to(device)
            logits = model(x, valid_mask)["logits"]
            _require(
                bool(torch.isfinite(logits).all()),
                "validation logits are non-finite",
            )
            probabilities = torch.softmax(logits, dim=-1)
            _require(
                bool(torch.isfinite(probabilities).all()),
                "validation probabilities are non-finite",
            )
            predictions = probabilities.argmax(dim=-1)
            for offset, sample_id in enumerate(payload["sample_ids"][start:stop]):
                records.append(
                    {
                        "epoch": epoch,
                        "sample_id": sample_id,
                        "subject_id": payload["subject_ids"][start:stop][offset],
                        "label": int(payload["labels"][start:stop][offset]),
                        "prediction": int(predictions[offset].cpu()),
                        "logits": logits[offset].cpu().tolist(),
                        "probabilities": probabilities[offset].cpu().tolist(),
                        "batch_size": batch_size,
                    }
                )
    return records


def _reproduce_best_predictions(
    *,
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, str]],
    output_dir: Path,
    checkpoint_path: Path,
    normalization_path: Path,
    best_predictions_path: Path,
    raw_config_sha256: str,
    canonical_config_sha256: str,
    manifest_sha256: str,
    seed: int,
    device: Any,
    batch_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        import torch
        from distraction_video.tools.train_distraction_video_baseline import BaselineGRU
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing; run reload verification in the project environment."
        ) from exc

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    _require(int(checkpoint.get("seed", -1)) == seed, "best checkpoint seed mismatch")
    _require(
        str(checkpoint.get("raw_config_sha256", "")).lower()
        == raw_config_sha256.lower(),
        "best checkpoint raw config hash mismatch",
    )
    _require(
        str(checkpoint.get("canonical_config_sha256", "")).lower()
        == canonical_config_sha256.lower(),
        "best checkpoint canonical config hash mismatch",
    )
    _require(
        str(checkpoint.get("manifest_sha256", "")).lower()
        == manifest_sha256.lower(),
        "best checkpoint manifest hash mismatch",
    )

    normalization = json.loads(normalization_path.read_text(encoding="utf-8"))
    checkpoint_normalization = checkpoint.get("normalization", {})
    normalization_consistent = json.dumps(
        normalization,
        sort_keys=True,
        separators=(",", ":"),
    ) == json.dumps(
        checkpoint_normalization,
        sort_keys=True,
        separators=(",", ":"),
    )
    _require(normalization_consistent, "checkpoint normalization differs from disk file")

    expected_records = _read_jsonl(best_predictions_path)
    expected_by_id: dict[str, dict[str, Any]] = {}
    duplicate_expected_ids = []
    for record in expected_records:
        sample_id = str(record.get("sample_id", ""))
        _require(bool(sample_id), "best prediction record has an empty sample_id")
        if sample_id in expected_by_id:
            duplicate_expected_ids.append(sample_id)
        expected_by_id[sample_id] = record
    _require(not duplicate_expected_ids, "duplicate best prediction sample_id")

    rows_val = [row for row in rows if row["split"] == "val"]
    expected_ids = {row["sample_id"] for row in rows_val}
    missing_ids = sorted(expected_ids - set(expected_by_id))
    extra_ids = sorted(set(expected_by_id) - expected_ids)
    _require(not missing_ids, "best predictions missing validation IDs")
    _require(not extra_ids, "best predictions contain non-validation IDs")

    video_root = Path(config["data"]["video_feature_root"])
    val_tensors = _load_rows_for_training(
        rows_val,
        video_root,
        normalization,
        splits=("val",),
    )["val"]
    model_config = config["model"]
    reloaded = BaselineGRU(
        input_dim=512,
        hidden_dim=int(model_config["hidden_dim"]),
        num_classes=6,
        dropout=float(model_config["dropout"]),
        bidirectional=bool(model_config["bidirectional"]),
        pooling=str(model_config["pooling"]),
    ).to(device)
    reloaded.load_state_dict(checkpoint["model_state_dict"])
    reloaded.eval()

    actual_records = _predict_validation_records(
        reloaded,
        val_tensors,
        device=device,
        batch_size=batch_size,
        epoch=int(checkpoint["epoch"]),
    )

    actual_by_id = {record["sample_id"]: record for record in actual_records}
    _require(
        len(actual_by_id) == len(actual_records),
        "duplicate sample_id in reloaded validation predictions",
    )
    id_mismatches = []
    field_mismatches = []
    max_logit_difference = 0.0
    max_probability_difference = 0.0
    max_logit_relative_difference = 0.0
    max_probability_relative_difference = 0.0
    logit_mismatched_elements = 0
    probability_mismatched_elements = 0
    prediction_agreement_count = 0
    expected_batch_sizes = {
        int(record.get("batch_size", -1)) for record in expected_records
    }
    batch_size_mismatch_ids = []
    for sample_id in sorted(expected_ids):
        expected = expected_by_id[sample_id]
        actual = actual_by_id.get(sample_id)
        if actual is None:
            id_mismatches.append(sample_id)
            continue
        checks = {
            "subject_id": actual["subject_id"] == expected.get("subject_id"),
            "label": int(actual["label"]) == int(expected.get("label", -1)),
            "prediction": int(actual["prediction"])
            == int(expected.get("prediction", -1)),
        }
        for field, matches in checks.items():
            if not matches:
                field_mismatches.append(
                    {
                        "sample_id": sample_id,
                        "field": field,
                        "expected": expected.get(field),
                        "actual": actual[field],
                    }
                )
        if int(expected.get("batch_size", -1)) != batch_size:
            batch_size_mismatch_ids.append(sample_id)
        logit_comparison = _compare_numeric_values(
            expected.get("logits"),
            actual["logits"],
            absolute_tolerance=NUMERIC_TOLERANCES["logits"]["absolute"],
            relative_tolerance=NUMERIC_TOLERANCES["logits"]["relative"],
        )
        probability_comparison = _compare_numeric_values(
            expected.get("probabilities"),
            actual["probabilities"],
            absolute_tolerance=NUMERIC_TOLERANCES["probabilities"]["absolute"],
            relative_tolerance=NUMERIC_TOLERANCES["probabilities"]["relative"],
        )
        if logit_comparison["max_abs_difference"] is not None:
            max_logit_difference = max(
                max_logit_difference,
                logit_comparison["max_abs_difference"],
            )
            max_logit_relative_difference = max(
                max_logit_relative_difference,
                logit_comparison["max_relative_difference"],
            )
            logit_mismatched_elements += logit_comparison[
                "mismatched_elements"
            ]
        if probability_comparison["max_abs_difference"] is not None:
            max_probability_difference = max(
                max_probability_difference,
                probability_comparison["max_abs_difference"],
            )
            max_probability_relative_difference = max(
                max_probability_relative_difference,
                probability_comparison["max_relative_difference"],
            )
            probability_mismatched_elements += probability_comparison[
                "mismatched_elements"
            ]
        if not logit_comparison["all_close"]:
            field_mismatches.append(
                {
                    "sample_id": sample_id,
                    "field": "logits",
                    **logit_comparison,
                }
            )
        if not probability_comparison["all_close"]:
            field_mismatches.append(
                {
                    "sample_id": sample_id,
                    "field": "probabilities",
                    **probability_comparison,
                }
            )
        if (
            int(expected.get("prediction", -1))
            == int(actual["prediction"])
        ):
            prediction_agreement_count += 1

    labels = np.asarray(
        [int(record["label"]) for record in actual_records],
        dtype=np.int64,
    )
    predictions = np.asarray(
        [int(record["prediction"]) for record in actual_records],
        dtype=np.int64,
    )
    recomputed_metrics = _class_metrics(labels, predictions)
    recorded_selection_value = float(checkpoint["selection_value"])
    recomputed_selection_value = float(recomputed_metrics["macro_f1"])
    selection_matches = (
        abs(recomputed_selection_value - recorded_selection_value)
        <= NUMERIC_TOLERANCES["selection_value_absolute"]
    )
    expected_epoch = int(checkpoint["epoch"])
    epoch_mismatch_ids = sorted(
        sample_id
        for sample_id, record in expected_by_id.items()
        if int(record.get("epoch", -1)) != expected_epoch
    )
    status = (
        "PASS"
        if (
            not id_mismatches
            and not field_mismatches
            and not batch_size_mismatch_ids
            and expected_batch_sizes == {batch_size}
            and prediction_agreement_count == len(expected_ids)
            and selection_matches
            and not epoch_mismatch_ids
        )
        else "FAIL"
    )
    report = {
        "status": status,
        "verification_method": (
            "fresh model + best.pt from disk + normalization.json from disk + "
            "sample_id-aligned best-epoch predictions"
        ),
        "batch_size": batch_size,
        "expected_prediction_batch_sizes": sorted(expected_batch_sizes),
        "reload_batch_size": batch_size,
        "batch_size_mismatch_ids": batch_size_mismatch_ids,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "normalization": normalization_path.name,
        "normalization_sha256": sha256_file(normalization_path),
        "normalization_consistent_with_checkpoint": normalization_consistent,
        "best_val_predictions": best_predictions_path.name,
        "best_val_predictions_sha256": sha256_file(best_predictions_path),
        "metadata": {
            "seed": checkpoint.get("seed"),
            "epoch": checkpoint.get("epoch"),
            "selection_metric": checkpoint.get("selection_metric"),
            "selection_value": checkpoint.get("selection_value"),
            "raw_config_sha256": checkpoint.get("raw_config_sha256"),
            "canonical_config_sha256": checkpoint.get("canonical_config_sha256"),
            "manifest_sha256": checkpoint.get("manifest_sha256"),
            "torch_version": checkpoint.get("torch_version"),
            "cuda_version": checkpoint.get("cuda_version"),
            "python_version": checkpoint.get("python_version"),
            "cudnn_version": checkpoint.get("cudnn_version"),
            "deterministic_algorithms": checkpoint.get("deterministic_algorithms"),
            "cudnn_deterministic": checkpoint.get("cudnn_deterministic"),
            "cudnn_benchmark": checkpoint.get("cudnn_benchmark"),
        },
        "validation_samples": len(rows_val),
        "expected_prediction_rows": len(expected_records),
        "reloaded_prediction_rows": len(actual_records),
        "missing_sample_ids": missing_ids,
        "extra_sample_ids": extra_ids,
        "id_mismatches": id_mismatches,
        "field_mismatches": field_mismatches,
        "epoch_mismatch_ids": epoch_mismatch_ids,
        "max_abs_logit_difference": max_logit_difference,
        "max_abs_probability_difference": max_probability_difference,
        "max_relative_logit_difference": max_logit_relative_difference,
        "max_relative_probability_difference": (
            max_probability_relative_difference
        ),
        "logit_mismatched_elements": logit_mismatched_elements,
        "probability_mismatched_elements": probability_mismatched_elements,
        "numeric_tolerances": dict(NUMERIC_TOLERANCES),
        "prediction_agreement_count": prediction_agreement_count,
        "prediction_agreement_rate": (
            prediction_agreement_count / len(expected_ids)
            if expected_ids
            else 0.0
        ),
        "selection_value_recorded": recorded_selection_value,
        "selection_value_recomputed": recomputed_selection_value,
        "selection_value_matches": selection_matches,
        "recomputed_val_metrics": recomputed_metrics,
        "test_access": False,
    }
    _write_json_atomic(output_dir / "reload.json", report)
    if status != "PASS":
        raise RuntimeError(
            "BEST_PREDICTION_RELOAD_MISMATCH: see reload.json"
        )
    return report, sorted(actual_records, key=lambda record: record["sample_id"])


def _select_stratified_rows(
    rows: Sequence[Mapping[str, str]],
    split: str,
    limit: int,
) -> list[Mapping[str, str]]:
    grouped: dict[int, list[Mapping[str, str]]] = {
        class_id: [] for class_id in CLASS_IDS
    }
    for row in sorted(
        (row for row in rows if row["split"] == split),
        key=lambda row: row["sample_id"],
    ):
        grouped[int(row["label_id"])].append(row)
    target = min(
        limit,
        sum(len(values) for values in grouped.values()),
    )
    selected = []
    while len(selected) < target:
        added = False
        for class_id in CLASS_IDS:
            if grouped[class_id]:
                selected.append(grouped[class_id].pop(0))
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
    return selected


def _validation_record_array(
    records: Sequence[Mapping[str, Any]],
    field: str,
) -> np.ndarray:
    return np.asarray([record[field] for record in records], dtype=np.float32)


def _batch_size_and_device_sensitivity(
    *,
    checkpoint_path: Path,
    payload: Mapping[str, Any],
    config: Mapping[str, Any],
    validation_batch_size: int,
) -> dict[str, Any]:
    import torch
    from distraction_video.tools.train_distraction_video_baseline import BaselineGRU

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    model_config = config["model"]
    alternate_batch_size = validation_batch_size * 2
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    results: dict[str, Any] = {
        "status": "PASS",
        "validation_batch_size": validation_batch_size,
        "alternate_batch_size": alternate_batch_size,
        "numeric_tolerances": dict(NUMERIC_TOLERANCES),
        "devices": {},
        "cross_device": {},
        "test_access": False,
        "formal_result": False,
    }
    records_by_device: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for device in devices:
        device_name = str(device)
        model = BaselineGRU(
            input_dim=512,
            hidden_dim=int(model_config["hidden_dim"]),
            num_classes=6,
            dropout=float(model_config["dropout"]),
            bidirectional=bool(model_config["bidirectional"]),
            pooling=str(model_config["pooling"]),
        ).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        records_by_device[device_name] = {}
        for batch_size in (validation_batch_size, alternate_batch_size):
            records_by_device[device_name][batch_size] = (
                _predict_validation_records(
                    model,
                    payload,
                    device=device,
                    batch_size=batch_size,
                    epoch=int(checkpoint["epoch"]),
                )
            )
        reference = records_by_device[device_name][validation_batch_size]
        alternate = records_by_device[device_name][alternate_batch_size]
        logit_comparison = _compare_numeric_values(
            _validation_record_array(reference, "logits"),
            _validation_record_array(alternate, "logits"),
            absolute_tolerance=NUMERIC_TOLERANCES["logits"]["absolute"],
            relative_tolerance=NUMERIC_TOLERANCES["logits"]["relative"],
        )
        probability_comparison = _compare_numeric_values(
            _validation_record_array(reference, "probabilities"),
            _validation_record_array(alternate, "probabilities"),
            absolute_tolerance=NUMERIC_TOLERANCES["probabilities"]["absolute"],
            relative_tolerance=NUMERIC_TOLERANCES["probabilities"]["relative"],
        )
        classes_identical = np.array_equal(
            np.asarray([record["prediction"] for record in reference]),
            np.asarray([record["prediction"] for record in alternate]),
        )
        device_passes = bool(
            logit_comparison["all_close"]
            and probability_comparison["all_close"]
            and classes_identical
        )
        results["devices"][device_name] = {
            "status": "PASS" if device_passes else "FAIL",
            "validation_rows": len(reference),
            "logits": logit_comparison,
            "probabilities": probability_comparison,
            "classes_identical": classes_identical,
        }
        if not device_passes:
            results["status"] = "FAIL"

    if "cuda" in records_by_device and "cpu" in records_by_device:
        cpu_records = records_by_device["cpu"][validation_batch_size]
        cuda_records = records_by_device["cuda"][validation_batch_size]
        logit_comparison = _compare_numeric_values(
            _validation_record_array(cpu_records, "logits"),
            _validation_record_array(cuda_records, "logits"),
            absolute_tolerance=NUMERIC_TOLERANCES["logits"]["absolute"],
            relative_tolerance=NUMERIC_TOLERANCES["logits"]["relative"],
        )
        probability_comparison = _compare_numeric_values(
            _validation_record_array(cpu_records, "probabilities"),
            _validation_record_array(cuda_records, "probabilities"),
            absolute_tolerance=NUMERIC_TOLERANCES["probabilities"]["absolute"],
            relative_tolerance=NUMERIC_TOLERANCES["probabilities"]["relative"],
        )
        classes_identical = np.array_equal(
            np.asarray([record["prediction"] for record in cpu_records]),
            np.asarray([record["prediction"] for record in cuda_records]),
        )
        cross_device_numeric_equivalence = bool(
            logit_comparison["all_close"]
            and probability_comparison["all_close"]
        )
        cross_device_passes = bool(
            logit_comparison["finite"]
            and probability_comparison["finite"]
            and classes_identical
        )
        results["cross_device"] = {
            "status": "PASS" if cross_device_passes else "FAIL",
            "comparison_role": (
                "informational; formal reload equivalence is same-device"
            ),
            "numeric_equivalence_under_recorded_tolerances": (
                cross_device_numeric_equivalence
            ),
            "cpu_batch_size": validation_batch_size,
            "cuda_batch_size": validation_batch_size,
            "logits": logit_comparison,
            "probabilities": probability_comparison,
            "classes_identical": classes_identical,
        }
        if not cross_device_passes:
            results["status"] = "FAIL"
    return results


def run_smoke_check(
    config_path: Path | str,
    output_dir: Path | str,
    *,
    seed: int = 11,
    max_train_samples: int = 32,
    max_val_samples: int = 36,
    device_preference: str = "cpu",
    evidence_kind: str = "small_batch_smoke",
) -> dict[str, Any]:
    """Run one real-feature optimization step and a disk-based reload check."""
    config, raw_sha, canonical_sha = load_config(config_path)
    report = run_preflight(config_path)
    _require(
        report.get("technical_status") == "PASS",
        "small-batch smoke check requires technical preflight PASS",
    )
    rows = _read_manifest_rows(
        Path(config["data"]["manifest_path"]),
        Path(config["data"]["release_record_path"]),
    )
    train_rows = _select_stratified_rows(rows, "train", max_train_samples)
    val_rows = _select_stratified_rows(rows, "val", max_val_samples)
    _require(len(train_rows) >= 2, "small-batch train selection is too small")
    _require(len(val_rows) >= 2, "small-batch validation selection is too small")
    selected_rows = train_rows + val_rows
    normalization = report["normalization"]
    tensors = _load_rows_for_training(
        selected_rows,
        Path(config["data"]["video_feature_root"]),
        normalization,
        splits=("train", "val"),
    )

    try:
        import torch
        from torch import nn
        from distraction_video.tools.train_distraction_video_baseline import (
            BaselineGRU,
            set_seed,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing; run the smoke check in the project environment."
        ) from exc

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if device_preference == "cuda_if_available" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif device_preference in {"cpu", "cuda_if_available"}:
        device = torch.device("cpu")
    else:
        raise ValueError(f"unsupported device preference: {device_preference}")
    validation_batch_size = int(config["training"]["batch_size"])
    model_config = config["model"]
    model = BaselineGRU(
        input_dim=512,
        hidden_dim=int(model_config["hidden_dim"]),
        num_classes=6,
        dropout=float(model_config["dropout"]),
        bidirectional=bool(model_config["bidirectional"]),
        pooling=str(model_config["pooling"]),
    ).to(device)
    optimizer = _build_optimizer(model, config)
    loss_fn = nn.CrossEntropyLoss()

    train_x = torch.from_numpy(tensors["train"]["x"]).to(device)
    train_mask = torch.from_numpy(
        tensors["train"]["valid_mask"].astype(bool)
    ).to(device)
    train_labels = torch.from_numpy(
        tensors["train"]["labels"].astype(np.int64)
    ).to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_logits = model(train_x, train_mask)["logits"]
    loss = loss_fn(train_logits, train_labels)
    _assert_finite_forward(loss, train_logits)
    loss.backward()
    gradient_info = _validate_finite_gradients(model)
    optimizer.step()
    _require(
        all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()),
        "small-batch parameters are non-finite after optimizer step",
    )

    best_records = _predict_validation_records(
        model,
        tensors["val"],
        device=device,
        batch_size=validation_batch_size,
        epoch=1,
    )
    val_labels_array = np.asarray(
        [int(record["label"]) for record in best_records],
        dtype=np.int64,
    )
    val_predictions = np.asarray(
        [int(record["prediction"]) for record in best_records],
        dtype=np.int64,
    )
    val_metrics = _class_metrics(
        val_labels_array,
        val_predictions,
    )

    normalization_path = output_path / "normalization.json"
    checkpoint_path = output_path / "best.pt"
    best_predictions_path = output_path / "best_val_predictions.jsonl"
    _write_json_atomic(normalization_path, normalization)
    _atomic_torch_save(
        _checkpoint_payload(
            model=model,
            optimizer=optimizer,
            config=config,
            normalization=normalization,
            seed=seed,
            epoch=1,
            selection_value=float(val_metrics["macro_f1"]),
            raw_config_sha256=raw_sha,
            canonical_config_sha256=canonical_sha,
            manifest_sha256=report["manifest_sha256"],
        ),
        checkpoint_path,
    )
    _write_jsonl_atomic(
        best_predictions_path,
        sorted(best_records, key=lambda record: record["sample_id"]),
    )
    reload_report, reloaded_records = _reproduce_best_predictions(
        config=config,
        rows=selected_rows,
        output_dir=output_path,
        checkpoint_path=checkpoint_path,
        normalization_path=normalization_path,
        best_predictions_path=best_predictions_path,
        raw_config_sha256=raw_sha,
        canonical_config_sha256=canonical_sha,
        manifest_sha256=report["manifest_sha256"],
        seed=seed,
        device=device,
        batch_size=validation_batch_size,
    )
    _write_jsonl_atomic(output_path / "predictions_val.jsonl", reloaded_records)
    full_validation = (
        max_val_samples >= EXPECTED_COUNTS["val"]
        and len(val_rows) == EXPECTED_COUNTS["val"]
    )
    batch_sensitivity = None
    if full_validation:
        batch_sensitivity = _batch_size_and_device_sensitivity(
            checkpoint_path=checkpoint_path,
            payload=tensors["val"],
            config=config,
            validation_batch_size=validation_batch_size,
        )
        _require(
            batch_sensitivity["status"] == "PASS",
            "validation batch-size or device sensitivity check failed",
        )
    evidence = {
        "status": "PASS",
        "evidence_kind": evidence_kind,
        "formal_training": False,
        "formal_result": False,
        "test_access": False,
        "seed": seed,
        "device": str(device),
        "validation_batch_size": validation_batch_size,
        "numeric_tolerances": dict(NUMERIC_TOLERANCES),
        "train_sample_count": len(train_rows),
        "val_sample_count": len(val_rows),
        "full_validation_covered": full_validation,
        "train_sample_ids": [row["sample_id"] for row in train_rows],
        "val_sample_ids": [row["sample_id"] for row in val_rows],
        "train_class_counts": dict(
            sorted(Counter(int(row["label_id"]) for row in train_rows).items())
        ),
        "val_class_counts": dict(
            sorted(Counter(int(row["label_id"]) for row in val_rows).items())
        ),
        "feature_shape": [10, 512],
        "feature_dtype": "float32",
        "one_optimizer_step": True,
        "finite_loss": True,
        "finite_logits": True,
        "finite_gradients": True,
        "finite_parameters_after_step": True,
        "train_loss": float(loss.detach().cpu()),
        "gradient_evidence": gradient_info,
        "val_metrics": val_metrics,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "normalization_sha256": sha256_file(normalization_path),
        "best_val_predictions_sha256": sha256_file(best_predictions_path),
        "reload_status": reload_report["status"],
        "reload_sample_count": reload_report["validation_samples"],
        "max_abs_logit_difference": reload_report[
            "max_abs_logit_difference"
        ],
        "max_abs_probability_difference": reload_report[
            "max_abs_probability_difference"
        ],
        "prediction_agreement_rate": reload_report[
            "prediction_agreement_rate"
        ],
        "batch_size_mismatch_ids": reload_report[
            "batch_size_mismatch_ids"
        ],
        "logit_mismatched_elements": reload_report[
            "logit_mismatched_elements"
        ],
        "probability_mismatched_elements": reload_report[
            "probability_mismatched_elements"
        ],
        "code_binding": report["code_binding"],
        "raw_config_sha256": raw_sha,
        "canonical_config_sha256": canonical_sha,
        "manifest_sha256": report["manifest_sha256"],
        "batch_size_sensitivity": batch_sensitivity,
    }
    _write_json_atomic(output_path / "small_batch_evidence.json", evidence)
    return evidence


def run_full_reload_check(
    config_path: Path | str,
    output_dir: Path | str,
    *,
    seed: int = 11,
    max_train_samples: int = 32,
) -> dict[str, Any]:
    return run_smoke_check(
        config_path,
        output_dir,
        seed=seed,
        max_train_samples=max_train_samples,
        max_val_samples=EXPECTED_COUNTS["val"],
        device_preference="cuda_if_available",
        evidence_kind="full_145_multi_batch_reload",
    )


def _require_training_gate(config_path: Path | str) -> dict[str, Any]:
    report = run_preflight(config_path)
    if report["status"] != "READY":
        reasons = report.get("blocking_reasons") or ["training gate is not ready"]
        raise RuntimeError("TRAINING_BLOCKED: " + "; ".join(reasons))
    return report


def train_seed(config_path: Path | str, seed: int) -> dict[str, Any]:
    report = _require_training_gate(config_path)
    config, raw_sha, canonical_sha = load_config(config_path)
    _require(seed in config["training"]["seeds"], f"seed {seed} is not in config training.seeds")
    if seed != 11:
        reasons, _ = _check_seed11_gate(
            config,
            raw_sha,
            report["manifest_sha256"],
            report["code_binding"],
        )
        if reasons:
            raise RuntimeError("SEED11_GATE_BLOCKED: " + "; ".join(reasons))
    data = config["data"]
    manifest_path = Path(data["manifest_path"])
    manifest_sha = sha256_file(manifest_path)
    rows = _read_manifest_rows(manifest_path, Path(data["release_record_path"]))
    coverage_record = _coverage_record(
        rows,
        manifest_sha,
        Path(data["release_record_path"]),
    )
    normalization = report["normalization"]
    tensors = _load_rows_for_training(rows, Path(data["video_feature_root"]), normalization)

    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
        from distraction_video.tools.train_distraction_video_baseline import BaselineGRU, set_seed
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing; run this entry in the project environment."
        ) from exc

    output_dir = Path(config["output_root"]) / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_config = _resolved_config_document(
        config,
        raw_sha,
        canonical_sha,
        manifest_sha,
        report["code_binding"],
    )
    _write_json_atomic(output_dir / "resolved_config.json", resolved_config)
    _write_json_atomic(output_dir / "coverage_record.json", coverage_record)
    log_path = output_dir / "train.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()],
    )
    logger = logging.getLogger("r2_video_baseline")
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    class ArrayDataset(Dataset):
        def __init__(self, split: str):
            payload = tensors[split]
            self.x = torch.from_numpy(payload["x"].astype(np.float32))
            self.valid_mask = torch.from_numpy(payload["valid_mask"].astype(bool))
            self.time_s = torch.from_numpy(payload["time_s"].astype(np.float64))
            self.labels = torch.from_numpy(payload["labels"].astype(np.int64))
            self.sample_ids = payload["sample_ids"]
            self.subject_ids = payload["subject_ids"]

        def __len__(self) -> int:
            return int(self.labels.shape[0])

        def __getitem__(self, index: int) -> dict[str, Any]:
            return {
                "x": self.x[index],
                "valid_mask": self.valid_mask[index],
                "time_s": self.time_s[index],
                "label": self.labels[index],
                "sample_id": self.sample_ids[index],
                "subject_id": self.subject_ids[index],
            }

    train_dataset = ArrayDataset("train")
    val_dataset = ArrayDataset("val")
    model_config = config["model"]
    model = BaselineGRU(
        input_dim=512,
        hidden_dim=int(model_config["hidden_dim"]),
        num_classes=6,
        dropout=float(model_config["dropout"]),
        bidirectional=bool(model_config["bidirectional"]),
        pooling=str(model_config["pooling"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_batch_size = int(config["training"]["batch_size"])
    optimizer = _build_optimizer(model, config)
    loss_fn = nn.CrossEntropyLoss()

    best_f1 = -math.inf
    best_epoch = -1
    patience = 0
    checkpoint_path = output_dir / "best.pt"
    steps_path = output_dir / "training_steps.jsonl"
    steps_path.write_text("", encoding="utf-8")
    diagnostics = {
        "status": "PASS",
        "batches_checked": 0,
        "finite_loss_checks": 0,
        "finite_logits_checks": 0,
        "finite_gradient_checks": 0,
        "max_gradient_norm": 0.0,
        "failure": None,
    }
    for epoch in range(1, int(config["training"]["max_epochs"]) + 1):
        model.train()
        running_loss = 0.0
        total = 0
        for batch_index, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["x"].to(device), batch["valid_mask"].to(device))["logits"]
            loss = loss_fn(logits, batch["label"].to(device))
            _assert_finite_forward(loss, logits)
            diagnostics["finite_loss_checks"] += 1
            diagnostics["finite_logits_checks"] += 1
            loss.backward()
            gradient_info = _validate_finite_gradients(model)
            diagnostics["finite_gradient_checks"] += 1
            diagnostics["batches_checked"] += 1
            diagnostics["max_gradient_norm"] = max(
                diagnostics["max_gradient_norm"],
                float(gradient_info["gradient_norm"]),
            )
            with steps_path.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "batch": batch_index,
                            "loss": float(loss.detach().cpu()),
                            "loss_finite": True,
                            "logits_finite": True,
                            "gradients_finite": True,
                            **gradient_info,
                        }
                    )
                    + "\n"
                )
            optimizer.step()
            running_loss += float(loss.item()) * len(batch["label"])
            total += len(batch["label"])
        if not all(
            bool(torch.isfinite(parameter).all())
            for parameter in model.parameters()
        ):
            raise RuntimeError(f"TRAINING_NONFINITE_PARAMETERS: seed={seed} epoch={epoch}")

        val_records = _predict_validation_records(
            model,
            tensors["val"],
            device=device,
            batch_size=validation_batch_size,
            epoch=epoch,
        )
        val_labels = np.asarray(
            [int(record["label"]) for record in val_records],
            dtype=np.int64,
        )
        val_predictions = np.asarray(
            [int(record["prediction"]) for record in val_records],
            dtype=np.int64,
        )
        val_metrics = _class_metrics(val_labels, val_predictions)
        train_loss = running_loss / max(total, 1)
        logger.info(
            "seed=%d epoch=%d train_loss=%.6f val_clip_macro_f1=%.6f",
            seed,
            epoch,
            train_loss,
            val_metrics["macro_f1"],
        )
        if val_metrics["macro_f1"] > best_f1 + 1e-8:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            patience = 0
            _atomic_torch_save(
                _checkpoint_payload(
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    normalization=normalization,
                    seed=seed,
                    epoch=epoch,
                    selection_value=best_f1,
                    raw_config_sha256=raw_sha,
                    canonical_config_sha256=canonical_sha,
                    manifest_sha256=manifest_sha,
                ),
                checkpoint_path,
            )
            _write_jsonl_atomic(
                output_dir / "best_val_predictions.jsonl",
                sorted(val_records, key=lambda item: item["sample_id"]),
            )
        else:
            patience += 1
            if patience >= int(config["training"]["early_stopping_patience"]):
                break
    (output_dir / "training_diagnostics.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    normalization_path = output_dir / "normalization.json"
    _write_json_atomic(normalization_path, normalization)
    normalization_sha = sha256_file(normalization_path)
    checkpoint_sha = sha256_file(checkpoint_path)
    reload_report, predictions = _reproduce_best_predictions(
        config=config,
        rows=rows,
        output_dir=output_dir,
        checkpoint_path=checkpoint_path,
        normalization_path=normalization_path,
        best_predictions_path=output_dir / "best_val_predictions.jsonl",
        raw_config_sha256=raw_sha,
        canonical_config_sha256=canonical_sha,
        manifest_sha256=manifest_sha,
        seed=seed,
        device=device,
        batch_size=validation_batch_size,
    )
    final_val_metrics = reload_report["recomputed_val_metrics"]
    labels = np.asarray(
        [int(record["label"]) for record in predictions],
        dtype=np.int64,
    )
    _write_jsonl_atomic(output_dir / "predictions_val.jsonl", predictions)

    per_subject: dict[str, Any] = {}
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in predictions:
        by_subject[record["subject_id"]].append(record)
    for subject_id, records in sorted(by_subject.items(), key=lambda item: int(item[0][1:])):
        subject_labels = np.asarray([item["label"] for item in records], dtype=np.int64)
        subject_predictions = np.asarray([item["prediction"] for item in records], dtype=np.int64)
        per_subject[subject_id] = {
            "sample_count": len(records),
            **_class_metrics(subject_labels, subject_predictions),
        }

    class_counts = Counter(int(row["label_id"]) for row in rows if row["split"] == "train")
    majority_class = max(CLASS_IDS, key=lambda class_id: class_counts[class_id])
    majority_predictions = np.full_like(labels, majority_class)
    majority_baseline = {
        "majority_class_id": majority_class,
        "majority_class_name": CLASS_NAMES[majority_class],
        "train_class_counts": {str(key): class_counts[key] for key in sorted(class_counts)},
        "val_metrics": _class_metrics(labels, majority_predictions),
    }
    (output_dir / "per_subject_metrics.json").write_text(
        json.dumps(per_subject, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "majority_baseline.json").write_text(
        json.dumps(majority_baseline, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    artifact_names = (
        "resolved_config.json",
        "coverage_record.json",
        "best.pt",
        "normalization.json",
        "best_val_predictions.jsonl",
        "predictions_val.jsonl",
        "reload.json",
        "per_subject_metrics.json",
        "majority_baseline.json",
        "training_steps.jsonl",
        "training_diagnostics.json",
    )
    artifact_hashes = _artifact_hashes(output_dir, artifact_names)
    run_manifest = {
        "status": "SEED_READY_FOR_REVIEW",
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": f"dcpt_video_6c_v1_seed_{seed}",
        "seed": seed,
        "code_binding": dict(report["code_binding"]),
        "data": {
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha,
            "release_record_path": str(data["release_record_path"]),
            "release_record_sha256": sha256_file(
                Path(data["release_record_path"])
            ),
            "video_feature_root": str(data["video_feature_root"]),
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "test_access": False,
        },
        "config": {
            "raw_sha256": raw_sha,
            "canonical_sha256": canonical_sha,
            "resolved_config": "resolved_config.json",
            "coverage_record": "coverage_record.json",
        },
        "model": {
            **dict(config["model"]),
            "parameter_count": _model_parameter_count(model),
        },
        "training": dict(config["training"]),
        "normalization": {
            "fit_split": "train",
            "valid_position_count": int(
                normalization["valid_position_count"]
            ),
            "path": "normalization.json",
            "sha256": normalization_sha,
        },
        "best_checkpoint": {
            "path": "best.pt",
            "sha256": checkpoint_sha,
            "epoch": reload_report["metadata"]["epoch"],
            "selection_metric": reload_report["metadata"]["selection_metric"],
            "selection_value": reload_report["metadata"]["selection_value"],
        },
        "reload": {
            "path": "reload.json",
            "status": reload_report["status"],
            "batch_size": reload_report["batch_size"],
            "numeric_tolerances": reload_report["numeric_tolerances"],
            "prediction_agreement_rate": reload_report[
                "prediction_agreement_rate"
            ],
            "selection_value_matches": reload_report[
                "selection_value_matches"
            ],
        },
        "environment": _runtime_metadata(),
        "determinism": {
            "deterministic_algorithms": True,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
        },
        "artifact_hashes": artifact_hashes,
        "test_access": False,
        "formal_result": False,
    }
    run_manifest_path = output_dir / "run_manifest.json"
    _write_json_atomic(run_manifest_path, run_manifest)
    run_manifest_sha = sha256_file(run_manifest_path)
    metrics = {
        "status": "SEED_READY_FOR_REVIEW",
        "seed": seed,
        "selection_metric": "val_clip_macro_f1",
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "val_metrics": final_val_metrics,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "class_names": list(CLASS_NAMES),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "normalization": str(output_dir / "normalization.json"),
        "normalization_sha256": normalization_sha,
        "resolved_config": str(output_dir / "resolved_config.json"),
        "resolved_config_sha256": artifact_hashes["resolved_config.json"],
        "coverage_record": str(output_dir / "coverage_record.json"),
        "coverage_record_sha256": artifact_hashes["coverage_record.json"],
        "best_val_predictions": str(
            output_dir / "best_val_predictions.jsonl"
        ),
        "best_val_predictions_sha256": artifact_hashes[
            "best_val_predictions.jsonl"
        ],
        "predictions": str(output_dir / "predictions_val.jsonl"),
        "log": str(log_path),
        "reload": str(output_dir / "reload.json"),
        "reload_sha256": artifact_hashes["reload.json"],
        "run_manifest": str(run_manifest_path),
        "run_manifest_sha256": run_manifest_sha,
        "raw_config_sha256": raw_sha,
        "canonical_config_sha256": canonical_sha,
        "manifest_sha256": manifest_sha,
        "reload_status": reload_report["status"],
        "validation_batch_size": validation_batch_size,
        "numeric_tolerances": reload_report["numeric_tolerances"],
        "prediction_agreement_rate": reload_report["prediction_agreement_rate"],
        "selection_value_matches": reload_report["selection_value_matches"],
        "test_access": False,
        "formal_result": False,
        "requires_reviewer_signature": "SEED11_PASS",
        "artifact_hashes": artifact_hashes,
    }
    _write_json_atomic(output_dir / "metrics.json", metrics)
    _validate_seed_run_package(
        config=config,
        rows=rows,
        output_root=Path(config["output_root"]),
        seed=seed,
        raw_config_sha256=raw_sha,
        manifest_sha256=manifest_sha,
        code_binding=report["code_binding"],
    )
    return metrics


def summarize(config_path: Path | str, seeds: Sequence[int]) -> dict[str, Any]:
    config, raw_config_sha, canonical_config_sha = load_config(config_path)
    output_root = Path(config["output_root"])
    data = config["data"]
    manifest_path = Path(data["manifest_path"])
    manifest_sha = sha256_file(manifest_path)
    manifest_rows = _read_manifest_rows(
        manifest_path,
        Path(data["release_record_path"]),
    )
    code_binding = _code_binding(config, manifest_sha)
    rows = []
    per_class_precision = []
    per_class_recall = []
    per_class_f1 = []
    confusion_matrices = {}
    majority_metrics = []
    package_validations = {}
    per_subject_values: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seed in seeds:
        package_validations[str(seed)] = _validate_seed_run_package(
            config=config,
            rows=manifest_rows,
            output_root=output_root,
            seed=seed,
            raw_config_sha256=raw_config_sha,
            manifest_sha256=manifest_sha,
            code_binding=code_binding,
        )
        metrics_path = output_root / f"seed_{seed}" / "metrics.json"
        _require(metrics_path.exists(), f"missing metrics for seed {seed}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "seed": seed,
                "best_epoch": metrics["best_epoch"],
                "best_val_macro_f1": metrics["best_val_macro_f1"],
                "val_macro_f1": metrics["val_metrics"]["macro_f1"],
                "val_accuracy": metrics["val_metrics"]["accuracy"],
                "val_balanced_accuracy": metrics["val_metrics"][
                    "balanced_accuracy"
                ],
            }
        )
        per_class_precision.append(
            metrics["val_metrics"]["per_class_precision"]
        )
        per_class_recall.append(metrics["val_metrics"]["per_class_recall"])
        per_class_f1.append(metrics["val_metrics"]["per_class_f1"])
        confusion_matrices[str(seed)] = metrics["val_metrics"][
            "confusion_matrix"
        ]
        subject_path = output_root / f"seed_{seed}" / "per_subject_metrics.json"
        _require(subject_path.exists(), f"missing per-subject metrics for seed {seed}")
        subject_metrics = json.loads(subject_path.read_text(encoding="utf-8"))
        for subject_id, subject_value in subject_metrics.items():
            per_subject_values[subject_id].append(subject_value)
        majority_path = output_root / f"seed_{seed}" / "majority_baseline.json"
        _require(majority_path.exists(), f"missing majority baseline for seed {seed}")
        majority = json.loads(majority_path.read_text(encoding="utf-8"))
        majority_metrics.append(majority["val_metrics"])
    value = np.asarray([row["val_macro_f1"] for row in rows], dtype=np.float64)
    accuracy_values = np.asarray(
        [row["val_accuracy"] for row in rows],
        dtype=np.float64,
    )
    balanced_values = np.asarray(
        [row["val_balanced_accuracy"] for row in rows],
        dtype=np.float64,
    )
    precision_values = np.asarray(per_class_precision, dtype=np.float64)
    recall_values = np.asarray(per_class_recall, dtype=np.float64)
    class_values = np.asarray(per_class_f1, dtype=np.float64)
    confusion_values = np.asarray(
        [confusion_matrices[str(seed)] for seed in seeds],
        dtype=np.float64,
    )
    majority_accuracy_values = np.asarray(
        [item["accuracy"] for item in majority_metrics],
        dtype=np.float64,
    )
    majority_f1_values = np.asarray(
        [item["macro_f1"] for item in majority_metrics],
        dtype=np.float64,
    )
    majority_balanced_values = np.asarray(
        [item["balanced_accuracy"] for item in majority_metrics],
        dtype=np.float64,
    )
    subject_summary = {}
    for subject_id, values in sorted(per_subject_values.items(), key=lambda item: int(item[0][1:])):
        subject_macro = np.asarray([item["macro_f1"] for item in values], dtype=np.float64)
        subject_accuracy = np.asarray(
            [item["accuracy"] for item in values],
            dtype=np.float64,
        )
        subject_balanced = np.asarray(
            [item["balanced_accuracy"] for item in values],
            dtype=np.float64,
        )
        subject_summary[subject_id] = {
            "sample_count": values[0]["sample_count"],
            "macro_f1_mean": float(subject_macro.mean()),
            "macro_f1_std": float(subject_macro.std(ddof=1)) if len(values) > 1 else 0.0,
            "accuracy_mean": float(subject_accuracy.mean()),
            "accuracy_std": (
                float(subject_accuracy.std(ddof=1))
                if len(values) > 1
                else 0.0
            ),
            "balanced_accuracy_mean": float(subject_balanced.mean()),
            "balanced_accuracy_std": (
                float(subject_balanced.std(ddof=1))
                if len(values) > 1
                else 0.0
            ),
        }
    summary = {
        "status": "PASS",
        "seeds": list(seeds),
        "results": rows,
        "val_macro_f1_mean": float(value.mean()),
        "val_macro_f1_std": float(value.std(ddof=1)) if len(value) > 1 else 0.0,
        "val_accuracy_mean": float(accuracy_values.mean()),
        "val_accuracy_std": (
            float(accuracy_values.std(ddof=1))
            if len(accuracy_values) > 1
            else 0.0
        ),
        "val_balanced_accuracy_mean": float(balanced_values.mean()),
        "val_balanced_accuracy_std": (
            float(balanced_values.std(ddof=1))
            if len(balanced_values) > 1
            else 0.0
        ),
        "per_class": {
            "class_names": list(CLASS_NAMES),
            "precision_mean": precision_values.mean(axis=0).tolist(),
            "precision_std": precision_values.std(axis=0, ddof=1).tolist()
            if len(precision_values) > 1
            else [0.0] * 6,
            "recall_mean": recall_values.mean(axis=0).tolist(),
            "recall_std": recall_values.std(axis=0, ddof=1).tolist()
            if len(recall_values) > 1
            else [0.0] * 6,
            "f1_mean": class_values.mean(axis=0).tolist(),
            "f1_std": class_values.std(axis=0, ddof=1).tolist()
            if len(class_values) > 1
            else [0.0] * 6,
        },
        "confusion_matrix_by_seed": confusion_matrices,
        "confusion_matrix_mean": confusion_values.mean(axis=0).tolist(),
        "train_only_majority_baseline": {
            "per_seed": majority_metrics,
            "accuracy_mean": float(majority_accuracy_values.mean()),
            "accuracy_std": (
                float(majority_accuracy_values.std(ddof=1))
                if len(majority_accuracy_values) > 1
                else 0.0
            ),
            "macro_f1_mean": float(majority_f1_values.mean()),
            "macro_f1_std": (
                float(majority_f1_values.std(ddof=1))
                if len(majority_f1_values) > 1
                else 0.0
            ),
            "balanced_accuracy_mean": float(majority_balanced_values.mean()),
            "balanced_accuracy_std": (
                float(majority_balanced_values.std(ddof=1))
                if len(majority_balanced_values) > 1
                else 0.0
            ),
        },
        "per_subject": subject_summary,
        "run_package_validations": package_validations,
        "raw_config_sha256": raw_config_sha,
        "canonical_config_sha256": canonical_config_sha,
        "manifest_sha256": manifest_sha,
        "code_binding": code_binding,
        "test_access": False,
        "formal_result": False,
    }
    _write_json_atomic(output_root / "summary_val.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "preflight",
            "smoke",
            "full-reload-check",
            "train",
            "summarize",
        ),
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--max-train-samples", type=int, default=32)
    parser.add_argument("--max-val-samples", type=int, default=36)
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            result = run_preflight(args.config)
        elif args.command == "smoke":
            if not args.output_dir:
                raise ValueError("--output-dir is required for smoke")
            result = run_smoke_check(
                args.config,
                args.output_dir,
                seed=args.seed,
                max_train_samples=args.max_train_samples,
                max_val_samples=args.max_val_samples,
            )
        elif args.command == "full-reload-check":
            if not args.output_dir:
                raise ValueError("--output-dir is required for full-reload-check")
            result = run_full_reload_check(
                args.config,
                args.output_dir,
                seed=args.seed,
                max_train_samples=args.max_train_samples,
            )
        elif args.command == "train":
            result = train_seed(args.config, args.seed)
        else:
            result = summarize(args.config, args.seeds or [11, 22, 33])
    except Exception as exc:
        print(json.dumps({"status": "BLOCKED", "error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return (
        0
        if result.get("status")
        in {"READY", "PASS", "SEED_READY_FOR_REVIEW"}
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
