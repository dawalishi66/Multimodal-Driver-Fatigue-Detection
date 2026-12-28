"""Formal DCPT R2 audio-only training entrypoint.

The entrypoint opens only the frozen train/validation split, requires a
project-owner R2_CONFIG_CONFIRMED record bound to the exact code/config/release,
runs seed 11 as a separate gate, and permits seed 22/33 only after an independent
SEED11_PASS record and the original seed-11 run package have both been checked.
The test split is never accepted by this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from driver_state.data import (  # noqa: E402
    DistractionAudioDataset,
    collate_distraction_audio_batch,
    fit_audio_normalizer,
    make_audio_model_inputs,
)
from driver_state.data.normalization import MaskedStandardizer  # noqa: E402
from driver_state.models.unimodal.audio_gru import AudioGRUBaseline  # noqa: E402

EXPECTED_SEEDS = [11, 22, 33]
LATER_SEEDS = [22, 33]
NUM_CLASSES = 6
CLASS_NAMES = ("No task", "Playing game", "Messaging", "Phone call", "Reading", "Eating")
SELECTION_METRIC = "val_clip_macro_f1_fixed_six_classes"
SUPPORTED_CONFIG_IDS = {"dcpt_audio_gru_r2_v2"}
REQUIRED_CODE_BINDING_PATHS = {
    "src/driver_state/data/distraction_audio.py",
    "src/driver_state/models/unimodal/audio_gru.py",
    "tools/baselines/distraction_audio/prepare.py",
    "tools/baselines/distraction_audio/train.py",
    "tests/test_audio_gru_r2.py",
}
ARTIFACT_HASH_EXCLUSIONS = {
    "artifact_hashes.json",
    "SHA256SUMS.txt",
    "seed_record.json",
}
PREDICTION_FIELDS = (
    "sample_id",
    "subject_id",
    "label_id",
    "label_class",
    "prediction",
    "prediction_class",
    "logit_0",
    "logit_1",
    "logit_2",
    "logit_3",
    "logit_4",
    "logit_5",
    "probability_0",
    "probability_1",
    "probability_2",
    "probability_3",
    "probability_4",
    "probability_5",
)


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path | str) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _atomic_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def _git_value(*args: str, cwd: Path = REPO_ROOT) -> str:
    completed = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def current_code_commit() -> str:
    commit = _git_value("rev-parse", "HEAD")
    if not commit:
        raise ValueError("could not resolve current git commit")
    return commit


def current_git_status() -> str:
    return _git_value("status", "--porcelain")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _require_bool(record: Mapping[str, Any], key: str, expected: bool) -> None:
    if record.get(key) is not expected:
        raise ValueError(f"{key} must be {str(expected).lower()}")


def validate_code_bindings(config: Mapping[str, Any]) -> dict[str, Any]:
    binding = config.get("code_binding", {})
    entries = binding.get("entrypoint_sha256")
    if not isinstance(entries, Mapping) or not entries:
        raise ValueError("config must bind the training source files by SHA-256")
    missing_bindings = REQUIRED_CODE_BINDING_PATHS - set(map(str, entries))
    if missing_bindings:
        raise ValueError(f"config is missing required code bindings: {sorted(missing_bindings)}")
    if set(map(str, entries)) != REQUIRED_CODE_BINDING_PATHS:
        raise ValueError("config code bindings must contain exactly the required source files")
    repo_root = REPO_ROOT.resolve()
    checks: dict[str, dict[str, Any]] = {}
    for relative, expected in entries.items():
        relative_text = str(relative).replace("\\", "/")
        candidate = (repo_root / relative_text).resolve()
        try:
            candidate.relative_to(repo_root)
        except ValueError as exc:
            raise ValueError(f"code-binding path escapes the repository: {relative_text}") from exc
        if not candidate.is_file():
            raise ValueError(f"code-binding source is missing: {relative_text}")
        actual = sha256_file(candidate)
        expected_text = str(expected).lower()
        if actual != expected_text:
            raise ValueError(f"code-binding SHA-256 mismatch: {relative_text}")
        checks[relative_text] = {
            "expected_sha256": expected_text,
            "actual_sha256": actual,
            "match": True,
        }
    if not str(binding.get("base_r1_release_commit", "")).strip():
        raise ValueError("config must record its R1 release base commit")
    return {
        "status": "PASS",
        "all_entrypoint_hashes_match": True,
        "checks": checks,
    }


def validate_config(config: Mapping[str, Any]) -> None:
    if config.get("schema_version") != "dcpt_audio_r2_config_v2":
        raise ValueError("revised audio training requires dcpt_audio_r2_config_v2 schema")
    if config.get("config_id") != "dcpt_audio_gru_r2_v2":
        raise ValueError("unexpected audio config_id; revised training requires dcpt_audio_gru_r2_v2")
    if config.get("r2_config_status") != "PENDING_PROJECT_OWNER":
        raise ValueError("training config must remain pending project-owner confirmation")
    release = config.get("release", {})
    if release.get("release_version") != "dcpt_video_audio_v1":
        raise ValueError("config release version mismatch")
    if release.get("audio_feature_version") != "panns_cnn14_16k_v1":
        raise ValueError("config audio feature version mismatch")
    if release.get("test_locked") is not True or release.get("data_frozen") is not True:
        raise ValueError("config must keep test locked and data frozen")
    data = config.get("data", {})
    if data.get("allowed_splits") != ["train", "val"]:
        raise ValueError("audio config may only allow train and val")
    if int(data.get("expected_train_samples", -1)) != 411:
        raise ValueError("config must expect 411 train samples")
    if int(data.get("expected_val_samples", -1)) != 145:
        raise ValueError("config must expect 145 validation samples")
    if int(data.get("expected_train_subjects", -1)) != 24:
        raise ValueError("config must expect 24 train subjects")
    if int(data.get("expected_val_subjects", -1)) != 8:
        raise ValueError("config must expect 8 validation subjects")
    if any("test" in str(key).lower() for key in data):
        raise ValueError("audio config must not contain test data keys")
    training = config.get("training", {})
    if training.get("seeds") != EXPECTED_SEEDS:
        raise ValueError("config seeds must be [11, 22, 33]")
    if training.get("selection_metric") != SELECTION_METRIC:
        raise ValueError("config selection metric mismatch")
    if training.get("selection_split") != "val":
        raise ValueError("selection split must be val")
    if training.get("selection_tie_break") != "earlier_epoch":
        raise ValueError("selection ties must retain the earlier epoch")
    if training.get("test_metrics_enabled") is not False:
        raise ValueError("R2 audio config must disable test metrics")
    if not math.isclose(float(training.get("weight_decay", -1)), 1e-4):
        raise ValueError("training.weight_decay must be 1e-4")
    if training.get("seed11_requires_config_confirmation") is not True:
        raise ValueError("seed 11 must require project-owner configuration confirmation")
    if training.get("seed11_must_complete_before_later_seeds") is not True:
        raise ValueError("seed 11 gate is not enabled")
    if training.get("later_seeds_bind_seed11_record_sha256") is not True:
        raise ValueError("later seeds must bind the seed-11 record")
    gates = config.get("gates", {})
    for key in (
        "r1_pass_required",
        "r2_config_confirmation_required_before_training",
        "seed11_acceptance_required_before_later_seeds",
    ):
        if gates.get(key) is not True:
            raise ValueError(f"config gate {key} must be true")
    for key in (
        "test_access_allowed",
        "formal_training_allowed_before_confirmation",
        "data_freeze_changes_allowed",
        "feature_reextraction_allowed",
        "label_split_mask_or_exclusion_changes_allowed",
    ):
        if gates.get(key) is not False:
            raise ValueError(f"config gate {key} must be false")
    model = config.get("model", {})
    if model.get("num_classes") != NUM_CLASSES:
        raise ValueError("model must use six fixed classes")
    if model.get("input_time_steps") != 5 or model.get("input_dim") != 2048:
        raise ValueError("audio model input must be [5,2048]")
    validate_code_bindings(config)


def parse_seed_schedule(value: str) -> list[int]:
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if not parts:
        raise ValueError("seeds must be 11 or 22,33")
    try:
        seeds = [int(part) for part in parts]
    except ValueError as exc:
        raise ValueError("seeds must contain integers") from exc
    if len(seeds) != len(set(seeds)):
        raise ValueError("seeds must not contain duplicates")
    if seeds == [11]:
        return seeds
    if seeds == LATER_SEEDS:
        return seeds
    raise ValueError("run seeds 11 first; later continuation must be 22,33")

def validate_confirmation(
    confirmation: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    config_path: Path,
    manifest_sha256: str,
    r1_pass_sha256: str,
    code_commit: str,
    requested_seeds: Sequence[int],
) -> None:
    if confirmation.get("status") != "R2_CONFIG_CONFIRMED":
        raise ValueError("project-owner R2_CONFIG_CONFIRMED record is required")
    if confirmation.get("approved_by") != "李坤洋":
        raise ValueError("R2 confirmation must be issued by 李坤洋")
    if confirmation.get("config_id") != config.get("config_id"):
        raise ValueError("R2 confirmation config_id mismatch")
    if confirmation.get("config_sha256") != sha256_file(config_path):
        raise ValueError("R2 confirmation does not bind this configuration SHA-256")
    if confirmation.get("code_commit") != code_commit:
        raise ValueError("R2 confirmation does not bind the running code commit")
    if confirmation.get("release_version") != config["release"]["release_version"]:
        raise ValueError("R2 confirmation release version mismatch")
    if confirmation.get("manifest_sha256") != manifest_sha256:
        raise ValueError("R2 confirmation manifest mismatch")
    if confirmation.get("r1_pass_sha256") != r1_pass_sha256:
        raise ValueError("R2 confirmation does not bind R1_PASS.json")
    allowed = confirmation.get("allowed_seeds")
    if not isinstance(allowed, list) or any(seed not in allowed for seed in requested_seeds):
        raise ValueError("R2 confirmation does not authorize the requested seeds")
    _require_bool(confirmation, "test_metrics_allowed", False)
    if confirmation.get("formal_training_allowed") is not True:
        raise ValueError("R2 confirmation must explicitly allow formal training")


def validate_seed11_acceptance(
    acceptance: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    config_path: Path,
    manifest_sha256: str,
    r1_pass_sha256: str,
    r2_confirmation_sha256: str,
    code_commit: str,
    seed11_package_sha256: str,
    requested_seeds: Sequence[int],
) -> None:
    if acceptance.get("status") != "SEED11_PASS":
        raise ValueError("independent SEED11_PASS record is required for seeds 22/33")
    if acceptance.get("approved_by") != "李坤洋":
        raise ValueError("SEED11_PASS must be issued by 李坤洋")
    if int(acceptance.get("seed", -1)) != 11:
        raise ValueError("SEED11_PASS must refer to seed 11")
    if acceptance.get("config_id") != config.get("config_id"):
        raise ValueError("SEED11_PASS config_id mismatch")
    if acceptance.get("config_sha256") != sha256_file(config_path):
        raise ValueError("SEED11_PASS does not bind this configuration SHA-256")
    if acceptance.get("code_commit") != code_commit:
        raise ValueError("SEED11_PASS does not bind the running code commit")
    if acceptance.get("manifest_sha256") != manifest_sha256:
        raise ValueError("SEED11_PASS manifest mismatch")
    if acceptance.get("r1_pass_sha256") != r1_pass_sha256:
        raise ValueError("SEED11_PASS does not bind R1_PASS.json")
    if acceptance.get("r2_config_confirmation_sha256") != r2_confirmation_sha256:
        raise ValueError("SEED11_PASS does not bind the configuration confirmation")
    if acceptance.get("seed11_run_package_sha256") != seed11_package_sha256:
        raise ValueError("SEED11_PASS does not bind the original seed-11 run package")
    allowed = acceptance.get("allowed_seeds")
    if not isinstance(allowed, list) or any(seed not in allowed for seed in requested_seeds):
        raise ValueError("SEED11_PASS does not authorize the requested later seeds")
    if acceptance.get("later_seeds_allowed") is not True:
        raise ValueError("SEED11_PASS must explicitly allow later seeds")
    _require_bool(acceptance, "test_metrics_allowed", False)


def make_dataset(
    manifest: Path,
    audio_root: Path,
    split: str,
    release_record: Path,
    r1_pass: Path,
) -> DistractionAudioDataset:
    return DistractionAudioDataset(
        manifest,
        audio_feature_root=audio_root,
        split=split,
        verify_feature_hashes=True,
        release_record=release_record,
        r1_pass=r1_pass,
    )


def build_model(config: Mapping[str, Any]) -> AudioGRUBaseline:
    model = config["model"]
    return AudioGRUBaseline(
        input_dim=int(model["input_dim"]),
        hidden_dim=int(model["hidden_dim"]),
        dropout=float(model["dropout"]),
        num_classes=int(model["num_classes"]),
        pooling=str(model["pooling"]),
        bidirectional=bool(model["bidirectional"]),
    )


def move_inputs(inputs: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in inputs.items()}


def _as_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def predict(
    model: AudioGRUBaseline,
    loader: DataLoader,
    normalizer: MaskedStandardizer,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for raw_batch in loader:
            inputs = move_inputs(make_audio_model_inputs(raw_batch, normalizer=normalizer), device)
            logits = model(inputs)["logits"]
            probabilities = torch.softmax(logits, dim=-1)
            labels = raw_batch["labels"].numpy()
            all_logits.append(_as_numpy(logits))
            all_labels.append(labels)
            for offset, sample_id in enumerate(raw_batch["sample_id"]):
                prediction = int(probabilities[offset].argmax().item())
                records.append(
                    {
                        "sample_id": str(sample_id),
                        "subject_id": str(raw_batch["subject_id"][offset]),
                        "label_id": int(labels[offset]),
                        "label_class": CLASS_NAMES[int(labels[offset])],
                        "prediction": prediction,
                        "prediction_class": CLASS_NAMES[prediction],
                        "logits": _as_numpy(logits[offset]),
                        "probabilities": _as_numpy(probabilities[offset]),
                    }
                )
    if not records:
        raise ValueError("prediction loader returned no samples")
    logits_array = np.concatenate(all_logits, axis=0)
    labels_array = np.concatenate(all_labels, axis=0)
    if logits_array.shape[1] != NUM_CLASSES or labels_array.shape[0] != len(records):
        raise ValueError("prediction output shape mismatch")
    if not np.isfinite(logits_array).all():
        raise ValueError("prediction logits contain NaN or Inf")
    probabilities_array = np.asarray([record["probabilities"] for record in records])
    if not np.isfinite(probabilities_array).all():
        raise ValueError("prediction probabilities contain NaN or Inf")
    if not np.allclose(probabilities_array.sum(axis=1), 1.0, rtol=0.0, atol=1e-5):
        raise ValueError("prediction probabilities do not sum to one")
    return logits_array, labels_array, records

def compute_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    if probability_array.ndim != 2 or probability_array.shape[1] != NUM_CLASSES:
        raise ValueError("probabilities must have shape [N,6]")
    if probability_array.shape[0] != labels_array.shape[0] or labels_array.size == 0:
        raise ValueError("labels and probabilities must be non-empty and aligned")
    if not np.isfinite(probability_array).all():
        raise ValueError("probabilities contain NaN or Inf")
    if np.any(labels_array < 0) or np.any(labels_array >= NUM_CLASSES):
        raise ValueError("label_id is outside the fixed six-class range")
    predictions = probability_array.argmax(axis=1)
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for label, prediction in zip(labels_array, predictions):
        confusion[int(label), int(prediction)] += 1
    support = confusion.sum(axis=1)
    per_class_precision: list[float] = []
    per_class_recall: list[float] = []
    per_class_f1: list[float] = []
    for index in range(NUM_CLASSES):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum() - true_positive)
        false_negative = int(confusion[index, :].sum() - true_positive)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class_precision.append(float(precision))
        per_class_recall.append(float(recall))
        per_class_f1.append(float(f1))
    present_support = [int(value) for value in support if value > 0]
    return {
        "num_classes": NUM_CLASSES,
        "class_order": list(CLASS_NAMES),
        "sample_count": int(labels_array.shape[0]),
        "accuracy": float((predictions == labels_array).mean()),
        "balanced_accuracy_fixed_six_classes": float(np.mean(per_class_recall)),
        "balanced_accuracy_supported_classes": float(
            np.mean([per_class_recall[index] for index in range(NUM_CLASSES) if support[index] > 0])
        ),
        "macro_f1_fixed_six_classes": float(np.mean(per_class_f1)),
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "class_support": [int(value) for value in support],
        "present_class_count": len(present_support),
        "confusion_matrix_fixed_six_classes": confusion.tolist(),
        "prediction_counts_fixed_six_classes": [
            int(value) for value in np.bincount(predictions, minlength=NUM_CLASSES)
        ],
        "coverage": {
            "expected_samples": None,
            "predicted_samples": int(labels_array.shape[0]),
            "coverage_ratio": None,
        },
    }


def attach_metric_coverage(metrics: Mapping[str, Any], expected_samples: int) -> dict[str, Any]:
    result = dict(metrics)
    if int(result["sample_count"]) != int(expected_samples):
        raise ValueError("metric sample count differs from expected coverage")
    result["coverage"] = {
        "expected_samples": int(expected_samples),
        "predicted_samples": int(result["sample_count"]),
        "coverage_ratio": float(result["sample_count"]) / float(expected_samples),
    }
    return result


def compute_majority_baseline(
    train_labels: Sequence[int],
    val_labels: np.ndarray,
    *,
    expected_val_samples: int,
) -> dict[str, Any]:
    counts = Counter(int(label) for label in train_labels)
    if not counts:
        raise ValueError("train labels are empty")
    majority_label = min(counts, key=lambda label: (-counts[label], label))
    labels = np.asarray(val_labels, dtype=np.int64).reshape(-1)
    probabilities = np.zeros((labels.shape[0], NUM_CLASSES), dtype=np.float64)
    probabilities[:, majority_label] = 1.0
    metrics = compute_metrics(labels, probabilities)
    metrics = attach_metric_coverage(metrics, expected_val_samples)
    return {
        "method": "train_only_majority_class",
        "label_id": int(majority_label),
        "label_class": CLASS_NAMES[majority_label],
        "train_label_counts_fixed_six_classes": [
            int(counts.get(index, 0)) for index in range(NUM_CLASSES)
        ],
        "metrics": metrics,
    }


def _prediction_rows(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        logits = np.asarray(record["logits"], dtype=np.float64)
        probabilities = np.asarray(record["probabilities"], dtype=np.float64)
        row: dict[str, Any] = {
            "sample_id": record["sample_id"],
            "subject_id": record["subject_id"],
            "label_id": int(record["label_id"]),
            "label_class": record["label_class"],
            "prediction": int(record["prediction"]),
            "prediction_class": record["prediction_class"],
        }
        for index in range(NUM_CLASSES):
            row[f"logit_{index}"] = f"{float(logits[index]):.12g}"
            row[f"probability_{index}"] = f"{float(probabilities[index]):.12g}"
        rows.append(row)
    return rows


def write_predictions_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    _atomic_csv(path, PREDICTION_FIELDS, _prediction_rows(records))


def _save_prediction_npz(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    logits = np.asarray([record["logits"] for record in records], dtype=np.float32)
    probabilities = np.asarray([record["probabilities"] for record in records], dtype=np.float32)
    labels = np.asarray([record["label_id"] for record in records], dtype=np.int64)
    predictions = np.asarray([record["prediction"] for record in records], dtype=np.int64)
    sample_ids = np.asarray([record["sample_id"] for record in records], dtype=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            logits=logits,
            probabilities=probabilities,
            predictions=predictions,
            labels=labels,
            sample_ids=sample_ids,
        )
    temporary.replace(path)


def _load_prediction_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"logits", "probabilities", "predictions", "labels", "sample_ids"}
        if not required.issubset(set(archive.files)):
            raise ValueError(f"{path} is missing prediction arrays")
        return {name: archive[name] for name in required}


def _validate_record_set(
    records: Sequence[Mapping[str, Any]], *, expected_count: int, split_name: str
) -> None:
    ids = [str(record["sample_id"]) for record in records]
    if len(ids) != expected_count:
        raise ValueError(f"{split_name} coverage is {len(ids)}/{expected_count}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{split_name} contains duplicate sample_id values")
    for record in records:
        if int(record["label_id"]) not in range(NUM_CLASSES):
            raise ValueError(f"{split_name} contains an invalid label_id")
        if int(record["prediction"]) not in range(NUM_CLASSES):
            raise ValueError(f"{split_name} contains an invalid prediction")

def dataset_coverage(dataset: DistractionAudioDataset) -> dict[str, Any]:
    rows = dataset.records
    subjects = sorted({row["subject_id"] for row in rows})
    sessions = sorted({row["session_id"] for row in rows})
    class_counts = [
        sum(1 for row in rows if int(row["label_id"]) == index)
        for index in range(NUM_CLASSES)
    ]
    return {
        "split": dataset.split,
        "samples": len(rows),
        "subjects": subjects,
        "subject_count": len(subjects),
        "sessions": sessions,
        "session_count": len(sessions),
        "class_order": list(CLASS_NAMES),
        "class_counts_fixed_six_classes": class_counts,
    }


def write_val_coverage(path: Path, dataset: DistractionAudioDataset) -> None:
    rows = []
    for record in dataset.records:
        rows.append(
            {
                "sample_id": record["sample_id"],
                "subject_id": record["subject_id"],
                "session_id": record["session_id"],
                "split": record["split"],
                "label_id": record["label_id"],
                "label_class": record["label_class"],
                "audio_feature_path": record["audio_feature_path"],
                "declared_sha256": record["audio_feature_sha256"],
                "status": "DECLARED_VALIDATED_ON_ACCESS",
            }
        )
    _atomic_csv(
        path,
        (
            "sample_id",
            "subject_id",
            "session_id",
            "split",
            "label_id",
            "label_class",
            "audio_feature_path",
            "declared_sha256",
            "status",
        ),
        rows,
    )


def _pkg_sha256s(root: Path, package_path: Path | None = None) -> list[dict[str, Any]]:
    package_resolved = package_path.resolve() if package_path else None
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        if package_resolved is not None and path.resolve() == package_resolved:
            continue
        if path.name == "SHA256SUMS.txt":
            continue
        rows.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return rows


def build_zip_package(root: Path, package_path: Path) -> dict[str, Any]:
    if not root.is_dir():
        raise FileNotFoundError(f"package root does not exist: {root}")
    package_path.parent.mkdir(parents=True, exist_ok=True)
    files = _pkg_sha256s(root, package_path)
    if not files:
        raise ValueError("refusing to create an empty run package")
    sums_path = root / "SHA256SUMS.txt"
    sums_text = "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in files)
    _atomic_text(sums_path, sums_text)
    files.append(
        {
            "path": "SHA256SUMS.txt",
            "size_bytes": sums_path.stat().st_size,
            "sha256": sha256_file(sums_path),
        }
    )
    temporary = package_path.with_suffix(package_path.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for entry in files:
            source = root / entry["path"]
            archive.write(source, arcname=entry["path"])
    temporary.replace(package_path)
    return {
        "package_path": str(package_path),
        "package_sha256": sha256_file(package_path),
        "files": files,
    }


def _safe_zip_name(name: str) -> str:
    normalized = name.replace("\\", "/")
    if normalized.startswith("/") or any(part in {"", ".", ".."} for part in normalized.split("/")):
        raise ValueError(f"unsafe package member: {name!r}")
    return normalized


def _parse_sums(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"invalid SHA256SUMS.txt line {line_number}")
        digest, relative = parts
        if any(character not in "0123456789abcdef" for character in digest.lower()):
            raise ValueError(f"invalid SHA256 digest at line {line_number}")
        if relative in entries:
            raise ValueError(f"duplicate SHA256SUMS.txt entry: {relative}")
        entries[relative] = digest.lower()
    return entries


def _artifact_payload_paths(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and not path.name.endswith(".tmp")
        and path.relative_to(root).as_posix() not in ARTIFACT_HASH_EXCLUSIONS
    }


def verify_artifact_hashes(root: Path) -> dict[str, Any]:
    """Recompute every artifact hash and reject missing or extra entries."""
    artifact_path = root / "artifact_hashes.json"
    document = read_json(artifact_path)
    if document.get("schema_version") != "dcpt_audio_r2_artifact_hashes_v1":
        raise ValueError("artifact_hashes.json has an unexpected schema")
    entries = document.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("artifact_hashes.json contains no file entries")
    listed: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("artifact_hashes.json contains a non-object entry")
        relative = _safe_zip_name(str(entry.get("path", "")))
        if relative in ARTIFACT_HASH_EXCLUSIONS:
            raise ValueError(f"artifact_hashes.json lists an excluded file: {relative}")
        if relative in listed:
            raise ValueError(f"artifact_hashes.json repeats a file: {relative}")
        listed[relative] = dict(entry)
    actual = _artifact_payload_paths(root)
    if set(listed) != actual:
        missing = sorted(actual - set(listed))
        extra = sorted(set(listed) - actual)
        raise ValueError(f"artifact_hashes.json inventory mismatch; missing={missing}, extra={extra}")
    for relative, entry in listed.items():
        path = root / relative
        if path.stat().st_size != int(entry.get("size_bytes", -1)):
            raise ValueError(f"artifact size mismatch: {relative}")
        if sha256_file(path) != str(entry.get("sha256", "")).lower():
            raise ValueError(f"artifact SHA-256 mismatch: {relative}")
    return {
        "status": "PASS",
        "files": len(listed),
        "excluded": sorted(ARTIFACT_HASH_EXCLUSIONS),
        "all_hashes_recomputed": True,
    }



def verify_seed11_run_package(
    package_path: Path,
    *,
    expected_sha256: str,
    config: Mapping[str, Any],
    config_sha256: str,
    manifest_sha256: str,
    r1_pass_sha256: str,
    r2_confirmation_sha256: str,
    code_commit: str,
) -> dict[str, Any]:
    actual_package_sha256 = sha256_file(package_path)
    if actual_package_sha256 != expected_sha256:
        raise ValueError("seed-11 run package SHA-256 does not match SEED11_PASS")
    required = {
        "training_summary.json",
        "submitted_config.json",
        "R2_CONFIG_CONFIRMED.json",
        "R1_PASS.json",
        "R1_DATA_FROZEN.json",
        "seed_11/seed_record.json",
        "seed_11/audio_normalizer.json",
        "seed_11/best_checkpoint.pt",
        "seed_11/best_epoch.json",
        "seed_11/best_epoch_val_outputs.npz",
        "seed_11/best_epoch_val_predictions.csv",
        "seed_11/metrics.json",
        "seed_11/coverage_report.json",
        "seed_11/checkpoint_reload_report.json",
        "seed_11/artifact_hashes.json",
        "seed_11/run_manifest.json",
        "seed_11/epoch_log.csv",
        "seed_11/training.log",
        "seed_11/val_coverage.csv",
        "seed_11/val_outputs.npz",
        "seed_11/val_predictions.csv",
        "SHA256SUMS.txt",
    }
    with tempfile.TemporaryDirectory(prefix="dcpt_seed11_pkg_") as temporary:
        extraction_root = Path(temporary)
        with zipfile.ZipFile(package_path, "r") as archive:
            infos = archive.infolist()
            names = [_safe_zip_name(info.filename) for info in infos]
            if len(names) != len(set(names)):
                raise ValueError("seed-11 package has duplicate members")
            if not required.issubset(set(names)):
                raise ValueError("seed-11 package is missing required binding files")
            for info in infos:
                target = extraction_root / _safe_zip_name(info.filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info, "r") as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
        sums = _parse_sums(extraction_root / "SHA256SUMS.txt")
        actual_payload = set(names) - {"SHA256SUMS.txt"}
        if actual_payload != set(sums):
            missing = sorted(actual_payload - set(sums))
            extra = sorted(set(sums) - actual_payload)
            raise ValueError(f"seed-11 package member inventory mismatch; missing={missing}, extra={extra}")
        for relative, digest in sums.items():
            file_path = extraction_root / relative
            if not file_path.is_file():
                raise ValueError(f"seed-11 package sums list a missing file: {relative}")
            if sha256_file(file_path) != digest:
                raise ValueError(f"seed-11 package member hash mismatch: {relative}")
        seed_record_path = extraction_root / "seed_11" / "seed_record.json"
        seed_record = read_json(seed_record_path)
        if seed_record.get("status") != "TRAIN_VAL_COMPLETE":
            raise ValueError("seed-11 record has an unexpected status")
        if int(seed_record.get("seed", -1)) != 11:
            raise ValueError("seed-11 record does not refer to seed 11")
        if seed_record.get("config_id") != config.get("config_id"):
            raise ValueError("seed-11 record config_id mismatch")
        if seed_record.get("config_sha256") != config_sha256:
            raise ValueError("seed-11 record config SHA-256 mismatch")
        if seed_record.get("manifest_sha256") != manifest_sha256:
            raise ValueError("seed-11 record manifest SHA-256 mismatch")
        if seed_record.get("r1_pass_sha256") != r1_pass_sha256:
            raise ValueError("seed-11 record R1_PASS SHA-256 mismatch")
        if seed_record.get("r2_confirmation_sha256") != r2_confirmation_sha256:
            raise ValueError("seed-11 record configuration confirmation mismatch")
        if seed_record.get("code_commit") != code_commit:
            raise ValueError("seed-11 record code commit mismatch")
        if seed_record.get("formal_result") is not False or seed_record.get("r2_pass_claimed") is not False:
            raise ValueError("seed-11 record claims a formal or R2 result")
        for flag in ("test_accessed", "test_features_loaded", "test_metrics_evaluated"):
            _require_bool(seed_record, flag, False)
        if int(seed_record.get("val_samples", -1)) != int(config["data"]["expected_val_samples"]):
            raise ValueError("seed-11 record validation coverage mismatch")
        expected_hashes = {
            "checkpoint_sha256": "seed_11/best_checkpoint.pt",
            "audio_normalizer_sha256": "seed_11/audio_normalizer.json",
            "best_epoch_json_sha256": "seed_11/best_epoch.json",
            "best_epoch_val_outputs_sha256": "seed_11/best_epoch_val_outputs.npz",
            "best_epoch_val_predictions_sha256": "seed_11/best_epoch_val_predictions.csv",
            "metrics_sha256": "seed_11/metrics.json",
            "coverage_report_sha256": "seed_11/coverage_report.json",
            "checkpoint_reload_report_sha256": "seed_11/checkpoint_reload_report.json",
            "artifact_hashes_sha256": "seed_11/artifact_hashes.json",
        }
        for key, relative in expected_hashes.items():
            actual = sha256_file(extraction_root / relative)
            if seed_record.get(key) != actual:
                raise ValueError(f"seed-11 record hash mismatch for {relative}")
        if sha256_file(extraction_root / "submitted_config.json") != config_sha256:
            raise ValueError("seed-11 package submitted config differs from the running config")
        if sha256_file(extraction_root / "R2_CONFIG_CONFIRMED.json") != r2_confirmation_sha256:
            raise ValueError("seed-11 package confirmation differs from the supplied receipt")
        if sha256_file(extraction_root / "R1_PASS.json") != r1_pass_sha256:
            raise ValueError("seed-11 package R1_PASS differs from the approved record")
        normalizer = MaskedStandardizer.from_json(extraction_root / "seed_11" / "audio_normalizer.json")
        if normalizer.source_manifest_sha256 != manifest_sha256:
            raise ValueError("seed-11 normalizer is not bound to the frozen manifest")
        if normalizer.valid_token_count != int(config["preprocessing"]["expected_valid_token_count"]):
            raise ValueError("seed-11 normalizer valid-token count mismatch")
        metrics = read_json(extraction_root / "seed_11" / "metrics.json")
        if int(metrics.get("seed", -1)) != 11:
            raise ValueError("seed-11 metrics refer to another seed")
        if metrics.get("checkpoint_reload", {}).get("status") != "PASS":
            raise ValueError("seed-11 checkpoint reload did not pass")
        metric_value = float(metrics["metrics"]["macro_f1_fixed_six_classes"])
        if not math.isclose(
            metric_value,
            float(seed_record["best_val_macro_f1_fixed_six_classes"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("seed-11 metrics do not match the seed record")
        if int(metrics["metrics"]["coverage"]["expected_samples"]) != int(config["data"]["expected_val_samples"]):
            raise ValueError("seed-11 metrics coverage mismatch")
        summary = read_json(extraction_root / "training_summary.json")
        if summary.get("status") != "SEED11_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE":
            raise ValueError("seed-11 package summary has an unexpected status")
        if summary.get("seeds_completed") != [11]:
            raise ValueError("seed-11 package summary does not cover only seed 11")
        if summary.get("later_seeds_started") is not False:
            raise ValueError("seed-11 package summary unexpectedly started later seeds")
        if summary.get("config_sha256") != config_sha256:
            raise ValueError("seed-11 package summary config SHA-256 mismatch")
        artifact_verification = verify_artifact_hashes(extraction_root / "seed_11")
        return {
            "package_sha256": actual_package_sha256,
            "seed_record": seed_record,
            "seed_record_sha256": sha256_file(seed_record_path),
            "seed_metrics": metrics,
            "normalizer": normalizer,
            "sha256sums_entries": len(sums),
            "members_verified": len(actual_payload),
            "artifact_hashes": artifact_verification,
        }


def write_package_receipts(
    output_dir: Path,
    package_path: Path,
    package: Mapping[str, Any],
    *,
    role: str,
) -> dict[str, str]:
    receipt_path = output_dir.parent / f"{output_dir.name}_package_receipt.json"
    sidecar_path = package_path.with_suffix(package_path.suffix + ".sha256")
    if receipt_path.exists() or sidecar_path.exists():
        raise FileExistsError("refusing to overwrite an existing package receipt or sidecar")
    receipt = {
        "schema_version": "dcpt_audio_r2_package_receipt_v1",
        "role": role,
        "output_dir": str(output_dir),
        "package_path": str(package_path),
        "package_sha256": str(package["package_sha256"]),
        "files": package["files"],
        "hash_algorithm": "sha256",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(receipt_path, receipt)
    _atomic_text(sidecar_path, f"{package['package_sha256']}  {package_path.name}\n")
    return {
        "receipt_path": str(receipt_path),
        "sidecar_path": str(sidecar_path),
        "package_sha256": str(package["package_sha256"]),
    }


def _mean_std(values: Sequence[float]) -> dict[str, Any]:
    sequence = [float(value) for value in values]
    return {
        "mean": float(np.mean(sequence)),
        "sample_std_ddof_1": float(statistics.stdev(sequence)) if len(sequence) > 1 else None,
        "values": sequence,
    }


def aggregate_seed_metrics(seed_metrics: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not seed_metrics:
        raise ValueError("no seed metrics to aggregate")
    macro = [float(metric["metrics"]["macro_f1_fixed_six_classes"]) for metric in seed_metrics]
    accuracy = [float(metric["metrics"]["accuracy"]) for metric in seed_metrics]
    balanced = [
        float(metric["metrics"]["balanced_accuracy_fixed_six_classes"])
        for metric in seed_metrics
    ]
    per_class: dict[str, Any] = {}
    for metric_name in ("per_class_precision", "per_class_recall", "per_class_f1"):
        values = [
            np.asarray(metric["metrics"][metric_name], dtype=np.float64)
            for metric in seed_metrics
        ]
        per_class[metric_name] = {
            "class_order": list(CLASS_NAMES),
            "mean": np.mean(np.stack(values, axis=0), axis=0).tolist(),
            "sample_std_ddof_1": (
                np.std(np.stack(values, axis=0), axis=0, ddof=1).tolist()
                if len(values) > 1 else None
            ),
        }
    confusion = np.sum(
        np.asarray(
            [metric["metrics"]["confusion_matrix_fixed_six_classes"] for metric in seed_metrics],
            dtype=np.int64,
        ),
        axis=0,
    )
    per_subject: dict[str, Any] = {}
    all_subjects = sorted(
        {subject for metric in seed_metrics for subject in metric["per_subject_metrics"]}
    )
    for subject in all_subjects:
        subject_metrics = [
            metric["per_subject_metrics"][subject]
            for metric in seed_metrics
            if subject in metric["per_subject_metrics"]
        ]
        subject_macro = [
            float(value["macro_f1_fixed_six_classes"]) for value in subject_metrics
        ]
        per_subject[subject] = {
            "macro_f1_fixed_six_classes": _mean_std(subject_macro),
            "samples": [int(value["sample_count"]) for value in subject_metrics],
        }
    return {
        "seeds": [int(metric["seed"]) for metric in seed_metrics],
        "macro_f1_fixed_six_classes": _mean_std(macro),
        "accuracy": _mean_std(accuracy),
        "balanced_accuracy_fixed_six_classes": _mean_std(balanced),
        "per_class": per_class,
        "per_subject": per_subject,
        "confusion_matrix_sum_fixed_six_classes": confusion.tolist(),
        "train_only_majority_baseline": [
            metric["train_only_majority"] for metric in seed_metrics
        ],
    }

def run_seed(
    *,
    seed: int,
    config: Mapping[str, Any],
    config_sha256: str,
    manifest_sha256: str,
    r1_pass_sha256: str,
    r2_confirmation_sha256: str,
    train: DistractionAudioDataset,
    val: DistractionAudioDataset,
    normalizer: MaskedStandardizer,
    output_root: Path,
    device: torch.device,
    prior_seed_record_sha256: str | None,
    seed11_package_sha256: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    set_seed(seed)
    run_dir = output_root / f"seed_{seed}"
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite seed output: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    normalizer_path = run_dir / "audio_normalizer.json"
    normalizer.save_json(normalizer_path)
    checkpoint_path = run_dir / "best_checkpoint.pt"
    best_outputs_path = run_dir / "best_epoch_val_outputs.npz"
    best_predictions_path = run_dir / "best_epoch_val_predictions.csv"
    best_epoch_path = run_dir / "best_epoch.json"

    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
        generator=generator,
        collate_fn=collate_distraction_audio_batch,
    )
    val_loader = DataLoader(
        val,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        collate_fn=collate_distraction_audio_batch,
    )
    expected_val_samples = int(config["data"]["expected_val_samples"])
    _validate_record_set(
        [
            {"sample_id": record["sample_id"], "label_id": int(record["label_id"]), "prediction": 0}
            for record in val.records
        ],
        expected_count=expected_val_samples,
        split_name="val",
    )
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_macro_f1 = -math.inf
    best_records: list[dict[str, Any]] | None = None
    epochs_without_improvement = 0
    epoch_rows: list[dict[str, Any]] = []
    log_lines: list[str] = []
    max_epochs = int(config["training"]["max_epochs"])
    patience = int(config["training"]["early_stopping_patience"])
    for epoch in range(1, max_epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        train_loss_sum = 0.0
        train_samples = 0
        for raw_batch in train_loader:
            inputs = move_inputs(make_audio_model_inputs(raw_batch, normalizer=normalizer), device)
            labels = raw_batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)["logits"]
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss).item():
                raise ValueError(f"seed {seed} epoch {epoch}: non-finite training loss")
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            if not gradients or not all(torch.isfinite(gradient).all().item() for gradient in gradients):
                raise ValueError(f"seed {seed} epoch {epoch}: non-finite or missing gradient")
            optimizer.step()
            train_loss_sum += float(loss.item()) * int(labels.shape[0])
            train_samples += int(labels.shape[0])
        if train_samples == 0:
            raise ValueError("training loader returned no samples")

        epoch_logits, epoch_labels, epoch_records = predict(model, val_loader, normalizer, device)
        epoch_probabilities = torch.softmax(torch.from_numpy(epoch_logits), dim=-1).numpy()
        epoch_metrics = compute_metrics(epoch_labels, epoch_probabilities)
        macro_f1 = float(epoch_metrics["macro_f1_fixed_six_classes"])
        improved = macro_f1 > best_macro_f1
        if improved:
            best_macro_f1 = macro_f1
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_records = epoch_records
            _atomic_torch_save(checkpoint_path, best_state)
            _save_prediction_npz(best_outputs_path, best_records)
            write_predictions_csv(best_predictions_path, best_records)
            write_json(
                best_epoch_path,
                {
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "selection_metric": SELECTION_METRIC,
                    "selection_value": best_macro_f1,
                    "val_samples": len(best_records),
                    "val_outputs": best_outputs_path.name,
                    "val_predictions": best_predictions_path.name,
                },
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        row = {
            "epoch": epoch,
            "train_loss": train_loss_sum / train_samples,
            "val_macro_f1_fixed_six_classes": macro_f1,
            "val_accuracy": epoch_metrics["accuracy"],
            "val_balanced_accuracy_fixed_six_classes": epoch_metrics["balanced_accuracy_fixed_six_classes"],
            "improved": improved,
            "best_epoch": best_epoch,
            "seconds": time.perf_counter() - epoch_started,
        }
        epoch_rows.append(row)
        log_line = (
            f"seed={seed} epoch={epoch:03d} train_loss={row['train_loss']:.6f} "
            f"val_macro_f1={macro_f1:.6f} best_epoch={best_epoch} improved={str(improved).lower()}"
        )
        log_lines.append(log_line)
        print(log_line, flush=True)
        if epochs_without_improvement >= patience:
            break
    if best_state is None or best_records is None or not checkpoint_path.is_file():
        raise RuntimeError("training produced no best checkpoint")
    _atomic_csv(run_dir / "epoch_log.csv", tuple(epoch_rows[0].keys()), epoch_rows)
    _atomic_text(run_dir / "training.log", "\n".join(log_lines) + "\n")
    reload_model = build_model(config).to(device)
    reload_state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    reload_model.load_state_dict(reload_state, strict=True)
    reload_model.eval()
    reload_normalizer = MaskedStandardizer.from_json(normalizer_path)
    if reload_normalizer.source_manifest_sha256 != manifest_sha256:
        raise ValueError("reloaded normalizer is not bound to the frozen manifest")
    reload_logits, reload_labels, reload_records = predict(
        reload_model, val_loader, reload_normalizer, device
    )
    _validate_record_set(reload_records, expected_count=expected_val_samples, split_name="val")
    saved = _load_prediction_npz(best_outputs_path)
    if list(saved["sample_ids"].tolist()) != [record["sample_id"] for record in reload_records]:
        raise ValueError("reloaded sample_id order differs from best-epoch outputs")
    if not np.array_equal(saved["labels"], reload_labels):
        raise ValueError("reloaded labels differ from best-epoch outputs")
    reload_probabilities = np.asarray([record["probabilities"] for record in reload_records])
    if not np.allclose(saved["logits"], reload_logits, rtol=0.0, atol=1e-6):
        raise ValueError("reloaded logits differ from best-epoch outputs")
    if not np.allclose(saved["probabilities"], reload_probabilities, rtol=0.0, atol=1e-6):
        raise ValueError("reloaded probabilities differ from best-epoch outputs")
    reload_predictions = np.asarray([record["prediction"] for record in reload_records])
    if not np.array_equal(saved["predictions"], reload_predictions):
        raise ValueError("reloaded predictions differ from best-epoch outputs")
    reload_max_logit_diff = float(np.max(np.abs(saved["logits"] - reload_logits)))
    reload_max_probability_diff = float(np.max(np.abs(saved["probabilities"] - reload_probabilities)))

    _save_prediction_npz(run_dir / "val_outputs.npz", reload_records)
    write_predictions_csv(run_dir / "val_predictions.csv", reload_records)
    reload_report = {
        "status": "PASS",
        "weights_only": True,
        "strict": True,
        "model_rebuilt_from_config": True,
        "normalizer_loaded_from_disk": True,
        "normalizer_path": normalizer_path.name,
        "val_samples": len(reload_records),
        "unique_sample_ids": len({record["sample_id"] for record in reload_records}),
        "best_epoch": best_epoch,
        "best_epoch_outputs": best_outputs_path.name,
        "max_abs_logit_difference": reload_max_logit_diff,
        "max_abs_probability_difference": reload_max_probability_diff,
        "labels_identical": True,
        "predictions_identical": True,
        "all_ids_covered": True,
    }
    write_json(run_dir / "checkpoint_reload_report.json", reload_report)

    metrics = attach_metric_coverage(
        compute_metrics(reload_labels, reload_probabilities), expected_val_samples
    )
    subject_metrics: dict[str, dict[str, Any]] = {}
    for subject_id in sorted({record["subject_id"] for record in reload_records}):
        indices = [
            index for index, record in enumerate(reload_records)
            if record["subject_id"] == subject_id
        ]
        subject_metrics[subject_id] = compute_metrics(
            reload_labels[indices], reload_probabilities[indices]
        )
    majority = compute_majority_baseline(
        [int(record["label_id"]) for record in train.records],
        reload_labels,
        expected_val_samples=expected_val_samples,
    )
    parameter_count = int(sum(parameter.numel() for parameter in reload_model.parameters()))
    coverage = {
        "status": "PASS",
        "expected_train_samples": int(config["data"]["expected_train_samples"]),
        "expected_val_samples": expected_val_samples,
        "train": dataset_coverage(train),
        "val": dataset_coverage(val),
        "validation_prediction_samples": len(reload_records),
        "validation_unique_sample_ids": len({record["sample_id"] for record in reload_records}),
        "missing_validation_predictions": 0,
        "duplicate_validation_predictions": 0,
        "test_dataset_created": False,
    }
    write_json(run_dir / "coverage_report.json", coverage)
    write_val_coverage(run_dir / "val_coverage.csv", val)

    metrics_doc = {
        "status": "TRAIN_VAL_COMPLETE",
        "formal_result": False,
        "stage": "R2",
        "seed": seed,
        "best_epoch": best_epoch,
        "selection_metric": SELECTION_METRIC,
        "best_val_macro_f1_fixed_six_classes": best_macro_f1,
        "epochs_completed": len(epoch_rows),
        "metrics": metrics,
        "per_subject_metrics": subject_metrics,
        "train_only_majority": majority,
        "checkpoint_reload": reload_report,
        "parameter_count": parameter_count,
        "training_seconds": time.perf_counter() - started,
        "test_accessed": False,
        "test_features_loaded": False,
        "test_metrics_evaluated": False,
        "review_method": "AI",
        "manual_review_performed": False,
    }
    write_json(run_dir / "metrics.json", metrics_doc)
    run_manifest = {
        "schema_version": "dcpt_audio_r2_run_manifest_v1",
        "status": "TRAIN_VAL_COMPLETE",
        "formal_result": False,
        "seed": seed,
        "config_id": config["config_id"],
        "config_sha256": config_sha256,
        "manifest_sha256": manifest_sha256,
        "r1_pass_sha256": r1_pass_sha256,
        "r2_confirmation_sha256": r2_confirmation_sha256,
        "prior_seed_record_sha256": prior_seed_record_sha256,
        "seed11_package_sha256": seed11_package_sha256,
        "device": str(device),
        "git_commit": current_code_commit(),
        "files": [
            "audio_normalizer.json",
            "best_checkpoint.pt",
            "best_epoch.json",
            "best_epoch_val_outputs.npz",
            "best_epoch_val_predictions.csv",
            "checkpoint_reload_report.json",
            "coverage_report.json",
            "epoch_log.csv",
            "metrics.json",
            "training.log",
            "val_coverage.csv",
            "val_outputs.npz",
            "val_predictions.csv",
        ],
        "test_accessed": False,
        "test_features_loaded": False,
        "test_metrics_evaluated": False,
        "review_method": "AI",
        "manual_review_performed": False,
    }
    write_json(run_dir / "run_manifest.json", run_manifest)
    seed_record = {
        "status": "TRAIN_VAL_COMPLETE",
        "stage": "R2",
        "seed": seed,
        "selection_metric": SELECTION_METRIC,
        "best_epoch": best_epoch,
        "best_val_macro_f1_fixed_six_classes": best_macro_f1,
        "config_id": config["config_id"],
        "config_sha256": config_sha256,
        "manifest_sha256": manifest_sha256,
        "r1_pass_sha256": r1_pass_sha256,
        "r2_confirmation_sha256": r2_confirmation_sha256,
        "prior_seed_record_sha256": prior_seed_record_sha256,
        "seed_11_record_sha256": prior_seed_record_sha256,
        "seed11_package_sha256": seed11_package_sha256,
        "code_commit": current_code_commit(),
        "val_samples": len(reload_records),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "audio_normalizer_sha256": sha256_file(normalizer_path),
        "best_epoch_json_sha256": sha256_file(best_epoch_path),
        "best_epoch_val_outputs_sha256": sha256_file(best_outputs_path),
        "best_epoch_val_predictions_sha256": sha256_file(best_predictions_path),
        "val_outputs_sha256": sha256_file(run_dir / "val_outputs.npz"),
        "val_predictions_sha256": sha256_file(run_dir / "val_predictions.csv"),
        "metrics_sha256": sha256_file(run_dir / "metrics.json"),
        "coverage_report_sha256": sha256_file(run_dir / "coverage_report.json"),
        "checkpoint_reload_report_sha256": sha256_file(run_dir / "checkpoint_reload_report.json"),
        "artifact_hashes_sha256": "",
        "review_method": "AI",
        "manual_review_performed": False,
        "seed_11_started": True,
        "test_accessed": False,
        "test_features_loaded": False,
        "test_metrics_evaluated": False,
        "formal_result": False,
        "r2_pass_claimed": False,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(run_dir / "seed_record.json", seed_record)
    artifact_rows = [
        row for row in _pkg_sha256s(run_dir)
        if row["path"] not in ARTIFACT_HASH_EXCLUSIONS
    ]
    write_json(
        run_dir / "artifact_hashes.json",
        {
            "schema_version": "dcpt_audio_r2_artifact_hashes_v1",
            "root": str(run_dir),
            "files": artifact_rows,
            "excluded_from_self_hash": sorted(ARTIFACT_HASH_EXCLUSIONS),
            "recompute_instruction": "SHA-256 each listed path relative to this run directory; artifact_hashes.json, SHA256SUMS.txt and the mutable seed_record.json wrapper are intentionally excluded.",
        },
    )
    seed_record["artifact_hashes_sha256"] = sha256_file(run_dir / "artifact_hashes.json")
    write_json(run_dir / "seed_record.json", seed_record)
    verify_artifact_hashes(run_dir)
    return seed_record

def _copy_if_available(source: Path, destination: Path) -> None:
    if source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _summary_common(
    *, config: Mapping[str, Any], config_sha256: str, manifest_sha256: str,
    r1_pass_sha256: str, r2_confirmation_sha256: str, seeds: Sequence[int],
) -> dict[str, Any]:
    return {
        "schema_version": "dcpt_audio_r2_training_summary_v1",
        "stage": "R2",
        "model": "AudioGRUBaseline",
        "config_id": config["config_id"],
        "config_sha256": config_sha256,
        "manifest_sha256": manifest_sha256,
        "r1_pass_sha256": r1_pass_sha256,
        "r2_confirmation_sha256": r2_confirmation_sha256,
        "code_commit": current_code_commit(),
        "code_commit_at_summary": current_code_commit(),
        "code_binding": config.get("code_binding", {}),
        "seeds_completed": list(seeds),
        "package_hash_location": "external_package_receipt_and_sidecar",
        "test_accessed": False,
        "test_features_loaded": False,
        "test_metrics_evaluated": False,
        "review_method": "AI",
        "manual_review_performed": False,
        "r2_pass_claimed": False,
        "data_freeze_modified": False,
        "formal_result": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--r2-config-confirmed", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--audio-feature-root", required=True, type=Path)
    parser.add_argument("--release-record", required=True, type=Path)
    parser.add_argument("--r1-pass", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seeds", default="11")
    parser.add_argument("--seed11-acceptance", type=Path)
    parser.add_argument("--seed11-run-package", type=Path)
    parser.add_argument("--run-package-output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)

    config = read_json(args.config)
    validate_config(config)
    requested_seeds = parse_seed_schedule(args.seeds)
    if requested_seeds == [11] and (args.seed11_acceptance or args.seed11_run_package):
        raise ValueError("the first seed-11 run must not consume a later-seed acceptance package")
    if requested_seeds == LATER_SEEDS and not (args.seed11_acceptance and args.seed11_run_package):
        raise ValueError("seeds 22/33 require --seed11-acceptance and --seed11-run-package")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory must be empty: {args.output_dir}")
    if current_git_status():
        raise ValueError("formal training requires a clean committed worktree")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_sha256 = sha256_file(args.manifest)
    r1_pass_sha256 = sha256_file(args.r1_pass)
    config_sha256 = sha256_file(args.config)
    confirmation = read_json(args.r2_config_confirmed)
    confirmation_sha256 = sha256_file(args.r2_config_confirmed)
    if config["release"]["manifest_sha256"] != manifest_sha256:
        raise ValueError("config manifest SHA-256 mismatch")
    if config["release"]["r1_pass_sha256"] != r1_pass_sha256:
        raise ValueError("config R1_PASS.json SHA-256 mismatch")
    code_commit = current_code_commit()
    validate_confirmation(
        confirmation,
        config=config,
        config_path=args.config,
        manifest_sha256=manifest_sha256,
        r1_pass_sha256=r1_pass_sha256,
        code_commit=code_commit,
        requested_seeds=requested_seeds,
    )

    train = make_dataset(args.manifest, args.audio_feature_root, "train", args.release_record, args.r1_pass)
    val = make_dataset(args.manifest, args.audio_feature_root, "val", args.release_record, args.r1_pass)
    if len(train) != int(config["data"]["expected_train_samples"]):
        raise ValueError("train sample count mismatch")
    if len(val) != int(config["data"]["expected_val_samples"]):
        raise ValueError("validation sample count mismatch")
    if len({row["subject_id"] for row in train.records}) != int(config["data"]["expected_train_subjects"]):
        raise ValueError("train subject count mismatch")
    if len({row["subject_id"] for row in val.records}) != int(config["data"]["expected_val_subjects"]):
        raise ValueError("validation subject count mismatch")
    if len({row["sample_id"] for row in train.records}) != len(train):
        raise ValueError("duplicate train sample_id")
    if len({row["sample_id"] for row in val.records}) != len(val):
        raise ValueError("duplicate validation sample_id")
    if {row["sample_id"] for row in train.records} & {row["sample_id"] for row in val.records}:
        raise ValueError("train and validation sample_id overlap")

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    package_path = args.run_package_output or (
        args.output_dir.parent / f"{args.output_dir.name}_{'later' if requested_seeds == LATER_SEEDS else 'seed11'}_run_package.zip"
    )
    if package_path.exists():
        raise FileExistsError(f"refusing to overwrite existing run package: {package_path}")

    if requested_seeds == [11]:
        normalizer = fit_audio_normalizer(train)
        expected_valid = int(config["preprocessing"]["expected_valid_token_count"])
        if normalizer.valid_token_count != expected_valid:
            raise ValueError("normalizer valid-token count mismatch")
        seed_record = run_seed(
            seed=11,
            config=config,
            config_sha256=config_sha256,
            manifest_sha256=manifest_sha256,
            r1_pass_sha256=r1_pass_sha256,
            r2_confirmation_sha256=confirmation_sha256,
            train=train,
            val=val,
            normalizer=normalizer,
            output_root=args.output_dir,
            device=device,
            prior_seed_record_sha256=None,
        )
        _copy_if_available(args.config, args.output_dir / "submitted_config.json")
        _copy_if_available(args.r2_config_confirmed, args.output_dir / "R2_CONFIG_CONFIRMED.json")
        _copy_if_available(args.r1_pass, args.output_dir / "R1_PASS.json")
        _copy_if_available(args.release_record, args.output_dir / "R1_DATA_FROZEN.json")
        summary = _summary_common(
            config=config,
            config_sha256=config_sha256,
            manifest_sha256=manifest_sha256,
            r1_pass_sha256=r1_pass_sha256,
            r2_confirmation_sha256=confirmation_sha256,
            seeds=[11],
        )
        summary.update(
            {
                "status": "SEED11_COMPLETE_PENDING_INDEPENDENT_ACCEPTANCE",
                "seed_record": seed_record,
                "seed_record_sha256": sha256_file(args.output_dir / "seed_11" / "seed_record.json"),
                "run_package_contract": "external_receipt_binds_zip_sha256",
                "later_seeds_started": False,
                "seed11_review_required": True,
            }
        )
        write_json(args.output_dir / "training_summary.json", summary)
        package = build_zip_package(args.output_dir, package_path)
        receipt_paths = write_package_receipts(
            args.output_dir,
            package_path,
            package,
            role="seed11_run_package",
        )
        summary["run_package_receipt"] = receipt_paths
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    acceptance = read_json(args.seed11_acceptance)
    seed11_package_sha256 = sha256_file(args.seed11_run_package)
    validate_seed11_acceptance(
        acceptance,
        config=config,
        config_path=args.config,
        manifest_sha256=manifest_sha256,
        r1_pass_sha256=r1_pass_sha256,
        r2_confirmation_sha256=confirmation_sha256,
        code_commit=code_commit,
        seed11_package_sha256=seed11_package_sha256,
        requested_seeds=requested_seeds,
    )
    verified_seed11 = verify_seed11_run_package(
        args.seed11_run_package,
        expected_sha256=seed11_package_sha256,
        config=config,
        config_sha256=config_sha256,
        manifest_sha256=manifest_sha256,
        r1_pass_sha256=r1_pass_sha256,
        r2_confirmation_sha256=confirmation_sha256,
        code_commit=code_commit,
    )
    normalizer = verified_seed11["normalizer"]
    expected_valid = int(config["preprocessing"]["expected_valid_token_count"])
    if normalizer.valid_token_count != expected_valid:
        raise ValueError("seed-11 normalizer valid-token count mismatch")
    prior_seed_record_sha256 = verified_seed11["seed_record_sha256"]
    seed_records = []
    for seed in requested_seeds:
        seed_records.append(
            run_seed(
                seed=seed,
                config=config,
                config_sha256=config_sha256,
                manifest_sha256=manifest_sha256,
                r1_pass_sha256=r1_pass_sha256,
                r2_confirmation_sha256=confirmation_sha256,
                train=train,
                val=val,
                normalizer=normalizer,
                output_root=args.output_dir,
                device=device,
                prior_seed_record_sha256=prior_seed_record_sha256,
                seed11_package_sha256=seed11_package_sha256,
            )
        )
    _copy_if_available(args.config, args.output_dir / "submitted_config.json")
    _copy_if_available(args.r2_config_confirmed, args.output_dir / "R2_CONFIG_CONFIRMED.json")
    _copy_if_available(args.r1_pass, args.output_dir / "R1_PASS.json")
    _copy_if_available(args.release_record, args.output_dir / "R1_DATA_FROZEN.json")
    _copy_if_available(args.seed11_acceptance, args.output_dir / "SEED11_PASS.json")
    seed_metrics = [verified_seed11["seed_metrics"]]
    for seed in requested_seeds:
        seed_metrics.append(read_json(args.output_dir / f"seed_{seed}" / "metrics.json"))
    summary = _summary_common(
        config=config,
        config_sha256=config_sha256,
        manifest_sha256=manifest_sha256,
        r1_pass_sha256=r1_pass_sha256,
        r2_confirmation_sha256=confirmation_sha256,
        seeds=[11, *requested_seeds],
    )
    summary.update(
        {
            "status": "THREE_SEED_TRAIN_VAL_COMPLETE_PENDING_REVIEW",
            "seed11_package_sha256": seed11_package_sha256,
            "seed11_record_sha256": prior_seed_record_sha256,
            "new_seed_records": seed_records,
            "per_seed_metrics": {
                str(metric["seed"]): metric for metric in seed_metrics
            },
            "three_seed_aggregate": aggregate_seed_metrics(seed_metrics),
            "run_package_contract": "external_receipt_binds_zip_sha256",
            "later_seeds_started": True,
            "later_seeds_completed": requested_seeds,
        }
    )
    write_json(args.output_dir / "training_summary.json", summary)
    package = build_zip_package(args.output_dir, package_path)
    receipt_paths = write_package_receipts(
        args.output_dir,
        package_path,
        package,
        role="later_seeds_run_package",
    )
    summary["run_package_receipt"] = receipt_paths
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
