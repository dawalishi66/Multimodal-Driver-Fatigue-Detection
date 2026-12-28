"""Run the DCPT R2 audio training-entry preflight.

This is not a training entrypoint. It reuses the accepted 556-file feature
interface evidence, loads the accepted train-only normalizer from disk, and
actually reads only the deterministic train/validation mini batches required
for a forward/backward/reload smoke check. It never constructs a test Dataset,
re-extracts features, or evaluates formal metrics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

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
    make_audio_model_inputs,
)
from driver_state.data.normalization import MaskedStandardizer  # noqa: E402
from driver_state.models.unimodal.audio_gru import AudioGRUBaseline  # noqa: E402

EXPECTED_SEEDS = [11, 22, 33]
EXPECTED_SELECTION_METRIC = "val_clip_macro_f1_fixed_six_classes"
MINI_BATCH_SIZE = 32
REQUIRED_CODE_BINDING_PATHS = {
    "src/driver_state/data/distraction_audio.py",
    "src/driver_state/models/unimodal/audio_gru.py",
    "tools/baselines/distraction_audio/prepare.py",
    "tools/baselines/distraction_audio/train.py",
    "tests/test_audio_gru_r2.py",
}
ACCEPTED_EVIDENCE_FILES = {
    "audio_feature_checks_train.csv",
    "audio_feature_checks_val.csv",
    "audio_normalizer.json",
    "preflight_report.json",
    "preflight_report.md",
}


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path | str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def git_value(*args: str) -> str:
    import subprocess

    completed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout.strip() if completed.returncode == 0 else ""


def validate_code_bindings(config: Mapping[str, Any]) -> dict[str, Any]:
    binding = config.get("code_binding", {})
    entries = binding.get("entrypoint_sha256")
    if not isinstance(entries, Mapping) or not entries:
        raise ValueError("config must bind the training source files by SHA-256")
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
        raise ValueError("preflight requires the revised v2 audio config schema")
    if config.get("config_id") != "dcpt_audio_gru_r2_v2":
        raise ValueError("preflight requires dcpt_audio_gru_r2_v2")
    if config.get("r2_config_status") != "PENDING_PROJECT_OWNER":
        raise ValueError("preflight requires a pending owner-approval config")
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
    if any("test" in str(key).lower() for key in data):
        raise ValueError("audio config must not contain test data keys")
    training = config.get("training", {})
    if training.get("seeds") != EXPECTED_SEEDS:
        raise ValueError("config seeds must be [11, 22, 33]")
    if training.get("selection_split") != "val":
        raise ValueError("config selection split must be val")
    if training.get("selection_metric") != EXPECTED_SELECTION_METRIC:
        raise ValueError("config selection metric mismatch")
    if training.get("selection_tie_break") != "earlier_epoch":
        raise ValueError("config selection ties must retain the earlier epoch")
    if training.get("test_metrics_enabled") is not False:
        raise ValueError("R2 config must disable test metrics")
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
    if model.get("num_classes") != 6:
        raise ValueError("model must use six fixed classes")
    if model.get("input_time_steps") != 5 or model.get("input_dim") != 2048:
        raise ValueError("audio model input must be [5,2048]")
    accepted = config.get("accepted_evidence", {})
    if accepted.get("feature_reextraction") is not False:
        raise ValueError("accepted evidence must explicitly disable feature re-extraction")
    if accepted.get("full_feature_reaudit") is not False:
        raise ValueError("accepted evidence must explicitly disable full re-audit")
    if accepted.get("accepted_feature_evidence_reused") is not True:
        raise ValueError("accepted evidence reuse must be enabled")
    if not isinstance(accepted.get("files_sha256"), Mapping):
        raise ValueError("accepted evidence must bind file hashes")
    validate_code_bindings(config)

def validate_accepted_evidence(
    evidence_dir: Path,
    *,
    config: Mapping[str, Any],
    train: DistractionAudioDataset,
    val: DistractionAudioDataset,
) -> tuple[Mapping[str, Any], Path, dict[str, Any]]:
    expected = config.get("accepted_evidence", {})
    files = expected.get("files_sha256")
    if not isinstance(files, Mapping) or set(map(str, files)) != ACCEPTED_EVIDENCE_FILES:
        raise ValueError("accepted_evidence.files_sha256 must bind exactly the five accepted files")
    checks: dict[str, dict[str, Any]] = {}
    for name, expected_hash in files.items():
        path = evidence_dir / str(name)
        if not path.is_file():
            raise ValueError(f"accepted evidence file is missing: {name}")
        actual_hash = sha256_file(path)
        if actual_hash != str(expected_hash).lower():
            raise ValueError(f"accepted evidence SHA-256 mismatch: {name}")
        checks[str(name)] = {
            "expected_sha256": str(expected_hash).lower(),
            "actual_sha256": actual_hash,
            "match": True,
        }

    accepted_report = read_json(evidence_dir / "preflight_report.json")
    if accepted_report.get("status") != "PASS_PREFLIGHT_PENDING_PROJECT_OWNER":
        raise ValueError("accepted evidence report is not a pass preflight record")
    if int(accepted_report.get("feature_files_read", -1)) != 556:
        raise ValueError("accepted evidence does not cover all 556 feature files")
    if int(accepted_report.get("feature_load_failures", -1)) != 0:
        raise ValueError("accepted evidence records feature-load failures")
    if accepted_report.get("feature_reextraction") not in (None, False):
        raise ValueError("accepted evidence unexpectedly includes feature re-extraction")
    if accepted_report.get("test_accessed") is not False:
        raise ValueError("accepted evidence unexpectedly accessed test")

    accepted_rows: dict[str, list[dict[str, str]]] = {}
    expected_rows = {"train": 411, "val": 145}
    for split in ("train", "val"):
        csv_path = evidence_dir / f"audio_feature_checks_{split}.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        if len(rows) != expected_rows[split]:
            raise ValueError(f"accepted {split} evidence row count mismatch")
        ids = [row.get("sample_id", "").strip() for row in rows]
        if any(not sample_id for sample_id in ids) or len(ids) != len(set(ids)):
            raise ValueError(f"accepted {split} evidence contains missing or duplicate sample IDs")
        dataset = train if split == "train" else val
        if ids != [row["sample_id"] for row in dataset.records]:
            raise ValueError(f"accepted {split} evidence sample order differs from the frozen manifest")
        if any(row.get("load_status") != "PASS" for row in rows):
            raise ValueError(f"accepted {split} evidence contains non-PASS rows")
        if any(row.get("hash_match") != "true" for row in rows):
            raise ValueError(f"accepted {split} evidence contains a hash mismatch")
        accepted_rows[split] = rows

    accepted_preflight_md = evidence_dir / "preflight_report.md"
    if "PASS" not in accepted_preflight_md.read_text(encoding="utf-8"):
        raise ValueError("accepted markdown report does not contain a PASS status")

    normalizer_path = evidence_dir / "audio_normalizer.json"
    normalizer = MaskedStandardizer.from_json(normalizer_path)
    expected_tokens = int(config["preprocessing"]["expected_valid_token_count"])
    expected_zero = int(config["preprocessing"]["expected_zero_variance_dimensions"])
    if normalizer.valid_token_count != expected_tokens:
        raise ValueError("accepted normalizer valid-token count differs from config")
    if normalizer.feature_dim != 2048:
        raise ValueError("accepted normalizer feature dimension is not 2048")
    if len(normalizer.zero_variance_indices) != expected_zero:
        raise ValueError("accepted normalizer zero-variance dimension count differs from config")
    if normalizer.source_manifest_sha256 != train.manifest_sha256:
        raise ValueError("accepted normalizer is not bound to the frozen manifest")

    reuse = {
        "status": "PASS",
        "accepted_feature_count": 556,
        "accepted_train_samples": len(accepted_rows["train"]),
        "accepted_val_samples": len(accepted_rows["val"]),
        "accepted_feature_load_failures": 0,
        "accepted_evidence_files": checks,
        "normalizer": {
            "path": str(normalizer_path),
            "sha256": sha256_file(normalizer_path),
            "valid_token_count": normalizer.valid_token_count,
            "feature_dim": normalizer.feature_dim,
            "zero_variance_dimensions": len(normalizer.zero_variance_indices),
            "source_manifest_sha256": normalizer.source_manifest_sha256,
        },
        "feature_reextraction": False,
        "full_feature_reaudit": False,
        "accepted_feature_evidence_reused": True,
    }
    return accepted_rows, normalizer_path, reuse


def audit_mini_batch(
    dataset: DistractionAudioDataset,
    *,
    count: int,
    output_path: Path,
    read_method: str,
) -> tuple[list[dict[str, str]], int]:
    rows: list[dict[str, str]] = []
    failures = 0
    selected = min(int(count), len(dataset))
    for index in range(selected):
        record = dataset.records[index]
        try:
            sample = dataset[index]
            arrays = sample["audio"]
            rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "subject_id": sample["subject_id"],
                    "session_id": sample["session_id"],
                    "split": sample["split"],
                    "feature_path": str(
                        Path(sample["feature_path"]).relative_to(dataset.audio_feature_root)
                    ),
                    "declared_sha256": sample["declared_sha256"],
                    "actual_sha256": sample["actual_sha256"],
                    "hash_match": "true",
                    "read_method": read_method,
                    "read_scope": f"1 NPZ; first {selected}/{len(dataset)} {dataset.split} records",
                    "arrays": "|".join(arrays),
                    "shape": f"{list(arrays['x'].shape)}",
                    "x_dtype": str(arrays["x"].dtype),
                    "finite": "true",
                    "valid_tokens": str(int(arrays["valid_mask"].sum())),
                    "coverage_ratio": f"{float(arrays['valid_mask'].mean()):.6f}",
                    "observed_fraction_min": f"{float(arrays['observed_fraction'].min()):.8f}",
                    "observed_fraction_max": f"{float(arrays['observed_fraction'].max()):.8f}",
                    "time_start_s": f"{float(arrays['time_s'][0]):.6f}",
                    "time_end_s": f"{float(arrays['time_s'][-1]):.6f}",
                    "support_start_s": f"{float(arrays['support_s'][0, 0]):.6f}",
                    "support_end_s": f"{float(arrays['support_s'][-1, 1]):.6f}",
                    "load_status": "PASS",
                    "error": "",
                }
            )
        except Exception as exc:  # retain the ID and continue the mini-batch audit
            failures += 1
            rows.append(
                {
                    "sample_id": record["sample_id"],
                    "subject_id": record["subject_id"],
                    "session_id": record["session_id"],
                    "split": record["split"],
                    "feature_path": record["audio_feature_path"],
                    "declared_sha256": record["audio_feature_sha256"],
                    "actual_sha256": "",
                    "hash_match": "false",
                    "read_method": read_method,
                    "read_scope": f"attempted 1 NPZ; first {selected}/{len(dataset)} {dataset.split} records",
                    "arrays": "",
                    "shape": "",
                    "x_dtype": "",
                    "finite": "false",
                    "valid_tokens": record["audio_valid_tokens"],
                    "coverage_ratio": record["audio_coverage_ratio"],
                    "observed_fraction_min": "",
                    "observed_fraction_max": "",
                    "time_start_s": "",
                    "time_end_s": "",
                    "support_start_s": "",
                    "support_end_s": "",
                    "load_status": "FAIL",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    fieldnames = list(rows[0]) if rows else []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows, failures

def model_from_config(config: Mapping[str, Any]) -> AudioGRUBaseline:
    model_cfg = config["model"]
    return AudioGRUBaseline(
        input_dim=int(model_cfg["input_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        dropout=float(model_cfg["dropout"]),
        num_classes=int(model_cfg["num_classes"]),
        pooling=str(model_cfg["pooling"]),
        bidirectional=bool(model_cfg["bidirectional"]),
    )


def parameter_abs_sum(model: torch.nn.Module) -> float:
    return float(sum(parameter.detach().abs().sum().item() for parameter in model.parameters()))


def move_inputs(inputs: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in inputs.items()}


def check_model_masking(model: AudioGRUBaseline, inputs: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    x = inputs["x"][:1].detach().clone()
    mask = inputs["valid_mask"][:1].detach().clone()
    if mask.shape[1] > 1:
        mask[0, 1] = False
        internal_x_a = x.clone()
        internal_x_a[0, 1] = 0.0
        internal_x_b = x.clone()
        internal_x_b[0, 1] = 1_000_000.0
        with torch.no_grad():
            first = model({"x": internal_x_a, "valid_mask": mask})["logits"]
            second = model({"x": internal_x_b, "valid_mask": mask})["logits"]
        torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
        internal_invariance = True
    else:
        internal_invariance = False

    tail_short_x = x[:, :4]
    tail_short_mask = torch.ones(1, 4, dtype=torch.bool, device=x.device)
    tail_padded_x = torch.cat((tail_short_x, torch.full_like(x[:, :2], 999_999.0)), dim=1)
    tail_padded_mask = torch.tensor(
        [[True, True, True, True, False, False]], dtype=torch.bool, device=x.device
    )
    with torch.no_grad():
        short = model({"x": tail_short_x, "valid_mask": tail_short_mask})["logits"]
        padded = model({"x": tail_padded_x, "valid_mask": tail_padded_mask})["logits"]
    torch.testing.assert_close(short, padded, rtol=0.0, atol=0.0)

    rejected_all_invalid = False
    try:
        with torch.no_grad():
            model({"x": x, "valid_mask": torch.zeros_like(mask)})
    except ValueError as exc:
        rejected_all_invalid = "at least one valid token" in str(exc)
    if not rejected_all_invalid:
        raise AssertionError("model did not reject an all-invalid sample")
    model.train(was_training)
    return {
        "internal_invalid_values_invariant": internal_invariance,
        "tail_padding_invariant": True,
        "all_invalid_rejected": True,
    }


def run_once(
    *,
    config: dict[str, Any],
    manifest: Path,
    audio_root: Path,
    release_record: Path,
    r1_pass: Path,
    r1_normalizer: Path,
    config_path: Path,
    output_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    config_hash = sha256_file(config_path)
    code_binding = validate_code_bindings(config)
    r1_pass_hash = sha256_file(r1_pass)
    expected_r1_pass_hash = str(config["release"]["r1_pass_sha256"])
    if r1_pass_hash != expected_r1_pass_hash:
        raise ValueError("R1_PASS.json SHA-256 differs from the configuration binding")

    r1 = read_json(r1_pass)
    if r1.get("release_version") != config["release"]["release_version"]:
        raise ValueError("R1_PASS.json release version differs from the configuration")
    manifest_hash = sha256_file(manifest)
    if r1.get("train_val_manifest_sha256") != manifest_hash:
        raise ValueError("R1_PASS.json does not bind the manifest")
    if manifest_hash != config["release"]["manifest_sha256"]:
        raise ValueError("config does not bind the manifest")
    release_hash = sha256_file(release_record)
    if release_hash != str(config["release"].get("release_record_sha256", release_hash)):
        raise ValueError("R1_DATA_FROZEN.json SHA-256 differs from the configuration binding")
    release = read_json(release_record)
    if release.get("status") != "R1_DATA_FROZEN" or release.get("data_frozen") is not True:
        raise ValueError("R1_DATA_FROZEN.json is not a frozen release record")

    # Constructing a Dataset validates the manifest schema and release bindings,
    # but does not open any NPZ. Only the deterministic mini batches below call
    # Dataset.__getitem__ and therefore read files.
    train = DistractionAudioDataset(
        manifest,
        audio_feature_root=audio_root,
        split="train",
        verify_feature_hashes=True,
        release_record=release_record,
        r1_pass=r1_pass,
    )
    val = DistractionAudioDataset(
        manifest,
        audio_feature_root=audio_root,
        split="val",
        verify_feature_hashes=True,
        release_record=release_record,
        r1_pass=r1_pass,
    )
    expected_counts = config["data"]
    if len(train) != int(expected_counts["expected_train_samples"]):
        raise ValueError("train sample count differs from config")
    if len(val) != int(expected_counts["expected_val_samples"]):
        raise ValueError("validation sample count differs from config")
    if len({row["subject_id"] for row in train.records}) != int(expected_counts["expected_train_subjects"]):
        raise ValueError("train subject count differs from config")
    if len({row["subject_id"] for row in val.records}) != int(expected_counts["expected_val_subjects"]):
        raise ValueError("validation subject count differs from config")

    accepted_rows, accepted_normalizer_path, evidence_reuse = validate_accepted_evidence(
        r1_normalizer.parent,
        config=config,
        train=train,
        val=val,
    )
    del accepted_rows
    copies = {
        "audio_normalizer.json": r1_normalizer,
        "accepted_audio_feature_checks_train.csv": r1_normalizer.parent / "audio_feature_checks_train.csv",
        "accepted_audio_feature_checks_val.csv": r1_normalizer.parent / "audio_feature_checks_val.csv",
        "accepted_preflight_report.json": r1_normalizer.parent / "preflight_report.json",
        "accepted_preflight_report.md": r1_normalizer.parent / "preflight_report.md",
    }
    for destination, source in copies.items():
        shutil.copy2(source, output_dir / destination)

    train_rows, train_failures = audit_mini_batch(
        train,
        count=MINI_BATCH_SIZE,
        output_path=output_dir / "mini_batch_checks_train.csv",
        read_method="DistractionAudioDataset.__getitem__ with SHA-256 verification",
    )
    val_rows, val_failures = audit_mini_batch(
        val,
        count=MINI_BATCH_SIZE,
        output_path=output_dir / "mini_batch_checks_val.csv",
        read_method="DistractionAudioDataset.__getitem__ with SHA-256 verification",
    )
    all_ids = [row["sample_id"] for row in (*train_rows, *val_rows)]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("duplicate sample IDs across the mini-batch read")
    if train_failures or val_failures:
        raise ValueError(f"mini-batch feature-load failures: {train_failures + val_failures}")

    # Reuse the accepted normalizer byte-for-byte; do not fit again.
    normalizer = MaskedStandardizer.from_json(output_dir / "audio_normalizer.json")
    if normalizer.valid_token_count != int(config["preprocessing"]["expected_valid_token_count"]):
        raise ValueError("accepted normalizer valid-token count differs from config")
    if normalizer.feature_dim != int(config["preprocessing"]["feature_dim"]):
        raise ValueError("accepted normalizer feature dimension differs from config")
    if len(normalizer.zero_variance_indices) != int(
        config["preprocessing"]["expected_zero_variance_dimensions"]
    ):
        raise ValueError("accepted normalizer zero-variance dimension count differs from config")
    if normalizer.source_manifest_sha256 != manifest_hash:
        raise ValueError("accepted normalizer is not bound to the frozen manifest")

    seed = int(config["training"]["seeds"][0])
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_from_config(config).to(device)
    model.train()

    train_samples = [train[index] for index in range(len(train_rows))]
    val_samples = [val[index] for index in range(len(val_rows))]
    raw_train = collate_distraction_audio_batch(train_samples)
    train_inputs = move_inputs(make_audio_model_inputs(raw_train, normalizer=normalizer), device)
    labels = raw_train["labels"].to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    before_update = model.proj[0].weight.detach().clone()
    optimizer.zero_grad(set_to_none=True)
    logits = model(train_inputs)["logits"]
    loss = torch.nn.functional.cross_entropy(logits, labels)
    if not torch.isfinite(loss).item():
        raise ValueError("preflight training loss is not finite")
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    gradient_abs_sum = float(sum(gradient.detach().abs().sum().item() for gradient in gradients))
    if not math.isfinite(gradient_abs_sum) or gradient_abs_sum == 0.0:
        raise ValueError("preflight gradients are non-finite or all zero")
    if not all(torch.isfinite(gradient).all().item() for gradient in gradients):
        raise ValueError("preflight gradient contains NaN or Inf")
    optimizer.step()
    parameter_changed = not torch.equal(before_update, model.proj[0].weight.detach())
    if not parameter_changed:
        raise ValueError("one-step AdamW update did not change model parameters")
    train_probabilities = torch.softmax(logits.detach(), dim=-1)
    if not torch.allclose(
        train_probabilities.sum(dim=1),
        torch.ones(train_probabilities.shape[0], device=device),
        rtol=0.0,
        atol=1e-5,
    ):
        raise ValueError("train probabilities do not sum to one")

    mask_checks = check_model_masking(model, train_inputs)
    params_before_val = parameter_abs_sum(model)
    model.eval()
    raw_val = collate_distraction_audio_batch(val_samples)
    val_inputs = move_inputs(make_audio_model_inputs(raw_val, normalizer=normalizer), device)
    with torch.no_grad():
        val_logits = model(val_inputs)["logits"]
        val_probabilities = torch.softmax(val_logits, dim=-1)
    params_after_val = parameter_abs_sum(model)
    if not math.isfinite(params_before_val) or params_before_val != params_after_val:
        raise ValueError("validation forward unexpectedly changed model parameters")
    if not torch.allclose(
        val_probabilities.sum(dim=1),
        torch.ones(val_probabilities.shape[0], device=device),
        rtol=0.0,
        atol=1e-5,
    ):
        raise ValueError("validation probabilities do not sum to one")

    checkpoint_path = output_dir / "preflight_checkpoint.pt"
    torch.save(model.state_dict(), checkpoint_path)
    reload_model = model_from_config(config).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    reload_model.load_state_dict(state_dict, strict=True)
    reload_model.eval()
    with torch.no_grad():
        expected_outputs = model(train_inputs)["logits"]
        reloaded_outputs = reload_model(train_inputs)["logits"]
    torch.testing.assert_close(reloaded_outputs, expected_outputs, rtol=0.0, atol=1e-6)
    reload_max_abs_diff = float((reloaded_outputs - expected_outputs).abs().max().item())

    finished_at = datetime.now(timezone.utc).isoformat()
    git_status = git_value("status", "--porcelain")
    return {
        "status": "PASS_PREFLIGHT_PENDING_PROJECT_OWNER",
        "scope": "dcpt_r2_audio_training_entry_revision_preflight",
        "formal_result": False,
        "review_method": "AI",
        "manual_review_performed": False,
        "r2_config_status": config["r2_config_status"],
        "seed_11_started": False,
        "formal_training_allowed": False,
        "test_accessed": False,
        "test_features_loaded": False,
        "test_metrics_evaluated": False,
        "data_freeze_modified": False,
        "feature_reextraction": False,
        "full_feature_reaudit": False,
        "accepted_feature_evidence_reused": True,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "config_id": config["config_id"],
        "config_sha256": config_hash,
        "r1_pass_path": str(r1_pass),
        "r1_pass_sha256": r1_pass_hash,
        "r1_pass_status": r1.get("status"),
        "release_version": r1.get("release_version"),
        "release_record_path": str(release_record),
        "release_record_sha256": release_hash,
        "manifest_path": str(manifest),
        "manifest_sha256": manifest_hash,
        "manifest_sha256_matches_r1_pass": True,
        "train_samples": len(train),
        "val_samples": len(val),
        "train_subjects": len({row["subject_id"] for row in train.records}),
        "val_subjects": len({row["subject_id"] for row in val.records}),
        "feature_files_read": len(train_rows) + len(val_rows),
        "feature_hashes_recomputed": len(train_rows) + len(val_rows),
        "accepted_feature_files_reused": 556,
        "feature_load_failures": train_failures + val_failures,
        "evidence_reuse": evidence_reuse,
        "mini_batch": {
            "selection": "first N records in frozen manifest order",
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "checks": {
                "train": str(output_dir / "mini_batch_checks_train.csv"),
                "val": str(output_dir / "mini_batch_checks_val.csv"),
            },
        },
        "normalization": {
            "status": "PASS",
            "loaded_from_accepted_evidence": True,
            "sha256": sha256_file(output_dir / "audio_normalizer.json"),
            "valid_token_count": normalizer.valid_token_count,
            "feature_dim": normalizer.feature_dim,
            "zero_variance_dimensions": len(normalizer.zero_variance_indices),
            "feature_reextraction_or_refit": False,
        },
        "one_step_preflight": {
            "device": str(device),
            "batch_samples": int(labels.shape[0]),
            "batch_shape": list(train_inputs["x"].shape),
            "loss": float(loss.detach().item()),
            "gradient_abs_sum": gradient_abs_sum,
            "parameter_changed": parameter_changed,
            "logits_all_finite": bool(torch.isfinite(logits).all().item()),
            "probabilities_row_sum_ok": True,
        },
        "validation_forward": {
            "batch_samples": int(val_logits.shape[0]),
            "logits_all_finite": bool(torch.isfinite(val_logits).all().item()),
            "parameters_unchanged": True,
            "formal_metrics_evaluated": False,
        },
        "mask_behavior": mask_checks,
        "checkpoint_reload": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "weights_only": True,
            "strict": True,
            "logits_max_abs_diff": reload_max_abs_diff,
        },
        "code": {
            "git_commit": git_value("rev-parse", "HEAD"),
            "git_status_porcelain": git_status,
            "git_worktree_clean": not bool(git_status),
        },
        "code_binding": code_binding,
        "environment": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": str(device),
        },
        "constraints": {
            "original_media_modified": False,
            "features_modified": False,
            "labels_modified": False,
            "split_modified": False,
            "mask_modified": False,
            "exclusions_modified": False,
            "full_training_run": False,
            "test_dataset_created": False,
            "github_operations_performed": False,
        },
    }

def render_markdown(report: Mapping[str, Any]) -> str:
    one = report["one_step_preflight"]
    reload = report["checkpoint_reload"]
    reuse = report["evidence_reuse"]
    mini = report["mini_batch"]
    lines = [
        "# DCPT R2 音频训练入口修订预检报告",
        "",
        f"- 结论状态：`{report['status']}`",
        f"- 配置：`{report['config_id']}`，SHA-256 `{report['config_sha256']}`",
        f"- 数据版本：`{report['release_version']}`，manifest SHA-256 `{report['manifest_sha256']}`",
        f"- R1 放行回执：`{report['r1_pass_status']}`，SHA-256 `{report['r1_pass_sha256']}`",
        f"- 已验收特征证据：`{reuse['accepted_feature_count']}` 条，"
        f"train `{reuse['accepted_train_samples']}` / val `{reuse['accepted_val_samples']}`；"
        "该证据复用而不重新提取或全量审计。",
        f"- 本次实际读取：train `{mini['train_samples']}` / val `{mini['val_samples']}`，"
        f"共 `{report['feature_files_read']}` 个 NPZ，逐文件重算 SHA-256。",
        "",
        "## 预检结果",
        "",
        f"- 训练集/验证集被试数：`{report['train_subjects']}` / `{report['val_subjects']}`。",
        f"- 标准化状态：直接加载已验收 train-only normalizer，"
        f"valid token `{report['normalization']['valid_token_count']}`，"
        f"零方差维 `{report['normalization']['zero_variance_dimensions']}`，未重新拟合。",
        f"- 单批次前向/反向/AdamW 更新：batch `{one['batch_samples']}`，"
        f"loss `{one['loss']:.6f}`，梯度非零且有限，参数已更新。",
        f"- 验证集单次前向：batch `{report['validation_forward']['batch_samples']}`，参数未更新。",
        f"- 严格 `weights_only=True` 重载：PASS，logits 最大绝对差 "
        f"`{reload['logits_max_abs_diff']:.3g}`。",
        "- 内部无效位置、尾部 padding、全无效样本拒绝：PASS。",
        "",
        "## 状态与边界",
        "",
        "- `review_method=AI`",
        "- `manual_review_performed=false`",
        f"- `r2_config_status={report['r2_config_status']}`",
        "- `seed_11_started=false`",
        "- `formal_training_allowed=false`",
        "- `test_accessed=false`",
        "- `test_features_loaded=false`",
        "- `test_metrics_evaluated=false`",
        "- `feature_reextraction=false`",
        "- `full_feature_reaudit=false`",
        "",
        "本报告只证明音频训练入口、配置和真实小批次预检可运行，"
        "不构成正式训练结果、R2 通过或数据冻结变更。须由李坤洋签发 "
        "`R2_CONFIG_CONFIRMED` 后，才可启动 seed 11。",
        "",
        "## 代码与逐 ID 记录",
        "",
        f"- 代码提交：`{report['code']['git_commit']}`",
        f"- 工作树 clean：`{str(report['code']['git_worktree_clean']).lower()}`",
        f"- 训练小批次逐 ID 检查：`{mini['checks']['train']}`",
        f"- 验证小批次逐 ID 检查：`{mini['checks']['val']}`",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--audio-feature-root", required=True, type=Path)
    parser.add_argument("--release-record", required=True, type=Path)
    parser.add_argument("--r1-pass", required=True, type=Path)
    parser.add_argument("--r1-normalizer", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)

    config = read_json(args.config)
    validate_config(config)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory must be empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    report = run_once(
        config=config,
        manifest=args.manifest,
        audio_root=args.audio_feature_root,
        release_record=args.release_record,
        r1_pass=args.r1_pass,
        r1_normalizer=args.r1_normalizer,
        config_path=args.config,
        output_dir=args.output_dir,
        device=device,
    )
    shutil.copy2(args.config, args.output_dir / "submitted_config.json")
    shutil.copy2(args.r1_pass, args.output_dir / "R1_PASS.json")
    shutil.copy2(args.release_record, args.output_dir / "R1_DATA_FROZEN.json")
    write_json(args.output_dir / "preflight_report.json", report)
    (args.output_dir / "preflight_report.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
