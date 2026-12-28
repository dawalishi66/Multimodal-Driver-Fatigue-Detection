"""Test-locked DCPT video/audio Dataset and collate contract."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from driver_state.constants import DCPT_LABEL_SCHEME, dcpt_formal_label
from driver_state.data.distraction_pairing import TRAIN_VAL_FIELDS
from driver_state.data.normalization import MaskedStandardizer

ARRAY_FIELDS = {"x", "time_s", "valid_mask", "support_s", "observed_fraction"}
EXPECTED_SHAPES = {"video": (10, 512), "audio": (5, 2048)}
EXPECTED_DTYPES = {
    "x": np.dtype("float32"),
    "time_s": np.dtype("float64"),
    "valid_mask": np.dtype("bool"),
    "support_s": np.dtype("float64"),
    "observed_fraction": np.dtype("float32"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_feature(root: Path, value: str) -> Path:
    relative = Path(value.replace("\\", "/"))
    if not value or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe feature path: {value!r}")
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"feature path escapes its root: {value!r}") from exc
    return resolved


def _load_npz(
    path: Path,
    *,
    modality: str,
    declared_sha256: str,
    verify_hash: bool,
) -> dict[str, np.ndarray]:
    if verify_hash and _sha256(path).lower() != declared_sha256.lower():
        raise ValueError(f"{modality} feature hash mismatch: {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != ARRAY_FIELDS:
            raise ValueError(f"{modality} feature must contain exactly five standard arrays")
        arrays = {name: np.asarray(archive[name]).copy() for name in ARRAY_FIELDS}
    expected_t, expected_d = EXPECTED_SHAPES[modality]
    expected_shapes = {
        "x": (expected_t, expected_d),
        "time_s": (expected_t,),
        "valid_mask": (expected_t,),
        "support_s": (expected_t, 2),
        "observed_fraction": (expected_t,),
    }
    for name, expected_shape in expected_shapes.items():
        value = arrays[name]
        if value.dtype != EXPECTED_DTYPES[name] or value.shape != expected_shape:
            raise ValueError(
                f"{modality}:{name} expected {EXPECTED_DTYPES[name]}{expected_shape}, "
                f"got {value.dtype}{value.shape}"
            )
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            raise ValueError(f"{modality}:{name} contains NaN or Inf")
    if not arrays["valid_mask"].any():
        raise ValueError(f"{modality} contains no valid token")
    if not np.all(np.diff(arrays["time_s"]) > 0):
        raise ValueError(f"{modality}:time_s must be strictly increasing")
    support = arrays["support_s"]
    if not (
        np.all(support[:, 0] >= 0)
        and np.all(support[:, 1] <= 10)
        and np.all(support[:, 1] > support[:, 0])
        and np.all(arrays["time_s"] > support[:, 0])
        and np.all(arrays["time_s"] < support[:, 1])
    ):
        raise ValueError(f"{modality}: time/support must be sample-relative within 0..10s")
    observed = arrays["observed_fraction"]
    if not np.all((observed >= 0) & (observed <= 1)):
        raise ValueError(f"{modality}:observed_fraction must be in [0,1]")
    return arrays


def _read_manifest(data: bytes, *, split: str, sync_status: str) -> list[dict[str, str]]:
    with io.StringIO(data.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = tuple(reader.fieldnames or ())
        if fields != TRAIN_VAL_FIELDS:
            raise ValueError("train/validation manifest columns differ from the frozen candidate contract")
        all_rows = list(reader)
    seen: set[str] = set()
    split_by_subject: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    for row in all_rows:
        sample_id = row["sample_id"]
        subject_id = row["subject_id"]
        if not all((sample_id.strip(), subject_id.strip(), row["session_id"].strip())):
            raise ValueError("sample_id, subject_id and session_id must be non-empty")
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id in pair manifest: {sample_id}")
        seen.add(sample_id)
        if row["split"] == "test":
            raise ValueError("test row found in train/validation candidate manifest")
        if row["split"] not in {"train", "val"}:
            raise ValueError(f"invalid split in pair manifest: {row['split']!r}")
        if split_by_subject.setdefault(subject_id, row["split"]) != row["split"]:
            raise ValueError(f"{subject_id}: subject crosses train/validation splits")
        if row["label_scheme"] != DCPT_LABEL_SCHEME:
            raise ValueError(f"{sample_id}: wrong label scheme")
        if (int(row["label_id"]), row["label_class"]) != dcpt_formal_label(row["task_id"]):
            raise ValueError(f"{sample_id}: task/label ID/class mismatch")
        if row["feature_pair_valid"].lower() != "true":
            raise ValueError(f"{sample_id}: invalid feature pair leaked into model manifest")
        if row["sync_status"] != sync_status:
            raise ValueError(f"{sample_id}: unexpected sync status")
        if row["split"] == split:
            rows.append(row)
    if not rows:
        raise ValueError(f"pair manifest has no {split} rows")
    return rows


class DistractionVideoAudioDataset:
    """Load declared train/validation pairs while keeping test inaccessible."""

    def __init__(
        self,
        manifest: Path | str,
        *,
        video_feature_root: Path | str,
        audio_feature_root: Path | str,
        split: str,
        verify_feature_hashes: bool = True,
        release_record: Path | str | None = None,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError("Dataset permits only train or val; test is locked")
        self.manifest_path = Path(manifest)
        self.video_feature_root = Path(video_feature_root)
        self.audio_feature_root = Path(audio_feature_root)
        self.split = split
        self.verify_feature_hashes = bool(verify_feature_hashes)
        manifest_data = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(manifest_data).hexdigest()
        sync_status = "pending_p04_manual_signoff"
        if release_record is not None:
            release = json.loads(Path(release_record).read_text(encoding="utf-8-sig"))
            if (
                release.get("status") != "R1_DATA_FROZEN"
                or release.get("train_val_manifest_sha256") != self.manifest_sha256
                or release.get("p04_sync_scope") != "publisher_tor_clip"
            ):
                raise ValueError("release record must authorize this exact train/val manifest")
            sync_status = "publisher_tor_clip_verified"
        self.records = _read_manifest(manifest_data, split=split, sync_status=sync_status)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        streams: dict[str, dict[str, np.ndarray]] = {}
        for modality, root in (
            ("video", self.video_feature_root),
            ("audio", self.audio_feature_root),
        ):
            feature_path = _resolve_feature(root, row[f"{modality}_feature_path"])
            streams[modality] = _load_npz(
                feature_path,
                modality=modality,
                declared_sha256=row[f"{modality}_feature_sha256"],
                verify_hash=self.verify_feature_hashes,
            )
        return {
            "sample_id": row["sample_id"],
            "subject_id": row["subject_id"],
            "session_id": row["session_id"],
            "split": row["split"],
            "manifest_sha256": self.manifest_sha256,
            "label_id": int(row["label_id"]),
            "label_class": row["label_class"],
            "video": streams["video"],
            "audio": streams["audio"],
        }


def collate_distraction_video_audio_batch(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack the raw five-array streams for inspection and model adaptation."""
    if not samples:
        raise ValueError("cannot collate an empty batch")
    import torch

    manifests = {sample.get("manifest_sha256") for sample in samples}
    if len(manifests) != 1:
        raise ValueError("cannot collate samples from different manifests")
    batch: dict[str, Any] = {
        "sample_id": [str(sample["sample_id"]) for sample in samples],
        "subject_id": [str(sample["subject_id"]) for sample in samples],
        "session_id": [str(sample["session_id"]) for sample in samples],
        "split": [str(sample["split"]) for sample in samples],
        "manifest_sha256": manifests.pop(),
        "labels": torch.tensor([int(sample["label_id"]) for sample in samples], dtype=torch.long),
    }
    for modality in ("video", "audio"):
        batch[modality] = {
            name: torch.from_numpy(
                np.stack([np.asarray(sample[modality][name]) for sample in samples])
            )
            for name in ARRAY_FIELDS
        }
    return batch


def fit_distraction_normalizers(
    train: DistractionVideoAudioDataset,
) -> dict[str, MaskedStandardizer]:
    """Fit one train-only standardizer per modality for reuse across splits."""
    return {
        modality: MaskedStandardizer.fit_dataset_modality(
            train,
            modality=modality,
            feature_names=tuple(f"{modality}_{index}" for index in range(dimension)),
        )
        for modality, (_, dimension) in EXPECTED_SHAPES.items()
    }


def make_distraction_model_inputs(
    batch: Mapping[str, Any],
    *,
    normalizers: Mapping[str, MaskedStandardizer] | None = None,
) -> dict[str, dict[str, Any]]:
    """Normalize at the model boundary while preserving the raw audit batch."""
    if normalizers is None or set(normalizers) != set(EXPECTED_SHAPES):
        raise ValueError("DCPT model inputs require video and audio train-fitted normalizers")
    manifest_sha256 = batch.get("manifest_sha256")
    if not manifest_sha256:
        raise ValueError("DCPT model inputs require a batch bound to its source manifest")
    inputs = {}
    for modality, (_, dimension) in EXPECTED_SHAPES.items():
        normalizer = normalizers[modality]
        if (
            normalizer.version != "masked_zscore_v1"
            or normalizer.fitted_split != "train"
            or normalizer.source_manifest_sha256 != manifest_sha256
            or normalizer.feature_dim != dimension
            or len(normalizer.scale) != dimension
        ):
            raise ValueError(f"{modality}: normalizer does not match the batch manifest and modality")
        stream = batch[modality]
        inputs[modality] = {
            "x": normalizer.transform_tensor(stream["x"], stream["valid_mask"]),
            "valid_mask": stream["valid_mask"],
            "time_s": stream["time_s"],
        }
    return inputs


def validate_real_feature_package(
    manifest: Path | str,
    *,
    video_feature_root: Path | str,
    audio_feature_root: Path | str,
    release_record: Path | str | None = None,
    check_normalization: bool = False,
) -> dict[str, Any]:
    """Rehash and load every train/validation feature without model evaluation."""
    datasets = {
        split: DistractionVideoAudioDataset(
            manifest,
            video_feature_root=video_feature_root,
            audio_feature_root=audio_feature_root,
            split=split,
            verify_feature_hashes=True,
            release_record=release_record,
        )
        for split in ("train", "val")
    }
    normalizers = fit_distraction_normalizers(datasets["train"]) if check_normalization else None
    batch_size = 16
    for dataset in datasets.values():
        for start in range(0, len(dataset), batch_size):
            samples = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
            if normalizers is not None:
                batch = collate_distraction_video_audio_batch(samples)
                make_distraction_model_inputs(batch, normalizers=normalizers)
    report: dict[str, Any] = {
        "status": "PASS",
        "scope": "dcpt_video_audio_real_feature_loading",
        "formal_result": False,
        "train_samples": len(datasets["train"]),
        "val_samples": len(datasets["val"]),
        "train_subjects": len({row["subject_id"] for row in datasets["train"].records}),
        "val_subjects": len({row["subject_id"] for row in datasets["val"].records}),
        "video_shape": list(EXPECTED_SHAPES["video"]),
        "audio_shape": list(EXPECTED_SHAPES["audio"]),
        "feature_hashes_recomputed": True,
        "test_manifest_accessed": False,
        "test_features_loaded": False,
        "model_loaded": False,
        "metrics_evaluated": False,
        "p04_manual_sync_complete": False,
    }
    if normalizers is not None:
        report["normalization"] = {
            "status": "PASS",
            "method": "masked_zscore_v1",
            "fitted_split": "train",
            "source_manifest_sha256": datasets["train"].manifest_sha256,
            "applied_samples": {split: len(dataset) for split, dataset in datasets.items()},
            "valid_fit_tokens": {
                modality: normalizer.valid_token_count for modality, normalizer in normalizers.items()
            },
        }
    return report
