"""Audio-only access to the frozen DCPT train/validation release.

The formal audio baseline must not construct a video stream or open any test
row. This module therefore has a deliberately narrower contract than the
shared video/audio fusion Dataset: it validates the frozen manifest, rehashes
and loads only the declared audio NPZ, and exposes the standard five arrays as
the model input.
"""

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

AUDIO_ARRAY_FIELDS = ("x", "time_s", "valid_mask", "support_s", "observed_fraction")
AUDIO_SHAPE = (5, 2048)
AUDIO_DTYPES = {
    "x": np.dtype("float32"),
    "time_s": np.dtype("float64"),
    "valid_mask": np.dtype("bool"),
    "support_s": np.dtype("float64"),
    "observed_fraction": np.dtype("float32"),
}
SYNC_STATUS = "publisher_tor_clip_verified"
RELEASE_VERSION = "dcpt_video_audio_v1"
FEATURE_VERSION = "panns_cnn14_16k_v1"


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path | str) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _validate_r1_pass(data: Mapping[str, Any], *, manifest_sha256: str) -> None:
    if data.get("status") != "R1_PASS":
        raise ValueError("R1 approval record does not have status R1_PASS")
    if data.get("stage") != "R1":
        raise ValueError("R1 approval record has the wrong stage")
    if data.get("release_version") != RELEASE_VERSION:
        raise ValueError("R1 approval record refers to another release")
    if data.get("train_val_manifest_sha256") != manifest_sha256:
        raise ValueError("R1 approval record refers to another manifest")
    if data.get("train_val") != {"train": 411, "val": 145}:
        raise ValueError("R1 approval record has unexpected train/val counts")
    if data.get("test_locked") is not True:
        raise ValueError("R1 approval record must keep test locked")
    if data.get("R1_DATA_FROZEN") is not True:
        raise ValueError("R1 approval record must confirm frozen data")
    if data.get("feature_versions", {}).get("audio") != FEATURE_VERSION:
        raise ValueError("R1 approval record has another audio feature version")
    if data.get("r2_config_approvals_issued") is not False:
        raise ValueError("preflight must not be run after an unexpected R2 approval state")


def _validate_frozen_record(data: Mapping[str, Any], *, manifest_sha256: str) -> None:
    if data.get("status") != "R1_DATA_FROZEN" or data.get("data_frozen") is not True:
        raise ValueError("release record does not confirm frozen data")
    if data.get("release_version") != RELEASE_VERSION:
        raise ValueError("release record refers to another release")
    if data.get("train_val_manifest_sha256") != manifest_sha256:
        raise ValueError("release record refers to another manifest")
    if data.get("test_features_included") is not False:
        raise ValueError("release record must exclude test features")


def _resolve_audio_path(root: Path, value: str) -> Path:
    text = str(value).replace("\\", "/").strip()
    relative = Path(text)
    if not text or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe audio_feature_path: {value!r}")
    resolved = (root / relative).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"audio_feature_path escapes its root: {value!r}") from exc
    return resolved

def _read_manifest_rows(
    data: bytes,
    *,
    split: str,
    sync_status: str = SYNC_STATUS,
) -> list[dict[str, str]]:
    """Parse the frozen pair manifest and return only the requested split."""
    with io.StringIO(data.decode("utf-8-sig"), newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = tuple(reader.fieldnames or ())
        if fields != TRAIN_VAL_FIELDS:
            raise ValueError("train/validation manifest columns differ from the frozen contract")
        all_rows = list(reader)

    seen: set[str] = set()
    split_by_subject: dict[str, str] = {}
    selected: list[dict[str, str]] = []
    for row in all_rows:
        sample_id = row["sample_id"].strip()
        subject_id = row["subject_id"].strip()
        if not sample_id or not subject_id or not row["session_id"].strip():
            raise ValueError("sample_id, subject_id and session_id must be non-empty")
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id in pair manifest: {sample_id}")
        seen.add(sample_id)
        row_split = row["split"]
        if row_split == "test":
            raise ValueError("test row found in train/validation manifest")
        if row_split not in {"train", "val"}:
            raise ValueError(f"invalid split in pair manifest: {row_split!r}")
        if split_by_subject.setdefault(subject_id, row_split) != row_split:
            raise ValueError(f"{subject_id}: subject crosses train/validation splits")
        if row["label_scheme"] != DCPT_LABEL_SCHEME:
            raise ValueError(f"{sample_id}: wrong label scheme")
        if (int(row["label_id"]), row["label_class"]) != dcpt_formal_label(row["task_id"]):
            raise ValueError(f"{sample_id}: task/label ID/class mismatch")
        if row["feature_pair_valid"].strip().lower() != "true":
            raise ValueError(f"{sample_id}: invalid feature pair leaked into model manifest")
        if row["sync_status"] != sync_status:
            raise ValueError(f"{sample_id}: unexpected sync status")
        if len(row["audio_feature_sha256"]) != 64:
            raise ValueError(f"{sample_id}: audio_feature_sha256 is not SHA-256 length")
        if row["audio_feature_shape"].replace(" ", "") != "[5,2048]":
            raise ValueError(f"{sample_id}: audio_feature_shape is not [5,2048]")
        valid_tokens = int(row["audio_valid_tokens"])
        if not 1 <= valid_tokens <= AUDIO_SHAPE[0]:
            raise ValueError(f"{sample_id}: audio_valid_tokens must be in [1,5]")
        coverage = float(row["audio_coverage_ratio"])
        if not 0.0 <= coverage <= 1.0:
            raise ValueError(f"{sample_id}: audio_coverage_ratio must be in [0,1]")
        if row_split == split:
            selected.append(row)
    if not selected:
        raise ValueError(f"pair manifest has no {split} rows")
    return selected


def _validate_audio_arrays(
    path: Path,
    *,
    sample_id: str,
    declared_sha256: str,
    declared_valid_tokens: int,
    declared_coverage_ratio: float,
    verify_hash: bool = True,
) -> tuple[dict[str, np.ndarray], str]:
    """Load and validate exactly the five standard audio arrays."""
    actual_sha256 = sha256_file(path)
    if verify_hash and actual_sha256.lower() != declared_sha256.lower():
        raise ValueError(f"{sample_id}: audio feature hash mismatch")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(AUDIO_ARRAY_FIELDS):
                raise ValueError(
                    f"{sample_id}: audio feature must contain exactly "
                    f"{sorted(AUDIO_ARRAY_FIELDS)}"
                )
            arrays = {name: np.asarray(archive[name]).copy() for name in AUDIO_ARRAY_FIELDS}
    except (OSError, EOFError) as exc:
        raise ValueError(f"{sample_id}: cannot load audio feature file {path}") from exc

    expected_shapes = {
        "x": AUDIO_SHAPE,
        "time_s": (AUDIO_SHAPE[0],),
        "valid_mask": (AUDIO_SHAPE[0],),
        "support_s": (AUDIO_SHAPE[0], 2),
        "observed_fraction": (AUDIO_SHAPE[0],),
    }
    for name in AUDIO_ARRAY_FIELDS:
        value = arrays[name]
        if value.dtype != AUDIO_DTYPES[name] or value.shape != expected_shapes[name]:
            raise ValueError(
                f"{sample_id}:{name} expected {AUDIO_DTYPES[name]}{expected_shapes[name]}, "
                f"got {value.dtype}{value.shape}"
            )
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            raise ValueError(f"{sample_id}:{name} contains NaN or Inf")

    mask = arrays["valid_mask"]
    if not mask.any():
        raise ValueError(f"{sample_id}: audio feature contains no valid token")
    if int(mask.sum()) != declared_valid_tokens:
        raise ValueError(f"{sample_id}: valid_mask count disagrees with manifest")
    if abs(float(mask.mean()) - declared_coverage_ratio) > 1e-6:
        raise ValueError(f"{sample_id}: coverage ratio disagrees with valid_mask")
    time_s = arrays["time_s"]
    if not np.all(np.diff(time_s) > 0):
        raise ValueError(f"{sample_id}:time_s must be strictly increasing")
    support = arrays["support_s"]
    if not (
        np.all(support[:, 0] >= 0.0)
        and np.all(support[:, 1] <= 10.0)
        and np.all(support[:, 1] > support[:, 0])
        and np.all(time_s > support[:, 0])
        and np.all(time_s < support[:, 1])
    ):
        raise ValueError(f"{sample_id}: time/support must be sample-relative within 0..10s")
    observed = arrays["observed_fraction"]
    if not np.all((observed >= 0.0) & (observed <= 1.0)):
        raise ValueError(f"{sample_id}:observed_fraction must be in [0,1]")
    return arrays, actual_sha256


class DistractionAudioDataset:
    """Audio-only view of the frozen train/validation release.

    Video paths in the pair manifest are intentionally ignored. Splitting test
    access out of this class makes it impossible for an audio training loop to
    instantiate a test Dataset by accident.
    """

    def __init__(
        self,
        manifest: Path | str,
        *,
        audio_feature_root: Path | str,
        split: str,
        verify_feature_hashes: bool = True,
        release_record: Path | str | None = None,
        r1_pass: Path | str | None = None,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError("Audio Dataset permits only train or val; test is locked")
        self.manifest_path = Path(manifest)
        self.audio_feature_root = Path(audio_feature_root)
        self.split = split
        self.verify_feature_hashes = bool(verify_feature_hashes)
        manifest_data = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(manifest_data).hexdigest()
        if release_record is not None:
            _validate_frozen_record(
                _read_json(release_record), manifest_sha256=self.manifest_sha256
            )
        if r1_pass is not None:
            _validate_r1_pass(_read_json(r1_pass), manifest_sha256=self.manifest_sha256)
        self.records = _read_manifest_rows(manifest_data, split=split)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        feature_path = _resolve_audio_path(
            self.audio_feature_root, row["audio_feature_path"]
        )
        if not feature_path.is_file():
            raise ValueError(f"{row['sample_id']}: missing audio feature file")
        audio, actual_sha256 = _validate_audio_arrays(
            feature_path,
            sample_id=row["sample_id"],
            declared_sha256=row["audio_feature_sha256"],
            declared_valid_tokens=int(row["audio_valid_tokens"]),
            declared_coverage_ratio=float(row["audio_coverage_ratio"]),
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
            "feature_path": str(feature_path),
            "declared_sha256": row["audio_feature_sha256"].lower(),
            "actual_sha256": actual_sha256,
            "audio": audio,
        }


def collate_distraction_audio_batch(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Stack raw audio streams while preserving sample identity and hashes."""
    if not samples:
        raise ValueError("cannot collate an empty audio batch")
    import torch

    manifests = {sample.get("manifest_sha256") for sample in samples}
    if len(manifests) != 1:
        raise ValueError("cannot collate samples from different manifests")
    return {
        "sample_id": [str(sample["sample_id"]) for sample in samples],
        "subject_id": [str(sample["subject_id"]) for sample in samples],
        "session_id": [str(sample["session_id"]) for sample in samples],
        "split": [str(sample["split"]) for sample in samples],
        "label_class": [str(sample["label_class"]) for sample in samples],
        "manifest_sha256": manifests.pop(),
        "labels": torch.tensor([int(sample["label_id"]) for sample in samples], dtype=torch.long),
        "audio": {
            name: torch.from_numpy(
                np.stack([np.asarray(sample["audio"][name]) for sample in samples])
            )
            for name in AUDIO_ARRAY_FIELDS
        },
    }


def fit_audio_normalizer(train: DistractionAudioDataset) -> MaskedStandardizer:
    """Fit the shared masked z-score state on train valid tokens only."""
    if train.split != "train":
        raise ValueError("audio normalization may only be fitted on the train split")
    return MaskedStandardizer.fit_dataset_modality(
        train,
        modality="audio",
        feature_names=tuple(f"audio_{index}" for index in range(AUDIO_SHAPE[1])),
    )


def make_audio_model_inputs(
    batch: Mapping[str, Any],
    *,
    normalizer: MaskedStandardizer,
) -> dict[str, Any]:
    """Normalize one raw batch at the model boundary."""
    manifest_sha256 = batch.get("manifest_sha256")
    if not manifest_sha256:
        raise ValueError("audio model inputs require a manifest-bound batch")
    if (
        normalizer.version != "masked_zscore_v1"
        or normalizer.fitted_split != "train"
        or normalizer.source_manifest_sha256 != manifest_sha256
        or normalizer.feature_dim != AUDIO_SHAPE[1]
    ):
        raise ValueError("audio normalizer does not match the batch manifest and feature dimension")
    stream = batch["audio"]
    return {
        "x": normalizer.transform_tensor(stream["x"], stream["valid_mask"]),
        "valid_mask": stream["valid_mask"],
        "time_s": stream["time_s"],
    }
