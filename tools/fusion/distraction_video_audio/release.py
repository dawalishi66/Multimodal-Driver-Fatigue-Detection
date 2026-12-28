"""Shared release checks for the DCPT train/val entry points."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from driver_state.data.distraction_video_audio import DistractionVideoAudioDataset

INTERFACE_COMMIT = "aa34178b1a6aef14ad8d3eedcf8088bec5a70c77"
FEATURE_VERSIONS = {"video": "r3d18_kinetics400_v1", "audio": "panns_cnn14_16k_v1"}
REPOSITORY = Path(__file__).resolve().parents[3]
CONFIG_ROOT = REPOSITORY / "configs" / "fusion" / "distraction_video_audio"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain an object")
    return data


def open_release(data_root: Path, interface_record: Path):
    interface = read_json(interface_record)
    if (
        interface.get("status") != "R1_INTERFACE_READY"
        or interface.get("R1_INTERFACE_READY") is not True
        or interface.get("R1_DATA_FROZEN") is not True
        or interface.get("code_commit") != INTERFACE_COMMIT
        or interface.get("release_version") != "dcpt_video_audio_v1"
        or interface.get("test_locked") is not True
        or interface.get("authorized_scope") != "R1 real train/val model G2 smoke only"
    ):
        raise ValueError("R1_INTERFACE_READY must approve interface aa34178")

    frozen_path = data_root / "R1_DATA_FROZEN.json"
    frozen = read_json(frozen_path)
    if sha256(frozen_path) != interface.get("data_freeze_record_sha256"):
        raise ValueError("interface approval refers to another freeze record")
    if (
        frozen.get("data_frozen") is not True
        or frozen.get("release_version") != "dcpt_video_audio_v1"
        or frozen.get("test_features_included") is not False
        or frozen.get("p04_acceptance_status") != "P04_PASS_CLIP_LEVEL"
    ):
        raise ValueError("expected the formal DCPT train/val v1 frozen release")
    p04_path = data_root / "P04_CLIP_LEVEL_ACCEPTANCE.json"
    if sha256(p04_path) != frozen.get("p04_acceptance_sha256"):
        raise ValueError("P04 acceptance checksum mismatch")
    manifest_name = frozen["train_val_manifest"]
    if Path(manifest_name).name != manifest_name:
        raise ValueError("expected a single train/val manifest filename")
    manifest = data_root / manifest_name
    datasets = {}
    for split in ("train", "val"):
        dataset = DistractionVideoAudioDataset(
            manifest, video_feature_root=data_root / "video",
            audio_feature_root=data_root / "audio", split=split,
            release_record=frozen_path,
        )
        if len(dataset) != frozen.get(f"{split}_samples"):
            raise ValueError(f"{split} count differs from the frozen release")
        for modality in FEATURE_VERSIONS:
            directory = f"{modality}_features_v1"
            if any(directory not in Path(row[f"{modality}_feature_path"]).parts
                   for row in dataset.records):
                raise ValueError(f"unexpected {modality} feature directory")
        datasets[split] = dataset

    manifest_hash = datasets["train"].manifest_sha256
    if interface.get("train_val_manifest_sha256") != manifest_hash:
        raise ValueError("interface approval refers to another manifest")
    if interface.get("train_val") != {split: len(data) for split, data in datasets.items()}:
        raise ValueError("interface approval sample counts differ from the manifest")
    if interface.get("feature_versions", FEATURE_VERSIONS) != FEATURE_VERSIONS:
        raise ValueError("interface approval refers to other feature versions")
    return datasets, {
        "interface_commit": INTERFACE_COMMIT,
        "interface_record_sha256": sha256(interface_record),
        "frozen_record_sha256": sha256(frozen_path),
        "p04_acceptance_sha256": sha256(p04_path),
        "train_val_manifest_sha256": manifest_hash,
        "feature_versions": FEATURE_VERSIONS,
        "train_samples": len(datasets["train"]),
        "val_samples": len(datasets["val"]),
    }
