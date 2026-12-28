"""Synthetic Dataset/collate checks for the DCPT fusion interface."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from driver_state.data.distraction_pairing import TRAIN_VAL_FIELDS
from driver_state.data.distraction_video_audio import (
    DistractionVideoAudioDataset,
    collate_distraction_video_audio_batch,
    fit_distraction_normalizers,
    make_distraction_model_inputs,
    validate_real_feature_package,
)


def test_formal_manifest_requires_release_bound_to_bytes(tmp_path: Path) -> None:
    manifest, video_root, audio_root = _package(tmp_path)
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace(
            "pending_p04_manual_signoff", "publisher_tor_clip_verified"
        ),
        encoding="utf-8",
    )
    kwargs = dict(video_feature_root=video_root, audio_feature_root=audio_root, split="train")
    with pytest.raises(ValueError, match="unexpected sync status"):
        DistractionVideoAudioDataset(manifest, **kwargs)
    release = tmp_path / "release.json"
    release.write_text(json.dumps({
        "status": "R1_DATA_FROZEN",
        "train_val_manifest_sha256": _sha256(manifest),
        "p04_sync_scope": "publisher_tor_clip",
    }), encoding="utf-8")
    assert len(DistractionVideoAudioDataset(manifest, release_record=release, **kwargs)) == 1
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="authorize this exact"):
        DistractionVideoAudioDataset(manifest, release_record=release, **kwargs)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_feature(path: Path, *, steps: int, dimension: int, shift: float = 0, masked: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    edges = np.linspace(0, 10, steps + 1, dtype=np.float64)
    x = np.arange(steps * dimension, dtype=np.float32).reshape(steps, dimension) + shift
    mask = np.ones(steps, dtype=bool)
    if masked:
        mask[1] = False
        x[1] = 1e6
    np.savez_compressed(
        path,
        x=x,
        time_s=(edges[:-1] + edges[1:]) / 2,
        valid_mask=mask,
        support_s=np.column_stack((edges[:-1], edges[1:])),
        observed_fraction=mask.astype(np.float32),
    )


def _package(
    tmp_path: Path, *, include_test: bool = False, normalization_probe: bool = False
) -> tuple[Path, Path, Path]:
    video_root = tmp_path / "video"
    audio_root = tmp_path / "audio"
    rows: list[dict[str, object]] = []
    specs = [
        ("01_P01_train", "P01", "train"),
        ("01_P02_val", "P02", "val"),
    ]
    if include_test:
        specs.append(("01_P03_test", "P03", "test"))
    for sample_id, subject, split in specs:
        video_rel = Path("processed/video_features_v1") / f"{sample_id}.npz"
        audio_rel = Path("audio_features_v1") / f"{sample_id}.npz"
        video_path = video_root / video_rel
        audio_path = audio_root / audio_rel
        shift = 65_536.0 if normalization_probe and split == "val" else 0.0
        _write_feature(video_path, steps=10, dimension=512, shift=shift, masked=normalization_probe)
        _write_feature(audio_path, steps=5, dimension=2048, shift=shift, masked=normalization_probe)
        rows.append(
            {
                "sample_id": sample_id,
                "subject_id": subject,
                "session_id": f"{subject}_20260101_1200_00",
                "split": split,
                "task_id": "01",
                "label_id": 0,
                "label_class": "No task",
                "label_scheme": "dcpt_video_6c_v1",
                "video_feature_path": video_rel.as_posix(),
                "video_feature_sha256": _sha256(video_path),
                "video_feature_shape": "[10,512]",
                "video_coverage_ratio": "0.900000" if normalization_probe else "1.000000",
                "video_valid_tokens": 9 if normalization_probe else 10,
                "audio_feature_path": audio_rel.as_posix(),
                "audio_feature_sha256": _sha256(audio_path),
                "audio_feature_shape": "[5,2048]",
                "audio_coverage_ratio": "0.800000" if normalization_probe else "1.000000",
                "audio_valid_tokens": 4 if normalization_probe else 5,
                "feature_pair_valid": "true",
                "sync_status": "pending_p04_manual_signoff",
            }
        )
    manifest = tmp_path / "pairs.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRAIN_VAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return manifest, video_root, audio_root


def test_dataset_rehashes_and_loads_each_modality(tmp_path: Path) -> None:
    manifest, video_root, audio_root = _package(tmp_path)
    dataset = DistractionVideoAudioDataset(
        manifest,
        video_feature_root=video_root,
        audio_feature_root=audio_root,
        split="train",
    )
    sample = dataset[0]
    assert sample["sample_id"] == "01_P01_train"
    assert sample["video"]["x"].shape == (10, 512)
    assert sample["audio"]["x"].shape == (5, 2048)
    assert sample["video"]["valid_mask"].dtype == np.bool_

    report = validate_real_feature_package(
        manifest,
        video_feature_root=video_root,
        audio_feature_root=audio_root,
    )
    assert report["status"] == "PASS"
    assert report["train_samples"] == 1
    assert report["val_samples"] == 1
    assert report["feature_hashes_recomputed"] is True
    assert report["test_manifest_accessed"] is False


def test_collate_preserves_five_arrays_but_model_gets_three(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    manifest, video_root, audio_root = _package(tmp_path)
    train = DistractionVideoAudioDataset(
        manifest,
        video_feature_root=video_root,
        audio_feature_root=audio_root,
        split="train",
    )
    batch = collate_distraction_video_audio_batch([train[0], train[0]])
    assert set(batch["video"]) == {
        "x", "time_s", "valid_mask", "support_s", "observed_fraction"
    }
    assert batch["video"]["x"].shape == (2, 10, 512)
    assert batch["audio"]["x"].shape == (2, 5, 2048)
    assert batch["labels"].dtype == torch.long
    model_inputs = make_distraction_model_inputs(batch, normalizers=fit_distraction_normalizers(train))
    assert set(model_inputs) == {"video", "audio"}
    assert set(model_inputs["video"]) == {"x", "valid_mask", "time_s"}


def test_model_inputs_use_train_statistics_for_both_splits(tmp_path: Path) -> None:
    manifest, video_root, audio_root = _package(tmp_path, normalization_probe=True)
    roots = {"video_feature_root": video_root, "audio_feature_root": audio_root}
    train = DistractionVideoAudioDataset(manifest, split="train", **roots)
    val = DistractionVideoAudioDataset(manifest, split="val", **roots)
    with pytest.raises(ValueError, match="only be fitted on the train"):
        fit_distraction_normalizers(val)
    normalizers = fit_distraction_normalizers(train)
    train_sample = train[0]
    for sample in (train_sample, val[0]):
        batch = collate_distraction_video_audio_batch([sample])
        inputs = make_distraction_model_inputs(batch, normalizers=normalizers)
        for modality in ("video", "audio"):
            train_values = train_sample[modality]["x"][train_sample[modality]["valid_mask"]]
            mask = sample[modality]["valid_mask"]
            expected = (sample[modality]["x"][mask] - train_values.mean(axis=0)) / train_values.std(axis=0)
            np.testing.assert_allclose(inputs[modality]["x"][0, mask].numpy(), expected, rtol=1e-5)
            assert not inputs[modality]["x"][0, ~mask].any()
            np.testing.assert_array_equal(batch[modality]["x"][0].numpy(), sample[modality]["x"])
            assert inputs[modality]["time_s"] is batch[modality]["time_s"]
            assert inputs[modality]["valid_mask"] is batch[modality]["valid_mask"]
    with pytest.raises(ValueError, match="train-fitted normalizers"):
        make_distraction_model_inputs(batch)
    wrong_manifest = dict(normalizers, video=replace(normalizers["video"], source_manifest_sha256="other"))
    with pytest.raises(ValueError, match="does not match the batch manifest"):
        make_distraction_model_inputs(batch, normalizers=wrong_manifest)


def test_dataset_rejects_hash_drift_and_any_test_row(tmp_path: Path) -> None:
    manifest, video_root, audio_root = _package(tmp_path)
    dataset = DistractionVideoAudioDataset(
        manifest,
        video_feature_root=video_root,
        audio_feature_root=audio_root,
        split="train",
    )
    feature = video_root / dataset.records[0]["video_feature_path"]
    with feature.open("ab") as stream:
        stream.write(b"drift")
    with pytest.raises(ValueError, match="feature hash mismatch"):
        dataset[0]

    manifest, video_root, audio_root = _package(tmp_path / "with_test", include_test=True)
    with pytest.raises(ValueError, match="test row found"):
        DistractionVideoAudioDataset(
            manifest,
            video_feature_root=video_root,
            audio_feature_root=audio_root,
            split="train",
        )
