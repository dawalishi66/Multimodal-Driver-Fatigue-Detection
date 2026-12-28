"""Focused contract and masking tests for the DCPT R2 audio baseline."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from driver_state.data import (  # noqa: E402
    DistractionAudioDataset,
    collate_distraction_audio_batch,
    fit_audio_normalizer,
    make_audio_model_inputs,
)
from driver_state.data.distraction_pairing import TRAIN_VAL_FIELDS  # noqa: E402
from driver_state.models.unimodal.audio_gru import AudioGRUBaseline  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_feature(
    root: Path,
    *,
    sample_id: str,
    mask: np.ndarray | None = None,
    invalid_value: float = 123.0,
) -> dict[str, object]:
    if mask is None:
        mask = np.ones(5, dtype=bool)
    x = np.zeros((5, 2048), dtype=np.float32)
    x[mask] = np.arange(1, int(mask.sum()) * 2048 + 1, dtype=np.float32).reshape(
        int(mask.sum()), 2048
    ) / 1000.0
    x[~mask] = invalid_value
    support = np.column_stack((np.arange(0, 10, 2), np.arange(2, 12, 2))).astype(np.float64)
    time_s = np.arange(1, 10, 2, dtype=np.float64)
    observed = np.where(mask, 0.9, 0.0).astype(np.float32)
    path = root / "audio_features_v1" / f"{sample_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        x=x,
        time_s=time_s,
        valid_mask=mask,
        support_s=support,
        observed_fraction=observed,
    )
    return {
        "path": f"audio_features_v1/{path.name}",
        "sha256": _sha256(path),
        "valid_tokens": int(mask.sum()),
        "coverage": float(mask.mean()),
    }


def _row(
    *,
    sample_id: str,
    subject_id: str,
    split: str,
    feature: dict[str, object],
    label_id: int = 0,
    task_id: str = "01",
    label_class: str = "No task",
) -> dict[str, str]:
    return {
        "sample_id": sample_id,
        "subject_id": subject_id,
        "session_id": f"{subject_id}_session",
        "split": split,
        "task_id": task_id,
        "label_id": str(label_id),
        "label_class": label_class,
        "label_scheme": "dcpt_video_6c_v1",
        "video_feature_path": "processed/video_features_v1/not_opened.npz",
        "video_feature_sha256": "0" * 64,
        "video_feature_shape": "[10,512]",
        "video_coverage_ratio": "1.000000",
        "video_valid_tokens": "10",
        "audio_feature_path": str(feature["path"]),
        "audio_feature_sha256": str(feature["sha256"]),
        "audio_feature_shape": "[5,2048]",
        "audio_coverage_ratio": f"{float(feature['coverage']):.6f}",
        "audio_valid_tokens": str(feature["valid_tokens"]),
        "feature_pair_valid": "true",
        "sync_status": "publisher_tor_clip_verified",
    }


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=TRAIN_VAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture()
def frozen_audio_fixture(tmp_path: Path) -> tuple[Path, Path, list[dict[str, str]]]:
    root = tmp_path / "audio"
    train_feature = _write_feature(root, sample_id="01_P01_train")
    val_feature = _write_feature(root, sample_id="01_P02_val")
    rows = [
        _row(
            sample_id="01_P01_train",
            subject_id="P01",
            split="train",
            feature=train_feature,
        ),
        _row(
            sample_id="01_P02_val",
            subject_id="P02",
            split="val",
            feature=val_feature,
        ),
    ]
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, rows)
    return manifest, root, rows


def test_audio_dataset_ignores_video_and_opens_declared_audio(
    frozen_audio_fixture: tuple[Path, Path, list[dict[str, str]]],
) -> None:
    manifest, root, _ = frozen_audio_fixture
    train = DistractionAudioDataset(manifest, audio_feature_root=root, split="train")

    sample = train[0]

    assert sample["split"] == "train"
    assert set(sample["audio"]) == {
        "x", "time_s", "valid_mask", "support_s", "observed_fraction"
    }
    assert sample["declared_sha256"] == sample["actual_sha256"]


def test_audio_dataset_rejects_hash_mismatch(
    frozen_audio_fixture: tuple[Path, Path, list[dict[str, str]]],
) -> None:
    manifest, root, _ = frozen_audio_fixture
    dataset = DistractionAudioDataset(manifest, audio_feature_root=root, split="train")
    feature = root / dataset.records[0]["audio_feature_path"]
    with np.load(feature, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["x"][0, 0] += 1.0
    np.savez(feature, **arrays)

    with pytest.raises(ValueError, match="hash mismatch"):
        _ = dataset[0]


def test_test_row_is_rejected_before_filtering(
    frozen_audio_fixture: tuple[Path, Path, list[dict[str, str]]],
) -> None:
    manifest, root, rows = frozen_audio_fixture
    test_feature = _write_feature(root, sample_id="01_P03_test")
    test_row = _row(
        sample_id="01_P03_test",
        subject_id="P03",
        split="test",
        feature=test_feature,
    )
    _write_manifest(manifest, [*rows, test_row])

    with pytest.raises(ValueError, match="test row"):
        DistractionAudioDataset(manifest, audio_feature_root=root, split="train")


def test_normalizer_uses_train_valid_tokens_only(
    frozen_audio_fixture: tuple[Path, Path, list[dict[str, str]]],
) -> None:
    manifest, root, _ = frozen_audio_fixture
    train = DistractionAudioDataset(manifest, audio_feature_root=root, split="train")
    val = DistractionAudioDataset(manifest, audio_feature_root=root, split="val")
    normalizer = fit_audio_normalizer(train)
    raw = collate_distraction_audio_batch([train[0], val[0]])
    inputs = make_audio_model_inputs(raw, normalizer=normalizer)

    assert normalizer.valid_token_count == 5
    assert torch.equal(inputs["x"], inputs["x"].masked_fill(~inputs["valid_mask"].unsqueeze(-1), 0.0))
    assert not torch.equal(
        inputs["x"][0, 0],
        torch.zeros_like(inputs["x"][0, 0]),
    )


def test_model_ignores_values_at_invalid_positions() -> None:
    torch.manual_seed(11)
    model = AudioGRUBaseline(input_dim=8, hidden_dim=6).eval()
    mask = torch.tensor([[True, False, True, False, True]])
    first = torch.randn(1, 5, 8)
    second = first.clone()
    second[:, ~mask[0]] = 1_000_000.0

    output_a = model({"x": first, "valid_mask": mask})["logits"]
    output_b = model({"x": second, "valid_mask": mask})["logits"]

    torch.testing.assert_close(output_a, output_b, rtol=0.0, atol=0.0)


def test_model_tail_padding_does_not_change_valid_output() -> None:
    torch.manual_seed(22)
    model = AudioGRUBaseline(input_dim=8, hidden_dim=6).eval()
    short_x = torch.randn(1, 3, 8)
    short_mask = torch.ones(1, 3, dtype=torch.bool)
    padded_x = torch.cat((short_x, torch.randn(1, 2, 8)), dim=1)
    padded_mask = torch.tensor([[True, True, True, False, False]])

    short = model({"x": short_x, "valid_mask": short_mask})["logits"]
    padded = model({"x": padded_x, "valid_mask": padded_mask})["logits"]

    torch.testing.assert_close(short, padded, rtol=0.0, atol=0.0)


def test_model_rejects_all_invalid_sample() -> None:
    model = AudioGRUBaseline(input_dim=8, hidden_dim=6)
    with pytest.raises(ValueError, match="at least one valid token"):
        model({"x": torch.zeros(1, 5, 8), "valid_mask": torch.zeros(1, 5, dtype=torch.bool)})



def _load_train_module():
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[1] / "tools" / "baselines" / "distraction_audio" / "train.py"
    module_name = "dcpt_r2_audio_train_contract"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _binding_config() -> dict[str, object]:
    return {
        "schema_version": "dcpt_audio_r2_config_v2",
        "config_id": "dcpt_audio_gru_r2_v2",
        "r2_config_status": "PENDING_PROJECT_OWNER",
        "release": {
            "release_version": "dcpt_video_audio_v1",
            "audio_feature_version": "panns_cnn14_16k_v1",
            "test_locked": True,
            "data_frozen": True,
        },
        "data": {
            "allowed_splits": ["train", "val"],
            "expected_train_samples": 411,
            "expected_val_samples": 145,
            "expected_train_subjects": 24,
            "expected_val_subjects": 8,
        },
        "training": {
            "seeds": [11, 22, 33],
            "selection_split": "val",
            "selection_metric": "val_clip_macro_f1_fixed_six_classes",
            "selection_tie_break": "earlier_epoch",
            "test_metrics_enabled": False,
            "weight_decay": 0.0001,
            "seed11_requires_config_confirmation": True,
            "seed11_must_complete_before_later_seeds": True,
            "later_seeds_bind_seed11_record_sha256": True,
        },
        "gates": {
            "r1_pass_required": True,
            "r2_config_confirmation_required_before_training": True,
            "seed11_acceptance_required_before_later_seeds": True,
            "test_access_allowed": False,
            "formal_training_allowed_before_confirmation": False,
            "data_freeze_changes_allowed": False,
            "feature_reextraction_allowed": False,
            "label_split_mask_or_exclusion_changes_allowed": False,
        },
        "model": {
            "num_classes": 6,
            "input_time_steps": 5,
            "input_dim": 2048,
        },
        "code_binding": {"base_r1_release_commit": "r1"},
    }


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _confirmation(config_path: Path, **overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "status": "R2_CONFIG_CONFIRMED",
        "approved_by": "李坤洋",
        "config_id": "dcpt_audio_gru_r2_v2",
        "config_sha256": _sha256(config_path),
        "code_commit": "c" * 40,
        "release_version": "dcpt_video_audio_v1",
        "manifest_sha256": "m" * 64,
        "r1_pass_sha256": "r" * 64,
        "allowed_seeds": [11],
        "test_metrics_allowed": False,
        "formal_training_allowed": True,
    }
    result.update(overrides)
    return result


def _acceptance(config_path: Path, **overrides: object) -> dict[str, object]:
    result: dict[str, object] = {
        "status": "SEED11_PASS",
        "approved_by": "李坤洋",
        "seed": 11,
        "config_id": "dcpt_audio_gru_r2_v2",
        "config_sha256": _sha256(config_path),
        "code_commit": "c" * 40,
        "manifest_sha256": "m" * 64,
        "r1_pass_sha256": "r" * 64,
        "r2_config_confirmation_sha256": "p" * 64,
        "seed11_run_package_sha256": "z" * 64,
        "allowed_seeds": [22, 33],
        "later_seeds_allowed": True,
        "test_metrics_allowed": False,
    }
    result.update(overrides)
    return result


def test_parse_seed_schedule_enforces_first_seed_gate() -> None:
    module = _load_train_module()

    assert module.parse_seed_schedule("11") == [11]
    assert module.parse_seed_schedule("22,33") == [22, 33]
    for invalid in ("", "22", "33", "11,22", "33,22", "22,33,11", "11,11"):
        with pytest.raises(ValueError):
            module.parse_seed_schedule(invalid)


def test_confirmation_must_bind_exact_training_inputs(tmp_path: Path) -> None:
    module = _load_train_module()
    config_path = tmp_path / "config.json"
    _write_json(config_path, {"config_id": "dcpt_audio_gru_r2_v2"})
    config = {"config_id": "dcpt_audio_gru_r2_v2", "release": {"release_version": "dcpt_video_audio_v1"}}
    kwargs = {
        "config": config,
        "config_path": config_path,
        "manifest_sha256": "m" * 64,
        "r1_pass_sha256": "r" * 64,
        "code_commit": "c" * 40,
        "requested_seeds": [11],
    }
    module.validate_confirmation(_confirmation(config_path), **kwargs)

    for key, value in (
        ("config_sha256", "0" * 64),
        ("code_commit", "0" * 40),
        ("manifest_sha256", "0" * 64),
        ("r1_pass_sha256", "0" * 64),
        ("allowed_seeds", [22, 33]),
        ("formal_training_allowed", False),
        ("test_metrics_allowed", True),
    ):
        with pytest.raises(ValueError):
            module.validate_confirmation(_confirmation(config_path, **{key: value}), **kwargs)


def test_later_seed_acceptance_binds_original_seed11_package(tmp_path: Path) -> None:
    module = _load_train_module()
    config_path = tmp_path / "config.json"
    _write_json(config_path, {"config_id": "dcpt_audio_gru_r2_v2"})
    config = {"config_id": "dcpt_audio_gru_r2_v2", "release": {"release_version": "dcpt_video_audio_v1"}}
    kwargs = {
        "config": config,
        "config_path": config_path,
        "manifest_sha256": "m" * 64,
        "r1_pass_sha256": "r" * 64,
        "r2_confirmation_sha256": "p" * 64,
        "code_commit": "c" * 40,
        "seed11_package_sha256": "z" * 64,
        "requested_seeds": [22, 33],
    }
    module.validate_seed11_acceptance(_acceptance(config_path), **kwargs)

    with pytest.raises(ValueError, match="SEED11_PASS"):
        module.validate_seed11_acceptance({}, **kwargs)
    for key, value in (
        ("config_sha256", "0" * 64),
        ("code_commit", "0" * 40),
        ("manifest_sha256", "0" * 64),
        ("r1_pass_sha256", "0" * 64),
        ("r2_config_confirmation_sha256", "0" * 64),
        ("seed11_run_package_sha256", "0" * 64),
        ("allowed_seeds", [22]),
        ("later_seeds_allowed", False),
    ):
        with pytest.raises(ValueError):
            module.validate_seed11_acceptance(_acceptance(config_path, **{key: value}), **kwargs)


def test_revised_config_requires_v2_and_default_weight_decay(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_train_module()
    monkeypatch.setattr(module, "validate_code_bindings", lambda config: {"status": "PASS"})

    module.validate_config(_binding_config())
    old_schema = _binding_config()
    old_schema["schema_version"] = "dcpt_audio_r2_config_v1"
    with pytest.raises(ValueError, match="v2"):
        module.validate_config(old_schema)
    heavy_decay = _binding_config()
    heavy_decay["training"]["weight_decay"] = 0.0005
    with pytest.raises(ValueError, match="1e-4"):
        module.validate_config(heavy_decay)
    no_seed_gate = _binding_config()
    no_seed_gate["training"]["seed11_requires_config_confirmation"] = False
    with pytest.raises(ValueError, match="seed 11"):
        module.validate_config(no_seed_gate)


def test_seed11_package_rejects_hash_and_inventory_mismatch(tmp_path: Path) -> None:
    import zipfile

    module = _load_train_module()
    package = tmp_path / "seed11.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("README.txt", "incomplete")
    kwargs = {
        "config": {"config_id": "dcpt_audio_gru_r2_v2", "data": {"expected_val_samples": 145}},
        "config_sha256": "c" * 64,
        "manifest_sha256": "m" * 64,
        "r1_pass_sha256": "r" * 64,
        "r2_confirmation_sha256": "p" * 64,
        "code_commit": "c" * 40,
    }
    with pytest.raises(ValueError, match="SHA-256"):
        module.verify_seed11_run_package(
            package,
            expected_sha256="0" * 64,
            **kwargs,
        )
    with pytest.raises(ValueError, match="missing required binding"):
        module.verify_seed11_run_package(
            package,
            expected_sha256=_sha256(package),
            **kwargs,
        )


def test_prediction_npz_save_round_trips_without_temporary_leftovers(tmp_path: Path) -> None:
    module = _load_train_module()
    records = [
        {
            "sample_id": "SYNTHETIC_SAVE_01",
            "subject_id": "P01",
            "label_id": 0,
            "label_class": "No task",
            "prediction": 1,
            "prediction_class": "Playing game",
            "logits": np.arange(6, dtype=np.float32),
            "probabilities": np.full(6, 1.0 / 6.0, dtype=np.float32),
        },
        {
            "sample_id": "SYNTHETIC_SAVE_02",
            "subject_id": "P02",
            "label_id": 1,
            "label_class": "Playing game",
            "prediction": 1,
            "prediction_class": "Playing game",
            "logits": np.arange(6, 12, dtype=np.float32),
            "probabilities": np.full(6, 1.0 / 6.0, dtype=np.float32),
        },
    ]
    for filename in ("best_epoch_val_outputs.npz", "val_outputs.npz"):
        target = tmp_path / filename
        module._save_prediction_npz(target, records)
        with np.load(target, allow_pickle=False) as archive:
            assert archive["sample_ids"].tolist() == [
                "SYNTHETIC_SAVE_01",
                "SYNTHETIC_SAVE_02",
            ]
            assert archive["logits"].shape == (2, 6)
            assert archive["labels"].tolist() == [0, 1]
            assert archive["predictions"].tolist() == [1, 1]
            np.testing.assert_allclose(archive["probabilities"].sum(axis=1), 1.0)
        assert not list(tmp_path.glob("*.tmp*"))
