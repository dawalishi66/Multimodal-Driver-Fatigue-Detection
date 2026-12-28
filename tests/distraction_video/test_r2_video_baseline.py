import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from distraction_video.tools import r2_video_baseline as r2


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_feature(path: Path, *, fill: float, valid: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.zeros(10, dtype=np.bool_)
    mask[:valid] = True
    support = np.tile(np.array([0.0, 10.0], dtype=np.float64), (10, 1))
    np.savez(
        path,
        x=np.full((10, 512), fill, dtype=np.float32),
        time_s=np.linspace(0.5, 9.5, 10, dtype=np.float64),
        valid_mask=mask,
        support_s=support,
        observed_fraction=np.ones(10, dtype=np.float32),
    )


def _write_demo_project(
    root: Path,
    *,
    include_test: bool = False,
    gates_ready: bool = True,
) -> Path:
    data_root = root / "data"
    video_root = data_root / "video"
    train_path = video_root / "processed/video_features_v1/train.npz"
    val_path = video_root / "processed/video_features_v1/val.npz"
    _write_feature(train_path, fill=0.0, valid=1)
    _write_feature(val_path, fill=10.0, valid=10)

    rows = [
        {
            "sample_id": "train_1",
            "subject_id": "P01",
            "split": "train",
            "task_id": "01",
            "label_id": "0",
            "label_class": "No task",
            "label_scheme": "dcpt_video_6c_v1",
            "video_feature_path": "processed/video_features_v1/train.npz",
            "video_feature_sha256": _sha256(train_path),
            "video_feature_shape": "[10,512]",
            "video_coverage_ratio": "0.1",
            "video_valid_tokens": "1",
            "feature_pair_valid": "true",
            "sync_status": "publisher_tor_clip_verified",
        },
        {
            "sample_id": "val_1",
            "subject_id": "P02",
            "split": "val",
            "task_id": "01",
            "label_id": "0",
            "label_class": "No task",
            "label_scheme": "dcpt_video_6c_v1",
            "video_feature_path": "processed/video_features_v1/val.npz",
            "video_feature_sha256": _sha256(val_path),
            "video_feature_shape": "[10,512]",
            "video_coverage_ratio": "1.0",
            "video_valid_tokens": "10",
            "feature_pair_valid": "true",
            "sync_status": "publisher_tor_clip_verified",
        },
    ]
    if include_test:
        test_row = dict(rows[1], sample_id="test_1", subject_id="P03", split="test")
        rows.append(test_row)

    manifest = root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    release = root / "R1_DATA_FROZEN.json"
    release.write_text(
        json.dumps(
            {
                "status": "R1_DATA_FROZEN",
                "train_val_manifest_sha256": _sha256(manifest),
                "formal_training_allowed": False,
            }
        ),
        encoding="utf-8",
    )

    r1_pass = root / "R1_PASS.txt"
    confirmation = root / "R2_CONFIG_CONFIRMED.json"
    seed11_pass = root / "R2_SEED11_PASS.json"
    if gates_ready:
        r1_pass.write_text("R1_PASS\n", encoding="utf-8")

    config_path = root / "r2.json"
    config = {
        "task": "distraction",
        "modalities": ["video"],
        "class_names": list(r2.CLASS_NAMES),
        "feature_shape": [10, 512],
        "expected_counts": dict(r2.EXPECTED_COUNTS),
        "code": {
            "base_commit": "c059c6cdd714f8d990c10078183520f0952df299",
            "revision_label": "r2-video-test-revision",
        },
        "test_access": "forbidden",
        "data": {
            "manifest_path": str(manifest),
            "release_record_path": str(release),
            "video_feature_root": str(video_root),
        },
        "model": {
            "version": "v4",
            "hidden_dim": 192,
            "dropout": 0.25,
            "bidirectional": True,
            "pooling": "mean_max_last",
        },
        "normalization": {
            "method": "per_feature_mean_std",
            "fit_split": "train",
            "use_valid_mask": True,
            "epsilon": 1e-6,
        },
        "training": {
            "seeds": [11, 22, 33],
            "first_seed": 11,
            "batch_size": 2,
            "max_epochs": 1,
            "early_stopping_patience": 1,
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "selection_metric": "val_clip_macro_f1",
        },
        "output_root": str(root / "outputs"),
        "gates": {
            "r1_pass_file": str(r1_pass),
            "config_confirmation_file": str(confirmation),
            "seed11_pass_file": str(seed11_pass),
        },
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    if gates_ready:
        loaded_config, _, _ = r2.load_config(config_path)
        code_binding = r2._code_binding(
            loaded_config,
            _sha256(manifest),
        )
        confirmation.write_text(
            json.dumps(
                {
                    "status": "R2_VIDEO_CONFIG_CONFIRMED",
                    "config_sha256": _sha256(config_path),
                    "approved_by": "李坤洋",
                    "frozen_manifest_sha256": _sha256(manifest),
                    "base_commit": code_binding["base_commit"],
                    "entry_sha256": code_binding["entry_sha256"],
                    "model_source_sha256": code_binding[
                        "model_source_sha256"
                    ],
                    "test_source_sha256": code_binding[
                        "test_source_sha256"
                    ],
                }
            ),
            encoding="utf-8",
        )
    return config_path


def test_preflight_ready_and_train_only_normalization(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(r2, "EXPECTED_COUNTS", {"train": 1, "val": 1})
    config_path = _write_demo_project(tmp_path)
    report = r2.run_preflight(config_path)
    assert report["status"] == "READY"
    assert report["technical_status"] == "PASS"
    assert report["train_samples"] == 1
    assert report["val_samples"] == 1
    assert report["features_checked"] == 2
    assert report["normalization"]["valid_position_count"] == 1
    assert report["normalization"]["mean"] == pytest.approx([0.0] * 512)


def test_preflight_blocks_without_gate_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(r2, "EXPECTED_COUNTS", {"train": 1, "val": 1})
    config_path = _write_demo_project(tmp_path, gates_ready=False)
    report = r2.run_preflight(config_path)
    assert report["status"] == "BLOCKED_GATES"
    assert report["technical_status"] == "PASS"
    assert report["gate_status"] == "BLOCKED"
    assert report["blocking_reasons"]


def test_preflight_rejects_confirmation_with_stale_source_hash(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(r2, "EXPECTED_COUNTS", {"train": 1, "val": 1})
    config_path = _write_demo_project(tmp_path)
    config, _, _ = r2.load_config(config_path)
    confirmation_path = Path(config["gates"]["config_confirmation_file"])
    confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
    confirmation["entry_sha256"] = "0" * 64
    confirmation_path.write_text(
        json.dumps(confirmation),
        encoding="utf-8",
    )
    report = r2.run_preflight(config_path)
    assert report["status"] == "BLOCKED_GATES"
    assert any(
        "entry_sha256" in reason for reason in report["blocking_reasons"]
    )


def test_manifest_rejects_test_rows(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(r2, "EXPECTED_COUNTS", {"train": 1, "val": 1})
    config_path = _write_demo_project(tmp_path, include_test=True)
    config, _, _ = r2.load_config(config_path)
    with pytest.raises(ValueError, match="test or unknown split"):
        r2._read_manifest_rows(
            Path(config["data"]["manifest_path"]),
            Path(config["data"]["release_record_path"]),
        )


def test_later_seed_requires_model_bound_seed11_pass(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(r2, "EXPECTED_COUNTS", {"train": 1, "val": 1})
    config_path = _write_demo_project(tmp_path)
    config, raw_sha, _ = r2.load_config(config_path)
    manifest_sha = _sha256(Path(config["data"]["manifest_path"]))
    code_binding = r2._code_binding(config, manifest_sha)
    reasons, _ = r2._check_seed11_gate(
        config,
        raw_sha,
        manifest_sha,
        code_binding,
    )
    assert any("SEED11_PASS evidence not found" in reason for reason in reasons)

    output_dir = Path(config["output_root"]) / "seed_11"
    output_dir.mkdir(parents=True)
    artifact_names = (
        "metrics.json",
        "best.pt",
        "normalization.json",
        "best_val_predictions.jsonl",
        "reload.json",
        "resolved_config.json",
        "coverage_record.json",
        "run_manifest.json",
    )
    for name in artifact_names:
        (output_dir / name).write_text(
            json.dumps({"artifact": name}) + "\n",
            encoding="utf-8",
        )
    seed11_path = Path(config["gates"]["seed11_pass_file"])
    seed11_path.write_text(
        json.dumps(
            {
                "status": "SEED11_PASS",
                "approved_by": "李坤洋",
                "seed": 11,
                "config_sha256": raw_sha,
                "frozen_manifest_sha256": manifest_sha,
                "base_commit": code_binding["base_commit"],
                "entry_sha256": code_binding["entry_sha256"],
                "model_source_sha256": code_binding["model_source_sha256"],
                "test_source_sha256": code_binding["test_source_sha256"],
                "metrics_sha256": _sha256(output_dir / "metrics.json"),
                "checkpoint_sha256": _sha256(output_dir / "best.pt"),
                "normalization_sha256": _sha256(
                    output_dir / "normalization.json"
                ),
                "best_val_predictions_sha256": _sha256(
                    output_dir / "best_val_predictions.jsonl"
                ),
                "reload_sha256": _sha256(output_dir / "reload.json"),
                "resolved_config_sha256": _sha256(
                    output_dir / "resolved_config.json"
                ),
                "coverage_record_sha256": _sha256(
                    output_dir / "coverage_record.json"
                ),
                "run_manifest_sha256": _sha256(
                    output_dir / "run_manifest.json"
                ),
            }
        ),
        encoding="utf-8",
    )
    reasons, _ = r2._check_seed11_gate(
        config,
        raw_sha,
        manifest_sha,
        code_binding,
    )
    assert reasons == []


def test_gru_ignores_invalid_positions_and_tail_padding() -> None:
    torch = pytest.importorskip("torch")
    from distraction_video.tools.train_distraction_video_baseline import BaselineGRU

    torch.manual_seed(7)
    model = BaselineGRU(
        input_dim=4,
        hidden_dim=3,
        num_classes=6,
        dropout=0.0,
        bidirectional=True,
        pooling="mean_max_last",
    ).eval()
    valid_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, False, True, False, False],
        ]
    )
    clean = torch.randn(2, 5, 4)
    dirty = clean.clone()
    dirty[~valid_mask] = 1e6
    with torch.no_grad():
        clean_logits = model(clean, valid_mask)["logits"]
        dirty_logits = model(dirty, valid_mask)["logits"]
    torch.testing.assert_close(clean_logits, dirty_logits, atol=0.0, rtol=0.0)


def test_adamw_uses_configured_weight_decay() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 2)
    config = {
        "training": {
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
            "batch_size": 2,
        }
    }
    optimizer = r2._build_optimizer(model, config)
    assert type(optimizer).__name__ == "AdamW"
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0003)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.0001)


def test_best_checkpoint_round_trip_records_reproducibility_evidence(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from distraction_video.tools.train_distraction_video_baseline import BaselineGRU

    config = {
        "training": {
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
        }
    }
    model = BaselineGRU(
        input_dim=4,
        hidden_dim=3,
        num_classes=6,
        dropout=0.0,
        bidirectional=True,
        pooling="mean_max_last",
    )
    optimizer = r2._build_optimizer(model, config)
    payload = r2._checkpoint_payload(
        model=model,
        optimizer=optimizer,
        config=config,
        normalization={"mean": [0.0] * 4, "std": [1.0] * 4},
        seed=11,
        epoch=3,
        selection_value=0.5,
        raw_config_sha256="a" * 64,
        canonical_config_sha256="b" * 64,
        manifest_sha256="c" * 64,
    )
    path = tmp_path / "best.pt"
    r2._atomic_torch_save(payload, path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert checkpoint["seed"] == 11
    assert checkpoint["epoch"] == 3
    assert checkpoint["raw_config_sha256"] == "a" * 64
    assert checkpoint["manifest_sha256"] == "c" * 64
    assert checkpoint["deterministic_algorithms"] is True

    reloaded = BaselineGRU(
        input_dim=4,
        hidden_dim=3,
        num_classes=6,
        dropout=0.0,
        bidirectional=True,
        pooling="mean_max_last",
    )
    reloaded.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    reloaded.eval()
    x = torch.randn(2, 5, 4)
    mask = torch.tensor(
        [[True, True, True, False, False], [True, False, True, False, False]]
    )
    with torch.no_grad():
        original_logits = model(x, mask)["logits"]
        reloaded_logits = reloaded(x, mask)["logits"]
    torch.testing.assert_close(original_logits, reloaded_logits, atol=0.0, rtol=0.0)
    assert r2.sha256_file(path)


def test_seed_run_writes_bound_reload_and_manifest(
    tmp_path: Path,
    monkeypatch,
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setattr(r2, "EXPECTED_COUNTS", {"train": 1, "val": 1})
    config_path = _write_demo_project(tmp_path)
    metrics = r2.train_seed(config_path, 11)
    output_dir = Path(metrics["checkpoint"]).parent
    reload_report = json.loads(
        (output_dir / "reload.json").read_text(encoding="utf-8")
    )
    run_manifest = json.loads(
        (output_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    package_validation = json.loads(
        (output_dir / "run_package_validation.json").read_text(
            encoding="utf-8"
        )
    )
    assert metrics["status"] == "SEED_READY_FOR_REVIEW"
    assert metrics["val_samples"] == 1
    assert metrics["reload_status"] == "PASS"
    assert metrics["prediction_agreement_rate"] == pytest.approx(1.0)
    assert reload_report["validation_samples"] == 1
    assert run_manifest["test_access"] is False
    assert run_manifest["formal_result"] is False
    assert run_manifest["artifact_hashes"]["best.pt"] == r2.sha256_file(
        output_dir / "best.pt"
    )
    assert package_validation["status"] == "PASS"
    assert package_validation["best_prediction_rows"] == 1


def test_three_seed_summary_validates_complete_run_packages(
    tmp_path: Path,
    monkeypatch,
) -> None:
    pytest.importorskip("torch")
    monkeypatch.setattr(r2, "EXPECTED_COUNTS", {"train": 1, "val": 1})
    monkeypatch.setattr(
        r2,
        "_check_seed11_gate",
        lambda *args, **kwargs: ([], {}),
    )
    config_path = _write_demo_project(tmp_path)
    for seed in (11, 22, 33):
        r2.train_seed(config_path, seed)
    summary = r2.summarize(config_path, [11, 22, 33])
    assert summary["status"] == "PASS"
    assert len(summary["results"]) == 3
    assert summary["val_macro_f1_std"] >= 0.0
    assert len(summary["confusion_matrix_by_seed"]) == 3
    assert set(summary["run_package_validations"]) == {"11", "22", "33"}
    assert summary["test_access"] is False
    assert summary["formal_result"] is False


def test_nonfinite_forward_and_gradients_fail_closed() -> None:
    torch = pytest.importorskip("torch")
    with pytest.raises(RuntimeError, match="TRAINING_NONFINITE_LOGITS"):
        r2._assert_finite_forward(
            torch.tensor(1.0),
            torch.tensor([[0.0, float("nan")]]),
        )
    with pytest.raises(RuntimeError, match="TRAINING_NONFINITE_LOSS"):
        r2._assert_finite_forward(
            torch.tensor(float("nan")),
            torch.tensor([[0.0, 1.0]]),
        )

    model = torch.nn.Linear(2, 2)
    model.weight.grad = torch.full_like(model.weight, float("inf"))
    with pytest.raises(RuntimeError, match="TRAINING_NONFINITE_GRADIENTS"):
        r2._validate_finite_gradients(model)


def test_best_predictions_reload_from_disk_by_sample_id(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from distraction_video.tools.train_distraction_video_baseline import BaselineGRU

    video_root = tmp_path / "video"
    feature_path = video_root / "val.npz"
    _write_feature(feature_path, fill=1.0, valid=10)
    rows = [
        {
            "sample_id": "val_b",
            "subject_id": "P02",
            "split": "val",
            "label_id": "1",
            "video_feature_path": "val.npz",
            "video_feature_sha256": _sha256(feature_path),
            "video_coverage_ratio": "1.0",
            "video_valid_tokens": "10",
        },
        {
            "sample_id": "val_a",
            "subject_id": "P01",
            "split": "val",
            "label_id": "0",
            "video_feature_path": "val.npz",
            "video_feature_sha256": _sha256(feature_path),
            "video_coverage_ratio": "1.0",
            "video_valid_tokens": "10",
        },
    ]
    config = {
        "data": {"video_feature_root": str(video_root)},
        "model": {
            "hidden_dim": 3,
            "dropout": 0.0,
            "bidirectional": True,
            "pooling": "mean_max_last",
        },
        "training": {
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
            "batch_size": 2,
        },
    }
    normalization = {
        "scope": "train_valid_positions_only",
        "valid_position_count": 1,
        "mean": [0.0] * 512,
        "std": [1.0] * 512,
        "epsilon": 1e-6,
    }
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    normalization_path = output_dir / "normalization.json"
    r2._write_json_atomic(normalization_path, normalization)

    torch.manual_seed(19)
    model = BaselineGRU(
        input_dim=512,
        hidden_dim=3,
        num_classes=6,
        dropout=0.0,
        bidirectional=True,
        pooling="mean_max_last",
    )
    optimizer = r2._build_optimizer(model, config)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.ones((2, 10, 512), dtype=np.float32))
        mask = torch.ones((2, 10), dtype=torch.bool)
        logits = model(x, mask)["logits"]
        probabilities = torch.softmax(logits, dim=-1)
        predictions = probabilities.argmax(dim=-1)
    labels = np.asarray([1, 0], dtype=np.int64)
    metrics = r2._class_metrics(labels, predictions.numpy())
    checkpoint_path = output_dir / "best.pt"
    r2._atomic_torch_save(
        r2._checkpoint_payload(
            model=model,
            optimizer=optimizer,
            config=config,
            normalization=normalization,
            seed=11,
            epoch=1,
            selection_value=float(metrics["macro_f1"]),
            raw_config_sha256="a" * 64,
            canonical_config_sha256="b" * 64,
            manifest_sha256="c" * 64,
        ),
        checkpoint_path,
    )
    prediction_records = [
        {
            "epoch": 1,
            "sample_id": row["sample_id"],
            "subject_id": row["subject_id"],
            "label": int(row["label_id"]),
            "prediction": int(predictions[index]),
            "logits": logits[index].tolist(),
            "probabilities": probabilities[index].tolist(),
            "batch_size": 2,
        }
        for index, row in enumerate(rows)
    ]
    prediction_path = output_dir / "best_val_predictions.jsonl"
    r2._write_jsonl_atomic(
        prediction_path,
        sorted(prediction_records, key=lambda record: record["sample_id"]),
    )

    report, reloaded = r2._reproduce_best_predictions(
        config=config,
        rows=rows,
        output_dir=output_dir,
        checkpoint_path=checkpoint_path,
        normalization_path=normalization_path,
        best_predictions_path=prediction_path,
        raw_config_sha256="a" * 64,
        canonical_config_sha256="b" * 64,
        manifest_sha256="c" * 64,
        seed=11,
        device=torch.device("cpu"),
        batch_size=2,
    )
    assert report["status"] == "PASS"
    assert report["validation_samples"] == 2
    assert report["prediction_agreement_rate"] == pytest.approx(1.0)
    assert report["max_abs_logit_difference"] == pytest.approx(0.0)
    assert [record["sample_id"] for record in reloaded] == ["val_a", "val_b"]

    prediction_records[0]["prediction"] = (
        prediction_records[0]["prediction"] + 1
    ) % 6
    r2._write_jsonl_atomic(prediction_path, prediction_records)
    with pytest.raises(RuntimeError, match="BEST_PREDICTION_RELOAD_MISMATCH"):
        r2._reproduce_best_predictions(
            config=config,
            rows=rows,
            output_dir=output_dir,
            checkpoint_path=checkpoint_path,
            normalization_path=normalization_path,
            best_predictions_path=prediction_path,
            raw_config_sha256="a" * 64,
            canonical_config_sha256="b" * 64,
            manifest_sha256="c" * 64,
            seed=11,
            device=torch.device("cpu"),
            batch_size=2,
        )


def test_all_145_validation_rows_reload_with_multiple_batches(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from distraction_video.tools.train_distraction_video_baseline import BaselineGRU

    video_root = tmp_path / "video"
    feature_path = video_root / "val.npz"
    _write_feature(feature_path, fill=1.0, valid=10)
    feature_sha = _sha256(feature_path)
    rows = [
        {
            "sample_id": f"val_{index:04d}",
            "subject_id": f"P{(index % 24) + 1:02d}",
            "split": "val",
            "label_id": str(index % 6),
            "video_feature_path": "val.npz",
            "video_feature_sha256": feature_sha,
            "video_coverage_ratio": "1.0",
            "video_valid_tokens": "10",
        }
        for index in range(145)
    ]
    config = {
        "data": {"video_feature_root": str(video_root)},
        "model": {
            "hidden_dim": 3,
            "dropout": 0.0,
            "bidirectional": True,
            "pooling": "mean_max_last",
        },
        "training": {
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
            "batch_size": 32,
        },
    }
    normalization = {
        "scope": "train_valid_positions_only",
        "valid_position_count": 1,
        "mean": [0.0] * 512,
        "std": [1.0] * 512,
        "epsilon": 1e-6,
    }
    payload = r2._load_rows_for_training(
        rows,
        video_root,
        normalization,
        splits=("val",),
    )["val"]
    torch.manual_seed(23)
    model = BaselineGRU(
        input_dim=512,
        hidden_dim=3,
        num_classes=6,
        dropout=0.0,
        bidirectional=True,
        pooling="mean_max_last",
    )
    optimizer = r2._build_optimizer(model, config)
    best_records = r2._predict_validation_records(
        model,
        payload,
        device=torch.device("cpu"),
        batch_size=32,
        epoch=1,
    )
    labels = np.asarray(
        [record["label"] for record in best_records],
        dtype=np.int64,
    )
    predictions = np.asarray(
        [record["prediction"] for record in best_records],
        dtype=np.int64,
    )
    metrics = r2._class_metrics(labels, predictions)
    output_dir = tmp_path / "full_run"
    output_dir.mkdir()
    normalization_path = output_dir / "normalization.json"
    checkpoint_path = output_dir / "best.pt"
    prediction_path = output_dir / "best_val_predictions.jsonl"
    r2._write_json_atomic(normalization_path, normalization)
    r2._atomic_torch_save(
        r2._checkpoint_payload(
            model=model,
            optimizer=optimizer,
            config=config,
            normalization=normalization,
            seed=11,
            epoch=1,
            selection_value=float(metrics["macro_f1"]),
            raw_config_sha256="a" * 64,
            canonical_config_sha256="b" * 64,
            manifest_sha256="c" * 64,
        ),
        checkpoint_path,
    )
    r2._write_jsonl_atomic(prediction_path, best_records)

    report, reloaded = r2._reproduce_best_predictions(
        config=config,
        rows=rows,
        output_dir=output_dir,
        checkpoint_path=checkpoint_path,
        normalization_path=normalization_path,
        best_predictions_path=prediction_path,
        raw_config_sha256="a" * 64,
        canonical_config_sha256="b" * 64,
        manifest_sha256="c" * 64,
        seed=11,
        device=torch.device("cpu"),
        batch_size=32,
    )
    assert report["status"] == "PASS"
    assert report["validation_samples"] == 145
    assert report["batch_size"] == 32
    assert report["expected_prediction_batch_sizes"] == [32]
    assert report["batch_size_mismatch_ids"] == []
    assert report["logit_mismatched_elements"] == 0
    assert report["probability_mismatched_elements"] == 0
    assert len(reloaded) == 145


def test_stratified_selection_keeps_all_rows_when_full_split_requested() -> None:
    rows = [
        {
            "sample_id": f"val_{index:04d}",
            "split": "val",
            "label_id": str(index % 6),
        }
        for index in range(145)
    ]
    selected = r2._select_stratified_rows(rows, "val", 145)
    assert len(selected) == 145
    assert {
        label: sum(row["label_id"] == label for row in selected)
        for label in ("0", "1", "2", "3", "4", "5")
    } == {
        "0": 25,
        "1": 24,
        "2": 24,
        "3": 24,
        "4": 24,
        "5": 24,
    }
