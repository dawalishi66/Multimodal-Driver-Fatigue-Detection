"""Train one approved DCPT fusion seed using the frozen train/val release."""
from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from driver_state.data.distraction_video_audio import (
    collate_distraction_video_audio_batch,
    fit_distraction_normalizers,
    make_distraction_model_inputs,
)
from driver_state.data.normalization import MaskedStandardizer
from driver_state.engine.reproducibility import capture_environment, capture_git_state, set_random_seed
from driver_state.evaluation.classification import (
    classification_metrics, majority_class_from_train, per_subject_metrics,
)
from tools.fusion.distraction_video_audio.prepare import build_model, _resolve_device, _write_json
from tools.fusion.distraction_video_audio.release import CONFIG_ROOT, REPOSITORY, open_release, read_json, sha256

TASK_IDS = ("01", "03", "04", "05", "07", "08")
SEEDS = (11, 22, 33)


def check_r1(path, release, commit):
    passed = read_json(path)
    keys = ("interface_commit", "interface_record_sha256", "frozen_record_sha256",
            "p04_acceptance_sha256", "train_val_manifest_sha256", "feature_versions")
    accepted = passed.get("code_commit")
    if (passed.get("status") != "R1_PASS" or passed.get("R1_REAL_BATCH_PASS") is not True
            or passed.get("test_locked") is not True
            or passed.get("release_version") != "dcpt_video_audio_v1"
            or passed.get("train_val") != {split: release[f"{split}_samples"] for split in ("train", "val")}
            or any(passed.get(key) != release[key] for key in keys)
            or not isinstance(accepted, str) or len(accepted) != 40
            or any(char not in "0123456789abcdef" for char in accepted)
            or subprocess.run(["git", "merge-base", "--is-ancestor", accepted, commit],
                              cwd=REPOSITORY, capture_output=True).returncode):
        raise ValueError("R1_PASS must match this frozen release and an ancestor validation commit")


def check_approvals(args, release, model_name, commit):
    manifest_hash = release["train_val_manifest_sha256"]
    check_r1(args.r1_pass, release, commit)
    records = {"r1_pass": sha256(args.r1_pass)}

    def require(path, status, model, config_hash, seeds=None):
        if path is None:
            raise ValueError(f"{status} for {model} is required")
        expected = {"status": status, "model": model, "code_commit": commit,
                    "config_sha256": config_hash, "train_val_manifest_sha256": manifest_hash}
        if seeds is not None:
            expected["seeds"] = list(seeds)
        record = read_json(path)
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{status} for {model} must match code, config, manifest and authorized seeds")
        return sha256(path)

    config_hash = sha256(args.config)
    records["config_approval"] = require(
        args.config_approval, "R2_CONFIG_CONFIRMED", model_name, config_hash
    )
    if model_name == "dual_modal_mult":
        records["simple_acceptance"] = require(
            args.simple_acceptance, "PASS", "simple_fusion",
            sha256(CONFIG_ROOT / "simple_fusion_r2_v1.json"), SEEDS
        )
    if args.seed == SEEDS[0]:
        records["seed11_permission"] = require(
            args.seed11_permission, "R2_SEED11_ALLOWED", model_name, config_hash, SEEDS[:1]
        )
    else:
        records["first_seed_acceptance"] = require(
            args.first_seed_acceptance, "PASS", model_name, config_hash, SEEDS[:1]
        )
    return records


def inputs_on_device(batch, normalizers, device):
    return {
        modality: {key: tensor.to(device) for key, tensor in stream.items()}
        for modality, stream in make_distraction_model_inputs(
            batch, normalizers=normalizers
        ).items()
    }


@torch.inference_mode()
def predict(model, loader, normalizers, device):
    model.eval()
    ids, subjects, labels, batches = [], [], [], []
    inference_seconds = 0.0
    for batch in loader:
        ids.extend(batch["sample_id"])
        subjects.extend(batch["subject_id"])
        labels.extend(batch["labels"].tolist())
        inputs = inputs_on_device(batch, normalizers, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        logits = model(inputs)["logits"]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds += perf_counter() - start
        if logits.shape != (len(batch["labels"]), 6) or not torch.isfinite(logits).all():
            raise RuntimeError("expected finite [B,6] validation logits")
        batches.append(logits.cpu())
    logits = torch.cat(batches)
    return ids, subjects, labels, logits, inference_seconds


def verify_coverage(dataset, ids):
    expected = [row["sample_id"] for row in dataset.records]
    if Counter(ids) != Counter(expected):
        raise RuntimeError(f"{dataset.split} prediction/training coverage differs from the manifest")


def write_results(root, datasets, validation, best, report):
    ids, subjects, labels, reloaded_logits, inference_seconds = validation
    logits = best[3]
    if (ids, subjects, labels) != best[:3]:
        raise RuntimeError("checkpoint reload changed validation sample ordering or labels")
    verify_coverage(datasets["val"], ids)
    torch.testing.assert_close(reloaded_logits, logits, atol=1e-6, rtol=1e-5)
    probabilities = logits.softmax(1).numpy()
    torch.testing.assert_close(reloaded_logits.softmax(1), logits.softmax(1), atol=1e-7, rtol=1e-5)
    if not torch.equal(reloaded_logits.argmax(1), logits.argmax(1)):
        raise RuntimeError("checkpoint reload changed predicted classes")
    metrics = classification_metrics(labels, probabilities, num_classes=6)
    train_labels = [int(row["label_id"]) for row in datasets["train"].records]
    majority = majority_class_from_train(train_labels, num_classes=6)
    majority_probs = torch.nn.functional.one_hot(
        torch.full((len(labels),), majority), num_classes=6
    ).numpy()
    per_subject = per_subject_metrics(subjects, labels, probabilities, num_classes=6)
    _write_json(root / "metrics.json", {
        "task_ids_in_class_order": TASK_IDS, "val": metrics, "per_subject": per_subject,
        "majority_baseline": {
            "selected_from_split": "train", "label_id": majority, "task_id": TASK_IDS[majority],
            "val": classification_metrics(labels, majority_probs, num_classes=6),
            "per_subject": per_subject_metrics(subjects, labels, majority_probs, num_classes=6),
        },
    })
    _write_json(root / "coverage.json", {
        split: {"samples": len(dataset), "subjects": len({row["subject_id"] for row in dataset.records}),
                "class_counts": [sum(int(row["label_id"]) == i for row in dataset.records) for i in range(6)]}
        for split, dataset in datasets.items()
    })
    with (root / "val_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "subject_id", "label_id", "prediction_id",
                         *(f"logit_{task}" for task in TASK_IDS), *(f"p_{task}" for task in TASK_IDS)])
        for sample, subject, label, raw, row in zip(ids, subjects, labels, logits, probabilities, strict=True):
            writer.writerow([sample, subject, label, int(row.argmax()), *raw.tolist(), *row.tolist()])
    with (root / "val_confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true_task_id", *TASK_IDS])
        writer.writerows(zip(TASK_IDS, *zip(*metrics["confusion_matrix"]), strict=True))
    reload = {
        "status": "PASS", "best_epoch": report["best_epoch"], "samples": len(ids),
        "max_abs_logit_difference": (reloaded_logits - logits).abs().max().item(),
        "max_abs_probability_difference": (reloaded_logits.softmax(1) - logits.softmax(1)).abs().max().item(),
        "class_predictions_identical": True,
        "reference": "original_best_epoch" if report["best_epoch"] else "preflight_before_save",
        "strict_weights_only_load": True,
        "normalizers_reloaded_from_disk": True,
    }
    _write_json(root / "reload.json", reload)
    _write_json(root / "report.json", {
        **report, "metrics": metrics, "per_subject": per_subject,
        "reload_max_logit_difference": reload["max_abs_logit_difference"],
        "inference_seconds": inference_seconds,
        "inference_ms_per_clip": inference_seconds * 1000 / len(ids),
        "inference_scope": "fresh model val forward, excluding loading, normalization and transfers",
    })
    _write_json(root / "run_manifest.json", {
        **report, "files": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                            for path in sorted(root.iterdir()) if path.is_file()},
    })


def run(args):
    config = read_json(args.config)
    name = config["model_name"]
    if (config["selection_metric"] != "val_clip_macro_f1_fixed_six_classes"
            or config["class_task_ids"] != list(TASK_IDS)
            or config["label_scheme"] != "dcpt_video_6c_v1"
            or config["input_dims"] != {"video": 512, "audio": 2048}):
        raise ValueError("expected frozen six-class DCPT input and selection contract")
    datasets, provenance = open_release(args.data_root, args.interface_ready)
    git = capture_git_state(REPOSITORY)
    if git["dirty"] is not False:
        raise ValueError("R2 requires a clean code commit")
    if args.preflight:
        check_r1(args.r1_pass, provenance, git["commit"])
        run_preflight(args, config, datasets, provenance, git)
        return
    approvals = check_approvals(args, provenance, name, git["commit"])
    device = _resolve_device(args.device)
    root = args.output_root / name / f"seed_{args.seed}"
    root.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    set_random_seed(args.seed)
    _write_json(root / "resolved_config.json", {
        **config, "seed": args.seed, "device": str(device), "task_ids_in_class_order": TASK_IDS,
        "loss": "CrossEntropyLoss", "optimizer": "AdamW", "amp": False,
        "normalization": "masked_zscore_v1", "normalization_fitted_split": "train",
        "release": provenance, "config_sha256": sha256(args.config), "code_commit": git["commit"],
    })
    normalizers = fit_distraction_normalizers(datasets["train"])
    for modality, normalizer in normalizers.items():
        normalizer.save_json(root / f"{modality}_normalizer.json")
    loaders = {
        split: DataLoader(
            dataset, batch_size=config["batch_size"], shuffle=split == "train",
            collate_fn=collate_distraction_video_audio_batch,
            generator=torch.Generator().manual_seed(args.seed),
        )
        for split, dataset in datasets.items()
    }

    def new_model():
        return build_model(name, config["model"], config["input_dims"]).to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = new_model()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    criterion = nn.CrossEntropyLoss()
    best_score, best_epoch = -1.0, 0
    best = None
    checkpoint = root / "best.pt"
    with (root / "epochs.csv").open("w", newline="", encoding="utf-8") as stream:
        log = csv.writer(stream)
        log.writerow(["epoch", "train_loss", "val_macro_f1", "train_samples", "val_samples"])
        for epoch in range(1, config["max_epochs"] + 1):
            model.train()
            loss_sum = 0.0
            train_ids = []
            for batch in loaders["train"]:
                labels = batch["labels"].to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs_on_device(batch, normalizers, device))["logits"]
                loss = criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite training loss")
                loss.backward()
                verify_gradients(model)
                optimizer.step()
                train_ids.extend(batch["sample_id"])
                loss_sum += loss.item() * len(labels)
            verify_coverage(datasets["train"], train_ids)
            validation = predict(model, loaders["val"], normalizers, device)
            ids, _, labels, logits, _ = validation
            verify_coverage(datasets["val"], ids)
            metrics = classification_metrics(labels, logits.softmax(1).numpy(), num_classes=6)
            score = metrics["macro_f1_fixed_classes"]
            log.writerow([epoch, loss_sum / len(datasets["train"]), score, len(train_ids), len(ids)])
            stream.flush()
            print(f"{name} seed={args.seed} epoch={epoch} val_macro_f1={score:.6f}", flush=True)
            if score > best_score:
                best_score, best_epoch, best = score, epoch, validation
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, checkpoint)
            if epoch - best_epoch >= config["patience"]:
                break

    fresh = new_model()
    fresh.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device)["model_state_dict"])
    restored = {
        modality: MaskedStandardizer.from_json(root / f"{modality}_normalizer.json")
        for modality in normalizers
    }
    validation = predict(fresh, loaders["val"], restored, device)
    write_results(root, datasets, validation, best, {
        "status": "PASS", "model": name, "seed": args.seed,
        "config": config, "config_sha256": sha256(args.config), "release": provenance,
        "git": git, "environment": capture_environment(), "device": str(device),
        "best_epoch": best_epoch, "task_ids_in_class_order": TASK_IDS,
        "approvals_sha256": approvals, "finite_train_gradients": True,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "seconds": perf_counter() - start,
        "peak_cuda_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "test_accessed": False,
    })
    run_root = root.parent
    reports = [run_root / f"seed_{seed}" / "report.json" for seed in SEEDS]
    if all(path.is_file() for path in reports):
        summarize(run_root, [read_json(path) for path in reports])


def verify_gradients(model):
    grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    if not grads or any(grad is None for grad in grads):
        raise RuntimeError("missing training gradients")
    finite = torch.stack([torch.isfinite(grad).all() for grad in grads]).all()
    if not finite:
        raise RuntimeError("non-finite training gradients")


def run_preflight(args, config, datasets, provenance, git):
    device = _resolve_device(args.device)
    name = config["model_name"]
    set_random_seed(args.seed)
    train = datasets["train"]
    normalizers = fit_distraction_normalizers(train)
    indices = {}
    for index, row in enumerate(train.records):
        indices.setdefault(int(row["label_id"]), index)
    batch = collate_distraction_video_audio_batch([train[indices[i]] for i in range(6)])
    model = build_model(name, config["model"], config["input_dims"]).to(device)
    logits = model(inputs_on_device(batch, normalizers, device))["logits"]
    if logits.shape != (6, 6) or not torch.isfinite(logits).all():
        raise RuntimeError("expected finite [6,6] train logits")
    loss = nn.functional.cross_entropy(logits, batch["labels"].to(device))
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite preflight loss")
    loss.backward()
    verify_gradients(model)
    loader = DataLoader(datasets["val"], batch_size=config["batch_size"],
                        collate_fn=collate_distraction_video_audio_batch)
    best = predict(model, loader, normalizers, device)
    params = sum(parameter.numel() for parameter in model.parameters())
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        checkpoint = root / "best.pt"
        torch.save(model.state_dict(), checkpoint)
        fresh = build_model(name, config["model"], config["input_dims"]).to(device)
        fresh.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
        restored = {}
        for modality, normalizer in normalizers.items():
            path = root / f"{modality}.json"
            normalizer.save_json(path)
            restored[modality] = MaskedStandardizer.from_json(path)
        validation = predict(fresh, loader, restored, device)
        write_results(root, datasets, validation, best, {"best_epoch": None})
        report = read_json(root / "reload.json")
        coverage = read_json(root / "coverage.json")
        with (root / "val_predictions.csv").open(newline="", encoding="utf-8") as stream:
            predictions = list(csv.DictReader(stream))
        if len(predictions) != len(datasets["val"]):
            raise RuntimeError("exported prediction count differs from validation manifest")
        for index, row in enumerate(predictions):
            exported = torch.tensor([float(row[f"logit_{task}"]) for task in TASK_IDS])
            torch.testing.assert_close(exported, best[3][index], rtol=0, atol=0)
        for filename, record in read_json(root / "run_manifest.json")["files"].items():
            if sha256(root / filename) != record["sha256"]:
                raise RuntimeError(f"run manifest checksum mismatch for {filename}")
    _write_json(args.output_root / f"{name}_preflight.json", {
        "status": "PASS", "scope": "train backward and validation output rehearsal",
        "model": name, "git": git, "config_sha256": sha256(args.config), "release": provenance,
        "r1_pass_sha256": sha256(args.r1_pass), "train_logits_shape": list(logits.shape),
        "train_loss": loss.item(), "finite_gradients": True, "parameters": params,
        "coverage": coverage, "reload": report, "exported_prediction_rows": len(predictions),
        "raw_logits_roundtrip_verified": True, "run_manifest_hashes_verified": True,
        "val_model_forward_seconds": validation[4], "device": str(device),
        "optimizer_steps": 0, "formal_training": False, "test_accessed": False,
    })


def summarize(root, reports):
    identity = ("config_sha256", "model", "release", "git")
    if any(any(report[key] != reports[0][key] for key in identity) for report in reports):
        raise ValueError("three-seed runs must share code, configuration and frozen data")

    def stats(values):
        return {"values": values, "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values)}

    def metrics_summary(metrics):
        return {
            "overall": {key: stats([row[key] for row in metrics])
                        for key in ("macro_f1_fixed_classes", "accuracy",
                                    "macro_f1_supported_classes",
                                    "balanced_accuracy_supported_classes")},
            "per_class": {
                task: {key: stats([row["per_class"][i][key] for row in metrics])
                       for key in ("precision", "recall", "f1", "support")}
                for i, task in enumerate(TASK_IDS)
            },
        }

    _write_json(root / "three_seed_summary.json", {
        "model": reports[0]["model"],
        "seeds": list(SEEDS),
        "metrics": metrics_summary([row["metrics"] for row in reports]),
        "seconds": stats([row["seconds"] for row in reports]),
        "parameters": [row["parameters"] for row in reports],
        "peak_cuda_memory_bytes": [row["peak_cuda_memory_bytes"] for row in reports],
        "per_subject": {
            subject: metrics_summary([row["per_subject"][subject] for row in reports])
            for subject in reports[0]["per_subject"]
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "data-root", "interface-ready", "r1-pass", "output-root"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--config-approval", type=Path)
    parser.add_argument("--preflight", action="store_true",
                        help="Check real train backward and val exports without optimizer updates.")
    parser.add_argument("--seed", required=True, choices=SEEDS, type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--first-seed-acceptance", type=Path)
    parser.add_argument("--seed11-permission", type=Path)
    parser.add_argument("--simple-acceptance", type=Path)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, RuntimeError, AssertionError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
