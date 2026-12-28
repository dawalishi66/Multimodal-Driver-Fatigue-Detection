"""Evaluate one frozen run; test permission is checked before test data access."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any
import numpy as np
from .protocol import (authorize_test, checked, claim_test_attempt, git_state,
                       read_json, resolve_test_paths, sha256, validate_plan)
from .data import fatigue_parent_groups, load_manifest, load_stream

def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    temporary.replace(path)

def parent_probabilities(samples, probabilities):
    groups = fatigue_parent_groups(samples)
    probabilities=np.asarray(probabilities)
    if (probabilities.shape!=(len(samples),3) or not np.isfinite(probabilities).all()
            or (probabilities<0).any()
            or not np.allclose(probabilities.sum(1),1.,rtol=0,atol=1e-5)):
        raise ValueError("fatigue parent aggregation requires valid [N,3] probabilities")
    lookup={s["sample_id"]:i for i,s in enumerate(samples)}
    records, labels, probs = [], [], []
    for parent, values in sorted(groups.items()):
        sample=values[0]
        subject,session,label=sample["subject_id"],sample["session_id"],sample["label_id"]
        average=np.mean([probabilities[lookup[s["sample_id"]]] for s in values],axis=0)
        records.append({"parent_id": parent, "subject_id": subject, "session_id": session,
                        "split":sample["split"],"label_start_ms":sample["label_start_ms"],
                        "label_end_ms":sample["label_end_ms"],
                        "label_id": label, "window_count": 8, "probabilities": average.tolist(),
                        "prediction": int(average.argmax())})
        labels.append(label); probs.append(average)
    return records, np.asarray(labels), np.asarray(probs)

def evaluate(args: argparse.Namespace, *, command: list[str]) -> dict[str, Any]:
    # Do not move manifest, feature, or checkpoint reads above this access check.
    plan = read_json(args.freeze)
    run = validate_plan(plan, args.run_id)
    commit, dirty = git_state()
    auth = authorize_test(args.freeze, plan, run, authorization=args.authorization,
                          operator=args.operator, command=command,
                          runtime_commit=commit, runtime_dirty=dirty)
    data_root,artifact_root,output=Path(args.data_root),Path(args.artifact_root),Path(args.output)
    if auth is not None:
        data_root,artifact_root,output=resolve_test_paths(args.freeze,plan,run,auth,
            data_root=data_root,artifact_root=artifact_root,output=output)
    if output.exists():
        raise FileExistsError("evaluation output already exists; original runs are immutable")
    attempt=None
    if run["split"] == "test":
        attempt=claim_test_attempt(args.freeze,run,args.authorization,auth,
            output=output,data_root=data_root,artifact_root=artifact_root)
    record = {"run_id": args.run_id, "task": run["task"], "split": run["split"],
              "seed": run["seed"], "freeze_sha256": sha256(args.freeze),
              "code_commit": commit, "runtime_dirty": dirty,
              "command": command, "operator": args.operator,
              "authorization_sha256": sha256(args.authorization) if auth is not None else None,
              "status": "STARTED", "test_manifest_accessed": False,
              "test_features_loaded": False, "test_metrics_evaluated": False,
              "formal_result": False,"resolved_data_root":str(data_root.resolve()),
              "resolved_artifact_root":str(artifact_root.resolve()),"resolved_output":str(output.resolve()),
              "execution_ledger_path":str(attempt) if attempt is not None else None}
    try:
        output.mkdir(parents=True)
        write_json(output/"access_record.json", record)
        record["test_manifest_accessed"] = run["split"] == "test"
        write_json(output/"access_record.json", record)
        samples = load_manifest(data_root, run)
        if "training_config" in run:
            if run["training_config"]["sha256"] != run["training_config_sha256"]:
                raise ValueError("original training configuration binding mismatch")
            checked(artifact_root, run["training_config"])
        elif run["split"] == "test":
            raise ValueError("test requires the original training configuration artifact")
        # Validate every actual input before any classifier is constructed or run.
        stream_cache={}
        for modality in run["modalities"]:
            if run["split"]=="test":
                record["test_features_loaded"]=True
                write_json(output/"access_record.json",record)
            stream_cache[modality]=[load_stream(data_root,run["task"],modality,s["features"][modality]) for s in samples]
        # Imports and checkpoint deserialization happen only after authorization.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from torch.torch_version import TorchVersion
        from driver_state.data.normalization import MaskedStandardizer
        from driver_state.evaluation.classification import classification_metrics, per_subject_metrics
        from .models import build_model, model_logits
        from driver_state.engine.reproducibility import set_random_seed
        set_random_seed(run["seed"], deterministic=True)
        torch.use_deterministic_algorithms(True)
        device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("the requested CUDA device is unavailable")
        record.update(device=str(device), python_version=sys.version.split()[0],
                      torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                      gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      deterministic_algorithms_enabled=torch.are_deterministic_algorithms_enabled(),
                      torch_num_threads=torch.get_num_threads())
        write_json(output/"access_record.json", record)
        model = build_model(run["adapter"], run["constructor"]).to(device)
        checkpoint = checked(artifact_root, run["checkpoint"])
        with torch.serialization.safe_globals([TorchVersion]):
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.eval()
        normalizers = {}
        for modality, spec in run["normalizers"].items():
            p = checked(artifact_root, spec)
            value = read_json(p)
            if spec["format"] == "masked_zscore_v1":
                normalizer = MaskedStandardizer.from_json(p)
                if (normalizer.fitted_split != "train"
                        or normalizer.source_manifest_sha256 != spec["training_manifest_sha256"]):
                    raise ValueError("normalization must be bound to the original train fit")
                normalizers[modality] = normalizer
            elif spec["format"] == "video_mean_std_v1":
                if value.get("scope") != "train_valid_positions_only":
                    raise ValueError("video normalization must be train-only")
                normalizers[modality] = value
            else:
                raise ValueError("unknown frozen normalization format")
        logits_batches = []
        batch_size = int(run["batch_size"])
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        with torch.inference_mode():
            for start in range(0, len(samples), batch_size):
                part = samples[start:start+batch_size]
                inputs = {}
                for modality in run["modalities"]:
                    values=stream_cache[modality][start:start+len(part)]
                    x = torch.from_numpy(np.stack([v["x"] for v in values]))
                    mask = torch.from_numpy(np.stack([v["valid_mask"] for v in values]))
                    norm = normalizers[modality]
                    if isinstance(norm, dict):
                        mean = torch.tensor(norm["mean"], dtype=x.dtype)
                        scale = torch.tensor(norm["std"], dtype=x.dtype)
                        if not torch.isfinite(scale).all() or (scale <= 0).any():
                            raise ValueError("invalid standard deviations")
                        x = ((x-mean)/scale).masked_fill(~mask.unsqueeze(-1),0)
                    else:
                        x = norm.transform_tensor(x, mask)
                    inputs[modality] = {"x": x.to(device), "valid_mask": mask.to(device),
                        "time_s": torch.from_numpy(np.stack([v["time_s"] for v in values])).to(device)}
                result = model_logits(model, run["adapter"], inputs)
                if (result.shape != (len(part),run["num_classes"]) or result.dtype!=torch.float32
                        or not torch.isfinite(result).all()):
                    raise ValueError("nonfinite or incorrectly shaped evaluation logits")
                logits_batches.append(result.cpu())
        logits = torch.cat(logits_batches)
        probabilities = logits.softmax(-1).numpy()
        labels = np.asarray([s["label_id"] for s in samples])
        subjects = [s["subject_id"] for s in samples]
        if run["split"] == "test":
            record["test_metrics_evaluated"] = True
            write_json(output/"access_record.json", record)
        window_metrics = classification_metrics(labels,probabilities,num_classes=run["num_classes"])
        metrics = {"window_or_clip": window_metrics,
                   "per_subject_window_or_clip": per_subject_metrics(subjects,labels,probabilities,num_classes=run["num_classes"])}
        primary_labels, primary_probs, primary_subjects = labels, probabilities, subjects
        if run["task"] == "fatigue":
            parents, primary_labels, primary_probs = parent_probabilities(samples,probabilities)
            primary_subjects = [p["subject_id"] for p in parents]
            write_json(output/"parent_predictions.json",{"records":parents})
            metrics["parent_240s"] = classification_metrics(primary_labels,primary_probs,num_classes=3)
            metrics["per_subject_parent_240s"] = per_subject_metrics(primary_subjects,primary_labels,primary_probs,num_classes=3)
        majority = int(run["train_majority_label_id"])
        baseline = np.zeros_like(primary_probs); baseline[:,majority]=1
        metrics["train_only_majority"] = classification_metrics(primary_labels,baseline,num_classes=run["num_classes"])
        rows = []
        for i,sample in enumerate(samples):
            row = {k:sample.get(k,"") for k in ("sample_id","subject_id","session_id","parent_id","window_index",
                "window_start_ms","window_end_ms","label_start_ms","label_end_ms","label_id","task_id","label_scheme")}
            row.update(run_id=run["run_id"],seed=run["seed"],split=run["split"],prediction=int(probabilities[i].argmax()))
            for j in range(run["num_classes"]):
                row[f"logit_{j}"]=float(logits[i,j]);row[f"prob_{j}"]=float(probabilities[i,j])
            rows.append(row)
        with (output/"predictions.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        record.update(status="PASS",test_metrics_evaluated=run["split"]=="test",
                      formal_result=run["split"]=="test",predictions=len(rows),
                      checkpoint_sha256=sha256(checkpoint),parameter_count=sum(p.numel() for p in model.parameters()))
        write_json(output/"metrics.json",metrics)
        write_json(output/"access_record.json",record)
        if attempt is not None:
            state=read_json(attempt);state["status"]="PASS";write_json(attempt,state)
            write_json(output/"execution_attempt.json",state)
        write_json(output/"artifact_hashes.json",{p.name:sha256(p) for p in output.iterdir() if p.is_file()})
        return {"status":"PASS","run_id":run["run_id"],"split":run["split"],
                "primary_metrics":metrics.get("parent_240s",window_metrics),"formal_result":record["formal_result"]}
    except Exception as exc:
        record.update(status="FAILED",formal_result=False,error=f"{type(exc).__name__}: {exc}")
        if attempt is not None:
            state=read_json(attempt);state.update(status="FAILED",error=record["error"]);write_json(attempt,state)
        if output.exists():
            write_json(output/"access_record.json",record)
            if attempt is not None:write_json(output/"execution_attempt.json",read_json(attempt))
        raise

def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--artifact-root",type=Path,required=True)
    parser.add_argument("--authorization",type=Path)
    parser.add_argument("--operator",default="")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    values=sys.argv[1:] if argv is None else list(argv)
    args=parser.parse_args(values)
    result=evaluate(args,command=["python","-m","driver_state.r3.evaluate",*values])
    print(json.dumps(result,ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
