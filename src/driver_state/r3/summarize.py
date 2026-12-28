"""Recompute saved predictions and summarize every declared three-seed model."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
from driver_state.evaluation.classification import classification_metrics, per_subject_metrics
from .evaluate import parent_probabilities, write_json
from .protocol import read_json, sha256, under, validate_plan
from .data import load_manifest

EXPECTED_MODELS = {
    "fatigue": {"VideoBaseline", "CanBaseline", "SimpleFusion", "DualModalMulT"},
    "distraction": {"VideoBaseline", "AudioBaseline", "SimpleFusion", "DualModalMulT"},
}

def require_equal(actual, expected, context):
    """Compare complete recomputed reports, including supported-class metrics."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys()!=expected.keys():
            raise ValueError(f"{context}: report keys differ")
        for key in expected:
            require_equal(actual[key],expected[key],f"{context}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual,list) or len(actual)!=len(expected):
            raise ValueError(f"{context}: list lengths differ")
        for i,(left,right) in enumerate(zip(actual,expected)):
            require_equal(left,right,f"{context}[{i}]")
    elif isinstance(expected,float):
        if (not isinstance(actual,(int,float)) or not np.isfinite(actual)
                or not np.isclose(actual,expected,rtol=0,atol=1e-12)):
            raise ValueError(f"{context}: numeric value differs")
    elif actual!=expected:
        raise ValueError(f"{context}: value differs")


def summarize(plan_path: Path, runs_root: Path, output: Path, *, data_root: Path) -> dict:
    if output.exists():
        raise FileExistsError("summary output already exists")
    plan=read_json(plan_path)
    runs=plan.get("runs",[])
    if not runs:
        raise ValueError("the comparison has no declared runs")
    grouped_runs=defaultdict(list)
    for run in runs:
        validate_plan(plan,run["run_id"])
        if run.get("model") not in EXPECTED_MODELS[run["task"]]:
            raise ValueError("unexpected comparison model")
        grouped_runs[(run["task"],run["model"],run["split"])].append(run)
    for values in grouped_runs.values():
        if sorted(r["seed"] for r in values)!=[11,22,33]:
            raise ValueError("each model requires all three existing seeds 11/22/33")
    for task in {r["task"] for r in runs}:
        if {r["model"] for r in runs if r["task"]==task}!=EXPECTED_MODELS[task]:
            raise ValueError("the task comparison is missing a required baseline or fusion model")
    records,grouped,cohorts=[],defaultdict(list),{}
    freeze_hash=sha256(plan_path)
    for run in runs:
        # Metadata is read and hash-checked independently of the exported predictions.
        samples=load_manifest(data_root,run)
        folder=under(runs_root,run["run_id"])
        access=read_json(folder/"access_record.json")
        expected_access={"status":"PASS","freeze_sha256":freeze_hash,
            "checkpoint_sha256":run["checkpoint"]["sha256"],"run_id":run["run_id"],
            "task":run["task"],"split":run["split"],"seed":run["seed"],
            "code_commit":plan["code_commit"],"runtime_dirty":False,
            "predictions":len(samples)}
        if any(access.get(k)!=v for k,v in expected_access.items()):
            raise ValueError("run acceptance or artifact binding mismatch")
        is_test=run["split"]=="test"
        if any(access.get(k) is not is_test for k in (
                "formal_result","test_manifest_accessed","test_features_loaded","test_metrics_evaluated")):
            raise ValueError("run access flags differ from the frozen split")
        if is_test and not access.get("authorization_sha256"):
            raise ValueError("test summary requires authorized completed runs")
        inventory=read_json(folder/"artifact_hashes.json")
        required={"access_record.json","predictions.csv","metrics.json"}
        if run["task"]=="fatigue":required.add("parent_predictions.json")
        if is_test:required.add("execution_attempt.json")
        actual_files={p.relative_to(folder).as_posix() for p in folder.rglob("*")
                      if p.is_file() and p.name!="artifact_hashes.json"}
        if not required.issubset(inventory) or set(inventory)!=actual_files:
            raise ValueError("required complete artifact hash inventory is missing")
        for name,expected in inventory.items():
            if sha256(under(folder,name))!=expected:
                raise ValueError("evaluation output was modified")
        if is_test:
            attempt=read_json(folder/"execution_attempt.json")
            if (attempt.get("status")!="PASS" or attempt.get("run_id")!=run["run_id"]
                    or attempt.get("freeze_sha256")!=freeze_hash
                    or attempt.get("authorization_sha256")!=access["authorization_sha256"]
                    or attempt.get("output_path")!=access.get("resolved_output")):
                raise ValueError("test execution attempt binding mismatch")
        with (folder/"predictions.csv").open(encoding="utf-8",newline="") as stream:
            predictions=list(csv.DictReader(stream))
        if (len(predictions)!=len(samples)
                or [p["sample_id"] for p in predictions]!=[s["sample_id"] for s in samples]):
            raise ValueError("saved prediction IDs/order differ from the frozen manifest")
        identity_fields=["subject_id","session_id","split","label_id"]
        identity_fields+=(["parent_id","window_index","window_start_ms","window_end_ms",
                            "label_start_ms","label_end_ms"] if run["task"]=="fatigue"
                          else ["task_id","label_scheme"])
        for p,sample in zip(predictions,samples):
            if (p.get("run_id")!=run["run_id"] or p.get("seed")!=str(run["seed"])
                    or any(p.get(k)!=str(sample[k]) for k in identity_fields)):
                raise ValueError("prediction identity/label/time differs from the frozen manifest")
        fingerprint=hashlib.sha256(json.dumps(
            [{k:s[k] for k in ["sample_id",*identity_fields]} for s in samples],
            sort_keys=True,separators=(",",":")).encode()).hexdigest()
        cohort_key=(run["task"],run["split"])
        cohort=(run["manifest"]["sha256"],fingerprint)
        if cohort_key in cohorts and cohorts[cohort_key]!=cohort:
            raise ValueError("four-model comparison requires the same actual frozen cohort")
        cohorts[cohort_key]=cohort
        n=run["num_classes"]
        labels=np.asarray([s["label_id"] for s in samples])
        # The evaluator exports float32 softmax. Preserve that dtype for its mean.
        probs=np.asarray([[float(p[f"prob_{i}"]) for i in range(n)] for p in predictions],dtype=np.float32)
        logits=np.asarray([[float(p[f"logit_{i}"]) for i in range(n)] for p in predictions],dtype=np.float64)
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite saved logits")
        stable=np.exp(logits-logits.max(axis=1,keepdims=True))
        stable/=stable.sum(axis=1,keepdims=True)
        if not np.allclose(probs,stable,rtol=0,atol=1e-6):
            raise ValueError("fixed-order probabilities do not match saved logits")
        if any(int(p["prediction"])!=int(q.argmax()) for p,q in zip(predictions,probs)):
            raise ValueError("stored prediction is not the fixed-order probability argmax")
        subjects=[s["subject_id"] for s in samples]
        window_metrics=classification_metrics(labels,probs,num_classes=n)
        recomputed={"window_or_clip":window_metrics,
            "per_subject_window_or_clip":per_subject_metrics(subjects,labels,probs,num_classes=n)}
        primary=window_metrics
        primary_labels,primary_probs=labels,probs
        if run["task"]=="fatigue":
            parents,primary_labels,primary_probs=parent_probabilities(samples,probs)
            require_equal(read_json(folder/"parent_predictions.json"),{"records":parents},"parent predictions")
            primary=classification_metrics(primary_labels,primary_probs,num_classes=n)
            recomputed["parent_240s"]=primary
            recomputed["per_subject_parent_240s"]=per_subject_metrics(
                [p["subject_id"] for p in parents],primary_labels,primary_probs,num_classes=n)
        majority=np.zeros_like(primary_probs);majority[:,run["train_majority_label_id"]]=1
        recomputed["train_only_majority"]=classification_metrics(primary_labels,majority,num_classes=n)
        require_equal(read_json(folder/"metrics.json"),recomputed,"saved metrics")
        record={"task":run["task"],"model":run["model"],"split":run["split"],
            "seed":run["seed"],"macro_f1":primary["macro_f1_fixed_classes"],
            "accuracy":primary["accuracy"],"balanced_accuracy":primary["balanced_accuracy_supported_classes"],
            "high_fatigue_recall":primary["per_class"][2]["recall"] if n==3 else None,
            "sample_count":primary["sample_count"],"parameter_count":access["parameter_count"]}
        grouped[(run["task"],run["model"],run["split"])].append((run,record));records.append(record)
    summaries = []
    for (task,model,split), values in sorted(grouped.items()):
        if sorted(r["seed"] for _,r in values) != [11,22,33]:
            raise ValueError("each model requires all three existing seeds 11/22/33")
        if len({r["manifest"]["sha256"] for r,_ in values}) != 1:
            raise ValueError("three seeds must use the same frozen evaluation manifest")
        summary={"task":task,"model":model,"split":split,"seeds":[11,22,33],
                 "primary_unit":"parent_240s" if task=="fatigue" else "original_clip",
                 "feature_encoder_cost_included":False,"sample_std_ddof":1}
        for metric in ["macro_f1","accuracy","balanced_accuracy","high_fatigue_recall"]:
            numbers=[r[metric] for _,r in values]
            if numbers[0] is not None:
                summary[metric]={"mean":float(np.mean(numbers)),"sample_std":float(np.std(numbers,ddof=1))}
        summaries.append(summary)
    for task in {r["task"] for r in plan["runs"]}:
        if {r["model"] for r in plan["runs"] if r["task"]==task} != EXPECTED_MODELS[task]:
            raise ValueError("the task comparison is missing a required baseline or fusion model")
        manifests={r["manifest"]["sha256"] for r in plan["runs"] if r["task"]==task}
        if len(manifests)!=1:
            raise ValueError("four-model comparison requires one common evaluation cohort")
    split_set={r["split"] for r in plan["runs"]}
    if len(split_set)!=1:
        raise ValueError("do not combine val and test into one result summary")
    report={"status":"EVALUATIONS_COMPLETE_AWAITING_INDEPENDENT_ACCEPTANCE" if split_set=={"test"} else "VAL_REPLAY_SUMMARY_PASS",
            "freeze_sha256":freeze_hash,"formal_test_runs":split_set=={"test"},
            "R3_accepted":False,"independent_review_or_main_merge_claimed":False,
            "per_seed":records,"models":summaries}
    output.mkdir(parents=True)
    write_json(output/"summary.json",report)
    with (output/"per_seed.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    return report

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",type=Path,required=True)
    parser.add_argument("--runs-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,required=True)
    args=parser.parse_args(argv)
    result=summarize(args.freeze,args.runs_root,args.output,data_root=args.data_root)
    print(json.dumps({"status":result["status"],"model_groups":len(result["models"])},ensure_ascii=False))
    return 0

if __name__=="__main__":raise SystemExit(main())
