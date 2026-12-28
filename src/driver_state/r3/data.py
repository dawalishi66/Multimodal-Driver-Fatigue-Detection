"""Evaluation-only five-array loader. Training Dataset test locks stay intact."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from driver_state.constants import ULDD_SPLIT_BY_SUBJECT, dcpt_formal_label
from .protocol import checked, read_json

FIELDS = {"x", "time_s", "valid_mask", "support_s", "observed_fraction"}
DTYPES = {"x": "float32", "time_s": "float64", "valid_mask": "bool",
          "support_s": "float64", "observed_fraction": "float32"}
SHAPES = {"fatigue": {"video": (6, 96), "can": (300, 9)},
          "distraction": {"video": (10, 512), "audio": (5, 2048)}}

def fatigue_parent_groups(samples):
    """Require each named parent to cover exactly its one 240-second interval."""
    groups={};seen=set();time_keys=set()
    required={"sample_id","parent_id","subject_id","session_id","split","label_id",
              "window_index","window_start_ms","window_end_ms","label_start_ms","label_end_ms"}
    for sample in samples:
        if not required.issubset(sample):
            raise ValueError("fatigue parent requires identity, index, and label/window boundaries")
        if sample["sample_id"] in seen:
            raise ValueError("fatigue parent has duplicate samples")
        seen.add(sample["sample_id"])
        time_key=tuple(sample[k] for k in ("subject_id","session_id","window_start_ms","window_end_ms"))
        if time_key in time_keys:
            raise ValueError("fatigue windows duplicate an actual subject/session time interval")
        time_keys.add(time_key)
        groups.setdefault(sample["parent_id"],[]).append(sample)
    for parent,values in groups.items():
        if len(values)!=8:
            raise ValueError("each fatigue parent requires exactly eight distinct windows")
        identities={tuple(s[k] for k in ("subject_id","session_id","split","label_id","label_start_ms","label_end_ms")) for s in values}
        if len(identities)!=1:
            raise ValueError("parent identity/label interval mismatch")
        left,right=values[0]["label_start_ms"],values[0]["label_end_ms"]
        if left<0 or left%240000 or right-left!=240000:
            raise ValueError("parent label interval must be one aligned 240-second interval")
        ordered=sorted(values,key=lambda s:s["window_start_ms"])
        if any(s["window_index"]!=i or s["window_start_ms"]!=left+i*30000
               or s["window_end_ms"]!=left+(i+1)*30000 for i,s in enumerate(ordered)):
            raise ValueError("parent requires eight contiguous windows exactly covering its label interval")
    return groups

def load_manifest(root: Path, run: dict[str, Any]) -> list[dict[str, Any]]:
    document = read_json(checked(root, run["manifest"]))
    if document.get("schema_version") != "driver_state_r3_samples_v1":
        raise ValueError("unsupported evaluation manifest schema")
    if document.get("task") != run["task"] or document.get("split") != run["split"]:
        raise ValueError("manifest task or split differs from the frozen run")
    samples = document.get("samples", [])
    ids = [s.get("sample_id") for s in samples]
    if not samples or any(not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("sample IDs must be nonempty and unique")
    if len(samples) != run["expected_samples"]:
        raise ValueError("sample count differs from the frozen run")
    for sample in samples:
        if sample.get("split") != run["split"] or not sample.get("subject_id") or not sample.get("session_id"):
            raise ValueError("sample identity/split is incomplete")
        if not isinstance(sample.get("label_id"), int) or not 0 <= sample["label_id"] < run["num_classes"]:
            raise ValueError("sample label is outside the fixed task classes")
        if not set(run["modalities"]).issubset(sample.get("features", {})):
            raise ValueError("required frozen modality is absent")
        if run["task"] == "fatigue" and not sample.get("parent_id"):
            raise ValueError("fatigue samples require a parent ID")
        if run["task"] == "fatigue":
            if ULDD_SPLIT_BY_SUBJECT.get(sample["subject_id"]) != run["split"]:
                raise ValueError("fatigue subject differs from the fixed train/val/test split")
            start, end = sample["window_start_ms"], sample["window_end_ms"]
            left, right = sample["label_start_ms"], sample["label_end_ms"]
            if (end-start != 30000 or right-left != 240000 or left < 0 or left % 240000
                    or start % 30000 or not left <= start < end <= right):
                raise ValueError("fatigue window or parent time range is invalid")
        elif (sample.get("label_scheme") != "dcpt_video_6c_v1"
              or dcpt_formal_label(sample.get("task_id", ""))[0] != sample["label_id"]):
            raise ValueError("DCPT raw task and frozen six-class label disagree")
    if run["task"]=="fatigue":
        fatigue_parent_groups(samples)
    return samples

def load_stream(root: Path, task: str, modality: str, spec: dict[str, Any]) -> dict[str, np.ndarray]:
    path = checked(root, spec)
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != FIELDS:
            raise ValueError("feature must contain exactly the five standard arrays")
        arrays = {k: z[k].copy() for k in FIELDS}
    t, d = SHAPES[task][modality]
    shapes = {"x": (t,d), "time_s": (t,), "valid_mask": (t,),
              "support_s": (t,2), "observed_fraction": (t,)}
    for key, value in arrays.items():
        if value.shape != shapes[key] or value.dtype != np.dtype(DTYPES[key]):
            raise ValueError(f"incorrect {modality} {key} shape/dtype")
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            raise ValueError("nonfinite feature values")
    if not arrays["valid_mask"].any():
        raise ValueError("all-invalid samples are forbidden")
    offset = float(spec.get("time_offset_s", 0.0))
    if not np.isfinite(offset):
        raise ValueError("nonfinite time offset")
    arrays["time_s"] -= offset
    arrays["support_s"] -= offset
    support, times = arrays["support_s"], arrays["time_s"]
    duration = 30 if task == "fatigue" else 10
    if (np.any(np.diff(times) <= 0) or np.any(support[:,0] < -1e-6)
            or np.any(support[:,1] > duration+1e-6)
            or np.any(support[:,1] <= support[:,0])
            or np.any(times <= support[:,0]) or np.any(times >= support[:,1])):
        raise ValueError("feature times/support do not lie inside the common sample")
    if np.any((arrays["observed_fraction"] < 0) | (arrays["observed_fraction"] > 1)):
        raise ValueError("observed fractions must be in [0,1]")
    return arrays
