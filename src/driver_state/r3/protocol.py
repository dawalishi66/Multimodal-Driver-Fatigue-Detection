"""Validate the release and its owner-issued, command-specific test permission."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[3]
TEAM = {"邓金祥", "胡煦轩", "陈星宇", "饶棋涛", "李坤洋"}
ADAPTERS = {
    "fatigue_can": ("fatigue", ["can"]),
    "fatigue_video": ("fatigue", ["video"]),
    "fatigue_simple": ("fatigue", ["video", "can"]),
    "fatigue_mult": ("fatigue", ["video", "can"]),
    "distraction_video": ("distraction", ["video"]),
    "distraction_audio": ("distraction", ["audio"]),
    "distraction_simple": ("distraction", ["video", "audio"]),
    "distraction_mult": ("distraction", ["video", "audio"]),
}

def read_json(path: Path | str) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value

def sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def under(root: Path | str, relative: str) -> Path:
    path = Path(str(relative).replace("\\", "/"))
    if not relative or path.is_absolute() or ".." in path.parts or ":" in str(relative):
        raise ValueError("expected a safe relative artifact path")
    resolved = (Path(root) / path).resolve()
    resolved.relative_to(Path(root).resolve())
    return resolved

def checked(root: Path | str, spec: dict[str, Any]) -> Path:
    path = under(root, spec["path"])
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"artifact SHA-256 mismatch: {spec['path']}")
    return path

def git_state() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPOSITORY))
    return commit, dirty

def validate_plan(plan: dict[str, Any], run_id: str) -> dict[str, Any]:
    if plan.get("schema_version") != "driver_state_r3_evaluation_v1":
        raise ValueError("unsupported R3 evaluation schema")
    runs = plan.get("runs", [])
    if not runs or any(not r.get("run_id") for r in runs) or len({r.get("run_id") for r in runs}) != len(runs):
        raise ValueError("run IDs must be nonempty and unique")
    matches = [r for r in runs if r["run_id"] == run_id]
    if len(matches) != 1:
        raise ValueError("run ID is not in the frozen plan")
    run = matches[0]
    if run.get("split") not in {"val", "test"} or run.get("task") not in {"fatigue", "distraction"}:
        raise ValueError("only declared fatigue/distraction val/test evaluation is supported")
    if run.get("seed") not in {11, 22, 33}:
        raise ValueError("expected an existing seed 11,22,33 checkpoint")
    if run.get("num_classes") != (3 if run["task"] == "fatigue" else 6):
        raise ValueError("task/class-count mismatch")
    if ADAPTERS.get(run.get("adapter")) != (run["task"], run.get("modalities")):
        raise ValueError("adapter/task/modality mismatch")
    if not isinstance(run.get("train_majority_label_id"), int) or not 0 <= run["train_majority_label_id"] < run["num_classes"]:
        raise ValueError("train majority label is outside the fixed task classes")
    return run

def authorize_test(
    plan_path: Path, plan: dict[str, Any], run: dict[str, Any], *,
    authorization: Path | None, operator: str, command: list[str],
    runtime_commit: str, runtime_dirty: bool,
) -> dict[str, Any] | None:
    """Called before the manifest, feature roots, or checkpoint are opened."""
    if run["split"] != "test":
        return None
    if authorization is None:
        raise PermissionError("test is locked; a concrete R3_TEST_UNLOCKED record is required")
    auth = read_json(authorization)
    if auth.get("status") != "R3_TEST_UNLOCKED" or auth.get("approved_by") != "李坤洋":
        raise PermissionError("test authorization must be issued by the project owner")
    if plan.get("status") != "R3_FROZEN" or auth.get("freeze_sha256") != sha256(plan_path):
        raise PermissionError("test authorization must bind this exact frozen release")
    if runtime_dirty or plan.get("code_commit") != runtime_commit or auth.get("code_commit") != runtime_commit:
        raise PermissionError("test requires the declared clean committed code")
    confirmations = auth.get("version_confirmations", [])
    if {c.get("person") for c in confirmations} != TEAM or len(confirmations) != 5:
        raise PermissionError("all five version confirmations are required")
    scopes = plan.get("version_scopes", {})
    if set(scopes) != TEAM:
        raise PermissionError("the freeze must declare each member's version scope")
    for confirmation in confirmations:
        if (confirmation.get("status") != "R3_VERSION_CONFIRMED"
                or not scopes.get(confirmation["person"])
                or confirmation.get("scope_sha256") != scopes[confirmation["person"]]):
            raise PermissionError("version confirmations must bind the member's own scope")
    allowed = [r for r in auth.get("runs", []) if r.get("run_id") == run["run_id"]]
    if len(allowed) != 1:
        raise PermissionError("this run is not individually authorized")
    record = allowed[0]
    expected = {"operator": operator, "command": command, "task": run["task"],
                "seed": run["seed"], "manifest_sha256": run["manifest"]["sha256"],
                "checkpoint_sha256": run["checkpoint"]["sha256"],
                "config_sha256": run["training_config_sha256"]}
    if not operator or any(record.get(k) != v for k, v in expected.items()):
        raise PermissionError("test command/operator/artifact binding mismatch")
    roots = plan.get("execution_roots")
    if (not isinstance(roots, dict)
            or set(roots) != {"data_root", "artifact_root", "output_root"}
            or auth.get("execution_roots") != roots):
        raise PermissionError("test requires matching frozen execution roots")
    for relative in roots.values():
        under(plan_path.resolve().parent, relative)
    if not record.get("output_path"):
        raise PermissionError("test requires an explicitly authorized output path")
    under(plan_path.resolve().parent, record["output_path"]).relative_to(
        under(plan_path.resolve().parent, roots["output_root"]))
    return auth


def resolve_test_paths(plan_path, plan, run, auth, *, data_root, artifact_root, output):
    """Resolve relative runtime arguments against the frozen plan, never cwd."""
    base = Path(plan_path).resolve().parent
    roots = {key: under(base, value) for key,value in plan["execution_roots"].items()}
    def resolve(value):
        value = Path(value)
        return value.resolve() if value.is_absolute() else (base/value).resolve()
    resolved_data, resolved_artifacts, resolved_output = map(resolve,(data_root,artifact_root,output))
    record = next(r for r in auth["runs"] if r["run_id"]==run["run_id"])
    authorized_output = under(base,record["output_path"])
    if (resolved_data != roots["data_root"] or resolved_artifacts != roots["artifact_root"]
            or resolved_output != authorized_output or resolved_output == roots["output_root"]):
        raise PermissionError("canonical data/artifact/output paths differ from authorization")
    resolved_output.relative_to(roots["output_root"])
    return resolved_data,resolved_artifacts,resolved_output


def claim_test_attempt(plan_path, run, authorization, auth, *, output, data_root, artifact_root):
    """Atomic per-freeze/run attempt chain anchored at the immutable release root."""
    freeze_hash=sha256(plan_path)
    key=hashlib.sha256((freeze_hash+"|"+run["run_id"]).encode()).hexdigest()
    # Short directory names also support Windows paths; the full key is checked below.
    folder=Path(plan_path).resolve().parent/".r3_ledger"/key[:24]
    folder.mkdir(parents=True,exist_ok=True)
    attempts=sorted(folder.glob("[0-9][0-9][0-9][0-9].json"))
    record=next(r for r in auth["runs"] if r["run_id"]==run["run_id"])
    previous_hash=None
    if attempts:
        if [p.name for p in attempts] != [f"{i:04d}.json" for i in range(1,len(attempts)+1)]:
            raise PermissionError("execution ledger is incomplete; owner investigation required")
        previous=read_json(attempts[-1]);previous_hash=sha256(attempts[-1])
        if (previous.get("execution_key") != key or previous.get("status") != "FAILED"
                or record.get("retry_after_attempt_sha256") != previous_hash
                or not str(record.get("retry_reason", "")).strip()
                or previous.get("authorization_sha256") == sha256(authorization)):
            raise PermissionError("run already started; a new explicit failed-attempt retry authorization is required")
    elif record.get("retry_after_attempt_sha256"):
        raise PermissionError("retry refers to a missing original attempt")
    if len(attempts)>=9999:
        raise PermissionError("execution ledger limit reached")
    path=folder/f"{len(attempts)+1:04d}.json"
    value={"status":"STARTED","execution_key":key,"run_id":run["run_id"],
           "freeze_sha256":freeze_hash,"authorization_sha256":sha256(authorization),
           "output_path":str(Path(output).resolve()),"data_root":str(Path(data_root).resolve()),
           "artifact_root":str(Path(artifact_root).resolve()),
           "retry_after_attempt_sha256":previous_hash,"retry_reason":record.get("retry_reason"),
           "attempt_number":len(attempts)+1}
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2)
    return path
