"""Synthetic regression evidence for R3 review; never opens real test data."""
from argparse import Namespace
import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from driver_state.r3 import evaluate as runner
from driver_state.r3.data import fatigue_parent_groups, load_manifest
from driver_state.r3.protocol import (claim_test_attempt, read_json, resolve_test_paths,
                                      sha256)
from driver_state.r3.summarize import summarize
from test_r3_protocol import fixture_auth, fixture_plan, parent_samples, save
from test_r3_evaluation import synthetic_eval


def test_changed_cwd_or_moved_output_cannot_restart_test(tmp_path, monkeypatch):
    plan,path,run=fixture_plan(tmp_path)
    auth,command=fixture_auth(tmp_path,plan,path,run)
    ap=save(tmp_path/"SYNTHETIC_auth.json",auth)
    monkeypatch.setattr(runner,"git_state",lambda:(plan["code_commit"],False))
    opened=[]
    def fail_manifest(*args):
        opened.append(True)
        raise ValueError("SYNTHETIC controlled failure before feature access")
    monkeypatch.setattr(runner,"load_manifest",fail_manifest)
    args=Namespace(freeze=path,run_id=run["run_id"],authorization=ap,
        operator="SYNTHETIC_OPERATOR",data_root=Path("."),artifact_root=Path("."),
        output=Path("results/run"),device="cpu")
    for name in ("cwd1","cwd2"):(tmp_path/name).mkdir()
    monkeypatch.chdir(tmp_path/"cwd1")
    with pytest.raises(ValueError,match="controlled failure"):runner.evaluate(args,command=command)
    (tmp_path/"results/run").rename(tmp_path/"results/preserved_failure")
    monkeypatch.chdir(tmp_path/"cwd2")
    with pytest.raises(PermissionError,match="already started"):runner.evaluate(args,command=command)
    assert len(opened)==1
    assert len(list((tmp_path/".r3_ledger").glob("*/0001.json")))==1
    assert not (tmp_path/"cwd2/results").exists()


@pytest.mark.parametrize("field",["data_root","artifact_root","output"])
def test_canonical_paths_must_match_frozen_authorization(tmp_path,field):
    plan,path,run=fixture_plan(tmp_path);auth,_=fixture_auth(tmp_path,plan,path,run)
    args=dict(data_root=Path("."),artifact_root=Path("."),output=Path("results/run"))
    args[field]=tmp_path/"SYNTHETIC_OTHER"
    with pytest.raises(PermissionError):resolve_test_paths(path,plan,run,auth,**args)


def test_retry_requires_new_linked_authorization_and_retains_attempts(tmp_path):
    plan,path,run=fixture_plan(tmp_path);auth,_=fixture_auth(tmp_path,plan,path,run)
    ap=save(tmp_path/"SYNTHETIC_auth.json",auth)
    roots=dict(output=tmp_path/"results/run",data_root=tmp_path,artifact_root=tmp_path)
    first=claim_test_attempt(path,run,ap,auth,**roots)
    # STARTED must also refuse an independently issued second authorization.
    retry=copy.deepcopy(auth);retry["note"]="SYNTHETIC fresh authorization"
    rp=save(tmp_path/"SYNTHETIC_retry.json",retry)
    with pytest.raises(PermissionError):claim_test_attempt(path,run,rp,retry,**roots)
    failed=read_json(first);failed["status"]="FAILED";save(first,failed)
    with pytest.raises(PermissionError):claim_test_attempt(path,run,rp,retry,**roots)
    retry["runs"][0].update(retry_after_attempt_sha256=sha256(first),retry_reason="SYNTHETIC I/O repaired")
    save(rp,retry)
    second=claim_test_attempt(path,run,rp,retry,**roots)
    assert second.name=="0002.json" and read_json(first)["status"]=="FAILED"
    assert read_json(second)["retry_after_attempt_sha256"]==sha256(first)
    done=read_json(second);done["status"]="PASS";save(second,done)
    retry["runs"][0]["retry_after_attempt_sha256"]=sha256(second);save(rp,retry)
    with pytest.raises(PermissionError):claim_test_attempt(path,run,rp,retry,**roots)


def test_atomic_attempt_claim_has_one_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    plan,path,run=fixture_plan(tmp_path);auth,_=fixture_auth(tmp_path,plan,path,run)
    ap=save(tmp_path/"SYNTHETIC_auth.json",auth)
    def claim(_):
        try:
            return claim_test_attempt(path,run,ap,auth,output=tmp_path/"results/run",
                data_root=tmp_path,artifact_root=tmp_path)
        except (PermissionError,FileExistsError,json.JSONDecodeError):return None
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(claim,range(2)))
    assert sum(p is not None for p in results)==1


@pytest.mark.parametrize("mutation",["cross_label","missing_boundary","wrong_end","wrong_index","duplicate_time"])
def test_parent_boundaries_cannot_be_inferred_from_just_eight_starts(mutation):
    samples=parent_samples()
    if mutation=="cross_label":
        for i,s in enumerate(samples):
            s["window_start_ms"]=(i+4)*30000;s["window_end_ms"]=(i+5)*30000
            s["label_start_ms"]=0 if i<4 else 240000
            s["label_end_ms"]=s["label_start_ms"]+240000
    elif mutation=="missing_boundary":samples[0].pop("label_end_ms")
    elif mutation=="wrong_end":samples[-1]["window_end_ms"]+=1
    elif mutation=="wrong_index":samples[-1]["window_index"]=0
    else:
        for k in ("window_start_ms","window_end_ms"):samples[-1][k]=samples[0][k]
    with pytest.raises(ValueError):fatigue_parent_groups(samples)
    with pytest.raises(ValueError):runner.parent_probabilities(samples,np.tile([.1,.7,.2],(8,1)))


def test_manifest_rejects_eight_individually_valid_cross_parent_windows(synthetic_eval):
    args,run,_=synthetic_eval
    p=args.data_root/run["manifest"]["path"];value=read_json(p)
    for i,s in enumerate(value["samples"]):
        s["window_start_ms"]=(i+4)*30000;s["window_end_ms"]=(i+5)*30000
        s["label_start_ms"]=0 if i<4 else 240000
        s["label_end_ms"]=s["label_start_ms"]+240000
    save(p,value);run["manifest"]["sha256"]=sha256(p)
    with pytest.raises(ValueError,match="interval mismatch"):load_manifest(args.data_root,run)


def test_all_features_validated_before_any_model_forward(synthetic_eval,monkeypatch):
    args,run,samples=synthetic_eval
    # A corrupt last sample must fail before even constructing the classifier.
    feature=args.data_root/samples[-1]["features"]["can"]["path"]
    feature.write_bytes(b"SYNTHETIC corruption")
    from driver_state.r3 import models
    def forbidden(*a,**kw):raise AssertionError("classifier was constructed before full input validation")
    monkeypatch.setattr(models,"build_model",forbidden)
    with pytest.raises(ValueError,match="SHA-256"):runner.evaluate(args,command=["SYNTHETIC_VAL"])


@pytest.fixture
def synthetic_comparison(synthetic_eval):
    """Duplicate toy outputs to exercise summary contracts, not model quality."""
    args,base_run,_=synthetic_eval
    runner.evaluate(args,command=["SYNTHETIC_VAL"])
    template=args.output
    runs=[]
    adapters={"VideoBaseline":("fatigue_video",["video"]),"CanBaseline":("fatigue_can",["can"]),
              "SimpleFusion":("fatigue_simple",["video","can"]),"DualModalMulT":("fatigue_mult",["video","can"])}
    manifest_path=args.data_root/base_run["manifest"]["path"]
    manifest=read_json(manifest_path)
    for s in manifest["samples"]:s["features"]["video"]=s["features"]["can"].copy()
    # Features are never loaded by summarize. This explicit synthetic reference
    # only gives all toy runs the same two-modality metadata.
    save(manifest_path,manifest)
    import shutil
    root=template.parent/"SYNTHETIC_runs";root.mkdir()
    for model,(adapter,modalities) in adapters.items():
        for seed in (11,22,33):
            run=copy.deepcopy(base_run);run.update(model=model,adapter=adapter,modalities=modalities,seed=seed,
                run_id=f"SYNTHETIC_{model}_{seed}")
            run["manifest"]["sha256"]=sha256(manifest_path);runs.append(run)
            folder=root/run["run_id"];shutil.copytree(template,folder)
            with (folder/"predictions.csv").open(encoding="utf-8",newline="") as stream:rows=list(csv.DictReader(stream))
            for row in rows:row.update(run_id=run["run_id"],seed=str(seed))
            write_rows(folder/"predictions.csv",rows)
    plan=read_json(args.freeze);plan["runs"]=runs;save(args.freeze,plan)
    for run in runs:
        folder=root/run["run_id"];access=read_json(folder/"access_record.json")
        access.update(run_id=run["run_id"],seed=run["seed"],freeze_sha256=sha256(args.freeze))
        save(folder/"access_record.json",access);rehash(folder)
    return args,root,runs


def rehash(folder):
    save(folder/"artifact_hashes.json",{p.name:sha256(p) for p in folder.iterdir()
                                      if p.is_file() and p.name!="artifact_hashes.json"})


def write_rows(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def test_complete_summary_independently_recomputes_all_metrics(synthetic_comparison):
    args,root,_=synthetic_comparison
    report=summarize(args.freeze,root,root.parent/"SYNTHETIC_summary",data_root=args.data_root)
    assert report["status"]=="VAL_REPLAY_SUMMARY_PASS" and len(report["models"])==4


@pytest.mark.parametrize("mutation",["empty_hashes","missing_hash","missing_manifest","different_ids",
    "label","subject","session","window_index","window_end_ms","label_end_ms",
    "parent_probability","per_subject","majority","logits"])
def test_summary_rejects_semantic_changes_even_with_rehashed_outputs(synthetic_comparison,mutation):
    args,root,runs=synthetic_comparison;folder=root/runs[0]["run_id"]
    if mutation=="empty_hashes":save(folder/"artifact_hashes.json",{})
    elif mutation=="missing_hash":
        inventory=read_json(folder/"artifact_hashes.json");inventory.pop("metrics.json");save(folder/"artifact_hashes.json",inventory)
    elif mutation=="missing_manifest":(args.data_root/runs[0]["manifest"]["path"]).unlink()
    elif mutation in {"parent_probability","per_subject","majority"}:
        if mutation=="parent_probability":
            p=folder/"parent_predictions.json";v=read_json(p);v["records"][0]["probabilities"]=[.1,.8,.1]
        else:
            p=folder/"metrics.json";v=read_json(p)
            if mutation=="per_subject":v["per_subject_parent_240s"]["A"]["accuracy"]=-1
            else:v["train_only_majority"]["accuracy"]=-1
        save(p,v);rehash(folder)
    else:
        p=folder/"predictions.csv"
        with p.open(encoding="utf-8",newline="") as stream:rows=list(csv.DictReader(stream))
        key={"different_ids":"sample_id","label":"label_id","subject":"subject_id",
             "session":"session_id","logits":"logit_0"}.get(mutation,mutation)
        rows[0][key]="SYNTHETIC_TAMPERED" if key in {"sample_id","subject_id","session_id"} else "999"
        write_rows(p,rows);rehash(folder)
    with pytest.raises((ValueError,FileNotFoundError)):
        summarize(args.freeze,root,root.parent/"SYNTHETIC_summary",data_root=args.data_root)
