"""Explicitly synthetic authorization and data fixtures; no real test is used."""
import copy
import json
from argparse import Namespace
import numpy as np
import pytest
from driver_state.r3 import evaluate as runner
from driver_state.r3.protocol import TEAM, authorize_test, sha256, validate_plan

def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False),encoding="utf-8")
    return path

def fixture_plan(tmp_path,split="test"):
    run={"run_id":"SYNTHETIC_VIDEO_11","task":"distraction","split":split,"seed":11,
         "adapter":"distraction_video","modalities":["video"],"num_classes":6,
         "train_majority_label_id":0,"manifest":{"path":"not-opened.json","sha256":"a"*64},
         "checkpoint":{"path":"not-opened.pt","sha256":"b"*64},"training_config_sha256":"c"*64}
    plan={"schema_version":"driver_state_r3_evaluation_v1","status":"R3_FROZEN",
          "execution_roots":{"data_root":".","artifact_root":".","output_root":"results"},
          "code_commit":"1"*40,"version_scopes":{p:"2"*64 for p in TEAM},"runs":[run],"synthetic_fixture":True}
    path=save(tmp_path/"SYNTHETIC_plan.json",plan)
    return plan,path,run

def fixture_auth(tmp_path,plan,path,run):
    command=["python","-m","driver_state.r3.evaluate","SYNTHETIC_COMMAND"]
    auth={"status":"R3_TEST_UNLOCKED","approved_by":"李坤洋","freeze_sha256":sha256(path),
          "code_commit":plan["code_commit"],"synthetic_fixture":True,
          "execution_roots":plan["execution_roots"],
          "version_confirmations":[{"person":p,"status":"R3_VERSION_CONFIRMED", "scope_sha256":plan["version_scopes"][p],"synthetic_fixture":True} for p in sorted(TEAM)],
          "runs":[{"run_id":run["run_id"],"operator":"SYNTHETIC_OPERATOR","command":command,
                   "task":run["task"],"seed":11,"manifest_sha256":run["manifest"]["sha256"],
                   "checkpoint_sha256":run["checkpoint"]["sha256"],"config_sha256":run["training_config_sha256"],"output_path":"results/run"}]}
    return auth,command

def check_auth(path,plan,run,authorization,command,dirty=False):
    return authorize_test(path,plan,run,authorization=authorization,
                          operator="SYNTHETIC_OPERATOR",command=command,
                          runtime_commit=plan["code_commit"],runtime_dirty=dirty)

def test_test_rejected_before_manifest_or_checkpoint_access(tmp_path,monkeypatch):
    plan,path,run=fixture_plan(tmp_path)
    monkeypatch.setattr(runner,"git_state",lambda:(plan["code_commit"],False))
    def forbidden(*args,**kwargs):raise AssertionError("test manifest was opened")
    monkeypatch.setattr(runner,"load_manifest",forbidden)
    args=Namespace(freeze=path,run_id=run["run_id"],authorization=None,operator="",output=tmp_path/"untouched",data_root=tmp_path,artifact_root=tmp_path,device="cpu")
    with pytest.raises(PermissionError,match="test is locked"):
        runner.evaluate(args,command=["synthetic"])
    assert not args.output.exists()

@pytest.mark.parametrize("mutation",["missing_person","wrong_bundle","wrong_command","wrong_checkpoint","wrong_freeze","dirty_code"])
def test_wrong_authorization_binding_rejected(tmp_path,mutation):
    plan,path,run=fixture_plan(tmp_path);auth,command=fixture_auth(tmp_path,plan,path,run)
    if mutation=="missing_person":auth["version_confirmations"].pop()
    elif mutation=="wrong_bundle":auth["version_confirmations"][0]["scope_sha256"]="0"*64
    elif mutation=="wrong_command":auth["runs"][0]["command"]=["other"]
    elif mutation=="wrong_checkpoint":auth["runs"][0]["checkpoint_sha256"]="0"*64
    elif mutation=="wrong_freeze":auth["freeze_sha256"]="0"*64
    ap=save(tmp_path/"SYNTHETIC_auth.json",auth)
    with pytest.raises(PermissionError):check_auth(path,plan,run,ap,command,mutation=="dirty_code")

def test_complete_synthetic_permission_validates_without_data_access(tmp_path):
    plan,path,run=fixture_plan(tmp_path);auth,command=fixture_auth(tmp_path,plan,path,run)
    ap=save(tmp_path/"SYNTHETIC_auth.json",auth)
    assert check_auth(path,plan,run,ap,command)["synthetic_fixture"] is True
    assert not (tmp_path/"not-opened.json").exists()

def test_wrong_adapter_task_and_duplicate_run_ids_rejected(tmp_path):
    plan,path,run=fixture_plan(tmp_path)
    wrong=copy.deepcopy(plan);wrong["runs"][0]["adapter"]="fatigue_can"
    with pytest.raises(ValueError,match="adapter"):validate_plan(wrong,run["run_id"])
    plan["runs"].append(copy.deepcopy(run))
    with pytest.raises(ValueError,match="unique"):validate_plan(plan,run["run_id"])

def parent_samples():
    return [{"sample_id":f"SYNTHETIC_{i}","parent_id":"SYNTHETIC_PARENT",
             "subject_id":"SYNTHETIC_SUBJECT","session_id":"SYNTHETIC_SESSION",
             "split":"val","label_id":1,"window_index":i,"window_start_ms":i*30000,
             "window_end_ms":(i+1)*30000,"label_start_ms":0,"label_end_ms":240000} for i in range(8)]

def test_parent_aggregation_requires_eight_contiguous_windows():
    samples=parent_samples();p=np.tile([.1,.7,.2],(8,1))
    result,y,mean=runner.parent_probabilities(samples,p)
    assert result[0]["window_count"]==8 and y.tolist()==[1]
    np.testing.assert_allclose(mean,[[.1,.7,.2]])
    with pytest.raises(ValueError,match="eight"):runner.parent_probabilities(samples[:-1],p[:-1])
    samples[-1]["window_start_ms"]+=30000
    with pytest.raises(ValueError,match="contiguous"):runner.parent_probabilities(samples,p)

@pytest.mark.parametrize("adapter",["fatigue_can","fatigue_video","fatigue_simple","fatigue_mult","distraction_video","distraction_audio","distraction_simple","distraction_mult"])
def test_all_eight_model_adapters_have_finite_outputs(adapter):
    torch=pytest.importorskip("torch")
    from driver_state.r3.models import build_model,model_logits
    fatigue=adapter.startswith("fatigue");classes=3 if fatigue else 6
    mods=["video","can"] if fatigue else ["video","audio"]
    if adapter.endswith("can"):mods=["can"]
    elif adapter.endswith("video"):mods=["video"]
    elif adapter.endswith("audio"):mods=["audio"]
    dims={"video":96 if fatigue else 512,"can":9,"audio":2048}
    params={"num_classes":classes,"dropout":0.0}
    if adapter.endswith("simple"):params.update(modalities=tuple(mods),input_dims={m:dims[m] for m in mods},projection_dim=4,classifier_hidden_dim=4)
    elif adapter.endswith("mult"):params.update(modalities=tuple(mods),input_dims={m:dims[m] for m in mods},d_model=4,num_heads=1,cross_layers=1,memory_layers=1)
    elif fatigue:params.update(input_dim=dims[mods[0]],projection_dim=4,hidden_dim=4)
    else:params.update(input_dim=dims[mods[0]],hidden_dim=4,bidirectional=True,pooling="mean_max_last")
    model=build_model(adapter,params).eval()
    inputs={m:{"x":torch.randn(2,3,dims[m]),"valid_mask":torch.ones(2,3,dtype=torch.bool),"time_s":torch.arange(3,dtype=torch.float64).repeat(2,1)} for m in mods}
    with torch.inference_mode():output=model_logits(model,adapter,inputs)
    assert output.shape==(2,classes) and torch.isfinite(output).all()
