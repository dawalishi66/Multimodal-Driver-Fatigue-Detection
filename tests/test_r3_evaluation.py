"""Synthetic end-to-end R3 evaluation, integrity and failure fixtures only."""
from argparse import Namespace
import copy
import json
import numpy as np
import pytest
from driver_state.r3 import evaluate as runner
from driver_state.r3.data import load_stream
from driver_state.r3.protocol import sha256

def write(path,value):
    path.write_text(json.dumps(value),encoding="utf-8")
    return path

@pytest.fixture
def synthetic_eval(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    from driver_state.baselines.fatigue_can import CanGruBaseline
    from driver_state.data.normalization import MaskedStandardizer
    torch.manual_seed(123)
    model=CanGruBaseline(projection_dim=4,hidden_dim=4,dropout=0.)
    ckpt=tmp_path/"SYNTHETIC_best.pt"
    torch.save({"model_state_dict":model.state_dict()},ckpt)
    normalizer=MaskedStandardizer(mean=(2.,)*9,scale=(3.,)*9,valid_token_count=3,
        zero_variance_indices=(),feature_names=tuple(f"synthetic_{i}" for i in range(9)),
        fitted_split="train",source_manifest_sha256="1"*64)
    norm=tmp_path/"SYNTHETIC_normalizer.json";normalizer.save_json(norm)
    samples=[]
    rng=np.random.default_rng(123)
    for i in range(8):
        feature=tmp_path/f"SYNTHETIC_{i}.npz"
        support=np.stack([np.arange(300)*.1,(np.arange(300)+1)*.1],axis=-1)
        mask=np.ones(300,dtype=bool);mask[50]=False
        np.savez_compressed(feature,x=rng.normal(size=(300,9)).astype("float32"),
            valid_mask=mask,time_s=support.mean(-1).astype("float64"),
            support_s=support.astype("float64"),observed_fraction=mask.astype("float32"))
        samples.append({"sample_id":f"SYNTHETIC_{i}","parent_id":"SYNTHETIC_PARENT",
            "subject_id":"A","session_id":"A_SYNTHETIC_SESSION",
            "split":"val","label_id":1,"window_index":i,"window_start_ms":i*30000,
            "window_end_ms":(i+1)*30000,"label_start_ms":0,"label_end_ms":240000,
            "features":{"can":{"path":feature.name,"sha256":sha256(feature)}}})
    manifest=write(tmp_path/"SYNTHETIC_manifest.json",{"schema_version":"driver_state_r3_samples_v1",
            "task":"fatigue","split":"val","samples":samples,"synthetic_fixture":True})
    run={"run_id":"SYNTHETIC_CAN_VAL","task":"fatigue","split":"val","seed":11,
        "model":"CanBaseline",
        "adapter":"fatigue_can","modalities":["can"],"num_classes":3,
        "train_majority_label_id":1,"manifest":{"path":manifest.name,"sha256":sha256(manifest)},
        "checkpoint":{"path":ckpt.name,"sha256":sha256(ckpt)},"training_config_sha256":"2"*64,
        "constructor":{"projection_dim":4,"hidden_dim":4,"dropout":0.},"batch_size":3,"expected_samples":8,
        "normalizers":{"can":{"path":norm.name,"sha256":sha256(norm),"format":"masked_zscore_v1",
                                 "training_manifest_sha256":"1"*64}}}
    plan=write(tmp_path/"SYNTHETIC_plan.json",{"schema_version":"driver_state_r3_evaluation_v1",
        "status":"VALIDATION_REPLAY_ONLY","code_commit":"3"*40,"runs":[run],"synthetic_fixture":True})
    args=Namespace(freeze=plan,run_id=run["run_id"],data_root=tmp_path,artifact_root=tmp_path,
        authorization=None,operator="SYNTHETIC_OPERATOR",output=tmp_path/"SYNTHETIC_output",device="cpu")
    monkeypatch.setattr(runner,"git_state",lambda:("3"*40,False))
    def forbid_fit(*a,**kw):raise AssertionError("evaluation must never fit normalization")
    monkeypatch.setattr(MaskedStandardizer,"fit_dataset_modality",forbid_fit)
    return args,run,samples

def test_synthetic_val_reload_predict_aggregate_and_refuse_overwrite(synthetic_eval):
    args,run,samples=synthetic_eval
    result=runner.evaluate(args,command=["SYNTHETIC_VAL"])
    assert result["status"]=="PASS" and result["formal_result"] is False
    metrics=json.loads((args.output/"metrics.json").read_text(encoding="utf-8"))
    assert metrics["window_or_clip"]["sample_count"]==8
    assert metrics["parent_240s"]["sample_count"]==1
    assert metrics["train_only_majority"]["accuracy"]==1.
    record=json.loads((args.output/"access_record.json").read_text(encoding="utf-8"))
    assert not any(record[k] for k in ["test_manifest_accessed","test_features_loaded","test_metrics_evaluated"])
    with pytest.raises(FileExistsError):runner.evaluate(args,command=["SYNTHETIC_VAL"])

@pytest.mark.parametrize("failure",["hash","nonfinite","all_invalid","shape","dtype","time"])
def test_bad_five_array_features_are_rejected(synthetic_eval,failure):
    args,run,samples=synthetic_eval
    spec=copy.deepcopy(samples[0]["features"]["can"]);path=args.data_root/spec["path"]
    with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    if failure=="hash":spec["sha256"]="0"*64
    else:
        if failure=="nonfinite":arrays["x"][0,0]=np.nan
        elif failure=="all_invalid":arrays["valid_mask"][:]=False
        elif failure=="shape":arrays["x"]=arrays["x"][:299]
        elif failure=="dtype":arrays["x"]=arrays["x"].astype("float64")
        elif failure=="time":arrays["time_s"][0]=-1
        np.savez_compressed(path,**arrays);spec["sha256"]=sha256(path)
    with pytest.raises(ValueError):load_stream(args.data_root,"fatigue","can",spec)

def test_wrong_normalizer_fit_manifest_fails_and_records_failure(synthetic_eval):
    args,run,samples=synthetic_eval
    plan=json.loads(args.freeze.read_text(encoding="utf-8"))
    plan["runs"][0]["normalizers"]["can"]["training_manifest_sha256"]="0"*64
    write(args.freeze,plan)
    with pytest.raises(ValueError,match="original train fit"):
        runner.evaluate(args,command=["SYNTHETIC_VAL"])
    record=json.loads((args.output/"access_record.json").read_text(encoding="utf-8"))
    assert record["status"]=="FAILED" and record["test_features_loaded"] is False

def test_summary_rejects_incomplete_three_seed_comparison(synthetic_eval):
    from driver_state.r3.summarize import summarize
    args,run,samples=synthetic_eval
    runner.evaluate(args,command=["SYNTHETIC_VAL"])
    # The report root uses declared run IDs; still a wholly synthetic fixture.
    target=args.output.parent/run["run_id"]
    args.output.rename(target)
    with pytest.raises(ValueError,match="all three"):
        summarize(args.freeze,args.output.parent,args.output.parent/"SYNTHETIC_summary",data_root=args.data_root)
    assert not (args.output.parent/"SYNTHETIC_summary").exists()
