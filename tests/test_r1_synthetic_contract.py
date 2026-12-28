from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from driver_state.models.mult import DualModalMulT
from driver_state.models.simple_fusion import SimpleFusion
from driver_state.constants import DCPT_CLASSES
from tools.fusion.r1_model_contract import validate_r1_model_batch


TASKS = ("fatigue", "distraction")
MODEL_TYPES = ("simple_fusion", "dual_modal_mult")


def _contract(task: str):
    if task == "fatigue":
        return ("video", "can"), {"video": 96, "can": 9}, {"video": 6, "can": 300}, 3
    return ("video", "audio"), {"video": 512, "audio": 2048}, {"video": 10, "audio": 5}, 6


def _make_inputs(task: str, batch_size: int = 3):
    modalities, dims, steps, _ = _contract(task)
    generator = torch.Generator().manual_seed(20261105)
    inputs = {}
    for modality in modalities:
        t, d = steps[modality], dims[modality]
        x = torch.randn(batch_size, t, d, generator=generator, dtype=torch.float32)
        mask = torch.ones(batch_size, t, dtype=torch.bool)
        # Explicit internal gaps and tail padding; True means valid.
        if t >= 5:
            mask[0, 1] = False
            mask[0, -2:] = False
            mask[1, 2] = False
            mask[2, 1] = False
            mask[2, -1] = False
        x[~mask] = 12345.0
        time_s = torch.arange(t, dtype=torch.float64).repeat(batch_size, 1)
        inputs[modality] = {"x": x, "valid_mask": mask, "time_s": time_s}
    return inputs


def _make_model(model_type: str, task: str):
    modalities, dims, _, classes = _contract(task)
    if model_type == "simple_fusion":
        if task == "fatigue":
            projection_dim, hidden_dim = 64, 64
        else:
            projection_dim, hidden_dim = 5, 4
        return SimpleFusion(
            modalities=modalities,
            input_dims=dims,
            num_classes=classes,
            projection_dim=projection_dim,
            classifier_hidden_dim=hidden_dim,
            dropout=0.2,
        )
    return DualModalMulT(
        modalities=modalities,
        input_dims=dims,
        num_classes=classes,
        d_model=30,
        num_heads=5,
        cross_layers=5,
        memory_layers=5,
        dropout=0.0,
    )


def _clone(inputs):
    return {
        modality: {name: value.clone() for name, value in stream.items()}
        for modality, stream in inputs.items()
    }


def _permute(inputs, permutation):
    changed = _clone(inputs)
    for stream in changed.values():
        for field in ("x", "valid_mask", "time_s"):
            stream[field] = stream[field][permutation]
    return changed


def _append_tail_padding(inputs, count: int = 2):
    padded = _clone(inputs)
    for stream in padded.values():
        x, mask, time_s = stream["x"], stream["valid_mask"], stream["time_s"]
        b, _, d = x.shape
        stream["x"] = torch.cat((x, torch.full((b, count, d), 9876.0)), dim=1)
        stream["valid_mask"] = torch.cat(
            (mask, torch.zeros((b, count), dtype=torch.bool)), dim=1
        )
        stream["time_s"] = torch.cat(
            (time_s, torch.full((b, count), -999.0, dtype=time_s.dtype)), dim=1
        )
    return padded


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_r1_task_logits_forward_backward_and_finite_gradients(task, model_type):
    model = _make_model(model_type, task).train()
    inputs = _make_inputs(task)
    _, _, _, classes = _contract(task)
    labels = torch.tensor([0, min(1, classes - 1), classes - 1], dtype=torch.long)

    output = model(inputs)
    assert set(output) == {"logits"}
    assert output["logits"].shape == (3, classes)
    assert torch.isfinite(output["logits"]).all()

    loss = torch.nn.CrossEntropyLoss()(output["logits"], labels)
    loss.backward()
    assert torch.isfinite(loss)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable
    assert all(p.grad is not None for p in trainable)
    assert all(torch.isfinite(p.grad).all() for p in trainable)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_r1_eval_batch_permutation_is_samplewise_invariant(task, model_type):
    model = _make_model(model_type, task).eval()
    inputs = _make_inputs(task)
    permutation = torch.tensor([2, 0, 1])

    with torch.no_grad():
        original = model(inputs)["logits"]
        permuted = model(_permute(inputs, permutation))["logits"]

    torch.testing.assert_close(permuted, original[permutation], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_r1_state_dict_checkpoint_roundtrip_is_identical(task, model_type, tmp_path: Path):
    model = _make_model(model_type, task).eval()
    inputs = _make_inputs(task)
    with torch.no_grad():
        expected = model(inputs)["logits"]

    checkpoint_path = tmp_path / f"{task}_{model_type}_state_dict.pt"
    torch.save(model.state_dict(), checkpoint_path)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    reloaded = _make_model(model_type, task).eval()
    reloaded.load_state_dict(state_dict)
    with torch.no_grad():
        actual = reloaded(inputs)["logits"]

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert all(isinstance(value, torch.Tensor) for value in state_dict.values())


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_r1_true_is_valid_internal_missing_and_tail_padding_invariant(task, model_type):
    model = _make_model(model_type, task).eval()
    inputs = _make_inputs(task)
    mutated = _clone(inputs)
    for stream in mutated.values():
        invalid = ~stream["valid_mask"]
        stream["x"][invalid] = -54321.0

    padded = _append_tail_padding(inputs)
    with torch.no_grad():
        reference = model(inputs)["logits"]
        changed_invalid = model(mutated)["logits"]
        changed_padding = model(padded)["logits"]

    torch.testing.assert_close(changed_invalid, reference, rtol=0.0, atol=1e-6)
    torch.testing.assert_close(changed_padding, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_r1_rejects_a_batch_row_with_an_all_invalid_modality(task, model_type):
    model = _make_model(model_type, task)
    inputs = _make_inputs(task)
    first_modality = next(iter(inputs))
    inputs[first_modality]["valid_mask"][1] = False

    with pytest.raises(ValueError, match="valid token"):
        model(inputs)


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_r1_real_entry_api_runs_synthetic_batch_without_optimizer_step(task, model_type, tmp_path):
    modalities, _, _, classes = _contract(task)
    inputs = _make_inputs(task)
    labels = torch.tensor([0, min(1, classes - 1), classes - 1], dtype=torch.long)
    factory = lambda: _make_model(model_type, task)

    report = validate_r1_model_batch(
        task=task,
        model_name=model_type,
        model_factory=factory,
        inputs=inputs,
        labels=labels,
        split="train",
        batch_source="synthetic_test",
        output_dir=tmp_path,
    )

    assert report["status"] == "PASS"
    assert report["training_performed"] is False
    assert report["optimizer_steps"] == 0
    assert report["parameters_unchanged_after_backward"] is True
    assert report["formal_result"] is False
    assert report["metrics_evaluated"] is False
    assert report["test_accessed"] is False
    assert report["checkpoint_format"] == "state_dict_only"
    assert report["checkpoint_reload_max_abs_difference"] == 0.0
    assert report["batch_permutation_max_abs_difference"] <= 1e-6
    assert report["logits_shape"] == [3, classes]
    assert set(report["input_shapes"]) == set(modalities)


def test_r1_real_entry_api_requires_both_readiness_gates_and_train_val_manifests(tmp_path):
    inputs = _make_inputs("distraction")
    labels = torch.tensor([0, 1, 5], dtype=torch.long)
    with pytest.raises(RuntimeError, match="R1_DATA_FROZEN and R1_INTERFACE_READY"):
        validate_r1_model_batch(
            task="distraction",
            model_name="simple_fusion",
            model_factory=lambda: _make_model("simple_fusion", "distraction"),
            inputs=inputs,
            labels=labels,
            split="train",
            batch_source="owner_public_dataset_collate",
            output_dir=tmp_path,
        )


def test_r1_real_entry_api_forbids_test_split(tmp_path):
    inputs = _make_inputs("fatigue")
    labels = torch.tensor([0, 1, 2], dtype=torch.long)
    with pytest.raises(ValueError, match="test is forbidden"):
        validate_r1_model_batch(
            task="fatigue",
            model_name="dual_modal_mult",
            model_factory=lambda: _make_model("dual_modal_mult", "fatigue"),
            inputs=inputs,
            labels=labels,
            split="test",
            batch_source="synthetic_test",
            output_dir=tmp_path,
        )


def test_r1_distraction_mapping_is_declared_without_changing_raw_nine_task_enum():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "fusion"
        / "distraction_video_audio"
        / "g2_preflight_v1.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["label_mapping"] == {
        "01": 0,
        "03": 1,
        "04": 2,
        "05": 3,
        "07": 4,
        "08": 5,
    }
    assert len(DCPT_CLASSES) == 9


@pytest.mark.parametrize(
    "config_name",
    ("simple_fusion_v1.example.json", "dual_modal_mult_v1.example.json"),
)
def test_r1_model_config_templates_keep_fatigue_three_and_distraction_six(config_name):
    config_path = Path(__file__).resolve().parents[1] / "configs" / config_name
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["task_profiles"]["fatigue"]["num_classes"] == 3
    assert config["task_profiles"]["distraction"]["num_classes"] == 6
