"""No-training R1 model contract validation for owner-provided batches.

This module never opens raw data, builds a Dataset, trains an optimizer, evaluates
performance metrics, or accesses test data. The owner supplies a batch produced
by the approved public Dataset/Collate interface and a factory that resolves
model dimensions from the frozen feature manifest.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


TASK_CONTRACTS = {
    "fatigue": {"modalities": ("video", "can"), "num_classes": 3},
    "distraction": {"modalities": ("video", "audio"), "num_classes": 6},
}
BATCH_SOURCES = {"synthetic_test", "owner_public_dataset_collate"}


def _validate_inputs(
    inputs: Mapping[str, Mapping[str, Tensor]],
    *,
    modalities: tuple[str, str],
    batch_size: int,
    model_device: torch.device,
) -> dict[str, dict[str, Tensor]]:
    if not isinstance(inputs, Mapping) or set(inputs) != set(modalities):
        raise ValueError(f"inputs must contain exactly {modalities}")
    selected: dict[str, dict[str, Tensor]] = {}
    for modality in modalities:
        stream = inputs[modality]
        if not isinstance(stream, Mapping) or set(stream) != {"x", "valid_mask", "time_s"}:
            raise ValueError(f"{modality} must contain exactly x, valid_mask, and time_s")
        x, mask, time_s = stream["x"], stream["valid_mask"], stream["time_s"]
        if not isinstance(x, Tensor) or x.ndim != 3 or not torch.is_floating_point(x):
            raise ValueError(f"{modality}.x must be a floating Tensor[B,T,D]")
        if not isinstance(mask, Tensor) or mask.dtype != torch.bool or mask.ndim != 2:
            raise ValueError(f"{modality}.valid_mask must be bool Tensor[B,T]")
        if not isinstance(time_s, Tensor) or time_s.ndim != 2 or not torch.is_floating_point(time_s):
            raise ValueError(f"{modality}.time_s must be floating Tensor[B,T]")
        if x.shape[0] != batch_size or x.shape[1] == 0:
            raise ValueError(f"{modality}.x batch/sequence dimensions are invalid")
        if mask.shape != x.shape[:2] or time_s.shape != x.shape[:2]:
            raise ValueError(f"{modality} mask/time_s must match x batch and time dimensions")
        if x.device != mask.device or x.device != time_s.device or x.device != model_device:
            raise ValueError(f"{modality} tensors must share the model device")
        if not torch.isfinite(x).all().item() or not torch.isfinite(time_s).all().item():
            raise ValueError(f"{modality} x/time_s must be finite")
        if not mask.any(dim=1).all().item():
            raise ValueError(f"every {modality} sample must have a valid token")
        selected[modality] = {"x": x, "valid_mask": mask, "time_s": time_s}
    return selected


def validate_r1_model_batch(
    *,
    task: str,
    model_name: str,
    model_factory: Callable[[], nn.Module],
    inputs: Mapping[str, Mapping[str, Tensor]],
    labels: Tensor,
    split: str,
    batch_source: str,
    output_dir: str | Path,
    r1_data_frozen: bool = False,
    r1_interface_ready: bool = False,
    train_manifest: str | Path | None = None,
    val_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Run one forward/backward, state-dict reload and eval permutation check.

    No optimizer is constructed and no parameter update is performed. Real
    batches are accepted only from train/val after both R1 readiness gates and
    the corresponding frozen train/val manifest files are present.
    """
    if task not in TASK_CONTRACTS:
        raise ValueError(f"task must be one of {tuple(TASK_CONTRACTS)}")
    if model_name not in {"simple_fusion", "dual_modal_mult"}:
        raise ValueError("model_name must be simple_fusion or dual_modal_mult")
    if split not in {"train", "val"}:
        raise ValueError("split must be train or val; test is forbidden")
    if batch_source not in BATCH_SOURCES:
        raise ValueError(f"batch_source must be one of {sorted(BATCH_SOURCES)}")

    is_real = batch_source == "owner_public_dataset_collate"
    manifest_paths: dict[str, str] = {}
    if is_real:
        if r1_data_frozen is not True or r1_interface_ready is not True:
            raise RuntimeError("R1_DATA_FROZEN and R1_INTERFACE_READY are required")
        if train_manifest is None or val_manifest is None:
            raise RuntimeError("frozen train and val manifests are required")
        train_path, val_path = Path(train_manifest), Path(val_manifest)
        if not train_path.is_file() or not val_path.is_file():
            raise RuntimeError("frozen train and val manifest files must exist")
        manifest_paths = {"train": str(train_path), "val": str(val_path)}

    contract = TASK_CONTRACTS[task]
    modalities = contract["modalities"]
    classes = int(contract["num_classes"])
    if not isinstance(labels, Tensor) or labels.dtype != torch.int64 or labels.ndim != 1:
        raise ValueError("labels must be int64 Tensor[B]")
    batch_size = int(labels.shape[0])
    if batch_size == 0:
        raise ValueError("batch size must be greater than zero")
    if labels.min().item() < 0 or labels.max().item() >= classes:
        raise ValueError(f"{task} labels must be in [0,{classes - 1}]")

    model = model_factory()
    if not isinstance(model, nn.Module):
        raise TypeError("model_factory must return a torch.nn.Module")
    model_device = next(model.parameters()).device
    selected = _validate_inputs(
        inputs,
        modalities=modalities,
        batch_size=batch_size,
        model_device=model_device,
    )
    for modality in modalities:
        model_input_dims = getattr(model, "input_dims", None)
        if isinstance(model_input_dims, Mapping):
            if selected[modality]["x"].shape[-1] != model_input_dims[modality]:
                raise ValueError(f"{modality} feature dimension differs from model config")

    model.zero_grad(set_to_none=True)
    parameters_before = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
    }
    model.train()
    logits = model(selected).get("logits")
    if not isinstance(logits, Tensor) or logits.shape != (batch_size, classes):
        raise ValueError(f"model must return raw logits with shape [{batch_size},{classes}]")
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("model logits must be finite")

    loss = nn.CrossEntropyLoss()(logits, labels.to(model_device))
    if not torch.isfinite(loss).item():
        raise RuntimeError("cross-entropy loss must be finite")
    loss.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable or any(parameter.grad is None for parameter in trainable):
        raise RuntimeError("every trainable model parameter must receive a gradient")
    if any(not torch.isfinite(parameter.grad).all().item() for parameter in trainable):
        raise RuntimeError("all model gradients must be finite")

    # Backward computes gradients only. No optimizer or optimizer.step() exists.
    parameters_unchanged = all(
        torch.equal(parameters_before[name], parameter.detach())
        for name, parameter in model.named_parameters()
    )
    if not parameters_unchanged:
        raise RuntimeError("model parameters changed during backward-only validation")
    model.eval()
    with torch.no_grad():
        reference_logits = model(selected)["logits"]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out / f"{task}_{model_name}_state_dict.pt"
    torch.save(model.state_dict(), checkpoint_path)

    reloaded = model_factory().to(model_device)
    state_dict = torch.load(checkpoint_path, map_location=model_device, weights_only=True)
    if not isinstance(state_dict, Mapping) or not all(
        isinstance(value, Tensor) for value in state_dict.values()
    ):
        raise RuntimeError("checkpoint must contain a parameter state_dict only")
    reloaded.load_state_dict(state_dict)
    reloaded.eval()
    with torch.no_grad():
        reloaded_logits = reloaded(selected)["logits"]
    checkpoint_difference = float((reference_logits - reloaded_logits).abs().max().cpu())
    if not torch.allclose(reference_logits, reloaded_logits, rtol=1e-5, atol=1e-6):
        raise RuntimeError("state_dict checkpoint reload changed eval logits")

    permutation = torch.arange(batch_size - 1, -1, -1, device=model_device)
    permuted_inputs = {
        modality: {
            field: value.index_select(0, permutation)
            for field, value in stream.items()
        }
        for modality, stream in selected.items()
    }
    with torch.no_grad():
        permuted_logits = model(permuted_inputs)["logits"]
    permutation_difference = float(
        (permuted_logits - reference_logits.index_select(0, permutation)).abs().max().cpu()
    )
    if not torch.allclose(
        permuted_logits,
        reference_logits.index_select(0, permutation),
        rtol=1e-5,
        atol=1e-6,
    ):
        raise RuntimeError("batch permutation changed sample-wise eval logits")

    gradient_norm = torch.sqrt(
        sum(parameter.grad.detach().float().pow(2).sum() for parameter in trainable)
    )
    report = {
        "status": "PASS",
        "task": task,
        "model_name": model_name,
        "batch_source": batch_source,
        "real_batch": is_real,
        "split": split,
        "formal_result": False,
        "metrics_evaluated": False,
        "test_accessed": False,
        "training_performed": False,
        "optimizer_steps": 0,
        "parameters_unchanged_after_backward": parameters_unchanged,
        "input_shapes": {name: list(stream["x"].shape) for name, stream in selected.items()},
        "logits_shape": list(reference_logits.shape),
        "cross_entropy_loss_not_a_metric": float(loss.detach().cpu()),
        "gradient_l2_norm": float(gradient_norm.cpu()),
        "checkpoint_format": "state_dict_only",
        "checkpoint": str(checkpoint_path),
        "checkpoint_reload_max_abs_difference": checkpoint_difference,
        "batch_permutation_max_abs_difference": permutation_difference,
        "manifests": manifest_paths,
    }
    return report
