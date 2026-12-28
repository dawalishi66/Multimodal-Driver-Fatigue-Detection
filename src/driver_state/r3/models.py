"""Explicit adapters for the eight already-trained task/model combinations."""
from __future__ import annotations
from typing import Any

def build_model(adapter: str, parameters: dict[str, Any]):
    parameters = dict(parameters)
    if "modalities" in parameters:
        parameters["modalities"] = tuple(parameters["modalities"])
    if adapter == "fatigue_can":
        from driver_state.baselines.fatigue_can import CanGruBaseline
        return CanGruBaseline(**parameters)
    if adapter == "fatigue_video":
        from driver_state.baselines.fatigue_video import VideoGruBaseline
        return VideoGruBaseline(**parameters)
    if adapter == "distraction_audio":
        from driver_state.models.unimodal.audio_gru import AudioGRUBaseline
        return AudioGRUBaseline(**parameters)
    if adapter == "distraction_video":
        from distraction_video.tools.train_distraction_video_baseline import BaselineGRU
        return BaselineGRU(**parameters)
    if adapter in {"fatigue_simple", "distraction_simple"}:
        from driver_state.models.simple_fusion import SimpleFusion
        return SimpleFusion(**parameters)
    if adapter in {"fatigue_mult", "distraction_mult"}:
        from driver_state.models.mult import DualModalMulT
        return DualModalMulT(**parameters)
    raise ValueError("unknown frozen model adapter")

def model_logits(model, adapter: str, inputs):
    if adapter == "distraction_audio":
        return model(inputs["audio"])["logits"]
    if adapter == "distraction_video":
        return model(inputs["video"]["x"], inputs["video"]["valid_mask"])["logits"]
    return model(inputs)["logits"]
