"""Shared data contracts and loaders; see docs/INTERFACES.md."""

from .can import (
    CanWindowDataset,
    CanWindowRecord,
    collate_can_batch,
    load_complete_parent_ids,
    make_can_collate,
)
from .distraction_audio import (
    DistractionAudioDataset,
    collate_distraction_audio_batch,
    fit_audio_normalizer,
    make_audio_model_inputs,
)
from .distraction_video_audio import (
    DistractionVideoAudioDataset,
    collate_distraction_video_audio_batch,
    fit_distraction_normalizers,
    make_distraction_model_inputs,
)
from .fatigue_pairing import (
    CompleteParent,
    canonical_pair_id,
    compare_labels,
    normalize_video_time_arrays,
    pairing_key,
    select_complete_parents,
    validate_normalized_video_time,
)
from .fatigue_video_can import (
    FatigueVideoCanDataset,
    FatigueVideoCanRecord,
    collate_fatigue_video_can_batch,
    make_fatigue_video_can_collate,
    make_fusion_model_inputs,
)
from .normalization import MaskedStandardizer

__all__ = [
    "CanWindowDataset",
    "CanWindowRecord",
    "CompleteParent",
    "DistractionAudioDataset",
    "DistractionVideoAudioDataset",
    "FatigueVideoCanDataset",
    "FatigueVideoCanRecord",
    "MaskedStandardizer",
    "canonical_pair_id",
    "collate_can_batch",
    "collate_distraction_audio_batch",
    "collate_distraction_video_audio_batch",
    "collate_fatigue_video_can_batch",
    "compare_labels",
    "fit_audio_normalizer",
    "fit_distraction_normalizers",
    "load_complete_parent_ids",
    "make_audio_model_inputs",
    "make_can_collate",
    "make_distraction_model_inputs",
    "make_fatigue_video_can_collate",
    "make_fusion_model_inputs",
    "normalize_video_time_arrays",
    "pairing_key",
    "select_complete_parents",
    "validate_normalized_video_time",
]
