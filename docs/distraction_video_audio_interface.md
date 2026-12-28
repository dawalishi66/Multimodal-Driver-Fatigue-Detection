# DCPT video and audio interface

The fusion task uses `dcpt_video_6c_v1`, with source tasks 01, 03, 04, 05,
07 and 08 mapped to IDs 0–5. The historical nine-task validator remains
available for source audits. Use `--label-scheme dcpt_video_6c_v1` for
the six-class metadata validator.

`DistractionVideoAudioDataset` loads a private train/val pair manifest.
It rejects test requests before reading any manifest and rejects test
rows and cross-split subjects in a train/val manifest. Paths are relative
to the supplied modality roots and feature SHA-256 values are checked by
default. The candidate manifest uses the historical
`pending_p04_manual_signoff` value. A formal manifest with
`publisher_tor_clip_verified` requires a private `R1_DATA_FROZEN` record
bound to its exact SHA-256 and the publisher TOR clip policy. This policy
refers to the published trial window. Per-sample measured offset is a
separate evidence field.

`collate_distraction_video_audio_batch` preserves all five raw arrays
for video [B,10,512] and audio [B,5,2048]. Fit separate
`masked_zscore_v1` statistics once with `fit_distraction_normalizers(train)`,
using the verified train Dataset. For both train and val, call
`make_distraction_model_inputs(batch, normalizers=normalizers)` with
that same mapping. The adapter passes standardized `x`, `valid_mask`
and `time_s`, zeros invalid tokens and leaves the raw batch available
for inspection. Missing statistics and manifest or modality mismatches
are rejected. Persist the two `MaskedStandardizer` states with a run
when subsequent evaluation needs to reuse them.

Run the real feature loader check with
`python scripts/validate_distraction_video_audio_data.py --manifest PATH
--video-feature-root PATH --audio-feature-root PATH`. Use
`--release-record PATH` for an approved formal manifest. Add
`--check-normalization` to run the model input adapter on every train/val
sample using only train statistics. For the real G2 optimizer smoke,
pass a raw public train batch and the same fitted `normalizers` mapping
to `run_model_g2`. Real model validation requires the separate R1
release gates.
