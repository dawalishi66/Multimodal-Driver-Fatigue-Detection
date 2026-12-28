"""Rehash and load every DCPT train/validation video/audio feature pair."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_state.data.distraction_video_audio import validate_real_feature_package  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--video-feature-root", required=True, type=Path)
    parser.add_argument("--audio-feature-root", required=True, type=Path)
    parser.add_argument("--release-record", type=Path)
    parser.add_argument(
        "--check-normalization",
        action="store_true",
        help="Fit video/audio statistics on train and check all train/val model inputs.",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        report = validate_real_feature_package(
            args.manifest,
            video_feature_root=args.video_feature_root,
            audio_feature_root=args.audio_feature_root,
            release_record=args.release_record,
            check_normalization=args.check_normalization,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, ensure_ascii=False))
        return 1
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
