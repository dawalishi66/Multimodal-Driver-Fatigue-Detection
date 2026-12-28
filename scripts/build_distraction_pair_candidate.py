"""Build the DCPT video/audio train-validation candidate without reading test features."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_state.data.distraction_pairing import write_candidate_package  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-metadata", required=True, type=Path)
    parser.add_argument("--pairing-handoff", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--min-valid-ratio", type=float, default=0.95)
    args = parser.parse_args()
    try:
        report = write_candidate_package(
            args.video_metadata,
            args.pairing_handoff,
            args.output_root,
            min_valid_ratio=args.min_valid_ratio,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
