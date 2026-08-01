import argparse
from pathlib import Path

from monitor import ProctoringMonitor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live proctoring monitor for webcam and microphone")
    parser.add_argument("--camera", type=int, default=0, help="Camera index to open")
    parser.add_argument("--confidence", type=float, default=0.4, help="Detection confidence threshold")
    parser.add_argument(
        "--person-limit",
        type=int,
        default=1,
        help="Maximum allowed people before a multi-person alert triggers",
    )
    parser.add_argument(
        "--event-log",
        type=Path,
        default=Path("events.jsonl"),
        help="Path to the JSONL event log",
    )
    parser.add_argument(
        "--frame-log",
        type=Path,
        default=Path("frame_log.jsonl"),
        help="Path to the per-frame JSONL session log",
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=Path("captures"),
        help="Directory for saved alert snapshots",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    monitor = ProctoringMonitor(
        camera_index=args.camera,
        confidence=args.confidence,
        person_limit=args.person_limit,
        event_log_path=args.event_log,
        frame_log_path=args.frame_log,
        snapshot_dir=args.snapshot_dir,
    )
    try:
        monitor.process()
    except KeyboardInterrupt:
        monitor.shutdown()


if __name__ == "__main__":
    main()
