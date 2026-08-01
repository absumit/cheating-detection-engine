import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize proctoring event logs")
    parser.add_argument(
        "log_file",
        nargs="?",
        type=Path,
        default=Path("events.jsonl"),
        help="Path to the JSONL event log",
    )
    return parser.parse_args()


def load_events(log_file: Path) -> list[dict]:
    events: list[dict] = []
    with log_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


def summarize(events: list[dict]) -> None:
    if not events:
        print("No events found.")
        return

    counts = Counter(event["event"] for event in events)
    timestamps = [datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")) for event in events]
    start_time = min(timestamps)
    end_time = max(timestamps)
    duration_minutes = (end_time - start_time).total_seconds() / 60

    print("Session summary")
    print("---------------")
    print(f"Events logged: {len(events)}")
    print(f"Start time:    {start_time.isoformat()}")
    print(f"End time:      {end_time.isoformat()}")
    print(f"Duration:      {duration_minutes:.2f} minutes")
    print()
    print("Event counts")
    print("------------")
    for event_name, count in counts.most_common():
        print(f"{event_name}: {count}")


def main() -> None:
    args = parse_args()
    if not args.log_file.exists():
        raise FileNotFoundError(f"Log file not found: {args.log_file}")
    events = load_events(args.log_file)
    summarize(events)


if __name__ == "__main__":
    main()