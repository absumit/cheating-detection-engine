import json
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


@dataclass
class EventLog:
    timestamp: str
    event: str
    details: dict = field(default_factory=dict)


class JsonlAppender:
    def append(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


class EventWriter:
    def __init__(self, path: Path, cooldown_seconds: float = 5.0) -> None:
        self.path = path
        self.cooldown_seconds = cooldown_seconds
        self.last_event_times: dict[str, float] = {}
        self.last_events: deque[str] = deque(maxlen=8)

    def log(self, event: str, details: dict) -> bool:
        now = time.monotonic()
        last_logged = self.last_event_times.get(event, 0.0)
        if now - last_logged < self.cooldown_seconds:
            return False

        self.last_event_times[event] = now
        payload = EventLog(timestamp=datetime.utcnow().isoformat() + "Z", event=event, details=details)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload.__dict__, ensure_ascii=True) + "\n")

        if not self.last_events or self.last_events[-1] != event:
            print(f"[{payload.timestamp}] {event}: {details}")
        self.last_events.append(event)
        return True


class SnapshotWriter:
    def __init__(self, snapshot_dir: Path, cooldown_seconds: float = 5.0) -> None:
        self.snapshot_dir = snapshot_dir
        self.cooldown_seconds = cooldown_seconds
        self.last_snapshot_times: dict[str, float] = {}

    def save(self, frame: np.ndarray, label: str) -> bool:
        now = time.monotonic()
        last_saved = self.last_snapshot_times.get(label, 0.0)
        if now - last_saved < self.cooldown_seconds:
            return False

        self.last_snapshot_times[label] = now
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{timestamp}_{label}.jpg"
        return cv2.imwrite(str(self.snapshot_dir / filename), frame)