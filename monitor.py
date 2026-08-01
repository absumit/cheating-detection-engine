import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from audio import AudioMonitor
from detection import DetectionEngine
from logging_utils import EventWriter, JsonlAppender, SnapshotWriter


class ProctoringMonitor:
    def __init__(
        self,
        camera_index: int,
        confidence: float,
        person_limit: int,
        event_log_path: Path,
        frame_log_path: Path,
        snapshot_dir: Path,
    ) -> None:
        self.camera_index = camera_index
        self.confidence = confidence
        self.person_limit = person_limit
        self.cap = cv2.VideoCapture(camera_index)
        self.audio_monitor = AudioMonitor()
        self.detector = DetectionEngine(confidence)
        self.event_writer = EventWriter(event_log_path)
        self.frame_writer = JsonlAppender()
        self.snapshot_writer = SnapshotWriter(snapshot_dir)
        self.frame_log_path = frame_log_path
        self.running = True

    def _log_frame(self, stats: dict, hand_points: list[tuple[int, int]], speech_level: float) -> None:
        payload = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "persons": stats["persons"],
            "phones": stats["phones"],
            "faces": stats["faces"],
            "phone_in_hand": stats["phone_in_hand"],
            "multiple_people": stats["multiple_people"],
            "face_missing": stats["face_missing"],
            "talking": stats["talking"],
            "hand_count": len(hand_points),
            "speech_level": round(speech_level, 4),
        }
        self.frame_writer.append(self.frame_log_path, payload)

    def draw_overlay(self, frame: np.ndarray, stats: dict, person_boxes, phone_boxes, faces, hand_points) -> np.ndarray:
        output = frame.copy()
        height, width = output.shape[:2]
        status_lines = [
            f"Persons: {stats['persons']}",
            f"Phones: {stats['phones']}",
            f"Faces: {stats['faces']}",
            f"Phone in hand: {'YES' if stats['phone_in_hand'] else 'NO'}",
            f"Talking: {'YES' if stats['talking'] else 'NO'}",
        ]
        if stats["multiple_people"]:
            status_lines.append("Alert: Multiple people detected")
        if stats["face_missing"]:
            status_lines.append("Alert: Face not visible")
        if stats["phones"] and stats["phone_in_hand"]:
            status_lines.append("Alert: Mobile phone detected")
        if stats["phones"] and not stats["phone_in_hand"]:
            status_lines.append("Info: Phone detected on desk")
        if stats["talking"]:
            status_lines.append("Alert: Voice activity detected")

        panel_height = 30 + 28 * len(status_lines)
        cv2.rectangle(output, (0, 0), (width, panel_height), (0, 0, 0), -1)
        for index, line in enumerate(status_lines):
            color = (0, 255, 0) if "Alert" not in line else (0, 0, 255)
            cv2.putText(output, line, (12, 28 + index * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        for x1, y1, x2, y2 in person_boxes:
            cv2.rectangle(output, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(output, "person", (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
        for x1, y1, x2, y2 in phone_boxes:
            phone_color = (0, 0, 255) if stats["phone_in_hand"] else (0, 165, 255)
            cv2.rectangle(output, (x1, y1), (x2, y2), phone_color, 2)
            cv2.putText(output, "phone", (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, phone_color, 2)
        for (x, y, w, h) in faces:
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(output, "face", (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        for hand_x, hand_y in hand_points:
            cv2.circle(output, (hand_x, hand_y), 6, (255, 255, 0), -1)
            cv2.putText(output, "hand", (hand_x + 8, hand_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
        return output

    def process(self) -> None:
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.camera_index}")

        print("Starting proctoring monitor. Press Q to quit.")
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.event_writer.log("camera_frame_failed", {"camera_index": self.camera_index})
                time.sleep(0.1)
                continue

            talking, speech_level = self.audio_monitor.get_state()
            stats, person_boxes, phone_boxes, faces, hand_points = self.detector.analyze_frame(
                frame,
                talking=talking,
                person_limit=self.person_limit,
            )
            self._log_frame(stats, hand_points, speech_level)

            if stats["phones"] and stats["phone_in_hand"]:
                self.event_writer.log("mobile_phone_detected", {"count": stats["phones"]})
                self.snapshot_writer.save(frame, "mobile_phone_detected")
            if stats["phones"] and not stats["phone_in_hand"]:
                self.event_writer.log("phone_on_desk_detected", {"count": stats["phones"]})
            if stats["multiple_people"]:
                self.event_writer.log("multiple_people_detected", {"count": stats["persons"], "limit": self.person_limit})
                self.snapshot_writer.save(frame, "multiple_people_detected")
            if stats["face_missing"]:
                self.event_writer.log("face_not_visible", {"persons": stats["persons"], "faces": stats["faces"]})
                self.snapshot_writer.save(frame, "face_not_visible")
            if stats["talking"]:
                self.event_writer.log("voice_activity_detected", {"level": round(speech_level, 4)})
                self.snapshot_writer.save(frame, "voice_activity_detected")

            output = self.draw_overlay(frame, stats, person_boxes, phone_boxes, faces, hand_points)
            cv2.imshow("Proctoring Monitor", output)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break

        self.shutdown()

    def shutdown(self) -> None:
        self.running = False
        self.audio_monitor.close()
        try:
            self.cap.release()
        except Exception:
            pass
        try:
            self.detector.close()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass