import time
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import hand_landmarker
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from ultralytics import YOLO

from constants import DEFAULT_PHONE_HAND_DISTANCE_PX, HAND_MODEL_URL, PHONE_CLASS_ID, PERSON_CLASS_ID


class DetectionEngine:
    def __init__(self, confidence: float) -> None:
        self.confidence = confidence
        self.phone_hand_distance_px = DEFAULT_PHONE_HAND_DISTANCE_PX
        self.model = YOLO("yolo11n.pt")
        self.hand_model_path = self._ensure_hand_model()
        self.hand_tracker = hand_landmarker.HandLandmarker.create_from_options(
            hand_landmarker.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.hand_model_path)),
                running_mode=VisionTaskRunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        self.face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def _ensure_hand_model(self) -> Path:
        models_dir = Path("models")
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / "hand_landmarker.task"
        if not model_path.exists():
            print("Downloading MediaPipe hand model...")
            urlretrieve(HAND_MODEL_URL, model_path)
        return model_path

    def close(self) -> None:
        try:
            self.hand_tracker.close()
        except Exception:
            pass

    def detect_hands(self, frame: np.ndarray) -> list[tuple[int, int]]:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.hand_tracker.detect_for_video(mp_image, int(time.time() * 1000))
        hand_points: list[tuple[int, int]] = []

        if not result.hand_landmarks:
            return hand_points

        image_height, image_width = frame.shape[:2]
        for hand_landmarks in result.hand_landmarks:
            wrist = hand_landmarks[0]
            index_mcp = hand_landmarks[5]
            pinky_mcp = hand_landmarks[17]
            hand_x = int(((wrist.x + index_mcp.x + pinky_mcp.x) / 3.0) * image_width)
            hand_y = int(((wrist.y + index_mcp.y + pinky_mcp.y) / 3.0) * image_height)
            hand_points.append((hand_x, hand_y))

        return hand_points

    def phone_is_near_hand(self, phone_box: tuple[int, int, int, int], hand_points: list[tuple[int, int]]) -> bool:
        x1, y1, x2, y2 = phone_box
        phone_center_x = (x1 + x2) / 2.0
        phone_center_y = (y1 + y2) / 2.0
        for hand_x, hand_y in hand_points:
            distance = float(np.hypot(phone_center_x - hand_x, phone_center_y - hand_y))
            if distance <= self.phone_hand_distance_px:
                return True
        return False

    def analyze_frame(
        self,
        frame: np.ndarray,
        talking: bool,
        person_limit: int,
    ) -> tuple[dict, list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], list, list[tuple[int, int]]]:
        result = {
            "persons": 0,
            "phones": 0,
            "faces": 0,
            "phone_in_hand": False,
            "multiple_people": False,
            "face_missing": False,
            "talking": talking,
        }

        detections = self.model.predict(frame, conf=self.confidence, verbose=False)[0]
        person_boxes: list[tuple[int, int, int, int]] = []
        phone_boxes: list[tuple[int, int, int, int]] = []
        for box in detections.boxes:
            class_id = int(box.cls[0])
            if class_id not in (PERSON_CLASS_ID, PHONE_CLASS_ID):
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            if class_id == PERSON_CLASS_ID:
                person_boxes.append((x1, y1, x2, y2))
            elif class_id == PHONE_CLASS_ID:
                phone_boxes.append((x1, y1, x2, y2))

        hand_points = self.detect_hands(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

        result["persons"] = len(person_boxes)
        result["phones"] = len(phone_boxes)
        result["faces"] = len(faces)
        result["phone_in_hand"] = any(self.phone_is_near_hand(phone_box, hand_points) for phone_box in phone_boxes)
        result["multiple_people"] = len(person_boxes) > person_limit
        result["face_missing"] = len(person_boxes) > 0 and len(faces) == 0
        return result, person_boxes, phone_boxes, faces, hand_points