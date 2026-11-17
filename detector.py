import cv2
import numpy as np
from ultralytics import YOLO


class SurveillanceDetector:
    def __init__(self):
        self.yolo = YOLO("yolov8n.pt")

        self.HUMAN_CLASS = {0}
        self.ANIMAL_CLASSES = {14, 15, 16, 17, 18, 19, 20, 21}
        self.OBJECT_CLASSES = {24, 26, 28, 43, 67}

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        # CLAHE filter for low-light / night-vision enhancement
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    def enhance_low_light(self, frame, force_night_mode=False):
        """Automatically boosts contrast in dark environments or when Night Mode ('n') is toggled."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        avg_brightness = float(np.mean(gray))

        if force_night_mode or avg_brightness < 75.0:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_enhanced = self.clahe.apply(l)
            enhanced = cv2.cvtColor(cv2.merge((l_enhanced, a, b)), cv2.COLOR_LAB2BGR)
            return enhanced, True

        return frame, False

    def scan_environment(self, frame):
        """Runs YOLOv8 ByteTrack to assign persistent IDs to Humans, Animals, and Objects."""
        results = self.yolo.track(frame, persist=True, verbose=False, conf=0.45)
        detections = {"humans": [], "animals": [], "objects": []}

        if not results:
            return detections

        first_res = next(iter(results))
        for box in first_res.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = map(int, box.xyxy.squeeze().tolist())
            track_id = int(box.id.item()) if box.id is not None else -1
            label_name = self.yolo.names[cls_id]

            item = {
                "id": track_id,
                "box": (x1, y1, x2, y2),
                "label": label_name,
                "conf": conf,
            }

            if cls_id in self.HUMAN_CLASS:
                detections["humans"].append(item)
            elif cls_id in self.ANIMAL_CLASSES:
                detections["animals"].append(item)
            elif cls_id in self.OBJECT_CLASSES:
                detections["objects"].append(item)

        return detections

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(45, 45)
        )
        return faces
