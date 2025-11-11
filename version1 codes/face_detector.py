import cv2
import mediapipe as mp
import json
import os
from datetime import datetime
import numpy as np

class FaceDetector:
    def __init__(self):
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5)

    def detect_faces(self, frame, frame_number, timestamp):
        """Detect faces in a frame and return detection data"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_frame)

        detections = []
        if results.detections:
            for i, detection in enumerate(results.detections):
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape

                # Convert to absolute coordinates
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                x2 = int((bbox.xmin + bbox.width) * w)
                y2 = int((bbox.ymin + bbox.height) * h)

                # Extract face region for saving
                face_region = frame[y1:y2, x1:x2]

                detection_data = {
                    "detection_id": f"face_{frame_number}_{i}",
                    "frame_number": frame_number,
                    "timestamp": timestamp,
                    "confidence": detection.score[0],
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "face_image_path": ""
                }

                detections.append({
                    "data": detection_data,
                    "face_image": face_region
                })

        return detections

    def save_detection(self, detection_info, video_name):
        """Save face detection to database folder"""
        detection_data = detection_info["data"]
        face_image = detection_info["face_image"]

        # Save face image
        face_filename = f"{detection_data['detection_id']}.jpg"
        face_path = f"database/face_detections/{face_filename}"
        cv2.imwrite(face_path, face_image)
        detection_data["face_image_path"] = face_path

        # Save detection metadata
        json_filename = f"database/face_detections/{detection_data['detection_id']}.json"
        detection_data["video_name"] = video_name
        detection_data["saved_at"] = datetime.now().isoformat()

        with open(json_filename, 'w') as f:
            json.dump(detection_data, f, indent=2)

        return detection_data
