import cv2
from ultralytics import YOLO
import json
import os
from datetime import datetime

class VehicleDetector:
    def __init__(self):
        # Use YOLOv8n (nano) - very lightweight
        self.model = YOLO('yolov8n.pt')

        # Vehicle class IDs in COCO dataset
        self.vehicle_classes = {
            2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'
        }

    def detect_vehicles(self, frame, frame_number, timestamp):
        """Detect vehicles in a frame"""
        results = self.model(frame, verbose=False)

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i, box in enumerate(boxes):
                    class_id = int(box.cls[0])

                    # Only process vehicle classes
                    if class_id in self.vehicle_classes:
                        confidence = float(box.conf[0])
                        if confidence > 0.5:  # Confidence threshold

                            # Get bounding box coordinates
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                            # Extract vehicle region
                            vehicle_region = frame[y1:y2, x1:x2]

                            detection_data = {
                                "detection_id": f"vehicle_{frame_number}_{i}",
                                "frame_number": frame_number,
                                "timestamp": timestamp,
                                "vehicle_type": self.vehicle_classes[class_id],
                                "confidence": confidence,
                                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                                "vehicle_image_path": ""
                            }

                            detections.append({
                                "data": detection_data,
                                "vehicle_image": vehicle_region
                            })

        return detections

    def save_detection(self, detection_info, video_name):
        """Save vehicle detection to database folder"""
        detection_data = detection_info["data"]
        vehicle_image = detection_info["vehicle_image"]

        # Save vehicle image
        vehicle_filename = f"{detection_data['detection_id']}.jpg"
        vehicle_path = f"database/vehicle_detections/{vehicle_filename}"
        cv2.imwrite(vehicle_path, vehicle_image)
        detection_data["vehicle_image_path"] = vehicle_path

        # Save detection metadata
        json_filename = f"database/vehicle_detections/{detection_data['detection_id']}.json"
        detection_data["video_name"] = video_name
        detection_data["saved_at"] = datetime.now().isoformat()

        with open(json_filename, 'w') as f:
            json.dump(detection_data, f, indent=2)

        return detection_data
