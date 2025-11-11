import cv2
import easyocr
import json
import os
from datetime import datetime
import re

class LicensePlateDetector:
    def __init__(self):
        # Initialize EasyOCR with English language
        self.reader = easyocr.Reader(['en'], gpu=False)  # CPU only for simplicity

        # License plate pattern (customize based on your region)
        self.plate_pattern = re.compile(r'^[A-Z0-9]{4,10}$')

    def detect_license_plates(self, frame, frame_number, timestamp):
        """Detect and read license plates in a frame"""
        # Convert to RGB for EasyOCR
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect text in the frame
        results = self.reader.readtext(rgb_frame)

        detections = []
        for i, (bbox, text, confidence) in enumerate(results):
            # Filter potential license plates
            if self.is_license_plate(text) and confidence > 0.6:
                # Get bounding box coordinates
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                x1, y1 = int(min(x_coords)), int(min(y_coords))
                x2, y2 = int(max(x_coords)), int(max(y_coords))

                # Extract license plate region
                plate_region = frame[y1:y2, x1:x2]

                detection_data = {
                    "detection_id": f"plate_{frame_number}_{i}",
                    "frame_number": frame_number,
                    "timestamp": timestamp,
                    "plate_text": text.upper().replace(' ', ''),
                    "confidence": confidence,
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "plate_image_path": ""
                }

                detections.append({
                    "data": detection_data,
                    "plate_image": plate_region
                })

        return detections

    def is_license_plate(self, text):
        """Simple heuristic to identify license plates"""
        # Remove spaces and special characters
        clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())

        # Check if it matches common license plate patterns
        if len(clean_text) >= 4 and len(clean_text) <= 10:
            # Should contain both letters and numbers
            has_letter = any(c.isalpha() for c in clean_text)
            has_number = any(c.isdigit() for c in clean_text)
            return has_letter and has_number

        return False

    def save_detection(self, detection_info, video_name):
        """Save license plate detection to database folder"""
        detection_data = detection_info["data"]
        plate_image = detection_info["plate_image"]

        # Save plate image
        plate_filename = f"{detection_data['detection_id']}.jpg"
        plate_path = f"database/license_plates/{plate_filename}"
        cv2.imwrite(plate_path, plate_image)
        detection_data["plate_image_path"] = plate_path

        # Save detection metadata
        json_filename = f"database/license_plates/{detection_data['detection_id']}.json"
        detection_data["video_name"] = video_name
        detection_data["saved_at"] = datetime.now().isoformat()

        with open(json_filename, 'w') as f:
            json.dump(detection_data, f, indent=2)

        return detection_data
