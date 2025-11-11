import json
import os
import glob
from datetime import datetime
import cv2
import numpy as np
from typing import List, Dict, Any
import face_recognition

class SearchEngine:
    def __init__(self):
        self.database_path = "database"

    def search_license_plate(self, plate_text: str) -> List[Dict[str, Any]]:
        """Search for a specific license plate across all videos"""
        print(f"🔍 Searching for license plate: {plate_text}")

        results = []
        plate_files = glob.glob(f"{self.database_path}/license_plates/*.json")

        for file_path in plate_files:
            try:
                with open(file_path, 'r') as f:
                    detection_data = json.load(f)

                # Check if plate text matches (case-insensitive, partial matching)
                if plate_text.upper() in detection_data.get('plate_text', '').upper():
                    result = {
                        "type": "license_plate",
                        "video_name": detection_data.get('video_name', 'Unknown'),
                        "timestamp": detection_data.get('timestamp', 0),
                        "frame_number": detection_data.get('frame_number', 0),
                        "plate_text": detection_data.get('plate_text', ''),
                        "confidence": detection_data.get('confidence', 0),
                        "image_path": detection_data.get('plate_image_path', ''),
                        "detection_id": detection_data.get('detection_id', ''),
                        "match_score": self._calculate_text_similarity(plate_text.upper(), detection_data.get('plate_text', '').upper())
                    }
                    results.append(result)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

        # Sort by match score (highest first)
        results.sort(key=lambda x: x['match_score'], reverse=True)

        print(f"✅ Found {len(results)} matches for license plate '{plate_text}'")
        return results

    def search_face_by_image(self, suspect_image_path: str, threshold: float = 0.6) -> List[Dict[str, Any]]:
        """Search for a person by comparing face images"""
        print(f"🔍 Searching for face matches using: {suspect_image_path}")

        if not os.path.exists(suspect_image_path):
            print(f"❌ Suspect image not found: {suspect_image_path}")
            return []

        # Load suspect image and get face encoding
        suspect_image = face_recognition.load_image_file(suspect_image_path)
        suspect_encodings = face_recognition.face_encodings(suspect_image)

        if not suspect_encodings:
            print("❌ No face found in suspect image")
            return []

        suspect_encoding = suspect_encodings[0]
        results = []

        # Search through all face detections
        face_files = glob.glob(f"{self.database_path}/face_detections/*.json")

        for file_path in face_files:
            try:
                with open(file_path, 'r') as f:
                    detection_data = json.load(f)

                face_image_path = detection_data.get('face_image_path', '')
                if os.path.exists(face_image_path):
                    # Load detected face image
                    detected_face = face_recognition.load_image_file(face_image_path)
                    detected_encodings = face_recognition.face_encodings(detected_face)

                    if detected_encodings:
                        detected_encoding = detected_encodings[0]

                        # Calculate similarity
                        distance = face_recognition.face_distance([suspect_encoding], detected_encoding)[0]
                        similarity = 1 - distance  # Convert distance to similarity

                        if similarity >= threshold:
                            result = {
                                "type": "face",
                                "video_name": detection_data.get('video_name', 'Unknown'),
                                "timestamp": detection_data.get('timestamp', 0),
                                "frame_number": detection_data.get('frame_number', 0),
                                "confidence": detection_data.get('confidence', 0),
                                "image_path": face_image_path,
                                "detection_id": detection_data.get('detection_id', ''),
                                "match_score": similarity,
                                "distance": distance
                            }
                            results.append(result)

            except Exception as e:
                print(f"Error processing {file_path}: {e}")
                continue

        # Sort by match score (highest first)
        results.sort(key=lambda x: x['match_score'], reverse=True)

        print(f"✅ Found {len(results)} face matches (threshold: {threshold})")
        return results

    def search_vehicle_by_type(self, vehicle_type: str) -> List[Dict[str, Any]]:
        """Search for vehicles by type"""
        print(f"🔍 Searching for vehicles of type: {vehicle_type}")

        results = []
        vehicle_files = glob.glob(f"{self.database_path}/vehicle_detections/*.json")

        for file_path in vehicle_files:
            try:
                with open(file_path, 'r') as f:
                    detection_data = json.load(f)

                # Check if vehicle type matches
                if vehicle_type.lower() in detection_data.get('vehicle_type', '').lower():
                    result = {
                        "type": "vehicle",
                        "video_name": detection_data.get('video_name', 'Unknown'),
                        "timestamp": detection_data.get('timestamp', 0),
                        "frame_number": detection_data.get('frame_number', 0),
                        "vehicle_type": detection_data.get('vehicle_type', ''),
                        "confidence": detection_data.get('confidence', 0),
                        "image_path": detection_data.get('vehicle_image_path', ''),
                        "detection_id": detection_data.get('detection_id', ''),
                        "match_score": 1.0  # Exact match for vehicle type
                    }
                    results.append(result)
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

        print(f"✅ Found {len(results)} vehicles of type '{vehicle_type}'")
        return results

    def search_by_video_name(self, video_name: str) -> Dict[str, List[Dict[str, Any]]]:
        """Get all detections from a specific video"""
        print(f"🔍 Searching for all detections in video: {video_name}")

        results = {
            "faces": [],
            "vehicles": [],
            "license_plates": []
        }

        # Search faces
        face_files = glob.glob(f"{self.database_path}/face_detections/*.json")
        for file_path in face_files:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                if data.get('video_name') == video_name:
                    results["faces"].append(data)
            except Exception as e:
                print(f"Error reading face file {file_path}: {e}")

        # Search vehicles
        vehicle_files = glob.glob(f"{self.database_path}/vehicle_detections/*.json")
        for file_path in vehicle_files:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                if data.get('video_name') == video_name:
                    results["vehicles"].append(data)
            except Exception as e:
                print(f"Error reading vehicle file {file_path}: {e}")

        # Search license plates
        plate_files = glob.glob(f"{self.database_path}/license_plates/*.json")
        for file_path in plate_files:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                if data.get('video_name') == video_name:
                    results["license_plates"].append(data)
            except Exception as e:
                print(f"Error reading plate file {file_path}: {e}")

        total = len(results["faces"]) + len(results["vehicles"]) + len(results["license_plates"])
        print(f"✅ Found {total} total detections in video '{video_name}'")

        return results

    def get_all_videos(self) -> List[str]:
        """Get list of all processed videos"""
        summary_files = glob.glob(f"{self.database_path}/*_summary.json")
        videos = []

        for file_path in summary_files:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                videos.append(data.get('video_name', ''))
            except Exception as e:
                print(f"Error reading summary {file_path}: {e}")

        return list(set(videos))  # Remove duplicates

    def get_statistics(self) -> Dict[str, Any]:
        """Get overall database statistics"""
        stats = {
            "total_videos": len(self.get_all_videos()),
            "total_faces": len(glob.glob(f"{self.database_path}/face_detections/*.json")),
            "total_vehicles": len(glob.glob(f"{self.database_path}/vehicle_detections/*.json")),
            "total_license_plates": len(glob.glob(f"{self.database_path}/license_plates/*.json")),
            "database_size_mb": self._get_database_size(),
            "last_updated": datetime.now().isoformat()
        }
        return stats

    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two text strings"""
        if text1 == text2:
            return 1.0

        # Simple similarity based on common characters
        common_chars = set(text1) & set(text2)
        total_chars = set(text1) | set(text2)

        if not total_chars:
            return 0.0

        return len(common_chars) / len(total_chars)

    def _get_database_size(self) -> float:
        """Calculate total database size in MB"""
        total_size = 0
        for root, dirs, files in os.walk(self.database_path):
            for file in files:
                file_path = os.path.join(root, file)
                if os.path.exists(file_path):
                    total_size += os.path.getsize(file_path)

        return round(total_size / (1024 * 1024), 2)  # Convert to MB

# Example usage
if __name__ == "__main__":
    search_engine = SearchEngine()

    # Example searches
    print("Search Engine Ready!")
    print("Available methods:")
    print("- search_license_plate('ABC123')")
    print("- search_face_by_image('suspect.jpg')")
    print("- search_vehicle_by_type('car')")
    print("- search_by_video_name('video1')")
    print("- get_statistics()")
