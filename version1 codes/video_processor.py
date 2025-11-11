import cv2
import os
import json
from datetime import datetime
import threading
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import time

from utils.face_detector import FaceDetector
from utils.vehicle_detector import VehicleDetector  
from utils.license_plate_detector import LicensePlateDetector

class VideoProcessor:
    def __init__(self):
        self.face_detector = FaceDetector()
        self.vehicle_detector = VehicleDetector()
        self.license_plate_detector = LicensePlateDetector()

        # Simple distributed computing using ThreadPoolExecutor
        self.max_workers = 3  # One for each detection type

    def process_single_video(self, video_path):
        """Process a single video file"""
        video_name = os.path.basename(video_path).split('.')[0]
        print(f"\n🎥 Processing video: {video_name}")

        # Open video
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        print(f"📊 Video info: {total_frames} frames, {fps:.2f} FPS")

        # Create video processing summary
        processing_summary = {
            "video_name": video_name,
            "video_path": video_path,
            "total_frames": total_frames,
            "fps": fps,
            "processing_started": datetime.now().isoformat(),
            "face_detections": 0,
            "vehicle_detections": 0,
            "license_plate_detections": 0,
            "processing_time": 0
        }

        start_time = time.time()

        # Process frames
        frame_number = 0
        with tqdm(total=total_frames, desc="Processing frames") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp = frame_number / fps

                # Simple distributed processing using threading
                self.process_frame_distributed(frame, frame_number, timestamp, video_name, processing_summary)

                frame_number += 1
                pbar.update(1)

                # Process every 30th frame to speed up (adjust as needed)
                for _ in range(29):
                    ret, _ = cap.read()
                    if not ret:
                        break
                    frame_number += 1
                    pbar.update(1)

        cap.release()

        # Finalize processing summary
        processing_summary["processing_completed"] = datetime.now().isoformat()
        processing_summary["processing_time"] = time.time() - start_time

        # Save processing summary
        summary_path = f"database/{video_name}_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(processing_summary, f, indent=2)

        print(f"✅ Video processing completed!")
        print(f"📈 Results: {processing_summary['face_detections']} faces, {processing_summary['vehicle_detections']} vehicles, {processing_summary['license_plate_detections']} plates")
        print(f"⏱️  Processing time: {processing_summary['processing_time']:.2f} seconds")

        return processing_summary

    def process_frame_distributed(self, frame, frame_number, timestamp, video_name, summary):
        """Process a single frame using distributed computing (threading)"""

        # Use ThreadPoolExecutor for parallel processing of different detection types
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit detection tasks
            face_future = executor.submit(self.detect_and_save_faces, frame, frame_number, timestamp, video_name)
            vehicle_future = executor.submit(self.detect_and_save_vehicles, frame, frame_number, timestamp, video_name)
            plate_future = executor.submit(self.detect_and_save_plates, frame, frame_number, timestamp, video_name)

            # Get results
            face_count = face_future.result()
            vehicle_count = vehicle_future.result()
            plate_count = plate_future.result()

            # Update summary (with thread-safe operations)
            with threading.Lock():
                summary["face_detections"] += face_count
                summary["vehicle_detections"] += vehicle_count
                summary["license_plate_detections"] += plate_count

    def detect_and_save_faces(self, frame, frame_number, timestamp, video_name):
        """Detect and save faces in a frame"""
        try:
            detections = self.face_detector.detect_faces(frame, frame_number, timestamp)
            for detection_info in detections:
                self.face_detector.save_detection(detection_info, video_name)
            return len(detections)
        except Exception as e:
            print(f"Error in face detection: {e}")
            return 0

    def detect_and_save_vehicles(self, frame, frame_number, timestamp, video_name):
        """Detect and save vehicles in a frame"""
        try:
            detections = self.vehicle_detector.detect_vehicles(frame, frame_number, timestamp)
            for detection_info in detections:
                self.vehicle_detector.save_detection(detection_info, video_name)
            return len(detections)
        except Exception as e:
            print(f"Error in vehicle detection: {e}")
            return 0

    def detect_and_save_plates(self, frame, frame_number, timestamp, video_name):
        """Detect and save license plates in a frame"""
        try:
            detections = self.license_plate_detector.detect_license_plates(frame, frame_number, timestamp)
            for detection_info in detections:
                self.license_plate_detector.save_detection(detection_info, video_name)
            return len(detections)
        except Exception as e:
            print(f"Error in license plate detection: {e}")
            return 0

    def process_multiple_videos(self, video_paths):
        """Process multiple videos one after another"""
        total_summary = {
            "total_videos": len(video_paths),
            "processing_started": datetime.now().isoformat(),
            "videos_processed": [],
            "total_face_detections": 0,
            "total_vehicle_detections": 0,
            "total_license_plate_detections": 0,
            "total_processing_time": 0
        }

        for video_path in video_paths:
            print(f"\n{'='*50}")
            video_summary = self.process_single_video(video_path)
            total_summary["videos_processed"].append(video_summary)
            total_summary["total_face_detections"] += video_summary["face_detections"]
            total_summary["total_vehicle_detections"] += video_summary["vehicle_detections"]
            total_summary["total_license_plate_detections"] += video_summary["license_plate_detections"]
            total_summary["total_processing_time"] += video_summary["processing_time"]

        total_summary["processing_completed"] = datetime.now().isoformat()

        # Save overall summary
        overall_summary_path = f"database/overall_processing_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(overall_summary_path, 'w') as f:
            json.dump(total_summary, f, indent=2)

        print(f"\n{'='*50}")
        print("🎉 ALL VIDEOS PROCESSED!")
        print(f"📊 Total Summary:")
        print(f"   Videos: {total_summary['total_videos']}")
        print(f"   Faces: {total_summary['total_face_detections']}")
        print(f"   Vehicles: {total_summary['total_vehicle_detections']}")
        print(f"   License Plates: {total_summary['total_license_plate_detections']}")
        print(f"   Total Time: {total_summary['total_processing_time']:.2f} seconds")

        return total_summary

# Example usage
if __name__ == "__main__":
    processor = VideoProcessor()

    # Example: Process a single video
    # video_path = "uploads/sample_video.mp4"
    # processor.process_single_video(video_path)

    # Example: Process multiple videos
    # video_paths = ["uploads/video1.mp4", "uploads/video2.mp4"]
    # processor.process_multiple_videos(video_paths)

    print("Video processor ready!")
