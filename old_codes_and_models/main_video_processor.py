
# MultiVideoProcessor - Complete implementation for multiple video processing with object detection

import cv2
import numpy as np
import pandas as pd
from datetime import datetime
import os
import threading
import time
from pathlib import Path
import json
from ultralytics import YOLO
import queue
from collections import defaultdict

class MultiVideoProcessor:
    def __init__(self, output_dir="results"):
        """Initialize the multi-video processor"""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Initialize YOLO model
        print("Loading YOLO model...")
        self.model = YOLO('yolov8n.pt')  # Download automatically if not present

        # Data storage
        self.detection_data = []
        self.video_sources = []
        self.processing_threads = []
        self.stop_processing = False

        # Excel file setup
        self.excel_file = self.output_dir / f"detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

        # Initialize Excel with headers
        self.init_excel_file()

        print(f"MultiVideoProcessor initialized. Results will be saved to: {self.excel_file}")

    def init_excel_file(self):
        """Initialize Excel file with column headers"""
        columns = [
            'Timestamp', 'Video_Source', 'Frame_Number', 'Object_Name', 
            'Confidence_Score', 'Bounding_Box_X1', 'Bounding_Box_Y1', 
            'Bounding_Box_X2', 'Bounding_Box_Y2', 'Object_Area', 
            'Center_X', 'Center_Y', 'Processing_Time_Ms'
        ]

        # Create empty DataFrame and save to Excel
        df = pd.DataFrame(columns=columns)
        df.to_excel(self.excel_file, index=False)
        print(f"Excel file initialized: {self.excel_file}")

    def add_video_source(self, video_path, source_name=None):
        """Add a video source for processing"""
        if not os.path.exists(video_path):
            print(f"Warning: Video file {video_path} not found!")
            return False

        if source_name is None:
            source_name = Path(video_path).stem

        video_info = {
            'path': video_path,
            'name': source_name,
            'cap': None,
            'frame_count': 0,
            'total_frames': 0,
            'fps': 0
        }

        # Get video properties
        temp_cap = cv2.VideoCapture(video_path)
        video_info['total_frames'] = int(temp_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_info['fps'] = temp_cap.get(cv2.CAP_PROP_FPS)
        temp_cap.release()

        self.video_sources.append(video_info)
        print(f"Added video source: {source_name} ({video_info['total_frames']} frames, {video_info['fps']:.2f} FPS)")
        return True

    def detect_objects_in_frame(self, frame, video_name, frame_number):
        """Detect objects in a single frame and return results"""
        start_time = time.time()

        # Run YOLO detection
        results = self.model(frame, verbose=False)

        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds

        detections = []

        if len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None:
                for box in boxes:
                    # Extract detection information
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id]

                    # Calculate additional metrics
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2
                    area = (x2 - x1) * (y2 - y1)

                    detection = {
                        'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3],
                        'Video_Source': video_name,
                        'Frame_Number': frame_number,
                        'Object_Name': class_name,
                        'Confidence_Score': confidence,
                        'Bounding_Box_X1': x1,
                        'Bounding_Box_Y1': y1,
                        'Bounding_Box_X2': x2,
                        'Bounding_Box_Y2': y2,
                        'Object_Area': area,
                        'Center_X': center_x,
                        'Center_Y': center_y,
                        'Processing_Time_Ms': processing_time
                    }

                    detections.append(detection)

        return detections

    def process_single_video(self, video_info):
        """Process a single video source"""
        video_path = video_info['path']
        video_name = video_info['name']

        print(f"Starting processing for video: {video_name}")

        cap = cv2.VideoCapture(video_path)
        frame_number = 0
        batch_detections = []

        while cap.isOpened() and not self.stop_processing:
            ret, frame = cap.read()

            if not ret:
                print(f"Finished processing video: {video_name}")
                break

            # Detect objects in current frame
            frame_detections = self.detect_objects_in_frame(frame, video_name, frame_number)

            if frame_detections:
                batch_detections.extend(frame_detections)
                print(f"{video_name} - Frame {frame_number}: Found {len(frame_detections)} objects")

            frame_number += 1

            # Save to Excel in batches (every 100 detections)
            if len(batch_detections) >= 100:
                self.save_detections_to_excel(batch_detections)
                batch_detections = []

        # Save remaining detections
        if batch_detections:
            self.save_detections_to_excel(batch_detections)

        cap.release()
        print(f"Completed processing for video: {video_name}")

    def save_detections_to_excel(self, detections):
        """Save detection results to Excel file"""
        if not detections:
            return

        # Read existing data
        try:
            existing_df = pd.read_excel(self.excel_file)
        except:
            existing_df = pd.DataFrame()

        # Create new DataFrame from detections
        new_df = pd.DataFrame(detections)

        # Combine with existing data
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)

        # Save to Excel
        combined_df.to_excel(self.excel_file, index=False)
        print(f"Saved {len(detections)} detections to Excel. Total records: {len(combined_df)}")

    def start_processing(self, max_threads=None):
        """Start processing all video sources"""
        if not self.video_sources:
            print("No video sources added!")
            return

        if max_threads is None:
            max_threads = min(len(self.video_sources), 4)  # Limit to 4 threads max

        print(f"Starting processing with {max_threads} threads...")
        self.stop_processing = False

        # Create and start threads
        for i, video_info in enumerate(self.video_sources):
            if i >= max_threads:
                break  # Limit number of concurrent threads

            thread = threading.Thread(
                target=self.process_single_video,
                args=(video_info,),
                name=f"VideoProcessor-{video_info['name']}"
            )
            thread.start()
            self.processing_threads.append(thread)

        print(f"Started {len(self.processing_threads)} processing threads")

    def wait_for_completion(self):
        """Wait for all processing threads to complete"""
        for thread in self.processing_threads:
            thread.join()

        print("All video processing completed!")

    def stop_all_processing(self):
        """Stop all processing threads"""
        self.stop_processing = True
        print("Stopping all processing...")

    def get_summary_statistics(self):
        """Get summary statistics of processed data"""
        try:
            df = pd.read_excel(self.excel_file)

            if df.empty:
                return "No data processed yet."

            summary = {
                'total_detections': len(df),
                'unique_objects': df['Object_Name'].nunique(),
                'videos_processed': df['Video_Source'].nunique(),
                'object_counts': df['Object_Name'].value_counts().to_dict(),
                'avg_confidence': df['Confidence_Score'].mean(),
                'processing_time_stats': {
                    'mean_ms': df['Processing_Time_Ms'].mean(),
                    'max_ms': df['Processing_Time_Ms'].max(),
                    'min_ms': df['Processing_Time_Ms'].min()
                }
            }

            return summary
        except Exception as e:
            return f"Error generating summary: {e}"
