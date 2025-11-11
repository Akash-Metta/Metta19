
# Demo Runner - Complete demo script for multi-video object detection

import os
import time
import cv2
from pathlib import Path
from datetime import datetime
from main_video_processor import MultiVideoProcessor

class DemoRunner:
    def __init__(self):
        self.processor = MultiVideoProcessor()
        self.sample_videos_dir = Path("sample_videos")
        self.sample_videos_dir.mkdir(exist_ok=True)

    def create_sample_videos(self):
        """Create or download sample videos for demo"""
        print("\n=== SAMPLE VIDEO SETUP ===")
        print("Please add video files to the 'sample_videos' directory:")
       
        # Check for existing videos
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv']
        found_videos = []

        for ext in video_extensions:
            found_videos.extend(self.sample_videos_dir.glob(f'*{ext}'))

        if found_videos:
            print(f"\nFound {len(found_videos)} video files:")
            for video in found_videos:
                print(f"  - {video.name}")
            return found_videos
        else:
            print("\nNo video files found in sample_videos directory.")
            print("Would you like to create a demo video from webcam? (y/n): ", end="")
            response = input()
            if response.lower() == 'y':
                demo_video = self.create_demo_video_from_webcam(30)
                if demo_video:
                    return [demo_video]
            print("Please add some video files and run again.")
            return []

    def run_demo(self):
        """Run the complete demo"""
        print("\n" + "="*60)
        print("MULTI-VIDEO OBJECT DETECTION DEMO")
        print("="*60)

        # Setup sample videos
        video_files = self.create_sample_videos()

        if not video_files:
            print("Cannot proceed without video files. Please add videos and try again.")
            return

        # Add video sources
        print(f"\nAdding {len(video_files)} video sources...")
        for video_file in video_files:
            success = self.processor.add_video_source(str(video_file))
            if not success:
                print(f"Failed to add video: {video_file}")

        if not self.processor.video_sources:
            print("No valid video sources found!")
            return

        # Start processing
        print("\n" + "="*60)
        print("STARTING OBJECT DETECTION PROCESSING")
        print("="*60)

        start_time = time.time()

        # Start processing in separate threads
        self.processor.start_processing(max_threads=3)  # Process up to 3 videos simultaneously

        try:
            # Wait for completion
            self.processor.wait_for_completion()

            end_time = time.time()
            processing_time = end_time - start_time

            print(f"\nProcessing completed in {processing_time:.2f} seconds")

            # Show summary statistics
            print("\n" + "="*60)
            print("PROCESSING SUMMARY")
            print("="*60)

            summary = self.processor.get_summary_statistics()
            if isinstance(summary, dict):
                print(f"Total Detections: {summary['total_detections']}")
                print(f"Unique Object Types: {summary['unique_objects']}")
                print(f"Videos Processed: {summary['videos_processed']}")
                print(f"Average Confidence: {summary['avg_confidence']:.3f}")
                print(f"Average Processing Time: {summary['processing_time_stats']['mean_ms']:.2f} ms/frame")

                print("\nObject Detection Counts:")
                for obj, count in summary['object_counts'].items():
                    print(f"  {obj}: {count}")
            else:
                print(summary)

            print(f"\nResults saved to: {self.processor.excel_file}")

        except KeyboardInterrupt:
            print("\nDemo interrupted by user")
            self.processor.stop_all_processing()
        except Exception as e:
            print(f"\nError during processing: {e}")

    def create_demo_video_from_webcam(self, duration=30):
        """Create a demo video from webcam for testing"""
        print(f"\nCreating {duration}-second demo video from webcam...")

        cap = cv2.VideoCapture(0)  # Use default webcam

        if not cap.isOpened():
            print("Cannot access webcam")
            return None

        # Video writer setup
        fps = 20.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_file = self.sample_videos_dir / "demo_webcam.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_file), fourcc, fps, (width, height))

        frames_to_capture = int(fps * duration)
        frames_captured = 0

        print("Recording... Press 'q' to stop early")

        while frames_captured < frames_to_capture:
            ret, frame = cap.read()

            if not ret:
                break

            # Add timestamp overlay
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            cv2.putText(frame, timestamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            out.write(frame)
            cv2.imshow('Recording Demo Video', frame)

            frames_captured += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        print(f"Demo video saved: {output_file}")
        return output_file

if __name__ == "__main__":
    demo = DemoRunner()
    demo.run_demo()
