
# quick_test.py - Quick test to verify the system works

import sys
import os
from pathlib import Path

def check_requirements():
    """Check if required packages are installed"""
    required_packages = [
        'cv2', 'pandas', 'numpy', 'ultralytics', 'openpyxl'
    ]

    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package} - OK")
        except ImportError:
            missing_packages.append(package)
            print(f"❌ {package} - MISSING")

    if missing_packages:
        print(f"\nPlease install missing packages:")
        if 'cv2' in missing_packages:
            print("pip install opencv-python")
        if 'ultralytics' in missing_packages:
            print("pip install ultralytics")
        if 'pandas' in missing_packages:
            print("pip install pandas")
        if 'openpyxl' in missing_packages:
            print("pip install openpyxl")
        return False

    print("\n✅ All required packages are installed!")
    return True

def create_directory_structure():
    """Create necessary directories"""
    dirs = ['sample_videos', 'results']

    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
        print(f"✅ Created directory: {dir_name}")

def show_usage_example():
    """Show example usage"""
    print("""
\n=== USAGE EXAMPLE ===

1. Basic Usage:
   from main_video_processor import MultiVideoProcessor

   # Initialize processor
   processor = MultiVideoProcessor()

   # Add video sources
   processor.add_video_source('sample_videos/video1.mp4')
   processor.add_video_source('sample_videos/video2.mp4')

   # Start processing
   processor.start_processing()
   processor.wait_for_completion()

   # Get results
   stats = processor.get_summary_statistics()
   print(stats)

2. Run Complete Demo:
   python demo_runner.py

3. Expected Output Files:
   - results/detection_results_YYYYMMDD_HHMMSS.xlsx
   - Console output with processing progress
   - Summary statistics

4. Excel Output Columns:
   - Timestamp: When object was detected
   - Video_Source: Name of source video
   - Frame_Number: Frame number in video
   - Object_Name: Detected object (person, car, etc.)
   - Confidence_Score: Detection confidence (0-1)
   - Bounding_Box_X1, Y1, X2, Y2: Object location
   - Object_Area: Size of detected object
   - Center_X, Center_Y: Object center coordinates
   - Processing_Time_Ms: Time to process frame
""")

def main():
    print("=" * 60)
    print("MULTI-VIDEO OBJECT DETECTION - QUICK TEST")
    print("=" * 60)

    # Check requirements
    if not check_requirements():
        print("\nPlease install required packages first!")
        return

    # Create directories
    create_directory_structure()

    # Show usage
    show_usage_example()

    print("\n=== READY TO RUN! ===")
    print("1. Add video files to 'sample_videos' directory")
    print("2. Run: python demo_runner.py")
    print("3. Check results in 'results' directory")

if __name__ == "__main__":
    main()
