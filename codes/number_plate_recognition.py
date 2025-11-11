import cv2
import numpy as np
from ultralytics import YOLO
import paddleocr
import matplotlib.pyplot as plt

def test_license_plate_detection():
    # Download YOLOv11n model (will auto-download)
    model = YOLO('yolo11n.pt')
    
    # Initialize PaddleOCR
    ocr = paddleocr.PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
    
    # Load test image
    image_path = r'D:\projects\sem7\distributed systems\Sample-Image-of-Face-Dataset-of-Person-A.png'  # Replace with your test image
    image = cv2.imread(image_path)
    
    # Run YOLOv11 inference
    results = model(image, classes=[2])  # Class 2 is 'car' in COCO
    
    # Process detections
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = box.conf[0]
                
                if confidence > 0.5:  # Confidence threshold
                    # Crop the detected region
                    cropped = image[y1:y2, x1:x2]
                    
                    # OCR on cropped region
                    ocr_results = ocr.ocr(cropped, cls=True)
                    
                    # Extract text
                    license_text = ""
                    if ocr_results and ocr_results[0]:
                        for line in ocr_results[0]:
                            license_text += line[1][0] + " "
                    
                    # Draw bounding box and text
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(image, f'{license_text.strip()}', (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    print(f"Detected License Plate: {license_text.strip()}")
    
    # Display result
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('License Plate Detection & Recognition')
    plt.axis('off')
    plt.show()

# Required installations
print("Install requirements:")
print("pip install ultralytics paddleocr matplotlib opencv-python")

if __name__ == "__main__":
    test_license_plate_detection()
