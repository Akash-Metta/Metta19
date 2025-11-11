import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

def test_person_detection():
    # Load YOLOv11n model (best performance for your use case)
    model = YOLO('yolo11n.pt')  # Will auto-download
    
    # Load test image
    image_path = 'test_persons.jpg'  # Replace with your test image
    image = cv2.imread(image_path)
    
    # Run inference specifically for person detection
    results = model(image, classes=[0])  # Class 0 is 'person' in COCO
    
    person_count = 0
    
    # Process detections
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = box.conf[0]
                
                if confidence > 0.5:  # Confidence threshold
                    person_count += 1
                    
                    # Draw bounding box
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(image, f'Person {person_count}: {confidence:.2f}', 
                               (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                    
                    print(f"Person {person_count} detected with confidence: {confidence:.2f}")
    
    print(f"Total persons detected: {person_count}")
    
    # Display result
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(f'Person Detection - {person_count} persons found')
    plt.axis('off')
    plt.show()

def benchmark_person_detection():
    """
    Benchmark different models for person detection
    """
    models = ['yolo8n.pt', 'yolo10n.pt', 'yolo11n.pt']
    image_path = 'test_persons.jpg'
    
    for model_name in models:
        model = YOLO(model_name)
        
        # Time the inference
        import time
        start_time = time.time()
        results = model(image_path, classes=[0])
        inference_time = time.time() - start_time
        
        print(f"{model_name}: Inference time = {inference_time*1000:.1f}ms")

print("Install requirements:")
print("pip install ultralytics matplotlib opencv-python")

if __name__ == "__main__":
    test_person_detection()
    # benchmark_person_detection()
