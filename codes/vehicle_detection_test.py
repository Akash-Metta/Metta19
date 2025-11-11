import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

def test_vehicle_detection():
    # Load YOLOv11n model (best for vehicle detection)
    model = YOLO('yolo11n.pt')  # Will auto-download
    
    # Vehicle classes in COCO dataset
    vehicle_classes = [1, 2, 3, 5, 7]  # bicycle, car, motorcycle, bus, truck
    vehicle_names = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
    
    # Load test image
    image_path = 'test_vehicles.jpg'  # Replace with your test image
    image = cv2.imread(image_path)
    
    # Run inference for vehicle detection
    results = model(image, classes=vehicle_classes)
    
    vehicle_counts = {name: 0 for name in vehicle_names.values()}
    
    # Process detections
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = box.conf[0]
                class_id = int(box.cls[0])
                
                if confidence > 0.5:  # Confidence threshold
                    vehicle_type = vehicle_names[class_id]
                    vehicle_counts[vehicle_type] += 1
                    
                    # Color coding for different vehicles
                    colors = {'car': (0, 255, 0), 'truck': (255, 0, 0), 
                             'bus': (0, 0, 255), 'motorcycle': (255, 255, 0), 
                             'bicycle': (255, 0, 255)}
                    color = colors.get(vehicle_type, (128, 128, 128))
                    
                    # Draw bounding box
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(image, f'{vehicle_type}: {confidence:.2f}', 
                               (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    print(f"{vehicle_type} detected with confidence: {confidence:.2f}")
    
    # Print summary
    print("\nVehicle Detection Summary:")
    for vehicle_type, count in vehicle_counts.items():
        if count > 0:
            print(f"{vehicle_type}: {count}")
    
    # Display result
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Vehicle Detection - Multiple Types')
    plt.axis('off')
    plt.show()

def benchmark_vehicle_models():
    """
    Compare different YOLO models for vehicle detection performance
    """
    models = ['yolo8n.pt', 'yolo10n.pt', 'yolo11n.pt']
    vehicle_classes = [1, 2, 3, 5, 7]
    image_path = 'test_vehicles.jpg'
    
    print("Model Performance Comparison:")
    print("-" * 50)
    
    for model_name in models:
        model = YOLO(model_name)
        
        # Time the inference
        import time
        start_time = time.time()
        results = model(image_path, classes=vehicle_classes)
        inference_time = time.time() - start_time
        
        # Count detections
        detection_count = 0
        if results[0].boxes is not None:
            detection_count = len(results[0].boxes)
        
        print(f"{model_name}:")
        print(f"  Inference time: {inference_time*1000:.1f}ms")
        print(f"  Detections: {detection_count}")
        print()

print("Install requirements:")
print("pip install ultralytics matplotlib opencv-python")

if __name__ == "__main__":
    test_vehicle_detection()
    # benchmark_vehicle_models()
