import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

def test_face_detection():
    # Load YOLOv8n model for face detection
    # You can also train a custom face detection model or use a pretrained one
    model = YOLO('yolo8n.pt')  # Will auto-download
    
    # Load test image
    image_path = r'D:\projects\sem7\distributed systems\Sample-Image-of-Face-Dataset-of-Person-A.png'  # Replace with your test image
    image = cv2.imread(image_path)
    
    # Run inference - we'll use person class as proxy, 
    # but for production use a face-specific model
    results = model(image, classes=[0])  # Class 0 is 'person' in COCO
    
    # For actual face detection, you'd use a model trained specifically for faces
    # Here's how to use a custom face detection model:
    # face_model = YOLO('path_to_face_model.pt')
    # results = face_model(image)
    
    # Process detections
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = box.conf[0]
                
                if confidence > 0.5:  # Confidence threshold
                    # Draw bounding box
                    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(image, f'Face: {confidence:.2f}', (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                    
                    print(f"Face detected with confidence: {confidence:.2f}")
    
    # Display result
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title('Face Detection')
    plt.axis('off')
    plt.show()

# For custom face detection model training:
def train_face_model():
    """
    To train a custom face detection model:
    1. Prepare face detection dataset (WIDER FACE, CelebA, etc.)
    2. Format data in YOLO format
    3. Train using: model.train(data='face_dataset.yaml', epochs=100)
    """
    pass

print("Install requirements:")
print("pip install ultralytics matplotlib opencv-python")

if __name__ == "__main__":
    test_face_detection()
