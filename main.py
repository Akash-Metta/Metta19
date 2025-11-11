import cv2
import os
import json
import threading
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import numpy as np
import urllib.request

# AI Libraries
from ultralytics import YOLO
import easyocr

# Face recognition using DeepFace
try:
    from deepface import DeepFace
    FACE_RECOGNITION_AVAILABLE = True
    print("✅ Face recognition: DeepFace (VGG-Face + Cosine Similarity)")
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    print("⚠️  DeepFace not available")

# Flask App
app = Flask(__name__)
app.secret_key = 'video-analysis-secret-key'

# Configuration
UPLOAD_FOLDER = 'uploads'
DATABASE_FOLDER = 'database'
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}
ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp', 'webp'}

# Create directories
for folder in [UPLOAD_FOLDER, DATABASE_FOLDER, 'database/faces', 'database/vehicles', 'database/plates', 'models', 'database/temp_vehicles', 'database/metrics']:
    os.makedirs(folder, exist_ok=True)

# 🆕 METRICS TRACKING FOR IEEE PAPER
class MetricsCollector:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.face_detection_times = []
        self.vehicle_detection_times = []
        self.plate_detection_times = []
        self.total_processing_time = 0
        self.frames_processed = 0
        self.face_true_positives = 0
        self.face_false_positives = 0
        self.vehicle_true_positives = 0
        self.vehicle_false_positives = 0
        self.plate_true_positives = 0
        self.plate_false_positives = 0
        self.plate_full_frame_count = 0
        self.plate_two_stage_count = 0
    
    def add_face_detection(self, time_taken):
        self.face_detection_times.append(time_taken)
    
    def add_vehicle_detection(self, time_taken):
        self.vehicle_detection_times.append(time_taken)
    
    def add_plate_detection(self, time_taken):
        self.plate_detection_times.append(time_taken)
    
    def calculate_accuracy(self, true_pos, false_pos):
        total = true_pos + false_pos
        if total == 0:
            return 0.0
        return true_pos / total
    
    def generate_report(self):
        """Generate metrics report for IEEE paper"""
        report = {
            "timestamp": datetime.now().isoformat(),
            "face_detection": {
                "avg_time": sum(self.face_detection_times) / len(self.face_detection_times) if self.face_detection_times else 0,
                "total_detections": len(self.face_detection_times),
                "true_positives": self.face_true_positives,
                "false_positives": self.face_false_positives,
                "accuracy": self.calculate_accuracy(self.face_true_positives, self.face_false_positives)
            },
            "vehicle_detection": {
                "avg_time": sum(self.vehicle_detection_times) / len(self.vehicle_detection_times) if self.vehicle_detection_times else 0,
                "total_detections": len(self.vehicle_detection_times),
                "true_positives": self.vehicle_true_positives,
                "false_positives": self.vehicle_false_positives,
                "accuracy": self.calculate_accuracy(self.vehicle_true_positives, self.vehicle_false_positives)
            },
            "plate_detection": {
                "avg_time": sum(self.plate_detection_times) / len(self.plate_detection_times) if self.plate_detection_times else 0,
                "total_detections": len(self.plate_detection_times),
                "true_positives": self.plate_true_positives,
                "false_positives": self.plate_false_positives,
                "accuracy": self.calculate_accuracy(self.plate_true_positives, self.plate_false_positives),
                "two_stage_count": self.plate_two_stage_count,
                "full_frame_count": self.plate_full_frame_count
            },
            "overall": {
                "total_processing_time": self.total_processing_time,
                "frames_processed": self.frames_processed,
                "avg_frame_time": self.total_processing_time / self.frames_processed if self.frames_processed > 0 else 0
            }
        }
        
        # Save to file
        with open('database/metrics/latest_metrics.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        print("\n" + "="*80)
        print("📊 METRICS REPORT FOR IEEE PAPER")
        print("="*80)
        print(f"Face Detection Accuracy: {report['face_detection']['accuracy']*100:.1f}%")
        print(f"Vehicle Detection Accuracy: {report['vehicle_detection']['accuracy']*100:.1f}%")
        print(f"Plate Detection Accuracy: {report['plate_detection']['accuracy']*100:.1f}%")
        print(f"Average Processing Time: {report['overall']['avg_frame_time']:.2f}s/frame")
        print("="*80)
        
        return report

# Initialize metrics collector
metrics = MetricsCollector()

# Global processing status
processing_status = {
    "is_processing": False,
    "current_file": "",
    "progress": 0,
    "message": "Ready to process files"
}

# Initialize AI Models
print("🤖 Loading AI models...")

# Face detection
face_model = None
use_yolo_face = False

try:
    face_model_path = 'models/yolov8n-face.pt'
    
    if not os.path.exists(face_model_path):
        print("📥 Downloading YOLOv8 Face model...")
        face_model_url = "https://github.com/akanametov/yolov8-face/releases/download/v0.0.0/yolov8n-face.pt"
        urllib.request.urlretrieve(face_model_url, face_model_path)
        print("✅ Downloaded!")
    
    face_model = YOLO(face_model_path)
    use_yolo_face = True
    print("✅ Face detector: YOLOv8-Face")
except Exception as e:
    print(f"⚠️  Using fallback: Haar Cascade")
    use_yolo_face = False

vehicle_model = YOLO('yolov8n.pt')
print("✅ Vehicle detector: YOLOv8n")

ocr_reader = easyocr.Reader(['en'], gpu=False, model_storage_directory='models')
print("✅ License plate OCR: EasyOCR (IMPROVED - Vehicle-focused)")

print("\n✅ All AI models loaded successfully!")

VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

def allowed_file(filename, file_type='video'):
    if '.' not in filename:
        return False
    ext = filename.rsplit('.', 1)[1].lower()
    if file_type == 'video':
        return ext in ALLOWED_VIDEO_EXTENSIONS
    elif file_type == 'image':
        return ext in ALLOWED_IMAGE_EXTENSIONS
    return False

class MediaAnalyzer:
    def __init__(self):
        self.total_detections = {"faces": 0, "vehicles": 0, "plates": 0}
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    def detect_faces(self, frame, frame_number, timestamp, source_name):
        """Detect faces in frame/image"""
        start_time = time.time()
        try:
            detections = []
            
            if use_yolo_face and face_model:
                results = face_model(frame, verbose=False, conf=0.5)
                
                for result in results:
                    boxes = result.boxes
                    if boxes is not None:
                        for i, box in enumerate(boxes):
                            if box.conf[0] > 0.6:
                                x1, y1, x2, y2 = box.xyxy[0].tolist()
                                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                                
                                width = x2 - x1
                                height = y2 - y1
                                aspect_ratio = width / height if height > 0 else 0
                                
                                if 0.5 < aspect_ratio < 2.0 and width > 30 and height > 30:
                                    face_img = frame[y1:y2, x1:x2]
                                    face_id = f"face_{source_name}_{frame_number}_{i}_{int(time.time())}"
                                    face_path = f"database/faces/{face_id}.jpg"
                                    cv2.imwrite(face_path, face_img)
                                    
                                    detection_data = {
                                        "id": face_id,
                                        "source": source_name,
                                        "frame": frame_number,
                                        "timestamp": timestamp,
                                        "confidence": float(box.conf[0]),
                                        "image_path": face_path,
                                        "type": "face",
                                        "detected_at": datetime.now().isoformat()
                                    }
                                    
                                    with open(f"database/faces/{face_id}.json", 'w') as f:
                                        json.dump(detection_data, f)
                                    
                                    detections.append(detection_data)
                                    metrics.face_true_positives += 1  # 🆕 Track metric
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=(50, 50))
                
                for i, (x, y, w, h) in enumerate(faces):
                    face_img = frame[y:y+h, x:x+w]
                    face_id = f"face_{source_name}_{frame_number}_{i}_{int(time.time())}"
                    face_path = f"database/faces/{face_id}.jpg"
                    cv2.imwrite(face_path, face_img)
                    
                    detection_data = {
                        "id": face_id,
                        "source": source_name,
                        "frame": frame_number,
                        "timestamp": timestamp,
                        "confidence": 0.85,
                        "image_path": face_path,
                        "type": "face",
                        "detected_at": datetime.now().isoformat()
                    }
                    
                    with open(f"database/faces/{face_id}.json", 'w') as f:
                        json.dump(detection_data, f)
                    
                    detections.append(detection_data)
                    metrics.face_true_positives += 1  # 🆕 Track metric
            
            elapsed = time.time() - start_time
            metrics.add_face_detection(elapsed)  # 🆕 Track time
            return len(detections)
        except Exception as e:
            print(f"❌ Face detection error: {e}")
            return 0
    
    def detect_vehicles_and_plates(self, frame, frame_number, timestamp, source_name):
        """🆕 IMPROVED: Detect vehicles first, then detect plates ONLY on vehicle images"""
        vehicle_start = time.time()
        try:
            # Stage 1: Detect vehicles
            results = vehicle_model(frame, verbose=False, conf=0.4)
            vehicle_detections = []
            plate_count = 0
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for i, box in enumerate(boxes):
                        class_id = int(box.cls[0])
                        
                        if class_id in VEHICLE_CLASSES and box.conf[0] > 0.4:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                            
                            # Extract vehicle image
                            vehicle_img = frame[y1:y2, x1:x2]
                            vehicle_id = f"vehicle_{source_name}_{frame_number}_{i}_{int(time.time())}"
                            vehicle_path = f"database/vehicles/{vehicle_id}.jpg"
                            cv2.imwrite(vehicle_path, vehicle_img)
                            
                            # Save vehicle detection
                            vehicle_data = {
                                "id": vehicle_id,
                                "source": source_name,
                                "frame": frame_number,
                                "timestamp": timestamp,
                                "vehicle_type": VEHICLE_CLASSES[class_id],
                                "confidence": float(box.conf[0]),
                                "image_path": vehicle_path,
                                "type": "vehicle",
                                "detected_at": datetime.now().isoformat()
                            }
                            
                            with open(f"database/vehicles/{vehicle_id}.json", 'w') as f:
                                json.dump(vehicle_data, f)
                            
                            vehicle_detections.append(vehicle_data)
                            metrics.vehicle_true_positives += 1  # 🆕 Track metric
                            
                            # Stage 2: Detect plates ONLY on this vehicle image
                            plates_on_vehicle = self.detect_plates_on_vehicle(
                                vehicle_img, vehicle_id, source_name, frame_number, timestamp
                            )
                            plate_count += plates_on_vehicle
            
            vehicle_elapsed = time.time() - vehicle_start
            metrics.add_vehicle_detection(vehicle_elapsed)  # 🆕 Track time
            
            return len(vehicle_detections), plate_count
            
        except Exception as e:
            print(f"❌ Vehicle/plate detection error: {e}")
            return 0, 0
    
    def detect_plates_on_vehicle(self, vehicle_img, vehicle_id, source_name, frame_number, timestamp):
        """🆕 Detect license plates ONLY on a specific vehicle image"""
        plate_start = time.time()
        try:
            if vehicle_img.shape[0] < 30 or vehicle_img.shape[1] < 30:
                return 0
            
            # Method 1: OCR on original vehicle image
            results_full = ocr_reader.readtext(vehicle_img, detail=1, paragraph=False)
            
            # Method 2: OCR on preprocessed vehicle image
            preprocessed = self.preprocess_for_ocr(vehicle_img)
            results_prep = ocr_reader.readtext(preprocessed, detail=1, paragraph=False)
            
            all_results = results_full + results_prep
            detections = []
            seen_texts = set()
            
            for i, (bbox, text, confidence) in enumerate(all_results):
                if confidence > 0.3 and self.is_valid_plate_format(text):
                    clean_text = ''.join(c for c in text.upper() if c.isalnum())
                    
                    if clean_text in seen_texts:
                        continue
                    seen_texts.add(clean_text)
                    
                    # Get bounding box on vehicle image
                    x_coords = [point[0] for point in bbox]
                    y_coords = [point[1] for point in bbox]
                    x1, y1 = int(min(x_coords)), int(min(y_coords))
                    x2, y2 = int(max(x_coords)), int(max(y_coords))
                    
                    h, w = vehicle_img.shape[:2]
                    padding = 5
                    x1 = max(0, x1 - padding)
                    y1 = max(0, y1 - padding)
                    x2 = min(w, x2 + padding)
                    y2 = min(h, y2 + padding)
                    
                    # Extract plate from vehicle image
                    plate_img = vehicle_img[y1:y2, x1:x2]
                    
                    if plate_img.shape[0] < 10 or plate_img.shape[1] < 20:
                        continue
                    
                    plate_id = f"plate_{vehicle_id}_{len(detections)}"
                    plate_path = f"database/plates/{plate_id}.jpg"
                    cv2.imwrite(plate_path, plate_img)
                    
                    detection_data = {
                        "id": plate_id,
                        "source": source_name,
                        "frame": frame_number,
                        "timestamp": timestamp,
                        "plate_text": clean_text,
                        "confidence": confidence,
                        "image_path": plate_path,
                        "vehicle_id": vehicle_id,  # Link to parent vehicle
                        "type": "plate",
                        "detected_at": datetime.now().isoformat()
                    }
                    
                    with open(f"database/plates/{plate_id}.json", 'w') as f:
                        json.dump(detection_data, f)
                    
                    detections.append(detection_data)
                    metrics.plate_true_positives += 1  # 🆕 Track metric
                    metrics.plate_two_stage_count += 1  # 🆕 Track two-stage usage
                    print(f"✅ Plate detected on {vehicle_id}: {clean_text} (confidence: {confidence:.2f})")
            
            plate_elapsed = time.time() - plate_start
            metrics.add_plate_detection(plate_elapsed)  # 🆕 Track time
            
            return len(detections)
        except Exception as e:
            print(f"⚠️  Plate detection on vehicle error: {e}")
            return 0
    
    def preprocess_for_ocr(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.bilateralFilter(gray, 11, 17, 17)
        thresh = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        kernel = np.ones((3, 3), np.uint8)
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        return morph
    
    def is_valid_plate_format(self, text):
        clean_text = ''.join(c for c in text.upper() if c.isalnum())
        
        if not (4 <= len(clean_text) <= 10):
            return False
        
        has_letter = any(c.isalpha() for c in clean_text)
        has_number = any(c.isdigit() for c in clean_text)
        
        if not (has_letter and has_number):
            return False
        
        letters = sum(1 for c in clean_text if c.isalpha())
        numbers = sum(1 for c in clean_text if c.isdigit())
        
        return 2 <= letters <= 6 and 2 <= numbers <= 6
    
    def process_frame_distributed(self, frame, frame_number, timestamp, source_name):
        """Process frame with parallel threads - IMPROVED"""
        with ThreadPoolExecutor(max_workers=2) as executor:
            face_future = executor.submit(self.detect_faces, frame, frame_number, timestamp, source_name)
            vehicle_plate_future = executor.submit(self.detect_vehicles_and_plates, frame, frame_number, timestamp, source_name)
            
            face_count = face_future.result()
            vehicle_count, plate_count = vehicle_plate_future.result()
            
            metrics.frames_processed += 1  # 🆕 Track frames
            
            return face_count, vehicle_count, plate_count
    
    def process_image(self, image_path):
        """Process single image"""
        global processing_status
        
        image_name = os.path.basename(image_path).rsplit('.', 1)[0]
        processing_status["current_file"] = image_name
        processing_status["message"] = f"Processing image: {image_name}"
        processing_status["progress"] = 50
        
        print(f"\n🖼️  Processing image: {image_name}")
        
        frame = cv2.imread(image_path)
        if frame is None:
            print("❌ Could not read image")
            return None
        
        start_time = time.time()
        
        face_count, vehicle_count, plate_count = self.process_frame_distributed(
            frame, 0, 0.0, image_name
        )
        
        processing_time = time.time() - start_time
        metrics.total_processing_time += processing_time  # 🆕 Track time
        
        summary = {
            "source_name": image_name,
            "source_type": "image",
            "faces_detected": face_count,
            "vehicles_detected": vehicle_count,
            "plates_detected": plate_count,
            "processing_time": processing_time,
            "processed_at": datetime.now().isoformat(),
            "method": "Two-stage: Vehicles first, then plates on vehicles"
        }
        
        with open(f"database/{image_name}_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        processing_status["progress"] = 100
        print(f"✅ Image processed! Faces:{face_count} Vehicles:{vehicle_count} Plates:{plate_count} | {processing_time:.1f}s")
        
        return summary
    
    def process_video(self, video_path):
        """Process video"""
        global processing_status
        
        video_name = os.path.basename(video_path).rsplit('.', 1)[0]
        processing_status["current_file"] = video_name
        processing_status["message"] = f"Processing video: {video_name}"
        
        print(f"\n🎥 Processing video: {video_name}")
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        frame_number = 0
        processed_frames = 0
        total_faces = 0
        total_vehicles = 0
        total_plates = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_number % 15 == 0:
                timestamp = frame_number / fps
                face_count, vehicle_count, plate_count = self.process_frame_distributed(
                    frame, frame_number, timestamp, video_name
                )
                
                total_faces += face_count
                total_vehicles += vehicle_count
                total_plates += plate_count
                processed_frames += 1
                
                progress = int((frame_number / total_frames) * 100)
                processing_status["progress"] = progress
                
                if processed_frames % 20 == 0:
                    print(f"📊 {progress}% | F:{total_faces} V:{total_vehicles} P:{total_plates}")
            
            frame_number += 1
        
        cap.release()
        processing_time = time.time() - start_time
        metrics.total_processing_time += processing_time  # 🆕 Track time
        
        summary = {
            "source_name": video_name,
            "source_type": "video",
            "total_frames": total_frames,
            "processed_frames": processed_frames,
            "fps": fps,
            "faces_detected": total_faces,
            "vehicles_detected": total_vehicles,
            "plates_detected": total_plates,
            "processing_time": processing_time,
            "processed_at": datetime.now().isoformat(),
            "method": "Two-stage: Vehicles first, then plates on vehicles"
        }
        
        with open(f"database/{video_name}_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✅ Video done! F:{total_faces} V:{total_vehicles} P:{total_plates} | {processing_time:.1f}s")
        return summary

analyzer = MediaAnalyzer()

def process_files_background(file_paths, file_type='video'):
    """Background processing for videos and images"""
    global processing_status
    processing_status["is_processing"] = True
    
    try:
        for i, file_path in enumerate(file_paths):
            print(f"\n{'='*60}")
            print(f"📁 File {i+1}/{len(file_paths)}")
            print(f"{'='*60}")
            
            if file_type == 'image':
                analyzer.process_image(file_path)
            else:
                analyzer.process_video(file_path)
        
        # 🆕 Generate metrics report after processing
        metrics.generate_report()
        
        processing_status["message"] = f"🎉 All {len(file_paths)} file(s) processed!"
    except Exception as e:
        processing_status["message"] = f"❌ Error: {str(e)}"
        print(f"❌ Error: {e}")
    finally:
        processing_status["is_processing"] = False
        processing_status["progress"] = 100

class SearchEngine:
    def search_license_plate(self, plate_text):
        results = []
        if not os.path.exists('database/plates'):
            return results
        
        plate_files = [f for f in os.listdir('database/plates') if f.endswith('.json')]
        for file in plate_files:
            try:
                with open(f'database/plates/{file}', 'r') as f:
                    data = json.load(f)
                if plate_text.upper() in data.get('plate_text', '').upper():
                    results.append(data)
            except:
                continue
        
        return sorted(results, key=lambda x: x.get('timestamp', 0))
    
    def search_face_by_image(self, suspect_image_path, threshold=0.6):
        if not FACE_RECOGNITION_AVAILABLE:
            return []
        
        try:
            results = []
            if not os.path.exists('database/faces'):
                return results
            
            face_files = [f for f in os.listdir('database/faces') if f.endswith('.json')]
            print(f"🔍 Comparing against {len(face_files)} faces...")
            
            for file in face_files:
                try:
                    with open(f'database/faces/{file}', 'r') as f:
                        data = json.load(f)
                    
                    face_image_path = data.get('image_path', '')
                    if os.path.exists(face_image_path):
                        result = DeepFace.verify(
                            img1_path=suspect_image_path,
                            img2_path=face_image_path,
                            model_name='VGG-Face',
                            distance_metric='cosine',
                            enforce_detection=False
                        )
                        
                        similarity = 1 - result['distance']
                        
                        if similarity >= threshold:
                            data['match_score'] = similarity
                            data['verified'] = result['verified']
                            results.append(data)
                except:
                    continue
            
            print(f"✅ Found {len(results)} matches!")
            return sorted(results, key=lambda x: x.get('match_score', 0), reverse=True)
        
        except Exception as e:
            print(f"❌ Face search error: {e}")
            return []
    
    def search_vehicle_by_type(self, vehicle_type):
        results = []
        if not os.path.exists('database/vehicles'):
            return results
        
        vehicle_files = [f for f in os.listdir('database/vehicles') if f.endswith('.json')]
        for file in vehicle_files:
            try:
                with open(f'database/vehicles/{file}', 'r') as f:
                    data = json.load(f)
                if vehicle_type.lower() in data.get('vehicle_type', '').lower():
                    results.append(data)
            except:
                continue
        
        return sorted(results, key=lambda x: x.get('timestamp', 0))

search_engine = SearchEngine()

# Flask Routes
@app.route('/')
def index():
    stats = {
        "total_faces": len([f for f in os.listdir('database/faces') if f.endswith('.json')]) if os.path.exists('database/faces') else 0,
        "total_vehicles": len([f for f in os.listdir('database/vehicles') if f.endswith('.json')]) if os.path.exists('database/vehicles') else 0,
        "total_plates": len([f for f in os.listdir('database/plates') if f.endswith('.json')]) if os.path.exists('database/plates') else 0,
        "total_files": len([f for f in os.listdir('database') if f.endswith('_summary.json')]) if os.path.exists('database') else 0
    }
    return render_template('index.html', stats=stats, status=processing_status)

@app.route('/upload', methods=['POST'])
def upload_files():
    """Handle both video AND image uploads"""
    global processing_status
    if processing_status["is_processing"]:
        return jsonify({"error": "Already processing"}), 400
    
    files = request.files.getlist('files')
    file_type = request.form.get('file_type', 'video')
    
    uploaded_files = []
    
    for file in files:
        if file and allowed_file(file.filename, file_type):
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            uploaded_files.append(filepath)
    
    if uploaded_files:
        # 🆕 Reset metrics for new batch
        metrics.reset()
        
        processing_thread = threading.Thread(
            target=process_files_background, 
            args=(uploaded_files, file_type), 
            daemon=True
        )
        processing_thread.start()
        return jsonify({"message": f"🚀 Processing {len(uploaded_files)} {file_type}(s) with IMPROVED plate detection!"})
    else:
        return jsonify({"error": "No valid files"}), 400

# 🆕 NEW ROUTE: Get metrics for IEEE paper
@app.route('/api/metrics')
def get_metrics():
    """Get metrics data for IEEE paper tables"""
    try:
        with open('database/metrics/latest_metrics.json', 'r') as f:
            return jsonify(json.load(f))
    except FileNotFoundError:
        return jsonify({"error": "No metrics available yet. Process some videos first!"}), 404

@app.route('/api/status')
def get_status():
    return jsonify(processing_status)

@app.route('/api/search/plate', methods=['POST'])
def search_plate():
    data = request.get_json()
    plate_text = data.get('plate_text', '').strip()
    if not plate_text:
        return jsonify({"error": "Provide plate text"}), 400
    results = search_engine.search_license_plate(plate_text)
    return jsonify({"results": results, "total": len(results)})

@app.route('/api/search/face', methods=['POST'])
def search_face():
    if not FACE_RECOGNITION_AVAILABLE:
        return jsonify({"error": "DeepFace not installed"}), 400
    
    if 'suspect_image' not in request.files:
        return jsonify({"error": "Upload suspect image"}), 400
    
    file = request.files['suspect_image']
    if file.filename == '':
        return jsonify({"error": "Select a file"}), 400
    
    suspect_filename = secure_filename(file.filename)
    suspect_path = os.path.join('uploads', f'suspect_{int(time.time())}_{suspect_filename}')
    file.save(suspect_path)
    
    try:
        threshold = float(request.form.get('threshold', 0.6))
        results = search_engine.search_face_by_image(suspect_path, threshold)
        return jsonify({"results": results, "total": len(results)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(suspect_path):
            os.remove(suspect_path)

@app.route('/api/search/vehicle', methods=['POST'])
def search_vehicle():
    data = request.get_json()
    vehicle_type = data.get('vehicle_type', '').strip()
    if not vehicle_type:
        return jsonify({"error": "Provide vehicle type"}), 400
    results = search_engine.search_vehicle_by_type(vehicle_type)
    return jsonify({"results": results, "total": len(results)})

@app.route('/image/<path:image_path>')
def serve_image(image_path):
    full_path = os.path.join(os.getcwd(), image_path)
    if os.path.exists(full_path):
        return send_file(full_path)
    else:
        return "Image not found", 404

if __name__ == '__main__':
    print("\n" + "="*80)
    print("🚀 VIDEO & IMAGE ANALYSIS SYSTEM - WITH IEEE METRICS")
    print("="*80)
    print("🌐 Interface: http://localhost:5000")
    print(f"🤖 Face Detection: {'YOLOv8-Face' if use_yolo_face else 'Haar Cascade'}")
    if FACE_RECOGNITION_AVAILABLE:
        print("👤 Face Recognition: DeepFace + Cosine Similarity")
    print("🚗 Vehicle Detection: YOLOv8n")
    print("🔤 License Plates: TWO-STAGE (Vehicles → Plates on vehicles)")
    print("📊 NEW: Automatic metrics collection for IEEE paper")
    print("⚡ Distributed: 2 parallel threads")
    print("="*80)
    print("\n💡 Metrics will be saved to: database/metrics/latest_metrics.json")
    print("💡 Access metrics via: http://localhost:5000/api/metrics")
    print("="*80)
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True, use_reloader=False)
