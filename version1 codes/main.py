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

# AI Libraries
from ultralytics import YOLO
import easyocr

# Try importing face_recognition (optional)
try:
    import face_recognition
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False
    print("⚠️  face_recognition not available - face search will be disabled")

# Flask App
app = Flask(__name__)
app.secret_key = 'video-analysis-secret-key'

# Configuration
UPLOAD_FOLDER = 'uploads'
DATABASE_FOLDER = 'database'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}

# Create directories
for folder in [UPLOAD_FOLDER, DATABASE_FOLDER, 'database/faces', 'database/vehicles', 'database/plates']:
    os.makedirs(folder, exist_ok=True)

# Global processing status
processing_status = {
    "is_processing": False,
    "current_video": "",
    "progress": 0,
    "message": "Ready to process videos"
}

# Initialize AI Models
print("🤖 Loading AI models...")

# Use Haar Cascade for face detection (built into OpenCV, works everywhere!)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
print("✅ Face detector loaded (Haar Cascade)")

vehicle_model = YOLO('yolov8n.pt')  # Will auto-download
print("✅ Vehicle detector loaded (YOLOv8n)")

ocr_reader = easyocr.Reader(['en'], gpu=False)
print("✅ License plate OCR loaded (EasyOCR)")

print("✅ All AI models loaded successfully!")

# Vehicle classes from COCO dataset
VEHICLE_CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

class VideoAnalyzer:
    def __init__(self):
        self.total_detections = {"faces": 0, "vehicles": 0, "plates": 0}

    def detect_faces(self, frame, frame_number, timestamp, video_name):
        """Detect faces using OpenCV Haar Cascade (Windows compatible!)"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

            detections = []
            for i, (x, y, w, h) in enumerate(faces):
                # Extract and save face
                face_img = frame[y:y+h, x:x+w]
                face_id = f"face_{video_name}_{frame_number}_{i}"
                face_path = f"database/faces/{face_id}.jpg"
                cv2.imwrite(face_path, face_img)

                detection_data = {
                    "id": face_id,
                    "video": video_name,
                    "frame": frame_number,
                    "timestamp": timestamp,
                    "confidence": 0.95,  # Haar cascade doesn't provide confidence
                    "image_path": face_path,
                    "type": "face"
                }

                # Save metadata
                with open(f"database/faces/{face_id}.json", 'w') as f:
                    json.dump(detection_data, f)

                detections.append(detection_data)

            return len(detections)
        except Exception as e:
            print(f"❌ Face detection error: {e}")
            return 0

    def detect_vehicles(self, frame, frame_number, timestamp, video_name):
        """Detect vehicles using YOLO"""
        try:
            results = vehicle_model(frame, verbose=False)
            detections = []

            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for i, box in enumerate(boxes):
                        class_id = int(box.cls[0])

                        if class_id in VEHICLE_CLASSES and box.conf[0] > 0.5:
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                            # Extract and save vehicle
                            vehicle_img = frame[y1:y2, x1:x2]
                            vehicle_id = f"vehicle_{video_name}_{frame_number}_{i}"
                            vehicle_path = f"database/vehicles/{vehicle_id}.jpg"
                            cv2.imwrite(vehicle_path, vehicle_img)

                            detection_data = {
                                "id": vehicle_id,
                                "video": video_name,
                                "frame": frame_number,
                                "timestamp": timestamp,
                                "vehicle_type": VEHICLE_CLASSES[class_id],
                                "confidence": float(box.conf[0]),
                                "image_path": vehicle_path,
                                "type": "vehicle"
                            }

                            # Save metadata
                            with open(f"database/vehicles/{vehicle_id}.json", 'w') as f:
                                json.dump(detection_data, f)

                            detections.append(detection_data)

            return len(detections)
        except Exception as e:
            print(f"❌ Vehicle detection error: {e}")
            return 0

    def detect_license_plates(self, frame, frame_number, timestamp, video_name):
        """Detect license plates using EasyOCR"""
        try:
            results = ocr_reader.readtext(frame)
            detections = []

            for i, (bbox, text, confidence) in enumerate(results):
                if confidence > 0.6 and self.is_license_plate(text):
                    # Get bounding box
                    x_coords = [point[0] for point in bbox]
                    y_coords = [point[1] for point in bbox]
                    x1, y1 = int(min(x_coords)), int(min(y_coords))
                    x2, y2 = int(max(x_coords)), int(max(y_coords))

                    # Extract and save plate
                    plate_img = frame[y1:y2, x1:x2]
                    plate_id = f"plate_{video_name}_{frame_number}_{i}"
                    plate_path = f"database/plates/{plate_id}.jpg"
                    cv2.imwrite(plate_path, plate_img)

                    detection_data = {
                        "id": plate_id,
                        "video": video_name,
                        "frame": frame_number,
                        "timestamp": timestamp,
                        "plate_text": text.upper().replace(' ', ''),
                        "confidence": confidence,
                        "image_path": plate_path,
                        "type": "plate"
                    }

                    # Save metadata
                    with open(f"database/plates/{plate_id}.json", 'w') as f:
                        json.dump(detection_data, f)

                    detections.append(detection_data)

            return len(detections)
        except Exception as e:
            print(f"❌ License plate detection error: {e}")
            return 0

    def is_license_plate(self, text):
        """Simple heuristic to identify license plates"""
        clean_text = ''.join(c for c in text.upper() if c.isalnum())
        if 4 <= len(clean_text) <= 10:
            has_letter = any(c.isalpha() for c in clean_text)
            has_number = any(c.isdigit() for c in clean_text)
            return has_letter and has_number
        return False

    def process_frame_distributed(self, frame, frame_number, timestamp, video_name):
        """🚀 DISTRIBUTED COMPUTING: Process frame using 3 parallel threads"""

        # Use ThreadPoolExecutor for distributed computing
        with ThreadPoolExecutor(max_workers=3) as executor:
            # Submit all detection tasks in parallel (DISTRIBUTED COMPUTING)
            face_future = executor.submit(self.detect_faces, frame, frame_number, timestamp, video_name)
            vehicle_future = executor.submit(self.detect_vehicles, frame, frame_number, timestamp, video_name)
            plate_future = executor.submit(self.detect_license_plates, frame, frame_number, timestamp, video_name)

            # Get results from all threads
            face_count = face_future.result()
            vehicle_count = vehicle_future.result()
            plate_count = plate_future.result()

            # Update totals thread-safely
            self.total_detections["faces"] += face_count
            self.total_detections["vehicles"] += vehicle_count
            self.total_detections["plates"] += plate_count

            return face_count + vehicle_count + plate_count

    def process_video(self, video_path):
        """Process entire video with distributed computing"""
        global processing_status

        video_name = os.path.basename(video_path).split('.')[0]
        processing_status["current_video"] = video_name
        processing_status["message"] = f"Processing {video_name} with distributed computing..."

        print(f"\n🎥 Processing video: {video_name}")
        print("🚀 Using distributed computing (3 parallel threads)!")

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_number = 0
        processed_frames = 0

        # Reset detection counts for this video
        self.total_detections = {"faces": 0, "vehicles": 0, "plates": 0}

        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process every 30th frame for speed
            if frame_number % 30 == 0:
                timestamp = frame_number / fps

                # 🚀 DISTRIBUTED PROCESSING OF THE FRAME
                detections = self.process_frame_distributed(frame, frame_number, timestamp, video_name)
                processed_frames += 1

                # Update progress
                progress = int((frame_number / total_frames) * 100)
                processing_status["progress"] = progress

                if processed_frames % 10 == 0:
                    print(f"📊 Progress: {progress}%")

            frame_number += 1

        cap.release()

        processing_time = time.time() - start_time

        # Save video summary
        summary = {
            "video_name": video_name,
            "total_frames": total_frames,
            "processed_frames": processed_frames,
            "fps": fps,
            "faces_detected": self.total_detections["faces"],
            "vehicles_detected": self.total_detections["vehicles"],
            "plates_detected": self.total_detections["plates"],
            "processing_time": processing_time,
            "processed_at": datetime.now().isoformat(),
            "distributed_computing": "ThreadPoolExecutor with 3 parallel workers"
        }

        with open(f"database/{video_name}_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\n✅ Video processed successfully!")
        print(f"📊 Results: {self.total_detections['faces']} faces, {self.total_detections['vehicles']} vehicles, {self.total_detections['plates']} plates")
        print(f"⏱️  Time: {processing_time:.2f} seconds")

        return summary

# Global video analyzer
analyzer = VideoAnalyzer()

def process_videos_background(video_paths):
    """Background processing function"""
    global processing_status

    processing_status["is_processing"] = True

    try:
        for i, video_path in enumerate(video_paths):
            print(f"\n{'='*60}")
            print(f"🎬 Video {i+1}/{len(video_paths)}: {os.path.basename(video_path)}")
            print(f"{'='*60}")

            analyzer.process_video(video_path)

        processing_status["message"] = f"🎉 All {len(video_paths)} video(s) processed!"

    except Exception as e:
        processing_status["message"] = f"❌ Error: {str(e)}"
        print(f"❌ Processing error: {e}")

    finally:
        processing_status["is_processing"] = False
        processing_status["progress"] = 100

class SearchEngine:
    def search_license_plate(self, plate_text):
        """🔍 Search for license plate"""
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
        """🔍 Search for face (requires face_recognition library)"""
        if not FACE_RECOGNITION_AVAILABLE:
            return []

        try:
            suspect_image = face_recognition.load_image_file(suspect_image_path)
            suspect_encodings = face_recognition.face_encodings(suspect_image)

            if not suspect_encodings:
                return []

            suspect_encoding = suspect_encodings[0]
            results = []

            if not os.path.exists('database/faces'):
                return results

            face_files = [f for f in os.listdir('database/faces') if f.endswith('.json')]

            for file in face_files:
                try:
                    with open(f'database/faces/{file}', 'r') as f:
                        data = json.load(f)

                    face_image_path = data.get('image_path', '')
                    if os.path.exists(face_image_path):
                        detected_face = face_recognition.load_image_file(face_image_path)
                        detected_encodings = face_recognition.face_encodings(detected_face)

                        if detected_encodings:
                            distance = face_recognition.face_distance([suspect_encoding], detected_encodings[0])[0]
                            similarity = 1 - distance

                            if similarity >= threshold:
                                data['match_score'] = similarity
                                results.append(data)
                except:
                    continue

            return sorted(results, key=lambda x: x.get('match_score', 0), reverse=True)

        except Exception as e:
            print(f"❌ Face search error: {e}")
            return []

    def search_vehicle_by_type(self, vehicle_type):
        """🔍 Search for vehicles by type"""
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

# Global search engine
search_engine = SearchEngine()

# Flask Routes
@app.route('/')
def index():
    """Single page with all features"""
    stats = {
        "total_faces": len([f for f in os.listdir('database/faces') if f.endswith('.json')]) if os.path.exists('database/faces') else 0,
        "total_vehicles": len([f for f in os.listdir('database/vehicles') if f.endswith('.json')]) if os.path.exists('database/vehicles') else 0,
        "total_plates": len([f for f in os.listdir('database/plates') if f.endswith('.json')]) if os.path.exists('database/plates') else 0,
        "total_videos": len([f for f in os.listdir('database') if f.endswith('_summary.json')]) if os.path.exists('database') else 0
    }

    return render_template('index.html', stats=stats, status=processing_status)

@app.route('/upload', methods=['POST'])
def upload_videos():
    """Handle video upload"""
    global processing_status

    if processing_status["is_processing"]:
        return jsonify({"error": "Already processing"}), 400

    files = request.files.getlist('videos')
    uploaded_files = []

    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            uploaded_files.append(filepath)

    if uploaded_files:
        processing_thread = threading.Thread(target=process_videos_background, args=(uploaded_files,), daemon=True)
        processing_thread.start()
        return jsonify({"message": f"🚀 Processing {len(uploaded_files)} video(s)!"})
    else:
        return jsonify({"error": "No valid files"}), 400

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
        return jsonify({"error": "Face recognition not available. Install dlib and face-recognition."}), 400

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
    print("🚀 SIMPLE VIDEO ANALYSIS SYSTEM")
    print("="*80)
    print("🌐 Web Interface: http://localhost:5000")
    print("🤖 Face Detection: OpenCV Haar Cascade")
    print("🚗 Vehicle Detection: YOLOv8 Nano")
    print("🔤 License Plate OCR: EasyOCR")
    print("⚡ Distributed Computing: ThreadPoolExecutor (3 parallel threads)")
    print("="*80)

    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
