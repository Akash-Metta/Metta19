from flask import Flask, render_template, request, jsonify, send_file, flash, redirect, url_for
import os
import json
from werkzeug.utils import secure_filename
from datetime import datetime
import threading

from utils.video_processor import VideoProcessor
from utils.search_engine import SearchEngine

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change this in production

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'}

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize processors
video_processor = VideoProcessor()
search_engine = SearchEngine()

# Global variable to track processing status
processing_status = {
    "is_processing": False,
    "current_video": "",
    "progress": 0,
    "message": "Ready"
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Main dashboard"""
    stats = search_engine.get_statistics()
    videos = search_engine.get_all_videos()
    return render_template('index.html', stats=stats, videos=videos, status=processing_status)

@app.route('/upload', methods=['GET', 'POST'])
def upload_videos():
    """Upload and process videos"""
    if request.method == 'POST':
        if processing_status["is_processing"]:
            flash("Another video is currently being processed. Please wait.", "warning")
            return redirect(url_for('upload_videos'))

        # Check if files were uploaded
        if 'videos' not in request.files:
            flash('No files selected', 'error')
            return redirect(request.url)

        files = request.files.getlist('videos')
        uploaded_files = []

        # Save uploaded files
        for file in files:
            if file.filename == '':
                continue

            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(UPLOAD_FOLDER, filename)
                file.save(filepath)
                uploaded_files.append(filepath)
            else:
                flash(f'File {file.filename} is not allowed. Please upload video files only.', 'error')

        if uploaded_files:
            # Start processing in background thread
            processing_thread = threading.Thread(
                target=process_videos_background, 
                args=(uploaded_files,)
            )
            processing_thread.daemon = True
            processing_thread.start()

            flash(f'Started processing {len(uploaded_files)} video(s). Check status on the main page.', 'success')
            return redirect(url_for('index'))
        else:
            flash('No valid video files were uploaded.', 'error')

    return render_template('upload.html')

def process_videos_background(video_paths):
    """Process videos in background thread"""
    global processing_status

    processing_status["is_processing"] = True
    processing_status["progress"] = 0
    processing_status["message"] = "Starting video processing..."

    try:
        total_videos = len(video_paths)

        for i, video_path in enumerate(video_paths):
            video_name = os.path.basename(video_path)
            processing_status["current_video"] = video_name
            processing_status["message"] = f"Processing {video_name}..."

            # Process single video
            video_processor.process_single_video(video_path)

            # Update progress
            processing_status["progress"] = int(((i + 1) / total_videos) * 100)

        processing_status["message"] = "All videos processed successfully!"

    except Exception as e:
        processing_status["message"] = f"Processing error: {str(e)}"

    finally:
        processing_status["is_processing"] = False
        processing_status["current_video"] = ""

@app.route('/search')
def search_page():
    """Search interface"""
    return render_template('search.html')

@app.route('/api/search/license_plate', methods=['POST'])
def api_search_license_plate():
    """API endpoint for license plate search"""
    data = request.get_json()
    plate_text = data.get('plate_text', '').strip()

    if not plate_text:
        return jsonify({"error": "Please provide plate text"}), 400

    results = search_engine.search_license_plate(plate_text)
    return jsonify({"results": results, "total": len(results)})

@app.route('/api/search/face', methods=['POST'])
def api_search_face():
    """API endpoint for face search"""
    if 'suspect_image' not in request.files:
        return jsonify({"error": "Please upload a suspect image"}), 400

    file = request.files['suspect_image']
    if file.filename == '':
        return jsonify({"error": "Please select a file"}), 400

    # Save uploaded suspect image temporarily
    suspect_filename = secure_filename(file.filename)
    suspect_path = os.path.join('uploads', f'suspect_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{suspect_filename}')
    file.save(suspect_path)

    try:
        threshold = float(request.form.get('threshold', 0.6))
        results = search_engine.search_face_by_image(suspect_path, threshold)
        return jsonify({"results": results, "total": len(results)})
    except Exception as e:
        return jsonify({"error": f"Face search failed: {str(e)}"}), 500
    finally:
        # Clean up temporary file
        if os.path.exists(suspect_path):
            os.remove(suspect_path)

@app.route('/api/search/vehicle', methods=['POST'])
def api_search_vehicle():
    """API endpoint for vehicle search"""
    data = request.get_json()
    vehicle_type = data.get('vehicle_type', '').strip()

    if not vehicle_type:
        return jsonify({"error": "Please provide vehicle type"}), 400

    results = search_engine.search_vehicle_by_type(vehicle_type)
    return jsonify({"results": results, "total": len(results)})

@app.route('/api/search/video/<video_name>')
def api_search_by_video(video_name):
    """API endpoint for video-specific search"""
    results = search_engine.search_by_video_name(video_name)
    total = sum(len(results[key]) for key in results)
    return jsonify({"results": results, "total": total})

@app.route('/api/status')
def api_status():
    """Get current processing status"""
    return jsonify(processing_status)

@app.route('/api/statistics')
def api_statistics():
    """Get database statistics"""
    stats = search_engine.get_statistics()
    return jsonify(stats)

@app.route('/results')
def results_page():
    """View all results"""
    videos = search_engine.get_all_videos()
    stats = search_engine.get_statistics()
    return render_template('results.html', videos=videos, stats=stats)

@app.route('/api/results/<video_name>')
def api_get_video_results(video_name):
    """Get detailed results for a specific video"""
    results = search_engine.search_by_video_name(video_name)
    return jsonify(results)

@app.route('/image/<path:image_path>')
def serve_image(image_path):
    """Serve detection images"""
    full_path = os.path.join(os.getcwd(), image_path)
    if os.path.exists(full_path):
        return send_file(full_path)
    else:
        return "Image not found", 404

if __name__ == '__main__':
    print("🚀 Starting Video Analysis Web Interface...")
    print("📝 Access the interface at: http://localhost:5000")
    print("💡 Features available:")
    print("   - Upload and process videos")
    print("   - Search for license plates")
    print("   - Search for faces (using suspect photos)")
    print("   - Search for vehicles by type")
    print("   - View processing results")
    print("   - Real-time processing status")

    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
