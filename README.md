# 🎥 Simple Video Analysis System

**One Python file + One HTML page = Complete video analysis solution!**

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the system
python main.py

# 3. Open browser
http://localhost:5000
```

## ✨ What You Get

### 🤖 **AI Detection Models**
- **Faces**: MediaPipe BlazeFace (70+ FPS)
- **Vehicles**: YOLOv8 Nano (cars, trucks, motorcycles, buses)  
- **License Plates**: EasyOCR text recognition

### ⚡ **Distributed Computing**
- ThreadPoolExecutor with 3 parallel workers
- 2-3x performance improvement
- Face, vehicle, and plate detection run simultaneously

### 🔍 **Search Features**
- Find license plates by text (partial matching)
- Face recognition using suspect photos
- Vehicle search by type
- Results show video name + exact timestamp

### 🌐 **Single Page Interface**
- Upload videos (drag & drop)
- Real-time processing status
- Live statistics dashboard
- Search all detection types
- Visual results with images

## 📁 File Structure

```
video-analysis-simple/
├── main.py              # ← EVERYTHING IS HERE
├── templates/
│   └── index.html       # ← SINGLE WEBPAGE  
├── requirements.txt
├── uploads/             # Video files
└── database/            # Detection results
    ├── faces/           # Face images + metadata
    ├── vehicles/        # Vehicle images + metadata
    └── plates/          # License plate images + metadata
```

## 🎯 How to Use

1. **Upload Videos**: Click upload area, select videos
2. **Processing**: Watch real-time progress with distributed computing
3. **Search**: 
   - License plate: Enter "ABC123" 
   - Face: Upload suspect photo
   - Vehicle: Select type (car/truck/etc)
4. **Results**: See matches with video name, timestamp, images

## 🔧 Key Features

- **Simple**: Just 2 files (main.py + index.html)
- **Fast**: Distributed computing for parallel processing
- **Smart**: AI-powered detection and recognition
- **Practical**: Built for real surveillance needs
- **Lightweight**: No Docker, Redis, or complex setup

## 🎉 Perfect For

- 🕵️ Missing person searches
- 🚗 Vehicle tracking investigations  
- 🏢 Security surveillance analysis
- 👮 Law enforcement evidence collection
- 🎓 Educational AI projects

**Just run `python main.py` and start analyzing your videos!** 🚀
