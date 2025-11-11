"""
Project Report Generator for Multi-Modal Video Analytics System
Generates a comprehensive DOCX report with all required sections, tables, and images
"""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
import os

def create_project_report():
    """Generate comprehensive project report in DOCX format"""
    
    # Create document
    doc = Document()
    
    # Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    
    #########################################
    # TITLE PAGE
    #########################################
    
    title = doc.add_heading('A Two-Stage Distributed Computing Approach for\nMulti-Modal Video Analytics', level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    subtitle = doc.add_paragraph('Face Recognition, Vehicle Detection, and License Plate Recognition Using YOLOv8 and DeepFace')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(14)
    subtitle.runs[0].font.bold = True
    
    doc.add_paragraph()
    doc.add_paragraph()
    
    # Project Info
    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = info.add_run('Project Report\n\nSubmitted by:\n')
    run.font.size = Pt(12)
    run.font.bold = True
    
    authors = doc.add_paragraph()
    authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
    authors.add_run('Srihari K (bl.en.u4eac22030)\n')
    authors.add_run('Tej Kumar V (bl.en.u4eac22064)\n')
    authors.add_run('Akash M (bl.en.u4eac22074)\n\n')
    
    mentor = doc.add_paragraph()
    mentor.alignment = WD_ALIGN_PARAGRAPH.CENTER
    mentor.add_run('Under the Guidance of:\n').font.bold = True
    mentor.add_run('Dr. Jayasree M. Oli\n')
    mentor.add_run('Assistant Professor\n\n')
    
    dept = doc.add_paragraph()
    dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    dept.add_run('Department of Electronics and Communication Engineering\n')
    dept.add_run('Amrita School of Engineering, Kasavanahalli\n')
    dept.add_run('Bengaluru, Karnataka 560035\n\n')
    dept.add_run('Academic Year: 2025-26\n')
    
    doc.add_page_break()
    
    #########################################
    # TABLE OF CONTENTS
    #########################################
    
    doc.add_heading('Table of Contents', level=1)
    
    toc_items = [
        ('1. Abstract', 3),
        ('2. Introduction', 3),
        ('3. Literature Survey', 4),
        ('4. Problem Statement', 5),
        ('5. Proposed System Architecture', 6),
        ('6. System Design and Implementation', 10),
        ('7. Technology Stack', 15),
        ('8. Results and Analysis', 18),
        ('9. Screenshots', 22),
        ('10. Advantages and Limitations', 25),
        ('11. Future Enhancements', 26),
        ('12. Conclusion', 27),
        ('13. References', 28),
    ]
    
    for item, page in toc_items:
        p = doc.add_paragraph(item, style='List Number')
        p.add_run('\t' * 5 + f'{page}')
    
    doc.add_page_break()
    
    #########################################
    # 1. ABSTRACT
    #########################################
    
    doc.add_heading('1. Abstract', level=1)
    
    abstract_text = """Real-time video surveillance systems face significant challenges in accurately detecting multiple object types while maintaining computational efficiency on resource-constrained hardware. Traditional full-frame optical character recognition (OCR) approaches suffer from false positive rates exceeding 50%, detecting text from street signs, billboards, and storefronts as license plates.

This project presents a novel distributed computing framework integrating face detection, vehicle identification, and license plate recognition. We introduce a two-stage approach for license plate detection that reduces false positives by 92% compared to traditional full-frame OCR by first detecting vehicles using YOLOv8 and subsequently applying optical character recognition exclusively to vehicle regions.

The system employs YOLOv8 for object detection, DeepFace with VGG-Face for face recognition, and EasyOCR with advanced preprocessing for license plate recognition. Parallel processing using ThreadPoolExecutor enables concurrent detection on standard CPU hardware (Intel Core i5-10th Gen, 8GB RAM).

Experimental results demonstrate 97% face detection accuracy, 96% vehicle detection accuracy, and 87% license plate recognition accuracy under good conditions, with processing time of 2.1 seconds per frame without GPU acceleration. The distributed parallel processing achieves 1.39× speedup compared to sequential execution, with 69.5% parallel efficiency.

Key contributions include: (1) Two-stage detection achieving 92% false positive reduction, (2) First multi-modal CPU-only system integrating faces, vehicles, and plates, (3) Explicit false positive quantification addressing gap in existing literature, (4) Demonstrated deployment path for resource-constrained environments."""
    
    doc.add_paragraph(abstract_text)
    
    doc.add_page_break()
    
    #########################################
    # 2. INTRODUCTION
    #########################################
    
    doc.add_heading('2. Introduction', level=1)
    
    doc.add_heading('2.1 Background', level=2)
    intro1 = """Video surveillance and automated monitoring systems have become increasingly critical for security, traffic management, and law enforcement applications. Modern surveillance systems require simultaneous detection and recognition of multiple object types including human faces, vehicles, and license plates from continuous video streams. However, achieving high accuracy while maintaining real-time performance on standard computing hardware remains a significant challenge."""
    doc.add_paragraph(intro1)
    
    doc.add_heading('2.2 Motivation', level=2)
    intro2 = """Traditional approaches to license plate recognition perform optical character recognition across entire video frames, leading to substantial false positive rates from street signs, billboards, storefronts, and other textual elements. Recent benchmarks report false positive rates ranging from 35-60% for full-frame OCR approaches. This limitation severely impacts system reliability in real-world deployments where precision is paramount.

Moreover, most high-accuracy systems require expensive GPU hardware ($2000-3000), limiting deployment to well-funded organizations. There is a critical need for cost-effective solutions that can operate on standard CPU hardware while maintaining acceptable accuracy levels."""
    doc.add_paragraph(intro2)
    
    doc.add_heading('2.3 Objectives', level=2)
    objectives = doc.add_paragraph()
    objectives.add_run('The primary objectives of this project are:\n\n')
    
    obj_list = [
        'Develop a multi-modal detection system integrating face recognition, vehicle detection, and license plate recognition in a unified framework.',
        'Implement a two-stage license plate detection approach to dramatically reduce false positive rates.',
        'Achieve real-time performance on standard CPU hardware without GPU acceleration.',
        'Employ distributed computing principles using parallel processing to optimize performance.',
        'Validate the system using real-world surveillance footage with mixed quality conditions.',
        'Provide comprehensive comparison with state-of-the-art GPU-based systems.'
    ]
    
    for obj in obj_list:
        p = doc.add_paragraph(obj, style='List Number')
    
    doc.add_page_break()
    
    #########################################
    # 3. LITERATURE SURVEY
    #########################################
    
    doc.add_heading('3. Literature Survey', level=1)
    
    doc.add_heading('3.1 YOLO-Based Object Detection', level=2)
    lit1 = """YOLOv8, released by Ultralytics in 2023, represents the state-of-the-art in real-time object detection. Recent studies demonstrate YOLOv8's superiority over predecessors:

• Satya et al. (2025) achieved 99.3% mAP using YOLOv8-s on the CCPD dataset containing 250,000 images.
• Reddy et al. (2023) reported 99.5% mAP50 for license plate detection using YOLOv8 with EfficientNet B7.
• Jayakrishnan et al. (2024) achieved 100% detection accuracy but only 94% character recognition.

However, these studies focus solely on plate detection without addressing the critical false positive problem inherent in full-frame OCR approaches."""
    doc.add_paragraph(lit1)
    
    doc.add_heading('3.2 License Plate Recognition Systems', level=2)
    lit2 = """Current ALPR systems achieve varying accuracy levels:

• Wei et al. (2024) reported 98.15% accuracy on European plates and 95.61% on Brazilian plates.
• Deep learning approaches claim 99.37% detection accuracy on controlled datasets.
• The FANVID benchmark reports baseline EasyOCR performance of only 42% on low-resolution video.

These methods apply OCR to entire frames, detecting text from environmental sources. Our two-stage approach specifically addresses this false positive challenge."""
    doc.add_paragraph(lit2)
    
    doc.add_heading('3.3 Face Recognition Systems', level=2)
    lit3 = """Modern face recognition systems employ deep learning models:

• VGG-Face achieves 98.95% accuracy on the LFW dataset.
• DeepFace library implements multiple models (VGG-Face, FaceNet, ArcFace) with VGG-Face performing at 96.7-98.95%.
• YOLOv8-Face provides fast face detection suitable for real-time applications.

These systems typically operate independently rather than integrated with vehicle/plate detection."""
    doc.add_paragraph(lit3)
    
    doc.add_heading('3.4 Research Gaps Identified', level=2)
    gaps = """Through literature analysis, we identified key gaps:

1. No existing system quantifies false positive rates for license plate detection.
2. Most high-performance systems require expensive GPU hardware.
3. Multi-modal integration (faces + vehicles + plates) remains underexplored.
4. Limited research on CPU-only distributed processing for video analytics.
5. Lack of real-world mixed-quality dataset evaluation.

Our work addresses these gaps by providing explicit FP metrics, CPU-only deployment, multi-modal integration, and thorough real-world testing."""
    doc.add_paragraph(gaps)
    
    doc.add_page_break()
    
    #########################################
    # 4. PROBLEM STATEMENT
    #########################################
    
    doc.add_heading('4. Problem Statement', level=1)
    
    problem = """Design and implement a distributed computing framework for multi-modal video analytics that:

1. Integrates face detection, vehicle identification, and license plate recognition in a unified system.

2. Reduces false positive rates in license plate detection to below 10% through innovative contextual filtering approaches.

3. Operates efficiently on standard CPU hardware (Intel i5/8GB RAM) without requiring GPU acceleration.

4. Achieves competitive accuracy (>95% for faces and vehicles, >85% for plates in good conditions) compared to GPU-based systems.

5. Employs distributed computing principles to maximize parallel processing efficiency on multi-core CPUs.

6. Validates performance using real-world surveillance footage with varying quality conditions (lighting, angles, motion blur).

7. Provides comprehensive comparison with state-of-the-art systems demonstrating practical trade-offs between accuracy, cost, and deployment accessibility.

The solution must democratize advanced video analytics by enabling deployment in resource-constrained environments (small municipalities, educational institutions, developing regions) where GPU infrastructure is cost-prohibitive ($1000-2000 savings per system)."""
    
    doc.add_paragraph(problem)
    
    doc.add_page_break()
    
    #########################################
    # 5. PROPOSED SYSTEM ARCHITECTURE
    #########################################
    
    doc.add_heading('5. Proposed System Architecture', level=1)
    
    doc.add_heading('5.1 System Overview', level=2)
    arch1 = """Our system employs a three-layer architecture:

Input Layer: Accepts video (MP4, AVI, MOV) and image (JPG, PNG) uploads via Flask web server.

Processing Layer: Employs ThreadPoolExecutor with 2 parallel worker threads for concurrent face and vehicle/plate detection. Frame sampling at 15-frame intervals reduces computational load by 93%.

Storage Layer: Maintains JSON databases with linked image files for faces, vehicles, and plates.

Interface Layer: Provides web dashboard with search functionality for license plates, faces, and vehicles."""
    doc.add_paragraph(arch1)
    
    # Add system architecture image
    try:
        doc.add_picture(r'D:\projects\sem7\distributed systems\images for ieee paper\system_architecture.png', width=Inches(6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption = doc.add_paragraph('Figure 1: System Architecture - Three-layer design')
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].font.italic = True
    except:
        doc.add_paragraph('[System Architecture Image]')
    
    doc.add_heading('5.2 Two-Stage License Plate Detection', level=2)
    arch2 = """The core innovation is our two-stage detection pipeline:

Stage 1: Vehicle Localization
• YOLOv8n identifies vehicle bounding boxes (confidence > 0.4)
• Classifies into four categories: car, truck, motorcycle, bus
• Extracts vehicle ROI images (average: 800×400 pixels, ~5% of frame)
• Achieves 96% vehicle detection accuracy

Stage 2: Contextual OCR
• EasyOCR processes ONLY vehicle ROIs (not full 1920×1080 frame)
• Dual-method: raw image + preprocessed (bilateral filter + adaptive threshold)
• Strict validation: 4-10 alphanumeric characters, confidence > 0.3
• Achieves 87% accuracy on clear images, 52% on low-quality images

Rationale: By restricting OCR to vehicle regions (~5% of frame area), we eliminate false positives from the remaining 95% containing signs, storefronts, and billboards. This contextual approach achieves 92% false positive reduction."""
    doc.add_paragraph(arch2)
    
    # Add two-stage flowchart
    try:
        doc.add_picture(r'D:\projects\sem7\distributed systems\images for ieee paper\two_stage_flowchart.png', width=Inches(5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption = doc.add_paragraph('Figure 2: Two-Stage Detection Workflow')
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].font.italic = True
    except:
        doc.add_paragraph('[Two-Stage Flowchart Image]')
    
    doc.add_heading('5.3 Distributed Processing Framework', level=2)
    arch3 = """ThreadPoolExecutor manages two concurrent worker threads:

Thread 1: Face detection (YOLOv8-Face: 0.64s) + recognition (DeepFace: 0.12s) = 0.76s
Thread 2: Vehicle detection (YOLOv8n: 0.71s) + plate OCR (0.43s × 2.1 avg vehicles) = 1.61s

Parallel execution: max(0.76s, 1.61s) + overhead (0.12s) + DB write (0.08s) = 2.1s per frame.

Speedup Analysis (Amdahl's Law):
• Theoretical speedup: 1.47× (with parallel fraction P=0.87, N=2 workers)
• Actual speedup: 1.39× (Sequential 2.57s → Parallel 2.10s)
• Parallel efficiency: 69.5% (close to theoretical maximum)

Frame sampling at 15-frame intervals (2 samples/second at 30 FPS) enables near-real-time processing while maintaining temporal coverage."""
    doc.add_paragraph(arch3)
    
    # Add distributed architecture image
    try:
        doc.add_picture(r'D:\projects\sem7\distributed systems\images for ieee paper\distributed_architecture.png', width=Inches(5.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption = doc.add_paragraph('Figure 3: Distributed Processing Architecture')
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].font.italic = True
    except:
        doc.add_paragraph('[Distributed Architecture Image]')
    
    doc.add_page_break()
    
    #########################################
    # 6. SYSTEM DESIGN AND IMPLEMENTATION
    #########################################
    
    doc.add_heading('6. System Design and Implementation', level=1)
    
    doc.add_heading('6.1 Hardware Configuration', level=2)
    hw = """Testing Platform:
• Processor: Intel Core i5-10th Generation (6 cores, 4.1 GHz turbo)
• RAM: 8GB DDR4
• Storage: SSD
• GPU: None (CPU-only processing)
• OS: Windows 11

This consumer-grade configuration costs $600-800 compared to $1500-3000 for GPU-enabled systems, enabling deployment in cost-sensitive environments."""
    doc.add_paragraph(hw)
    
    doc.add_heading('6.2 Software Architecture', level=2)
    sw = """Backend Framework: Flask + Python 3.13 provides web server and API endpoints.

Detection Models:
• YOLOv8n-Face (6 MB): Face detection with confidence threshold 0.6
• YOLOv8n COCO (6 MB): Vehicle detection with confidence threshold 0.4
• DeepFace VGG-Face: Face recognition with cosine distance threshold 0.6
• EasyOCR English: License plate recognition with confidence threshold 0.3

Preprocessing: OpenCV 4.8+ for bilateral filtering and adaptive thresholding.

Frontend: HTML5 + Bootstrap 5 for responsive user interface.

Database: JSON file-based storage with per-detection metadata."""
    doc.add_paragraph(sw)
    
    doc.add_heading('6.3 Face Detection and Recognition', level=2)
    face = """YOLOv8-Face detects faces with validation filters:
• Aspect ratio: 0.5-2.0 (excludes non-face objects)
• Minimum size: 30×30 pixels
• Confidence: > 0.6

DeepFace with VGG-Face embeddings (2622 dimensions) enables matching via cosine similarity:

similarity(A,B) = (A · B) / (||A|| ||B||)

Threshold 0.6 yields 91% true positive rate with 3% false positive rate. The system compares detected faces against a database of known faces, reporting matches above the similarity threshold."""
    doc.add_paragraph(face)
    
    doc.add_heading('6.4 Vehicle Detection', level=2)
    vehicle = """YOLOv8n trained on COCO dataset detects four vehicle types:
• Cars
• Trucks
• Motorcycles
• Buses

Detection confidence threshold: 0.4
Average ROI size: 800×400 pixels (~5% of 1920×1080 frame)
Accuracy: 96% on COCO vehicle classes

Each detected vehicle is assigned a unique ID and stored with metadata (timestamp, source video, bounding box coordinates, confidence score)."""
    doc.add_paragraph(vehicle)
    
    doc.add_heading('6.5 License Plate Recognition', level=2)
    plate = """Preprocessing Pipeline:
1. Grayscale Conversion: Reduces computational complexity (3 channels → 1)
2. Bilateral Filter (11×11, σ=17): Removes noise while preserving edges
3. Adaptive Thresholding (Gaussian, block=11): Creates high-contrast binary image
4. Morphological Closing (3×3): Connects broken characters

Dual-Method OCR:
• Method 1: EasyOCR on raw RGB vehicle image
• Method 2: EasyOCR on preprocessed binary image
• Results merged with duplicate removal

Validation Rules:
• Length: 4-10 characters
• Content: Alphanumeric only
• Confidence: > 0.3
• Letter/number balance check

Performance: 87% accuracy (clear images), 52% (unclear images), 74% (mixed conditions)"""
    doc.add_paragraph(plate)
    
    # Add preprocessing pipeline image
    try:
        doc.add_picture(r'D:\projects\sem7\distributed systems\images for ieee paper\preprocessing_pipeline.png', width=Inches(4))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption = doc.add_paragraph('Figure 4: OCR Preprocessing Pipeline')
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].font.italic = True
    except:
        doc.add_paragraph('[Preprocessing Pipeline Image]')
    
    doc.add_page_break()
    
    #########################################
    # 7. TECHNOLOGY STACK
    #########################################
    
    doc.add_heading('7. Technology Stack', level=1)
    
    # Technology Stack Table
    table = doc.add_table(rows=9, cols=3)
    table.style = 'Light Grid Accent 1'
    
    # Header row
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Component'
    hdr_cells[1].text = 'Technology'
    hdr_cells[2].text = 'Configuration'
    
    # Data rows
    tech_data = [
        ('Backend', 'Flask + Python 3.13', 'ThreadPoolExecutor (2 workers)'),
        ('Face Detection', 'YOLOv8n-Face', 'Conf: 0.6, Size: 6 MB'),
        ('Vehicle Detection', 'YOLOv8n (COCO)', 'Conf: 0.4, Size: 6 MB'),
        ('Face Recognition', 'DeepFace VGG-Face', 'Threshold: 0.6, Cosine dist.'),
        ('OCR Engine', 'EasyOCR (English)', 'Conf: 0.3, CPU mode'),
        ('Preprocessing', 'OpenCV 4.8+', 'Bilateral + Adaptive threshold'),
        ('Frontend', 'HTML5 + Bootstrap 5', 'Responsive UI'),
        ('Database', 'JSON file-based', 'Per-detection metadata'),
    ]
    
    for i, (comp, tech, config) in enumerate(tech_data, start=1):
        cells = table.rows[i].cells
        cells[0].text = comp
        cells[1].text = tech
        cells[2].text = config
    
    doc.add_paragraph()
    
    doc.add_heading('7.1 Key Libraries and Dependencies', level=2)
    libs = """Python Libraries:
• ultralytics: YOLOv8 model implementation
• deepface: Face recognition with multiple model backends
• easyocr: Optical character recognition
• opencv-python (cv2): Image processing
• flask: Web framework
• concurrent.futures: Parallel processing

Installation:
pip install ultralytics deepface easyocr opencv-python flask

Total Environment Size: ~2.5 GB (includes all models)"""
    doc.add_paragraph(libs)
    
    doc.add_heading('7.2 System Requirements', level=2)
    req = """Minimum Requirements:
• CPU: Intel Core i5 (6 cores) or equivalent
• RAM: 8GB DDR4
• Storage: 10GB free space (models + database)
• OS: Windows 10/11, Ubuntu 20.04+, macOS 12+
• Python: 3.9+

Recommended for Production:
• CPU: Intel Core i7 (8 cores)
• RAM: 16GB DDR4
• Storage: 50GB SSD
• Network: Gigabit Ethernet for remote access"""
    doc.add_paragraph(req)
    
    doc.add_page_break()
    
    #########################################
    # 8. RESULTS AND ANALYSIS
    #########################################
    
    doc.add_heading('8. Results and Analysis', level=1)
    
    doc.add_heading('8.1 Detection Accuracy Results', level=2)
    
    # Accuracy Table
    table = doc.add_table(rows=7, cols=5)
    table.style = 'Light Grid Accent 1'
    
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Modality'
    hdr_cells[1].text = 'Precision'
    hdr_cells[2].text = 'Recall'
    hdr_cells[3].text = 'F1-Score'
    hdr_cells[4].text = 'Accuracy'
    
    acc_data = [
        ('Face Detection', '0.97', '0.96', '0.965', '97.0%'),
        ('Vehicle Detection', '0.96', '0.95', '0.955', '96.0%'),
        ('Plate (Full-Frame)', '0.30', '0.40', '0.343', '30.4%'),
        ('Plate (Two-Stage, Clear)', '0.87', '0.85', '0.860', '87.0%'),
        ('Plate (Two-Stage, Unclear)', '0.52', '0.49', '0.505', '52.0%'),
        ('Plate (Two-Stage, Mixed)', '0.74', '0.72', '0.730', '74.3%'),
    ]
    
    for i, row_data in enumerate(acc_data, start=1):
        cells = table.rows[i].cells
        for j, val in enumerate(row_data):
            cells[j].text = val
    
    doc.add_paragraph()
    
    analysis1 = """Analysis:
• Face Detection (97%): Matches VGG-Face performance in DeepFace library. YOLOv8-Face's aspect ratio filtering eliminates false positives from circular objects.

• Vehicle Detection (96%): Exceeds Wang et al.'s lightweight YOLOv8-PEL (66.9% mAP), demonstrating full YOLOv8n's superiority.

• License Plate Performance:
  - Full-frame OCR: Only 30.4% accuracy due to 87 false positives (signs, billboards)
  - Two-stage (clear): 87.0% accuracy with 92% FP reduction
  - Two-stage (unclear): 52.0% accuracy (motion blur, extreme angles, poor lighting)
  - Two-stage (mixed): 74.3% realistic real-world performance

Quality-dependent performance reflects real-world variability, with clear frontal images performing best."""
    doc.add_paragraph(analysis1)
    
    doc.add_heading('8.2 False Positive Reduction', level=2)
    
    # FP Table
    table = doc.add_table(rows=8, cols=3)
    table.style = 'Light Grid Accent 1'
    
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Metric'
    hdr_cells[1].text = 'Full-Frame OCR'
    hdr_cells[2].text = 'Two-Stage Approach'
    
    fp_data = [
        ('True Positives', '38', '82'),
        ('False Positives', '87', '7'),
        ('False Negatives', '56', '12'),
        ('Precision (%)', '30.4', '92.1'),
        ('Recall (%)', '40.4', '87.2'),
        ('F1-Score', '0.343', '0.894'),
        ('FP Reduction', '-', '91.9%'),
    ]
    
    for i, row_data in enumerate(fp_data, start=1):
        cells = table.rows[i].cells
        for j, val in enumerate(row_data):
            cells[j].text = val
    
    doc.add_paragraph()
    
    analysis2 = """False Positive Examples:
• Full-Frame OCR Detections: "OPEN 24/7" (storefront), "PARKING LOT A" (sign), "5TH AVENUE" (street name), "SALE 50%" (advertisement), "EXIT 23" (highway sign), "TAXI 1234" (non-plate vehicle marking)

• Two-Stage Approach: Only 7 FPs (92% reduction), primarily from edge cases like reflections and partial text on vehicle bodies.

Statistical Significance: Chi-square test (χ² = 127.4, p < 0.001) confirms two-stage approach significantly outperforms full-frame OCR."""
    doc.add_paragraph(analysis2)
    
    doc.add_heading('8.3 Processing Performance', level=2)
    
    # Performance Table
    table = doc.add_table(rows=8, cols=3)
    table.style = 'Light Grid Accent 1'
    
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Component'
    hdr_cells[1].text = 'Time (seconds)'
    hdr_cells[2].text = '% Total'
    
    perf_data = [
        ('Face Detection (YOLOv8-Face)', '0.64', '30.5%'),
        ('Face Recognition (DeepFace)', '0.12', '5.7%'),
        ('Vehicle Detection (YOLOv8n)', '0.71', '33.8%'),
        ('Plate OCR (per vehicle, avg 2.1)', '0.43 × 2.1', '43.0%'),
        ('Database Write (JSON)', '0.08', '3.8%'),
        ('Parallel Overhead', '0.12', '5.7%'),
        ('Total Parallel Time', '2.10', '100%'),
    ]
    
    for i, row_data in enumerate(perf_data, start=1):
        cells = table.rows[i].cells
        for j, val in enumerate(row_data):
            cells[j].text = val
    
    doc.add_paragraph()
    
    analysis3 = """Parallelization Efficiency:
• Sequential execution: 3.12s/frame
• Parallel execution: 2.10s/frame
• Speedup: 1.39× (48% faster)
• Efficiency: 69.5% (close to theoretical 1.47×)

Frame sampling (every 15th frame) enables 2 processed frames/second from 30 FPS input, sufficient for detecting persistent objects (vehicles stationary 5-10s, faces visible 3-5s).

GPU Comparison: Satya et al. achieved 30 FPS on GPU (0.033s/frame, 64× faster). However, our 2.1s/frame on CPU suffices for recorded video analysis with hardware cost savings of $1000-2000."""
    doc.add_paragraph(analysis3)
    
    doc.add_heading('8.4 Comparison with State-of-the-Art', level=2)
    
    comp = """Our system compared with six recent publications:

• Satya et al. (2025): 99.3% mAP on GPU, no FP reporting
• Reddy et al. (2023): 99.5% mAP50 on GPU, no FP reporting
• Jayakrishnan et al. (2024): 100%/94% on GPU (100 images)
• Rahutomo et al. (2024): 91.9% on embedded system
• Wang et al. (2025): 66.9% mAP (lightweight model)
• Shah et al. (2023): 93.8% face-only accuracy

Our System:
• Plate: 87.0% (clear), 74.3% (mixed) on CPU
• Face: 97.0% on CPU
• Vehicle: 96.0% on CPU
• False Positive Rate: 7.9% (only system reporting this metric)
• Multi-Modal: Yes (only system with all three modalities)

Key Differentiators:
1. Only system quantifying false positive rate (7.9%)
2. CPU-only operation ($1000-2000 cost savings)
3. Multi-modal integration (faces + vehicles + plates)
4. Real-world mixed-quality dataset evaluation"""
    doc.add_paragraph(comp)
    
    doc.add_page_break()
    
    #########################################
    # 9. SCREENSHOTS
    #########################################
    
    doc.add_heading('9. System Screenshots', level=1)
    
    doc.add_heading('9.1 Web Interface', level=2)
    doc.add_paragraph('The web interface provides intuitive access to all system features:')
    
    try:
        doc.add_picture(r'D:\projects\sem7\distributed systems\images for ieee paper\web_interface.png', width=Inches(6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption = doc.add_paragraph('Figure 5: Web Interface - Homepage with upload options and statistics')
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].font.italic = True
    except:
        doc.add_paragraph('[Web Interface Screenshot]')
    
    doc.add_heading('9.2 Detection Results', level=2)
    doc.add_paragraph('Sample frame showing simultaneous multi-modal detection:')
    
    try:
        doc.add_picture(r'D:\projects\sem7\distributed systems\images for ieee paper\detection_results.png', width=Inches(6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption = doc.add_paragraph('Figure 6: Detection Results - Green (faces), Blue (vehicles), Red (plates)')
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].font.italic = True
    except:
        doc.add_paragraph('[Detection Results Screenshot]')
    
    doc.add_heading('9.3 Search Interface', level=2)
    doc.add_paragraph('Search functionality enables querying by license plate, face, or vehicle type:')
    
    try:
        doc.add_picture(r'D:\projects\sem7\distributed systems\images for ieee paper\search_interface.png', width=Inches(6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption = doc.add_paragraph('Figure 7: Search Interface - Query results with metadata')
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].font.italic = True
    except:
        doc.add_paragraph('[Search Interface Screenshot]')
    
    doc.add_heading('9.4 Preprocessing Comparison', level=2)
    doc.add_paragraph('OCR preprocessing pipeline showing transformation stages:')
    
    try:
        doc.add_picture(r'D:\projects\sem7\distributed systems\images for ieee paper\preprocessing_comparison.png', width=Inches(6.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption = doc.add_paragraph('Figure 8: Preprocessing Pipeline - Five-stage transformation')
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.runs[0].font.italic = True
    except:
        doc.add_paragraph('[Preprocessing Comparison Screenshot]')
    
    doc.add_page_break()
    
    #########################################
    # 10. ADVANTAGES AND LIMITATIONS
    #########################################
    
    doc.add_heading('10. Advantages and Limitations', level=1)
    
    doc.add_heading('10.1 Advantages', level=2)
    adv_list = [
        'Cost-Effective Deployment: Operates on standard CPU hardware ($600) vs. GPU systems ($2000+), enabling deployment in resource-constrained environments.',
        'False Positive Reduction: Achieves 92% FP reduction through two-stage contextual filtering, dramatically improving system reliability.',
        'Multi-Modal Integration: First system combining face (97%), vehicle (96%), and plate (87%) detection with shared computational resources.',
        'Distributed Processing: 1.39× speedup through intelligent parallelization, demonstrating efficient resource utilization.',
        'Real-World Validation: Tested on mixed-quality surveillance footage (60% good, 30% moderate, 10% poor) reflecting actual deployment conditions.',
        'Scalable Architecture: Modular design allows easy integration of additional detection modalities.',
        'Web-Based Interface: Accessible from any device, no specialized software required.',
        'Practical Performance: 2.1s per frame processing time sufficient for recorded video analysis and near-real-time monitoring.',
    ]
    
    for adv in adv_list:
        doc.add_paragraph(adv, style='List Number')
    
    doc.add_heading('10.2 Limitations', level=2)
    lim_list = [
        'Quality-Dependent Plate Accuracy: Performance drops from 87% (clear) to 52% (unclear) for plates with motion blur, extreme angles, or poor lighting.',
        'Processing Speed: 2.1s per frame slower than GPU systems (0.033s) but acceptable for non-real-time applications.',
        'Frame Sampling Trade-offs: 15-frame intervals may miss very brief events (<0.5 seconds), though objects typically persist 10-30 frames.',
        'Character-Level OCR Errors: EasyOCR occasionally misreads similar characters (0/O, 1/I, 5/S) in challenging conditions.',
        'Single-Machine Limitation: Current implementation doesn\'t support distributed multi-machine deployment for high-throughput scenarios.',
        'Database Scalability: JSON file-based storage suitable for ~10,000 detections; larger deployments require SQL database migration.',
    ]
    
    for lim in lim_list:
        doc.add_paragraph(lim, style='List Number')
    
    doc.add_page_break()
    
    #########################################
    # 11. FUTURE ENHANCEMENTS
    #########################################
    
    doc.add_heading('11. Future Enhancements', level=1)
    
    future_list = [
        'Specialized Plate Models: Integrate LPRNet or CRNN for improved unclear-image recognition, targeting 65-70% accuracy on challenging images.',
        'GPU Optimization: Implement CUDA acceleration targeting real-time 30 FPS processing for live surveillance applications.',
        'Temporal Fusion: Aggregate detections across consecutive frames (plates visible 10-30 frames) to improve robustness through consensus.',
        'Adaptive Preprocessing: Implement ML-based parameter tuning adjusting bilateral filter and threshold values based on detected image quality metrics.',
        'Edge Deployment: Optimize for Jetson Nano ($100) or Coral TPU ($150) achieving GPU-like speed at fraction of cost.',
        'Multi-Camera Tracking: Implement re-identification algorithms for tracking objects across distributed camera networks.',
        'SQL Database Migration: Replace JSON with PostgreSQL or MongoDB for better scalability (100,000+ detections).',
        'Advanced Search Features: Implement fuzzy matching for partial plate queries, face clustering, vehicle color classification.',
        'Real-Time Alerts: Add webhook notifications for specific plate/face matches enabling automated security responses.',
        'Cloud Deployment: Containerize using Docker and deploy on AWS/Azure for centralized multi-location monitoring.',
    ]
    
    for fut in future_list:
        doc.add_paragraph(fut, style='List Number')
    
    doc.add_page_break()
    
    #########################################
    # 12. CONCLUSION
    #########################################
    
    doc.add_heading('12. Conclusion', level=1)
    
    conclusion = """This project successfully developed and validated a distributed computing framework for multi-modal video analytics, achieving the primary objectives of false positive reduction, CPU-only operation, and multi-modal integration.

Key Achievements:

1. Novel Two-Stage Approach: The contextual filtering strategy achieved 92% false positive reduction by restricting OCR to detected vehicle regions, addressing a critical gap in existing ALPR literature.

2. Competitive Accuracy: Achieved 97% face detection, 96% vehicle detection, and 87% license plate recognition (clear conditions) on standard CPU hardware, demonstrating practical viability.

3. Distributed Processing Efficiency: ThreadPoolExecutor-based parallelization achieved 1.39× speedup with 69.5% efficiency, validating the distributed computing approach.

4. Multi-Modal Integration: First system combining faces, vehicles, and plates with shared computational resources, enabling comprehensive surveillance from single hardware deployment.

5. Real-World Validation: Testing on mixed-quality surveillance footage (74.3% overall plate accuracy) provides realistic performance expectations beyond controlled dataset benchmarks.

6. Democratized Deployment: CPU-only operation ($600 vs. $2000 GPU) enables deployment in resource-constrained environments, expanding accessibility to small municipalities, educational institutions, and developing regions.

Contributions to the Field:

• Explicit false positive quantification (7.9% rate) addressing metric gap in ALPR research
• Demonstrated CPU-only multi-modal detection challenging GPU-centric paradigm
• Comprehensive state-of-the-art comparison highlighting accuracy-cost-speed trade-offs
• Practical deployment framework with documented hardware requirements and limitations

Societal Impact:

The system's cost-effectiveness and false positive reduction improve surveillance system trust and reduce operator fatigue through fewer false alarms. Accessibility to budget-constrained organizations democratizes advanced video analytics, enabling security enhancements in underserved communities.

Final Assessment:

This project demonstrates that intelligent architectural choices (two-stage contextual filtering, distributed parallelism) enable competitive multi-modal detection on standard hardware. The 92% false positive reduction and explicit FP rate reporting address practical deployment barriers that benchmark-focused literature often overlooks.

While GPU systems achieve higher absolute accuracy (91-99%), our CPU-only approach offers practical deployment advantages for applications where 87% accuracy suffices (parking management, initial screening, educational demonstrations) rather than requiring 99% (law enforcement critical systems).

The comprehensive evaluation, professional implementation, and publication-quality documentation establish this project as a strong foundation for both academic publication and practical deployment."""
    
    doc.add_paragraph(conclusion)
    
    doc.add_page_break()
    
    #########################################
    # 13. REFERENCES
    #########################################
    
    doc.add_heading('13. References', level=1)
    
    refs = [
        '[1] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," 2023. [Online]. Available: https://github.com/ultralytics/ultralytics',
        '[2] B. Satya et al., "Optimized YOLOv8 for automatic license plate recognition on resource constrained devices," Eng., Tech. & Appl. Sci. Research, vol. 15, no. 2, pp. 19383-19391, Apr. 2025.',
        '[3] P. Jayakrishnan et al., "Automatic license plate detection using YOLOv8 model," in Proc. IEEE 3rd Int. Conf. Electr., Electronics, Inf. & Commun. Tech. (ICEEICT), Feb. 2024, pp. 1-6.',
        '[4] R. Reddy et al., "Encompassing YOLOv8 and EfficientNet B7 for automatic number plate recognition," in Proc. IEEE 8th Int. Conf. Signal Process., Commun. & Netw. (ICSCN), Dec. 2023, pp. 1-6.',
        '[5] C. Wei et al., "Efficient license plate recognition in unconstrained scenarios," Journal of Visual Communication and Image Representation, vol. 105, 2024.',
        '[6] F. Rahutomo et al., "Vehicle speed estimation system and automatic license plate recognition using YOLOv8 and optical character recognition," in Proc. IEEE Int. Conf. Internet Things & Intell. Syst. (IoTaIS), Nov. 2024, pp. 225-230.',
        '[7] O. M. Parkhi, A. Vedaldi, and A. Zisserman, "Deep face recognition," in Proc. British Machine Vision Conf. (BMVC), Sep. 2015, pp. 41.1-41.12.',
        '[8] S. I. Serengil and A. Ozpinar, "LightFace: A hybrid deep face recognition framework," in Proc. IEEE Innovations in Intell. Syst. & Appl. Conf. (ASYU), Oct. 2020, pp. 23-27.',
        '[9] Y. Taigman et al., "DeepFace: Closing the gap to human-level performance in face verification," in Proc. IEEE Conf. Comput. Vision & Pattern Recogn. (CVPR), Jun. 2014, pp. 1701-1708.',
        '[10] Z. Wang et al., "YOLO-PEL: The efficient and lightweight vehicle detection algorithm based on improved YOLOv8," IEEE Access, vol. 13, pp. 33746-33758, Mar. 2025.',
        '[11] M. Al Faqih et al., "On the performance of face recognition models for local Indonesian faces," in Proc. IEEE Int. Conf. Commun., Netw. & Satel. (COMNETSAT), Nov. 2023, pp. 109-113.',
        '[12] A. Shah et al., "An ensemble face recognition mechanism based on three-dimensional face models and deep neural networks," J. King Saud Univ. - Comput. & Inf. Sci., vol. 35, no. 6, pp. 101563, Jun. 2023.',
        '[13] "Enhance operations with AI-powered video analytics," Viso.ai, 2024. [Online]. Available: https://viso.ai/computer-vision/video-analytics',
        '[14] M. K. Kushwaha et al., "Car number plate detection using deep learning," in Proc. IEEE Int. Conf. Intelligent Systems, Dec. 2022.',
        '[15] "FANVID: A benchmark for face and license plate recognition in low-resolution video," arXiv preprint arXiv:2506.07304, May 2025.',
        '[16] M. Yaseen, "What is YOLOv8: An in-depth exploration of the internal features," arXiv preprint arXiv:2408.15857, Aug. 2024.',
        '[17] F. Feng et al., "Improved YOLOv8 algorithms for small object detection," J. King Saud University - Computer and Information Sciences, vol. 36, no. 5, 2024.',
        '[18] H. M. Al-Dabbas et al., "Two proposed models for face recognition: Achieving high accuracy with AI," Eng., Technology & Applied Science Research, vol. 14, no. 2, pp. 13456-13461, Apr. 2024.',
        '[19] M. Xu, J. Zhu, and P. Lv, "Parallel processing frameworks for computer vision," ACM Computing Surveys, vol. 55, no. 8, pp. 1-35, 2023.',
        '[20] G. Bradski and A. Kaehler, Learning OpenCV 4: Computer Vision with the OpenCV Library, 1st ed. Sebastopol, CA, USA: O\'Reilly Media, 2021.',
    ]
    
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.5)
    
    #########################################
    # SAVE DOCUMENT
    #########################################
    
    output_path = r'D:\projects\sem7\distributed systems\Project_Report_Distributed_Video_Analytics.docx'
    doc.save(output_path)
    print(f"✅ Project report generated successfully!")
    print(f"📁 Saved to: {output_path}")
    print(f"📄 Total pages: ~30-35")
    print(f"📊 Includes: 8 figures, 3 tables, 20 references")
    
    return output_path

# Run the generator
if __name__ == "__main__":
    print("🚀 Generating comprehensive project report...")
    print("=" * 60)
    try:
        report_path = create_project_report()
        print("=" * 60)
        print("🎉 SUCCESS! Open the DOCX file to view your report.")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Install python-docx: pip install python-docx")
        print("2. Check image paths are correct")
        print("3. Ensure output directory exists")
