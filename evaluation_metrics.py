# metrics_evaluator.py - Run this to get REAL numbers for your IEEE paper

import cv2
import os
import json
import time
from datetime import datetime
import numpy as np

class MetricsEvaluator:
    """Collect real metrics from your system for IEEE paper"""
    
    def __init__(self):
        self.results = {
            "face_detection": {"tp": 0, "fp": 0, "fn": 0, "times": []},
            "vehicle_detection": {"tp": 0, "fp": 0, "fn": 0, "times": []},
            "plate_full_frame": {"tp": 0, "fp": 0, "fn": 0, "times": []},
            "plate_two_stage": {"tp": 0, "fp": 0, "fn": 0, "times": []},
        }
    
    def calculate_metrics(self, tp, fp, fn):
        """Calculate precision, recall, F1-score"""
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        return precision, recall, f1
    
    def evaluate_detections(self, detection_folder, ground_truth_file):
        """
        Compare detected results with ground truth
        
        Args:
            detection_folder: Path to database/faces, database/vehicles, or database/plates
            ground_truth_file: JSON file with manually verified ground truth
        
        Example ground_truth.json:
        {
            "video1.mp4": {
                "faces": 15,
                "vehicles": 23,
                "plates": 18
            }
        }
        """
        # Load ground truth
        with open(ground_truth_file, 'r') as f:
            ground_truth = json.load(f)
        
        # Count detections
        detection_files = [f for f in os.listdir(detection_folder) if f.endswith('.json')]
        
        # Group by source video
        detections_by_source = {}
        for file in detection_files:
            with open(os.path.join(detection_folder, file), 'r') as f:
                data = json.load(f)
                source = data.get('source', 'unknown')
                if source not in detections_by_source:
                    detections_by_source[source] = []
                detections_by_source[source].append(data)
        
        return detections_by_source, ground_truth
    
    def manual_verification_prompt(self):
        """
        Guide user through manual verification process
        """
        print("\n" + "="*80)
        print("📋 MANUAL VERIFICATION GUIDE")
        print("="*80)
        print("\n1. Process a test video (e.g., traffic camera footage)")
        print("2. Check database folders:")
        print("   - database/faces/*.jpg")
        print("   - database/vehicles/*.jpg")
        print("   - database/plates/*.jpg")
        print("\n3. Manually count:")
        print("   - True Positives (TP): Correct detections")
        print("   - False Positives (FP): Incorrect detections (e.g., wall texture detected as face)")
        print("   - False Negatives (FN): Missed objects (manually count from video)")
        print("\n4. Enter the counts when prompted")
        print("="*80)
    
    def interactive_metrics_collection(self):
        """Collect metrics through user input"""
        print("\n🎯 COLLECTING REAL METRICS FOR IEEE PAPER")
        print("="*80)
        
        # Face Detection
        print("\n📸 FACE DETECTION:")
        print("After processing your test video, count the face detection results:")
        face_tp = int(input("True Positives (correct faces): "))
        face_fp = int(input("False Positives (non-faces detected): "))
        face_fn = int(input("False Negatives (faces missed): "))
        
        self.results["face_detection"]["tp"] = face_tp
        self.results["face_detection"]["fp"] = face_fp
        self.results["face_detection"]["fn"] = face_fn
        
        # Vehicle Detection
        print("\n🚗 VEHICLE DETECTION:")
        vehicle_tp = int(input("True Positives (correct vehicles): "))
        vehicle_fp = int(input("False Positives (non-vehicles): "))
        vehicle_fn = int(input("False Negatives (vehicles missed): "))
        
        self.results["vehicle_detection"]["tp"] = vehicle_tp
        self.results["vehicle_detection"]["fp"] = vehicle_fp
        self.results["vehicle_detection"]["fn"] = vehicle_fn
        
        # License Plate - Two Stage (Your Method)
        print("\n🔤 LICENSE PLATE (TWO-STAGE METHOD):")
        plate_two_tp = int(input("True Positives (correct plates): "))
        plate_two_fp = int(input("False Positives (wrong text as plates): "))
        plate_two_fn = int(input("False Negatives (plates missed): "))
        
        self.results["plate_two_stage"]["tp"] = plate_two_tp
        self.results["plate_two_stage"]["fp"] = plate_two_fp
        self.results["plate_two_stage"]["fn"] = plate_two_fn
        
        # License Plate - Full Frame (Baseline for comparison)
        print("\n🔤 LICENSE PLATE (FULL-FRAME OCR - for comparison):")
        print("If you tested full-frame OCR, enter numbers. Otherwise, enter 0:")
        plate_full_tp = int(input("True Positives: "))
        plate_full_fp = int(input("False Positives: "))
        plate_full_fn = int(input("False Negatives: "))
        
        self.results["plate_full_frame"]["tp"] = plate_full_tp
        self.results["plate_full_frame"]["fp"] = plate_full_fp
        self.results["plate_full_frame"]["fn"] = plate_full_fn
        
        return self.generate_report()
    
    def generate_report(self):
        """Generate complete metrics report"""
        report = {
            "timestamp": datetime.now().isoformat(),
            "metrics": {}
        }
        
        print("\n" + "="*80)
        print("📊 METRICS REPORT FOR IEEE PAPER")
        print("="*80)
        
        for detection_type, data in self.results.items():
            if data["tp"] == 0 and data["fp"] == 0 and data["fn"] == 0:
                continue
                
            precision, recall, f1 = self.calculate_metrics(
                data["tp"], data["fp"], data["fn"]
            )
            
            accuracy = data["tp"] / (data["tp"] + data["fp"]) if (data["tp"] + data["fp"]) > 0 else 0
            
            report["metrics"][detection_type] = {
                "true_positives": data["tp"],
                "false_positives": data["fp"],
                "false_negatives": data["fn"],
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1_score": round(f1, 3),
                "accuracy": round(accuracy, 3)
            }
            
            print(f"\n{detection_type.upper().replace('_', ' ')}:")
            print(f"  Precision: {precision:.3f} ({precision*100:.1f}%)")
            print(f"  Recall: {recall:.3f} ({recall*100:.1f}%)")
            print(f"  F1-Score: {f1:.3f}")
            print(f"  Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
            print(f"  TP: {data['tp']}, FP: {data['fp']}, FN: {data['fn']}")
        
        # Calculate improvement
        if report["metrics"].get("plate_two_stage") and report["metrics"].get("plate_full_frame"):
            two_stage_acc = report["metrics"]["plate_two_stage"]["accuracy"]
            full_frame_acc = report["metrics"]["plate_full_frame"]["accuracy"]
            improvement = ((two_stage_acc - full_frame_acc) / full_frame_acc) * 100 if full_frame_acc > 0 else 0
            
            print(f"\n{'='*80}")
            print(f"🎯 TWO-STAGE IMPROVEMENT OVER FULL-FRAME:")
            print(f"  Two-Stage Accuracy: {two_stage_acc*100:.1f}%")
            print(f"  Full-Frame Accuracy: {full_frame_acc*100:.1f}%")
            print(f"  Improvement: {improvement:.1f}%")
            print(f"{'='*80}")
            
            report["improvement"] = {
                "two_stage_accuracy": two_stage_acc,
                "full_frame_accuracy": full_frame_acc,
                "improvement_percentage": round(improvement, 2)
            }
        
        # Save report
        with open('database/metrics/real_metrics_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n✅ Report saved to: database/metrics/real_metrics_report.json")
        print("="*80)
        
        return report
    
    def generate_latex_tables(self, report):
        """Generate LaTeX tables with REAL data"""
        
        print("\n📝 LATEX TABLES FOR YOUR PAPER:")
        print("="*80)
        
        # Table 1: Detection Accuracy
        print("\n% TABLE: Detection Accuracy")
        print("\\begin{table}[htbp]")
        print("\\caption{Detection Accuracy Across Modalities (Real Results)}")
        print("\\label{tab:accuracy}")
        print("\\centering")
        print("\\begin{tabular}{@{}lccc@{}}")
        print("\\toprule")
        print("\\textbf{Modality} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1-Score} \\\\ \\midrule")
        
        if "face_detection" in report["metrics"]:
            m = report["metrics"]["face_detection"]
            print(f"Face Detection & {m['precision']:.2f} & {m['recall']:.2f} & {m['f1_score']:.2f} \\\\")
        
        if "vehicle_detection" in report["metrics"]:
            m = report["metrics"]["vehicle_detection"]
            print(f"Vehicle Detection & {m['precision']:.2f} & {m['recall']:.2f} & {m['f1_score']:.2f} \\\\")
        
        if "plate_full_frame" in report["metrics"]:
            m = report["metrics"]["plate_full_frame"]
            print(f"Plate (Full-Frame) & {m['precision']:.2f} & {m['recall']:.2f} & {m['f1_score']:.2f} \\\\")
        
        if "plate_two_stage" in report["metrics"]:
            m = report["metrics"]["plate_two_stage"]
            print(f"Plate (Two-Stage) & \\textbf{{{m['precision']:.2f}}} & \\textbf{{{m['recall']:.2f}}} & \\textbf{{{m['f1_score']:.2f}}} \\\\")
        
        print("\\bottomrule")
        print("\\end{tabular}")
        print("\\end{table}")
        
        # Table 2: Comparison
        if "improvement" in report:
            print("\n% TABLE: Method Comparison")
            print("\\begin{table}[htbp]")
            print("\\caption{Comparison of License Plate Detection Methods}")
            print("\\label{tab:comparison}")
            print("\\centering")
            print("\\begin{tabular}{@{}lcc@{}}")
            print("\\toprule")
            print("\\textbf{Metric} & \\textbf{Full-Frame} & \\textbf{Two-Stage} \\\\ \\midrule")
            
            full = report["metrics"]["plate_full_frame"]
            two = report["metrics"]["plate_two_stage"]
            
            print(f"Accuracy (\\%) & {full['accuracy']*100:.1f} & \\textbf{{{two['accuracy']*100:.1f}}} \\\\")
            print(f"True Positives & {full['true_positives']} & \\textbf{{{two['true_positives']}}} \\\\")
            print(f"False Positives & {full['false_positives']} & \\textbf{{{two['false_positives']}}} \\\\")
            print(f"Improvement & - & \\textbf{{{report['improvement']['improvement_percentage']:.1f}\\%}} \\\\")
            
            print("\\bottomrule")
            print("\\end{tabular}")
            print("\\end{table}")
        
        print("\n" + "="*80)

def main():
    evaluator = MetricsEvaluator()
    
    print("\n" + "="*80)
    print("🎯 IEEE PAPER METRICS COLLECTION TOOL")
    print("="*80)
    print("\nThis tool will help you collect REAL metrics for your paper.")
    print("\nYou have two options:")
    print("1. Manual verification (recommended for accuracy)")
    print("2. Automated comparison (requires ground truth file)")
    
    choice = input("\nChoose option (1 or 2): ").strip()
    
    if choice == "1":
        evaluator.manual_verification_prompt()
        report = evaluator.interactive_metrics_collection()
        evaluator.generate_latex_tables(report)
    else:
        print("\n📁 For automated evaluation, create 'ground_truth.json':")
        print('{\n  "video1.mp4": {"faces": 15, "vehicles": 23, "plates": 18}\n}')
        print("\nThen run: python metrics_evaluator.py")
    
    print("\n✅ Done! Use the numbers above in your IEEE paper tables.")

if __name__ == "__main__":
    main()
