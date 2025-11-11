import cv2
import numpy as np

def create_preprocessing_comparison(vehicle_image_path, output_path='preprocessing_comparison.png'):
    """Create side-by-side preprocessing comparison image"""
    
    # Load vehicle image
    img = cv2.imread(vehicle_image_path)
    h, w = img.shape[:2]
    
    # Resize for display (all images same size)
    display_width = 200
    display_height = int(h * (display_width / w))
    
    # Step (a): Original
    original = cv2.resize(img, (display_width, display_height))
    
    # Step (b): Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_resized = cv2.resize(gray, (display_width, display_height))
    gray_color = cv2.cvtColor(gray_resized, cv2.COLOR_GRAY2BGR)
    
    # Step (c): Bilateral filter
    bilateral = cv2.bilateralFilter(gray, 11, 17, 17)
    bilateral_resized = cv2.resize(bilateral, (display_width, display_height))
    bilateral_color = cv2.cvtColor(bilateral_resized, cv2.COLOR_GRAY2BGR)
    
    # Step (d): Adaptive threshold
    thresh = cv2.adaptiveThreshold(bilateral, 255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    thresh_resized = cv2.resize(thresh, (display_width, display_height))
    thresh_color = cv2.cvtColor(thresh_resized, cv2.COLOR_GRAY2BGR)
    
    # Step (e): Morphological closing
    kernel = np.ones((3,3), np.uint8)
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    morph_resized = cv2.resize(morph, (display_width, display_height))
    morph_color = cv2.cvtColor(morph_resized, cv2.COLOR_GRAY2BGR)
    
    # Add labels
    def add_label(img, text, color=(0, 255, 0)):
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, text, (10, 30), font, 0.7, color, 2, cv2.LINE_AA)
        return img
    
    original = add_label(original.copy(), "(a) Original")
    gray_color = add_label(gray_color.copy(), "(b) Grayscale")
    bilateral_color = add_label(bilateral_color.copy(), "(c) Bilateral")
    thresh_color = add_label(thresh_color.copy(), "(d) Threshold")
    morph_color = add_label(morph_color.copy(), "(e) Morphology")
    
    # Combine horizontally (all 5 images in one row)
    combined = np.hstack([original, gray_color, bilateral_color, thresh_color, morph_color])
    
    # Save
    cv2.imwrite(output_path, combined)
    print(f"✅ Saved preprocessing comparison: {output_path}")
    print(f"   Size: {combined.shape[1]}×{combined.shape[0]} pixels")

# Usage - pick one vehicle image from your database
create_preprocessing_comparison(r'D:\projects\sem7\distributed systems\database\vehicles\vehicle_original_0_1_1761203512.jpg')
