"""
Extract Individual Objects from Image
This script detects objects and saves each one as a separate cut-out image.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np


def extract_objects(image_path: str, output_dir: str = 'extracted_objects', 
                   conf_threshold: float = 0.25, background: str = 'transparent'):
    """
    Extract each detected object as a separate image.
    
    Args:
        image_path: Path to input image
        output_dir: Directory to save extracted objects
        conf_threshold: Confidence threshold for detection
        background: 'transparent', 'white', 'black', or 'original'
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return
    
    print("=" * 70)
    print("Extracting Individual Objects from Image")
    print("=" * 70)
    print(f"Image: {image_path}")
    print(f"Output: {output_dir}")
    print(f"Confidence threshold: {conf_threshold}")
    print(f"Background: {background}")
    print("=" * 70)
    
    # Load model
    print("\nLoading YOLOv8 model...")
    model = YOLO('yolov8n-seg.pt')
    print("[OK] Model loaded!")
    
    # Run inference
    print(f"\nRunning inference...")
    results = model.predict(
        source=str(image_path),
        conf=conf_threshold,
        iou=0.45,
        save=False,
        verbose=False
    )
    
    result = results[0]
    
    # Load original image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return
    
    # Convert BGR to RGB for processing
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Check if we have detections
    if result.boxes is None or len(result.boxes) == 0:
        print("\n[WARNING] No objects detected!")
        print("[INFO] Try lowering confidence threshold:")
        print(f"  python extract_objects.py {image_path} --conf 0.1")
        return
    
    if result.masks is None:
        print("\n[WARNING] No segmentation masks available!")
        print("[INFO] Using bounding boxes instead...")
        extract_with_boxes(image, result, output_path, background)
        return
    
    print(f"\n[OK] Detected {len(result.boxes)} objects")
    print("-" * 70)
    
    # Extract each object
    extracted_count = 0
    
    for i, (box, mask) in enumerate(zip(result.boxes, result.masks.data)):
        # Get class info
        cls_id = int(box.cls[0].cpu().numpy())
        conf = float(box.conf[0].cpu().numpy())
        class_name = result.names[cls_id]
        
        # Get bounding box
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        
        # Convert mask to numpy
        mask_np = mask.cpu().numpy()
        
        # Resize mask to image size if needed
        if mask_np.shape != image.shape[:2]:
            mask_np = cv2.resize(mask_np.astype(np.float32), 
                                (image.shape[1], image.shape[0]))
        
        # Create binary mask
        binary_mask = (mask_np > 0.5).astype(np.uint8)
        
        # Extract object using mask
        if background == 'transparent':
            # Create RGBA image with transparency
            extracted = image_rgb.copy()
            alpha_channel = binary_mask * 255
            extracted_rgba = np.dstack([extracted, alpha_channel])
            
            # Crop to bounding box with padding
            padding = 10
            x1_crop = max(0, x1 - padding)
            y1_crop = max(0, y1 - padding)
            x2_crop = min(image.shape[1], x2 + padding)
            y2_crop = min(image.shape[0], y2 + padding)
            
            cropped = extracted_rgba[y1_crop:y2_crop, x1_crop:x2_crop]
            
            # Save as PNG (supports transparency)
            output_file = output_path / f"object_{i+1:03d}_{class_name}_{conf:.2f}.png"
            cv2.imwrite(str(output_file), cv2.cvtColor(cropped, cv2.COLOR_RGBA2BGRA))
            
        elif background == 'white':
            # White background
            extracted = image_rgb.copy()
            extracted[binary_mask == 0] = [255, 255, 255]
            
            # Crop to bounding box
            padding = 10
            x1_crop = max(0, x1 - padding)
            y1_crop = max(0, y1 - padding)
            x2_crop = min(image.shape[1], x2 + padding)
            y2_crop = min(image.shape[0], y2 + padding)
            
            cropped = extracted[y1_crop:y2_crop, x1_crop:x2_crop]
            
            output_file = output_path / f"object_{i+1:03d}_{class_name}_{conf:.2f}.jpg"
            cv2.imwrite(str(output_file), cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
            
        elif background == 'black':
            # Black background
            extracted = image_rgb.copy()
            extracted[binary_mask == 0] = [0, 0, 0]
            
            # Crop to bounding box
            padding = 10
            x1_crop = max(0, x1 - padding)
            y1_crop = max(0, y1 - padding)
            x2_crop = min(image.shape[1], x2 + padding)
            y2_crop = min(image.shape[0], y2 + padding)
            
            cropped = extracted[y1_crop:y2_crop, x1_crop:x2_crop]
            
            output_file = output_path / f"object_{i+1:03d}_{class_name}_{conf:.2f}.jpg"
            cv2.imwrite(str(output_file), cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
            
        else:  # original
            # Keep original background
            extracted = image_rgb.copy()
            
            # Crop to bounding box
            padding = 10
            x1_crop = max(0, x1 - padding)
            y1_crop = max(0, y1 - padding)
            x2_crop = min(image.shape[1], x2 + padding)
            y2_crop = min(image.shape[0], y2 + padding)
            
            cropped = extracted[y1_crop:y2_crop, x1_crop:x2_crop]
            
            output_file = output_path / f"object_{i+1:03d}_{class_name}_{conf:.2f}.jpg"
            cv2.imwrite(str(output_file), cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
        
        # Also save the mask separately
        mask_file = output_path / f"object_{i+1:03d}_{class_name}_mask.png"
        cv2.imwrite(str(mask_file), binary_mask * 255)
        
        extracted_count += 1
        print(f"  [{i+1:3d}] {class_name:20s} (conf: {conf:.2f}) -> {output_file.name}")
    
    print("-" * 70)
    print(f"\n[SUCCESS] Extracted {extracted_count} objects to: {output_path}")
    print(f"  - Individual object images: {extracted_count} files")
    print(f"  - Mask files: {extracted_count} files")
    print("=" * 70)


def extract_with_boxes(image, result, output_path, background):
    """Extract objects using bounding boxes when masks are not available."""
    print(f"\n[INFO] Extracting {len(result.boxes)} objects using bounding boxes...")
    
    for i, box in enumerate(result.boxes):
        cls_id = int(box.cls[0].cpu().numpy())
        conf = float(box.conf[0].cpu().numpy())
        class_name = result.names[cls_id]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        
        # Crop to bounding box
        padding = 10
        x1_crop = max(0, x1 - padding)
        y1_crop = max(0, y1 - padding)
        x2_crop = min(image.shape[1], x2 + padding)
        y2_crop = min(image.shape[0], y2 + padding)
        
        cropped = image[y1_crop:y2_crop, x1_crop:x2_crop]
        
        output_file = output_path / f"object_{i+1:03d}_{class_name}_{conf:.2f}.jpg"
        cv2.imwrite(str(output_file), cropped)
        
        print(f"  [{i+1:3d}] {class_name:20s} (conf: {conf:.2f}) -> {output_file.name}")
    
    print(f"\n[SUCCESS] Extracted {len(result.boxes)} objects to: {output_path}")


def create_separated_image(image_path: str, output_dir: str = 'separated_objects', 
                          conf_threshold: float = 0.25):
    """
    Create an image with each object separated on a grid.
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return
    
    print("=" * 70)
    print("Creating Separated Objects Image")
    print("=" * 70)
    
    # Load model and run inference
    model = YOLO('yolov8n-seg.pt')
    results = model.predict(
        source=str(image_path),
        conf=conf_threshold,
        iou=0.45,
        save=False,
        verbose=False
    )
    
    result = results[0]
    image = cv2.imread(str(image_path))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    if result.boxes is None or len(result.boxes) == 0:
        print("[WARNING] No objects detected!")
        return
    
    if result.masks is None:
        print("[WARNING] No masks available!")
        return
    
    # Calculate grid size
    num_objects = len(result.boxes)
    cols = int(np.ceil(np.sqrt(num_objects)))
    rows = int(np.ceil(num_objects / cols))
    
    # Create grid image
    grid_size = 300
    grid_image = np.ones((rows * grid_size, cols * grid_size, 3), dtype=np.uint8) * 255
    
    for i, (box, mask) in enumerate(zip(result.boxes, result.masks.data)):
        cls_id = int(box.cls[0].cpu().numpy())
        class_name = result.names[cls_id]
        
        # Get mask
        mask_np = mask.cpu().numpy()
        if mask_np.shape != image.shape[:2]:
            mask_np = cv2.resize(mask_np.astype(np.float32), 
                                (image.shape[1], image.shape[0]))
        binary_mask = (mask_np > 0.5).astype(np.uint8)
        
        # Extract object
        extracted = image_rgb.copy()
        extracted[binary_mask == 0] = [255, 255, 255]  # White background
        
        # Resize to fit grid
        resized = cv2.resize(extracted, (grid_size, grid_size))
        
        # Place in grid
        row = i // cols
        col = i % cols
        y_start = row * grid_size
        x_start = col * grid_size
        grid_image[y_start:y_start+grid_size, x_start:x_start+grid_size] = resized
    
    # Save grid
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    grid_file = output_path / f"{image_path.stem}_separated_grid.jpg"
    cv2.imwrite(str(grid_file), cv2.cvtColor(grid_image, cv2.COLOR_RGB2BGR))
    
    print(f"[SUCCESS] Separated grid saved to: {grid_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Extract individual objects from image',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract objects with transparent background
  python extract_objects.py image.jpg
  
  # Extract with white background
  python extract_objects.py image.jpg --background white
  
  # Extract with lower confidence threshold
  python extract_objects.py image.jpg --conf 0.1
  
  # Create separated grid image
  python extract_objects.py image.jpg --grid
        """
    )
    
    parser.add_argument('image', type=str, help='Path to input image')
    parser.add_argument('--output', type=str, default='extracted_objects',
                       help='Output directory (default: extracted_objects)')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Confidence threshold (default: 0.25)')
    parser.add_argument('--background', type=str, default='transparent',
                       choices=['transparent', 'white', 'black', 'original'],
                       help='Background type (default: transparent)')
    parser.add_argument('--grid', action='store_true',
                       help='Also create a grid image with all objects')
    
    args = parser.parse_args()
    
    # Extract objects
    extract_objects(args.image, args.output, args.conf, args.background)
    
    # Create grid if requested
    if args.grid:
        print("\n")
        create_separated_image(args.image, args.output, args.conf)

