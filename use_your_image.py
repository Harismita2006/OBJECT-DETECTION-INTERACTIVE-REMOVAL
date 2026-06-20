"""
Simple script to run inference on your own image.
Just update the image path and run!
"""

from pathlib import Path
from ultralytics import YOLO
from utils.visualization import visualize_segmentation, create_colored_mask
import cv2
import sys


def process_your_image(image_path: str, output_dir: str = 'results'):
    """
    Process your own image with YOLOv8 instance segmentation.
    
    Args:
        image_path: Path to your image file
        output_dir: Directory to save results
    """
    image_path = Path(image_path)
    
    # Check if image exists
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        print("\n[INFO] Please provide the correct path to your image.")
        print("Example:")
        print("  python use_your_image.py path/to/your/image.jpg")
        print("  python use_your_image.py D:/images/my_photo.jpg")
        return
    
    print("=" * 60)
    print("Processing Your Image with YOLOv8 Instance Segmentation")
    print("=" * 60)
    print(f"Image: {image_path}")
    print(f"Output: {output_dir}")
    print("=" * 60)
    
    # Load pretrained model (downloads automatically if not present)
    print("\nLoading YOLOv8 model...")
    model = YOLO('yolov8n-seg.pt')
    print("[OK] Model loaded!")
    
    # Run inference
    print(f"\nRunning inference on: {image_path.name}...")
    results = model.predict(
        source=str(image_path),
        conf=0.25,      # Confidence threshold
        iou=0.45,       # IoU threshold for NMS
        save=False,     # We'll save manually with custom visualization
        verbose=False
    )
    
    result = results[0]
    
    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Create visualizations
    print("\nCreating visualizations...")
    
    # 1. Annotated image with boxes and labels
    annotated = visualize_segmentation(
        image.copy(),
        result,
        show_labels=True,
        show_conf=True,
        line_width=2
    )
    annotated_output = output_path / f"{image_path.stem}_annotated.jpg"
    cv2.imwrite(str(annotated_output), annotated)
    print(f"[OK] Saved annotated image: {annotated_output}")
    
    # 2. Colored mask overlay
    if result.masks is not None:
        mask_image = create_colored_mask(image, result, alpha=0.5)
        mask_output = output_path / f"{image_path.stem}_mask.jpg"
        cv2.imwrite(str(mask_output), mask_image)
        print(f"[OK] Saved mask overlay: {mask_output}")
    
    # Print detection summary
    print("\n" + "=" * 60)
    if result.boxes is not None and len(result.boxes) > 0:
        print(f"[OK] Detected {len(result.boxes)} objects:")
        print("-" * 60)
        for i, box in enumerate(result.boxes, 1):
            cls_id = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            class_name = result.names[cls_id]
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            print(f"  {i}. {class_name:20s} | Confidence: {conf:.2f} | Box: ({x1},{y1}) to ({x2},{y2})")
    else:
        print("[WARNING] No objects detected")
        print("\n[INFO] Try:")
        print("  - Lower confidence threshold (currently 0.25)")
        print("  - Check if image contains common objects (person, car, dog, etc.)")
    
    print("=" * 60)
    print(f"\n[SUCCESS] Results saved to: {output_path}")
    print(f"  - Annotated: {annotated_output}")
    if result.masks is not None:
        print(f"  - Mask: {mask_output}")
    print("=" * 60)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("=" * 60)
        print("YOLOv8 Instance Segmentation - Use Your Own Image")
        print("=" * 60)
        print("\nUsage:")
        print("  python use_your_image.py <path_to_your_image>")
        print("\nExamples:")
        print("  python use_your_image.py my_photo.jpg")
        print("  python use_your_image.py D:/images/picture.png")
        print("  python use_your_image.py C:/Users/YourName/Pictures/image.jpg")
        print("\nSupported formats: .jpg, .jpeg, .png, .bmp, .tiff")
        print("=" * 60)
        
        # Show example with demo image if it exists
        demo_image = Path('demo_image.jpg')
        if demo_image.exists():
            print("\n[TIP] Example with demo image:")
            print(f"  python use_your_image.py {demo_image}")
            print("\nTo use your own image, provide the path as an argument.")
        else:
            print("\n[TIP] Provide image path as argument:")
            print("  python use_your_image.py path/to/your/image.jpg")
    else:
        image_path = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else 'results'
        process_your_image(image_path, output_dir)

