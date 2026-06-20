"""
Test Inference Script
Quick test script using pretrained model and demo image.
"""

from pathlib import Path
from ultralytics import YOLO
from utils.visualization import visualize_segmentation, create_colored_mask
import cv2


def test_with_demo_image():
    """Test inference using the demo image created by demo.py"""
    print("=" * 60)
    print("Testing Inference with Demo Image")
    print("=" * 60)
    
    # Check if demo image exists
    demo_image_path = Path('demo_image.jpg')
    if not demo_image_path.exists():
        print("Demo image not found. Creating one...")
        from demo import create_demo_image
        demo_image = create_demo_image()
        cv2.imwrite(str(demo_image_path), demo_image)
        print(f"[OK] Created: {demo_image_path}")
    
    # Load pretrained model
    print("\nLoading pretrained YOLOv8n-seg model...")
    model = YOLO('yolov8n-seg.pt')
    
    # Run inference
    print(f"Running inference on: {demo_image_path}")
    results = model.predict(
        source=str(demo_image_path),
        conf=0.25,
        iou=0.45,
        save=False,
        verbose=False
    )
    
    result = results[0]
    
    # Load image
    image = cv2.imread(str(demo_image_path))
    
    # Visualize
    print("Creating visualizations...")
    annotated = visualize_segmentation(image, result, show_labels=True, show_conf=True)
    cv2.imwrite('test_result_annotated.jpg', annotated)
    print("[OK] Saved: test_result_annotated.jpg")
    
    if result.masks is not None:
        mask_image = create_colored_mask(image, result)
        cv2.imwrite('test_result_mask.jpg', mask_image)
        print("[OK] Saved: test_result_mask.jpg")
    
    # Print results
    if result.boxes is not None and len(result.boxes) > 0:
        print(f"\n[OK] Detected {len(result.boxes)} objects:")
        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            class_name = result.names[cls_id]
            print(f"  {i+1}. {class_name} (confidence: {conf:.2f})")
    else:
        print("\n[WARNING] No objects detected")
    
    print("\n" + "=" * 60)
    print("Test complete! Check test_result_*.jpg files")
    print("=" * 60)


def test_with_custom_image(image_path: str):
    """Test inference on a custom image"""
    image_path = Path(image_path)
    
    if not image_path.exists():
        print(f"[ERROR] Image not found at {image_path}")
        print("\n[INFO] Try:")
        print("   python test_inference.py  # Uses demo image")
        return
    
    print("=" * 60)
    print(f"Testing Inference on: {image_path}")
    print("=" * 60)
    
    # Load pretrained model
    model = YOLO('yolov8n-seg.pt')
    
    # Run inference
    results = model.predict(
        source=str(image_path),
        conf=0.25,
        iou=0.45,
        save=True,
        project='test_results',
        name='custom',
        exist_ok=True
    )
    
    result = results[0]
    
    if result.boxes is not None and len(result.boxes) > 0:
        print(f"\n[OK] Detected {len(result.boxes)} objects")
    else:
        print("\n[WARNING] No objects detected")
    
    print(f"\n[OK] Results saved to: test_results/custom/")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Test inference with pretrained model')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to custom image (optional, uses demo image if not provided)')
    
    args = parser.parse_args()
    
    if args.image:
        test_with_custom_image(args.image)
    else:
        test_with_demo_image()

