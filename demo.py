"""
Demo script to test YOLOv8 instance segmentation with a pretrained model.
This script downloads a pretrained model and runs inference on a sample image.
"""

from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np
from utils.visualization import visualize_segmentation, create_colored_mask


def demo_pretrained_model():
    """
    Demo using pretrained YOLOv8 segmentation model.
    This works without any training - uses COCO pretrained weights.
    """
    print("=" * 60)
    print("YOLOv8 Instance Segmentation - Demo")
    print("=" * 60)
    print("This demo uses a pretrained YOLOv8 model on COCO dataset.")
    print("It can detect and segment 80 common object classes.")
    print("=" * 60)
    
    # Load pretrained model (will download if not present)
    print("\nLoading pretrained YOLOv8n-seg model...")
    model = YOLO('yolov8n-seg.pt')
    print("Model loaded successfully!")
    
    # Create a demo image (or use your own)
    print("\nCreating demo image...")
    demo_image = create_demo_image()
    
    # Save demo image
    demo_path = Path('demo_image.jpg')
    cv2.imwrite(str(demo_path), demo_image)
    print(f"Demo image saved to: {demo_path}")
    
    # Run inference
    print("\nRunning inference...")
    results = model.predict(
        source=str(demo_path),
        conf=0.25,
        iou=0.45,
        save=False,
        verbose=False
    )
    
    result = results[0]
    
    # Visualize results
    print("Visualizing results...")
    
    # Method 1: Annotated image with boxes and labels
    annotated = visualize_segmentation(
        demo_image.copy(),
        result,
        show_labels=True,
        show_conf=True
    )
    cv2.imwrite('demo_result_annotated.jpg', annotated)
    print("✓ Saved: demo_result_annotated.jpg")
    
    # Method 2: Colored mask overlay
    if result.masks is not None:
        mask_image = create_colored_mask(demo_image, result, alpha=0.5)
        cv2.imwrite('demo_result_mask.jpg', mask_image)
        print("✓ Saved: demo_result_mask.jpg")
    
    # Print detection summary
    if result.boxes is not None and len(result.boxes) > 0:
        print(f"\nDetected {len(result.boxes)} objects:")
        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            class_name = result.names[cls_id]
            print(f"  {i+1}. {class_name} (confidence: {conf:.2f})")
    else:
        print("\nNo objects detected. Try with a different image.")
    
    print("\n" + "=" * 60)
    print("Demo complete! Check the generated images.")
    print("=" * 60)
    
    return results


def create_demo_image():
    """
    Create a simple demo image with geometric shapes.
    In practice, you would use your own images.
    """
    # Create a 640x640 image
    image = np.ones((640, 640, 3), dtype=np.uint8) * 255
    
    # Draw some shapes (these won't be detected, but shows the pipeline)
    # Draw a rectangle
    cv2.rectangle(image, (100, 100), (300, 300), (0, 255, 0), -1)
    
    # Draw a circle
    cv2.circle(image, (450, 200), 80, (255, 0, 0), -1)
    
    # Draw an ellipse
    cv2.ellipse(image, (320, 450), (120, 80), 45, 0, 360, (0, 0, 255), -1)
    
    # Add some text
    cv2.putText(image, "Demo Image", (200, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    return image


def demo_with_custom_image(image_path: str):
    """
    Run demo on a custom image.
    
    Args:
        image_path: Path to your image
    """
    if not Path(image_path).exists():
        print(f"Error: Image not found at {image_path}")
        return
    
    print("=" * 60)
    print("YOLOv8 Instance Segmentation - Custom Image Demo")
    print("=" * 60)
    
    # Load pretrained model
    model = YOLO('yolov8n-seg.pt')
    
    # Run inference
    results = model.predict(
        source=image_path,
        conf=0.25,
        iou=0.45,
        save=True,
        project='demo_results',
        name='custom_image'
    )
    
    result = results[0]
    
    # Load and visualize
    image = cv2.imread(image_path)
    annotated = visualize_segmentation(image, result, show_labels=True, show_conf=True)
    
    output_path = Path('demo_results') / 'custom_image' / f'{Path(image_path).stem}_annotated.jpg'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)
    
    print(f"\nResults saved to: {output_path}")
    
    if result.boxes is not None and len(result.boxes) > 0:
        print(f"\nDetected {len(result.boxes)} objects:")
        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls[0].cpu().numpy())
            conf = float(box.conf[0].cpu().numpy())
            class_name = result.names[cls_id]
            print(f"  {i+1}. {class_name} (confidence: {conf:.2f})")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='YOLOv8 Instance Segmentation Demo')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to custom image (optional)')
    
    args = parser.parse_args()
    
    if args.image:
        demo_with_custom_image(args.image)
    else:
        demo_pretrained_model()

