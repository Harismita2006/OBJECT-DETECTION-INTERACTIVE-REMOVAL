"""
Example usage scripts for YOLOv8 Instance Segmentation
This file demonstrates how to use the training and inference scripts.
"""

from ultralytics import YOLO
from pathlib import Path
import cv2
from utils.visualization import visualize_segmentation, create_colored_mask


def example_train():
    """Example: Train a YOLOv8 instance segmentation model."""
    print("Example: Training YOLOv8 Instance Segmentation Model")
    print("-" * 50)
    
    # Initialize model (using nano version for faster training)
    model = YOLO('yolov8n-seg.pt')
    
    # Train the model
    results = model.train(
        data='datasets/coco',  # Path to your dataset
        epochs=50,
        batch=16,
        imgsz=640,
        device='cuda',  # or 'cpu'
        project='runs/segment',
        name='example_train'
    )
    
    print(f"Training completed! Best model: {results}")


def example_inference_image():
    """Example: Run inference on a single image."""
    print("Example: Inference on Single Image")
    print("-" * 50)
    
    # Load trained model
    model = YOLO('runs/segment/example_train/weights/best.pt')
    
    # Run inference
    results = model.predict(
        source='path/to/image.jpg',
        conf=0.25,
        iou=0.45,
        save=True
    )
    
    # Visualize results
    result = results[0]
    image = cv2.imread('path/to/image.jpg')
    
    # Method 1: Use built-in visualization
    annotated = visualize_segmentation(image, result)
    cv2.imwrite('result_annotated.jpg', annotated)
    
    # Method 2: Create colored mask
    mask_image = create_colored_mask(image, result)
    cv2.imwrite('result_mask.jpg', mask_image)
    
    print("Inference completed! Check result_annotated.jpg and result_mask.jpg")


def example_inference_video():
    """Example: Run inference on a video."""
    print("Example: Inference on Video")
    print("-" * 50)
    
    # Load trained model
    model = YOLO('runs/segment/example_train/weights/best.pt')
    
    # Run inference on video
    results = model.predict(
        source='path/to/video.mp4',
        conf=0.25,
        iou=0.45,
        save=True,
        project='results',
        name='video_inference'
    )
    
    print("Video inference completed!")


def example_inference_webcam():
    """Example: Real-time inference using webcam."""
    print("Example: Real-time Webcam Inference")
    print("-" * 50)
    
    # Load trained model
    model = YOLO('runs/segment/example_train/weights/best.pt')
    
    # Run inference on webcam (0 for default camera)
    results = model.predict(
        source=0,
        conf=0.25,
        iou=0.45,
        show=True,
        stream=True
    )
    
    # Process stream
    for result in results:
        # Results are automatically displayed
        pass


def example_export_model():
    """Example: Export model to different formats."""
    print("Example: Export Model")
    print("-" * 50)
    
    # Load trained model
    model = YOLO('runs/segment/example_train/weights/best.pt')
    
    # Export to ONNX
    model.export(format='onnx')
    print("Exported to ONNX format")
    
    # Export to TensorRT
    # model.export(format='engine', device=0)
    # print("Exported to TensorRT format")
    
    # Export to CoreML
    # model.export(format='coreml')
    # print("Exported to CoreML format")


def example_validate_model():
    """Example: Validate model on validation set."""
    print("Example: Model Validation")
    print("-" * 50)
    
    # Load trained model
    model = YOLO('runs/segment/example_train/weights/best.pt')
    
    # Validate on validation set
    metrics = model.val(
        data='datasets/coco',
        conf=0.25,
        iou=0.45
    )
    
    print(f"mAP50: {metrics.box.map50}")
    print(f"mAP50-95: {metrics.box.map}")
    print(f"mAP50 (mask): {metrics.seg.map50}")
    print(f"mAP50-95 (mask): {metrics.seg.map}")


if __name__ == '__main__':
    print("YOLOv8 Instance Segmentation - Example Usage")
    print("=" * 50)
    print("\nAvailable examples:")
    print("1. example_train() - Train a model")
    print("2. example_inference_image() - Inference on image")
    print("3. example_inference_video() - Inference on video")
    print("4. example_inference_webcam() - Real-time webcam")
    print("5. example_export_model() - Export model")
    print("6. example_validate_model() - Validate model")
    print("\nUncomment the function you want to run below:")
    
    # Uncomment the example you want to run:
    # example_train()
    # example_inference_image()
    # example_inference_video()
    # example_inference_webcam()
    # example_export_model()
    # example_validate_model()

