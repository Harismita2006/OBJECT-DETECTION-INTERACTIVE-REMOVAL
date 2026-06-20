"""
YOLOv8 Instance Segmentation Inference Script
This script performs inference on images/videos using a trained YOLOv8 model.
"""

import argparse
import yaml
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np
from utils.visualization import visualize_segmentation, create_colored_mask


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def predict_image(model_path, image_path, output_dir='results', config_path='config.yaml'):
    """
    Perform instance segmentation on a single image.
    
    Args:
        model_path: Path to trained YOLOv8 model
        image_path: Path to input image
        output_dir: Directory to save results
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    inference_cfg = config['inference']
    
    # Load model
    model = YOLO(model_path)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Read image
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    # Perform inference
    results = model.predict(
        source=str(image_path),
        conf=inference_cfg['conf_threshold'],
        iou=inference_cfg['iou_threshold'],
        max_det=inference_cfg['max_det'],
        save=False,
        verbose=False
    )
    
    # Process results
    result = results[0]
    
    # Visualize segmentation
    annotated_image = visualize_segmentation(
        image.copy(),
        result,
        show_labels=inference_cfg['show_labels'],
        show_conf=inference_cfg['show_conf'],
        line_width=inference_cfg['line_width']
    )
    
    # Save annotated image
    output_image_path = output_path / f"{Path(image_path).stem}_result.jpg"
    cv2.imwrite(str(output_image_path), annotated_image)
    print(f"Result saved to: {output_image_path}")
    
    # Save mask if segments are available
    if result.masks is not None:
        mask_image = create_colored_mask(image, result)
        mask_output_path = output_path / f"{Path(image_path).stem}_mask.jpg"
        cv2.imwrite(str(mask_output_path), mask_image)
        print(f"Mask saved to: {mask_output_path}")
    
    # Print detection summary
    if result.boxes is not None:
        num_detections = len(result.boxes)
        print(f"\nDetections: {num_detections}")
        if result.names:
            for cls_id, count in zip(*np.unique(result.boxes.cls.cpu().numpy(), return_counts=True)):
                class_name = result.names[int(cls_id)]
                print(f"  {class_name}: {count}")
    
    return result, annotated_image


def predict_video(model_path, video_path, output_dir='results', config_path='config.yaml'):
    """
    Perform instance segmentation on a video.
    
    Args:
        model_path: Path to trained YOLOv8 model
        video_path: Path to input video
        output_dir: Directory to save results
        config_path: Path to configuration file
    """
    # Load configuration
    config = load_config(config_path)
    inference_cfg = config['inference']
    
    # Load model
    model = YOLO(model_path)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Perform inference on video
    output_video_path = output_path / f"{Path(video_path).stem}_result.mp4"
    
    results = model.predict(
        source=str(video_path),
        conf=inference_cfg['conf_threshold'],
        iou=inference_cfg['iou_threshold'],
        max_det=inference_cfg['max_det'],
        save=True,
        project=str(output_path),
        name='video',
        exist_ok=True
    )
    
    print(f"Result video saved to: {output_path / 'video'}")
    return results


def predict_directory(model_path, image_dir, output_dir='results', config_path='config.yaml'):
    """
    Perform instance segmentation on all images in a directory.
    
    Args:
        model_path: Path to trained YOLOv8 model
        image_dir: Directory containing input images
        output_dir: Directory to save results
        config_path: Path to configuration file
    """
    # Load model
    model = YOLO(model_path)
    
    # Load configuration
    config = load_config(config_path)
    inference_cfg = config['inference']
    
    # Get all image files
    image_dir = Path(image_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    image_files = [f for f in image_dir.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No image files found in {image_dir}")
        return
    
    print(f"Processing {len(image_files)} images...")
    
    # Process each image
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {image_path.name}")
        try:
            predict_image(model_path, image_path, output_dir, config_path)
        except Exception as e:
            print(f"Error processing {image_path.name}: {e}")
    
    print(f"\nAll results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='YOLOv8 Instance Segmentation Inference')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained YOLOv8 model (.pt file)')
    parser.add_argument('--source', type=str, required=True,
                        help='Path to image, video, or directory')
    parser.add_argument('--output', type=str, default='results',
                        help='Output directory (default: results)')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to configuration file (default: config.yaml)')
    
    args = parser.parse_args()
    
    source_path = Path(args.source)
    
    if not source_path.exists():
        print(f"\n[ERROR] Source path does not exist: {args.source}")
        print("\n[SUGGESTIONS]")
        print("1. Check if the file path is correct")
        print("2. Use absolute path instead of relative path")
        print("3. For testing with pretrained model:")
        print("   python demo.py")
        print("   python demo.py --image path/to/your/image.jpg")
        print("\n4. If you have demo_image.jpg from demo.py:")
        print("   python inference.py --model yolov8n-seg.pt --source demo_image.jpg")
        raise FileNotFoundError(f"Source path does not exist: {args.source}")
    
    if source_path.is_file():
        if source_path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}:
            # Single image
            predict_image(args.model, args.source, args.output, args.config)
        elif source_path.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.webm'}:
            # Video
            predict_video(args.model, args.source, args.output, args.config)
        else:
            raise ValueError(f"Unsupported file format: {source_path.suffix}")
    elif source_path.is_dir():
        # Directory of images
        predict_directory(args.model, args.source, args.output, args.config)
    else:
        raise ValueError(f"Invalid source path: {args.source}")


if __name__ == '__main__':
    main()

