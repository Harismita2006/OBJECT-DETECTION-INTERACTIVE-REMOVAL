"""
Quick Start Script for YOLOv8 Instance Segmentation
This script provides a simple way to get started with the project.
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
import torch


def quick_train(dataset_path: str, epochs: int = 50, model_size: str = 'n'):
    """
    Quick training function with minimal configuration.
    
    Args:
        dataset_path: Path to dataset directory
        epochs: Number of training epochs
        model_size: Model size ('n', 's', 'm', 'l', 'x')
    """
    model_name = f'yolov8{model_size}-seg.pt'
    
    print("=" * 60)
    print("YOLOv8 Instance Segmentation - Quick Start Training")
    print("=" * 60)
    print(f"Model: {model_name}")
    print(f"Dataset: {dataset_path}")
    print(f"Epochs: {epochs}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 60)
    
    # Check if dataset exists
    if not Path(dataset_path).exists():
        print(f"\n[ERROR] Dataset path does not exist: {dataset_path}")
        print("\n[INFO] To create the dataset structure, run:")
        print(f"   python setup_dataset.py {dataset_path}")
        print("\nOr manually create the following structure:")
        print("  dataset_path/")
        print("    train/")
        print("      images/")
        print("      labels/")
        print("    val/")
        print("      images/")
        print("      labels/")
        print("\n[TIP] You can also use a pretrained model for inference without training:")
        print("   python demo.py")
        return
    
    # Initialize model
    model = YOLO(model_name)
    
    # Train
    results = model.train(
        data=dataset_path,
        epochs=epochs,
        batch=16,
        imgsz=640,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        project='runs/segment',
        name='quick_start'
    )
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Best model saved at: {model.trainer.best}")
    print(f"\nTo use the model for inference:")
    print(f"  python inference.py --model {model.trainer.best} --source path/to/image.jpg")
    print("=" * 60)


def quick_inference(model_path: str, source: str, output: str = 'results'):
    """
    Quick inference function.
    
    Args:
        model_path: Path to trained model
        source: Path to image, video, or directory
        output: Output directory
    """
    print("=" * 60)
    print("YOLOv8 Instance Segmentation - Quick Inference")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Source: {source}")
    print(f"Output: {output}")
    print("=" * 60)
    
    # Check if model exists
    if not Path(model_path).exists():
        print(f"\n[ERROR] Model file does not exist: {model_path}")
        print("\n[OPTIONS]")
        print("1. Train a model first:")
        print("   python quick_start.py train --dataset datasets/your_dataset")
        print("\n2. Use pretrained model for testing:")
        print("   python demo.py")
        print("\n3. Download pretrained model manually:")
        print("   from ultralytics import YOLO")
        print("   model = YOLO('yolov8n-seg.pt')  # Downloads automatically")
        return
    
    # Check if source exists
    if not Path(source).exists():
        print(f"\n[ERROR] Source path does not exist: {source}")
        print("\n[SUGGESTIONS]")
        print("1. Check if the file path is correct")
        print("2. Use absolute path instead of relative path")
        print("3. For testing, try:")
        print("   python demo.py  # Uses demo image")
        print(f"   python demo.py --image {source}  # If file exists elsewhere")
        return
    
    # Load model
    model = YOLO(model_path)
    
    # Run inference
    results = model.predict(
        source=source,
        conf=0.25,
        iou=0.45,
        save=True,
        project=output,
        name='inference',
        exist_ok=True
    )
    
    print("\n" + "=" * 60)
    print("Inference Complete!")
    print(f"Results saved to: {Path(output) / 'inference'}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='YOLOv8 Instance Segmentation - Quick Start',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick training
  python quick_start.py train --dataset datasets/coco --epochs 50
  
  # Quick inference on image
  python quick_start.py infer --model runs/segment/quick_start/weights/best.pt --source image.jpg
  
  # Quick inference on video
  python quick_start.py infer --model runs/segment/quick_start/weights/best.pt --source video.mp4
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Quick training')
    train_parser.add_argument('--dataset', type=str, required=True,
                             help='Path to dataset directory')
    train_parser.add_argument('--epochs', type=int, default=50,
                             help='Number of training epochs (default: 50)')
    train_parser.add_argument('--model', type=str, default='n',
                             choices=['n', 's', 'm', 'l', 'x'],
                             help='Model size: n=nano, s=small, m=medium, l=large, x=xlarge (default: n)')
    
    # Inference command
    infer_parser = subparsers.add_parser('infer', help='Quick inference')
    infer_parser.add_argument('--model', type=str, required=True,
                             help='Path to trained model (.pt file)')
    infer_parser.add_argument('--source', type=str, required=True,
                             help='Path to image, video, or directory')
    infer_parser.add_argument('--output', type=str, default='results',
                             help='Output directory (default: results)')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        quick_train(args.dataset, args.epochs, args.model)
    elif args.command == 'infer':
        quick_inference(args.model, args.source, args.output)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

