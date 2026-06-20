# YOLOv8 Instance Segmentation Project

A complete implementation of instance segmentation using YOLOv8 for computer vision tasks. This project provides training, inference, and visualization tools for instance segmentation on images and videos.

## Features

- 🎯 **YOLOv8 Instance Segmentation**: Full support for YOLOv8 segmentation models
- 🚀 **Easy Training**: Simple configuration-based training pipeline
- 📊 **Comprehensive Inference**: Support for images, videos, and directories
- 🎨 **Advanced Visualization**: Colored masks, contours, and bounding boxes
- ⚙️ **Configurable**: YAML-based configuration for all parameters
- 🔧 **Utilities**: Dataset conversion and validation tools

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- pip package manager

### Setup

1. Clone or download this repository:
```bash
cd DLCV
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Verify installation:
```bash
python -c "from ultralytics import YOLO; print('Installation successful!')"
```

## Project Structure

```
DLCV/
├── config.yaml              # Configuration file for training and inference
├── train.py                 # Training script
├── inference.py             # Inference script
├── example_usage.py         # Example usage demonstrations
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── utils/
│   ├── __init__.py
│   ├── visualization.py    # Visualization utilities
│   └── data_utils.py       # Dataset utilities
└── datasets/               # Your dataset directory (create this)
    └── coco/               # COCO format dataset
        ├── train/
        │   ├── images/
        │   └── labels/
        └── val/
            ├── images/
            └── labels/
```

## Quick Start

### 1. Prepare Your Dataset

Your dataset should be in YOLO format with the following structure:

```
datasets/
└── your_dataset/
    ├── train/
    │   ├── images/        # Training images
    │   └── labels/        # Training labels (.txt files)
    └── val/
        ├── images/        # Validation images
        └── labels/        # Validation labels (.txt files)
```

**Label Format**: Each label file should contain one line per object:
```
class_id x1 y1 x2 y2 x3 y3 ... xn yn
```
Where coordinates are normalized (0-1) polygon points.

**Convert COCO to YOLO format**:
```python
from utils.data_utils import coco_to_yolo_format

coco_to_yolo_format('annotations.json', 'datasets/coco')
```

### 2. Configure Training

Edit `config.yaml` to set your dataset path and training parameters:

```yaml
dataset:
  path: "datasets/your_dataset"  # Update this path

training:
  epochs: 100
  batch_size: 16
  img_size: 640
  device: "cuda"  # or "cpu"
```

### 3. Train the Model

**Using the training script**:
```bash
python train.py --config config.yaml
```

**Resume training from checkpoint**:
```bash
python train.py --config config.yaml --resume runs/segment/train/weights/last.pt
```

**Using Python directly**:
```python
from ultralytics import YOLO

model = YOLO('yolov8n-seg.pt')  # or yolov8s-seg.pt, yolov8m-seg.pt, etc.
model.train(data='datasets/your_dataset', epochs=100, batch=16, imgsz=640)
```

### 4. Run Inference

**On a single image**:
```bash
python inference.py --model runs/segment/train/weights/best.pt --source path/to/image.jpg --output results
```

**On a video**:
```bash
python inference.py --model runs/segment/train/weights/best.pt --source path/to/video.mp4 --output results
```

**On a directory of images**:
```bash
python inference.py --model runs/segment/train/weights/best.pt --source path/to/images/ --output results
```

**Using Python directly**:
```python
from ultralytics import YOLO

model = YOLO('runs/segment/train/weights/best.pt')
results = model.predict(source='path/to/image.jpg', conf=0.25, save=True)
```

## Model Variants

YOLOv8 provides several model sizes for instance segmentation:

- `yolov8n-seg.pt` - Nano (fastest, smallest)
- `yolov8s-seg.pt` - Small
- `yolov8m-seg.pt` - Medium
- `yolov8l-seg.pt` - Large
- `yolov8x-seg.pt` - Extra Large (most accurate)

Choose based on your speed/accuracy requirements.

## Configuration Options

### Training Configuration

Edit `config.yaml` to customize:

- **Model**: Choose model size (nano, small, medium, large, xlarge)
- **Training**: Epochs, batch size, image size, device
- **Hyperparameters**: Learning rate, momentum, weight decay, etc.
- **Augmentation**: HSV, rotation, translation, scale, mosaic, mixup, etc.
- **Inference**: Confidence threshold, IoU threshold, visualization options

### Key Parameters

- `epochs`: Number of training epochs
- `batch_size`: Batch size (adjust based on GPU memory)
- `img_size`: Input image size (640 is standard)
- `conf_threshold`: Minimum confidence for detections (0.25 default)
- `iou_threshold`: IoU threshold for NMS (0.45 default)

## Visualization

The project includes several visualization utilities:

```python
from utils.visualization import visualize_segmentation, create_colored_mask, draw_segmentation_contours

# Annotated image with boxes and labels
annotated = visualize_segmentation(image, result, show_labels=True, show_conf=True)

# Colored mask overlay
mask_image = create_colored_mask(image, result, alpha=0.5)

# Contour visualization
contour_image = draw_segmentation_contours(image, result, contour_thickness=2)
```

## Dataset Utilities

### Validate Dataset Structure

```python
from utils.data_utils import validate_dataset

validate_dataset('datasets/your_dataset')
```

### Create Dataset YAML

```python
from utils.data_utils import create_dataset_yaml

class_names = ['person', 'car', 'bicycle', 'dog', 'cat']
create_dataset_yaml('datasets/your_dataset', class_names, 'dataset.yaml')
```

### Convert COCO to YOLO Format

```python
from utils.data_utils import coco_to_yolo_format

coco_to_yolo_format('annotations.json', 'datasets/coco')
```

## Training Tips

1. **Start with a pretrained model**: Always use a pretrained YOLOv8 model
2. **Adjust batch size**: Reduce if you get out-of-memory errors
3. **Use data augmentation**: Enable mosaic, mixup for better generalization
4. **Monitor training**: Check TensorBoard logs in `runs/segment/train/`
5. **Early stopping**: Configure patience in config.yaml to prevent overfitting
6. **Learning rate**: Start with default (0.01) and adjust if needed

## Inference Tips

1. **Confidence threshold**: Lower (0.1-0.2) for more detections, higher (0.3-0.5) for fewer false positives
2. **IoU threshold**: Lower (0.3-0.4) for overlapping objects, higher (0.5-0.6) for cleaner results
3. **Image size**: Match training size for best results, or use larger for better accuracy
4. **Batch processing**: Process multiple images at once for efficiency

## Output Structure

After training, results are saved in:

```
runs/segment/train/
├── weights/
│   ├── best.pt          # Best model (lowest validation loss)
│   └── last.pt          # Last checkpoint
├── results.png          # Training curves
├── confusion_matrix.png
├── F1_curve.png
├── PR_curve.png
└── args.yaml            # Training arguments
```

## Model Evaluation

Evaluate your trained model:

```python
from ultralytics import YOLO

model = YOLO('runs/segment/train/weights/best.pt')
metrics = model.val(data='datasets/your_dataset')

print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")
print(f"mAP50 (mask): {metrics.seg.map50}")
print(f"mAP50-95 (mask): {metrics.seg.map}")
```

## Export Models

Export to different formats for deployment:

```python
from ultralytics import YOLO

model = YOLO('runs/segment/train/weights/best.pt')

# Export to ONNX
model.export(format='onnx')

# Export to TensorRT (requires CUDA)
model.export(format='engine', device=0)

# Export to CoreML (for iOS)
model.export(format='coreml')
```

## Troubleshooting

### Out of Memory Errors
- Reduce `batch_size` in config.yaml
- Reduce `img_size` (e.g., from 640 to 416)
- Use a smaller model (yolov8n-seg.pt instead of yolov8x-seg.pt)

### Poor Detection Results
- Check dataset quality and annotations
- Increase training epochs
- Adjust confidence and IoU thresholds
- Try data augmentation
- Use a larger model variant

### Slow Training/Inference
- Use GPU (CUDA) instead of CPU
- Reduce image size
- Use a smaller model variant
- Reduce batch size

## Examples

See `example_usage.py` for complete examples of:
- Training a model
- Running inference on images/videos
- Real-time webcam inference
- Model export
- Model validation

## License

This project uses YOLOv8 from Ultralytics, which is licensed under AGPL-3.0.

## References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)
- [YOLOv8 Paper](https://arxiv.org/abs/2304.00501)

## Support

For issues and questions:
1. Check the [Ultralytics YOLOv8 documentation](https://docs.ultralytics.com/)
2. Review the example scripts in `example_usage.py`
3. Check configuration in `config.yaml`

---

**Happy Training! 🚀**

