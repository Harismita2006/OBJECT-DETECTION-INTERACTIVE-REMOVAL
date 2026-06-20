# Quick Start Guide

## 🚀 Getting Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Test with Pretrained Model
```bash
# Run demo (downloads model automatically)
python demo.py

# Or test inference
python test_inference.py
```

### Step 3: Use Your Own Data

#### Option A: Quick Inference (No Training Needed)
```bash
# Use pretrained model on your image
python demo.py --image path/to/your/image.jpg

# Or use inference script
python inference.py --model yolov8n-seg.pt --source path/to/your/image.jpg
```

#### Option B: Train Your Own Model

1. **Create Dataset Structure:**
```bash
python setup_dataset.py datasets/my_dataset --sample
```

2. **Add Your Data:**
   - Put images in `datasets/my_dataset/train/images/` and `datasets/my_dataset/val/images/`
   - Create label files (.txt) in `datasets/my_dataset/train/labels/` and `datasets/my_dataset/val/labels/`

3. **Train:**
```bash
python quick_start.py train --dataset datasets/my_dataset --epochs 50
```

4. **Use Trained Model:**
```bash
python inference.py --model runs/segment/quick_start/weights/best.pt --source image.jpg
```

## 📋 Common Commands

### Training
```bash
# Quick training
python quick_start.py train --dataset datasets/my_dataset --epochs 50

# Full training with config
python train.py --config config.yaml

# Resume training
python train.py --config config.yaml --resume runs/segment/train/weights/last.pt
```

### Inference
```bash
# Single image
python inference.py --model model.pt --source image.jpg

# Video
python inference.py --model model.pt --source video.mp4

# Directory of images
python inference.py --model model.pt --source images_folder/

# Quick inference (simpler)
python quick_start.py infer --model model.pt --source image.jpg
```

### Testing
```bash
# Test with demo image
python test_inference.py

# Test with custom image
python test_inference.py --image path/to/image.jpg

# Run full demo
python demo.py
```

## 🛠️ Troubleshooting

### Error: "Dataset path does not exist"
**Solution:** Create dataset structure first:
```bash
python setup_dataset.py datasets/your_dataset
```

### Error: "Source path does not exist"
**Solution:** 
- Check file path is correct
- Use absolute path: `python inference.py --model model.pt --source D:/path/to/image.jpg`
- Test with demo: `python demo.py`

### Error: "Model file does not exist"
**Solution:**
- Train a model first: `python quick_start.py train --dataset datasets/your_dataset`
- Or use pretrained: `python demo.py` (downloads automatically)

### Import Errors (numpy/opencv)
**Solution:** Reinstall compatible versions:
```bash
pip uninstall numpy opencv-python
pip install "numpy>=1.24.0,<2.0.0" "opencv-python>=4.8.0,<5.0.0"
pip install -r requirements.txt
```

## 📁 Dataset Format

Your dataset should follow this structure:
```
datasets/
└── your_dataset/
    ├── train/
    │   ├── images/     # Training images (.jpg, .png, etc.)
    │   └── labels/     # Training labels (.txt files)
    └── val/
        ├── images/     # Validation images
        └── labels/     # Validation labels
```

**Label Format:** Each .txt file should contain:
```
class_id x1 y1 x2 y2 x3 y3 ... xn yn
```
Where coordinates are normalized (0-1) polygon points.

## 🎯 Model Variants

- `yolov8n-seg.pt` - Nano (fastest, smallest)
- `yolov8s-seg.pt` - Small
- `yolov8m-seg.pt` - Medium  
- `yolov8l-seg.pt` - Large
- `yolov8x-seg.pt` - Extra Large (most accurate)

Change model size in `quick_start.py` with `--model` flag (n, s, m, l, x).

## 💡 Tips

1. **Start with pretrained model** - Test inference before training
2. **Use demo.py** - Quick way to test everything works
3. **Small dataset?** - Use `yolov8n-seg.pt` for faster training
4. **GPU available?** - Set `device: "cuda"` in config.yaml
5. **Out of memory?** - Reduce `batch_size` in config.yaml

## 📚 More Help

- See `README.md` for detailed documentation
- Check `example_usage.py` for code examples
- Review `config.yaml` for all configuration options

