# How to Use Your Own Image

## 🖼️ Quick Methods

### Method 1: Simple Script (Easiest)
```bash
python use_your_image.py path/to/your/image.jpg
```

**Examples:**
```bash
# Relative path
python use_your_image.py my_photo.jpg

# Absolute path (Windows)
python use_your_image.py D:/images/picture.png
python use_your_image.py C:/Users/YourName/Pictures/image.jpg

# Absolute path (Linux/Mac)
python use_your_image.py /home/user/images/photo.jpg
```

### Method 2: Using Demo Script
```bash
python demo.py --image path/to/your/image.jpg
```

### Method 3: Using Inference Script
```bash
python inference.py --model yolov8n-seg.pt --source path/to/your/image.jpg
```

### Method 4: Quick Start Script
```bash
python quick_start.py infer --model yolov8n-seg.pt --source path/to/your/image.jpg
```

## 📝 Step-by-Step Guide

1. **Place your image** in an accessible location
   - You can use any folder: `C:/Users/YourName/Pictures/`
   - Or in the project folder: `D:/DLCV/`

2. **Run the script** with your image path:
   ```bash
   python use_your_image.py "C:/Users/YourName/Pictures/my_image.jpg"
   ```

3. **Check results** in the `results/` folder:
   - `your_image_annotated.jpg` - Image with bounding boxes and labels
   - `your_image_mask.jpg` - Image with colored mask overlay

## 🎯 What You'll Get

After running inference on your image, you'll get:

1. **Annotated Image** - Shows:
   - Bounding boxes around detected objects
   - Class labels (person, car, dog, etc.)
   - Confidence scores

2. **Mask Overlay** - Shows:
   - Colored segmentation masks
   - Overlay on original image

3. **Console Output** - Shows:
   - Number of objects detected
   - List of detected classes with confidence scores
   - Bounding box coordinates

## 💡 Tips

### Using Paths with Spaces
If your path has spaces, use quotes:
```bash
python use_your_image.py "C:/Users/My Name/Pictures/my image.jpg"
```

### Supported Image Formats
- `.jpg` / `.jpeg`
- `.png`
- `.bmp`
- `.tiff` / `.tif`

### Adjusting Detection Sensitivity
Edit `use_your_image.py` to change:
- `conf=0.25` - Lower (0.1) for more detections, Higher (0.5) for fewer false positives
- `iou=0.45` - IoU threshold for non-maximum suppression

## 🔍 Example Output

```
============================================================
Processing Your Image with YOLOv8 Instance Segmentation
============================================================
Image: my_photo.jpg
Output: results
============================================================

Loading YOLOv8 model...
[OK] Model loaded!

Running inference on: my_photo.jpg...

Creating visualizations...
[OK] Saved annotated image: results/my_photo_annotated.jpg
[OK] Saved mask overlay: results/my_photo_mask.jpg

============================================================
[OK] Detected 3 objects:
------------------------------------------------------------
  1. person                | Confidence: 0.89 | Box: (120,50) to (350,600)
  2. dog                   | Confidence: 0.76 | Box: (400,300) to (550,500)
  3. car                   | Confidence: 0.92 | Box: (50,200) to (300,400)
============================================================

[SUCCESS] Results saved to: results
  - Annotated: results/my_photo_annotated.jpg
  - Mask: results/my_photo_mask.jpg
============================================================
```

## 🚀 Quick Test

Test with the demo image first:
```bash
python use_your_image.py demo_image.jpg
```

Then use your own image:
```bash
python use_your_image.py your_image.jpg
```

## ❓ Troubleshooting

### "Image not found" Error
- Check the path is correct
- Use absolute path instead of relative
- Make sure file extension is correct (.jpg, .png, etc.)

### "Could not read image" Error
- Image file might be corrupted
- Try opening the image in an image viewer first
- Convert to .jpg or .png format

### No Objects Detected
- The model detects 80 common object classes (COCO dataset)
- Try lowering confidence threshold in the script
- Make sure image contains recognizable objects

## 📚 More Options

For advanced usage, see:
- `README.md` - Full documentation
- `example_usage.py` - Code examples
- `config.yaml` - Configuration options

