# Extract Objects from Your Own Image - Quick Guide

## 🚀 Simple Steps

### Step 1: Place Your Image
Put your image file in the project folder (D:\DLCV) or note its full path.

### Step 2: Run the Script

**If your image is in the project folder:**
```bash
python extract_objects.py my_image.jpg
```

**If your image is elsewhere, use full path:**
```bash
python extract_objects.py "D:/Pictures/my_photo.jpg"
python extract_objects.py "C:/Users/YourName/Desktop/image.png"
```

**If path has spaces, use quotes:**
```bash
python extract_objects.py "D:/My Images/photo.jpg"
```

## 📁 Where to Find Results

After running, check the `extracted_objects/` folder:
```
extracted_objects/
├── object_001_classname_confidence.png    # First object
├── object_001_classname_mask.png          # Mask for first object
├── object_002_classname_confidence.png    # Second object
└── object_002_classname_mask.png          # Mask for second object
```

## 🎨 Background Options

### Transparent Background (Default - Best for editing)
```bash
python extract_objects.py my_image.jpg
```

### White Background
```bash
python extract_objects.py my_image.jpg --background white
```

### Black Background
```bash
python extract_objects.py my_image.jpg --background black
```

### Keep Original Background
```bash
python extract_objects.py my_image.jpg --background original
```

## ⚙️ Adjust Detection Sensitivity

### More Detections (Lower threshold)
```bash
python extract_objects.py my_image.jpg --conf 0.1
```

### Fewer but More Confident (Higher threshold)
```bash
python extract_objects.py my_image.jpg --conf 0.5
```

## 📋 Complete Examples

### Example 1: Basic Extraction
```bash
python extract_objects.py photo.jpg
```
**Result:** Objects extracted with transparent background

### Example 2: White Background + Lower Confidence
```bash
python extract_objects.py image.jpg --background white --conf 0.15
```
**Result:** More objects detected, saved with white background

### Example 3: Custom Output Folder
```bash
python extract_objects.py photo.jpg --output my_results
```
**Result:** Files saved in `my_results/` folder

### Example 4: Create Grid View
```bash
python extract_objects.py image.jpg --grid
```
**Result:** Individual objects + grid image showing all objects

## ✅ Supported Image Formats

- `.jpg` / `.jpeg`
- `.png`
- `.bmp`
- `.tiff` / `.tif`

## 💡 Quick Tips

1. **Start simple:** Just run `python extract_objects.py your_image.jpg`
2. **Check results:** Look in `extracted_objects/` folder
3. **Adjust if needed:** Use `--conf` to get more/fewer detections
4. **Use transparent:** Best for further editing (default option)

## 🎯 What Objects Can Be Detected?

The script detects 80 common object classes from COCO dataset:
- People, animals (cat, dog, bird, etc.)
- Vehicles (car, bus, motorcycle, etc.)
- Food (apple, banana, pizza, etc.)
- Furniture (chair, couch, bed, etc.)
- And more...

See `COCO_CLASSES.md` for complete list.

## ❓ Troubleshooting

### "Image not found" Error
- Check the file path is correct
- Use full path: `python extract_objects.py "D:/full/path/to/image.jpg"`
- Make sure file extension is correct (.jpg, .png, etc.)

### No Objects Detected
- Lower confidence: `python extract_objects.py image.jpg --conf 0.1`
- Check if objects are in COCO dataset (see `COCO_CLASSES.md`)
- Make sure image has recognizable objects

### Too Many False Detections
- Increase confidence: `python extract_objects.py image.jpg --conf 0.5`
- Manually delete unwanted extracted files

## 🎬 Complete Command Reference

```bash
python extract_objects.py <image_path> [options]

Options:
  --output DIR          Output directory (default: extracted_objects)
  --conf FLOAT          Confidence threshold (default: 0.25)
  --background TYPE     Background: transparent/white/black/original (default: transparent)
  --grid                Also create grid image
```

---

**That's it! Just run the command with your image path! 🎨**

