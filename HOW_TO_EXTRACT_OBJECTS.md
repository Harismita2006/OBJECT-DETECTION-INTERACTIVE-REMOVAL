# How to Extract/Cut Out Objects from Images

This guide shows you how to separate and extract individual objects from images using instance segmentation.

## 🎯 Quick Start

### Extract All Objects from an Image

```bash
python extract_objects.py your_image.jpg
```

This will:
- Detect all objects in the image
- Extract each object as a separate image
- Save with transparent background (PNG format)
- Save individual mask files

## 📁 Output Structure

After running the script, you'll get:

```
extracted_objects/
├── object_001_broccoli_0.81.png      # Extracted broccoli (transparent background)
├── object_001_broccoli_mask.png      # Mask for broccoli
├── object_002_orange_0.78.png        # Extracted orange (transparent background)
└── object_002_orange_mask.png        # Mask for orange
```

## 🎨 Background Options

### 1. Transparent Background (Default)
```bash
python extract_objects.py image.jpg --background transparent
```
- Saves as PNG with alpha channel
- Perfect for compositing objects onto other backgrounds
- Best for professional use

### 2. White Background
```bash
python extract_objects.py image.jpg --background white
```
- Clean white background
- Saves as JPG
- Good for presentations

### 3. Black Background
```bash
python extract_objects.py image.jpg --background black
```
- Black background
- Saves as JPG
- Good for dark themes

### 4. Original Background
```bash
python extract_objects.py image.jpg --background original
```
- Keeps original background
- Just crops to bounding box
- Saves as JPG

## ⚙️ Advanced Options

### Adjust Confidence Threshold
Lower threshold = more detections (may include false positives)
```bash
python extract_objects.py image.jpg --conf 0.1
```

Higher threshold = fewer but more confident detections
```bash
python extract_objects.py image.jpg --conf 0.5
```

### Create Grid View
Create a grid image showing all extracted objects:
```bash
python extract_objects.py image.jpg --grid
```

### Custom Output Directory
```bash
python extract_objects.py image.jpg --output my_objects
```

## 📝 Complete Examples

### Example 1: Extract with Transparent Background
```bash
python extract_objects.py food_image.jpg --background transparent --output food_objects
```

### Example 2: Extract with White Background and Lower Confidence
```bash
python extract_objects.py photo.jpg --background white --conf 0.15
```

### Example 3: Extract and Create Grid
```bash
python extract_objects.py image.jpg --grid --output results
```

## 🖼️ What You Get

For each detected object, you get:

1. **Object Image** (`object_XXX_classname_confidence.png/jpg`)
   - The extracted object
   - Cropped to bounding box with padding
   - Background removed (or colored based on option)

2. **Mask Image** (`object_XXX_classname_mask.png`)
   - Binary mask showing object shape
   - White = object, Black = background
   - Useful for further processing

## 💡 Use Cases

### 1. Product Photography
Extract individual products from catalog images:
```bash
python extract_objects.py catalog.jpg --background white
```

### 2. Object Removal/Replacement
Extract objects to place on different backgrounds:
```bash
python extract_objects.py scene.jpg --background transparent
```

### 3. Dataset Creation
Extract objects for training custom models:
```bash
python extract_objects.py dataset_image.jpg --output training_data
```

### 4. Image Editing
Get individual objects for compositing:
```bash
python extract_objects.py photo.jpg --background transparent
```

## 🔍 Understanding the Output

### File Naming
Files are named: `object_XXX_classname_confidence.ext`

- `XXX` = Object number (001, 002, 003...)
- `classname` = Detected class (broccoli, orange, person, etc.)
- `confidence` = Detection confidence (0.00 to 1.00)
- `ext` = File extension (.png for transparent, .jpg for others)

### Example Files
```
object_001_broccoli_0.81.png    # Broccoli with 81% confidence
object_002_orange_0.78.png      # Orange with 78% confidence
object_003_person_0.95.png      # Person with 95% confidence
```

## ⚠️ Troubleshooting

### No Objects Detected
**Problem:** Script says "No objects detected"

**Solutions:**
1. Lower confidence threshold:
   ```bash
   python extract_objects.py image.jpg --conf 0.1
   ```

2. Check if objects are in COCO dataset:
   ```bash
   python check_coco_classes.py
   ```

3. Make sure image has recognizable objects

### Objects Not Extracted Properly
**Problem:** Extracted objects have wrong shapes or include background

**Solutions:**
1. The model uses segmentation masks - should be accurate
2. If bounding boxes are used instead, masks weren't available
3. Try different confidence threshold

### Too Many False Positives
**Problem:** Extracting objects that aren't really there

**Solutions:**
1. Increase confidence threshold:
   ```bash
   python extract_objects.py image.jpg --conf 0.5
   ```

2. Manually delete unwanted extracted files

## 🎓 Tips

1. **Start with default settings** - Usually works well
2. **Use transparent background** - Most flexible for further editing
3. **Check COCO classes** - Know what objects can be detected
4. **Adjust confidence** - Fine-tune based on your images
5. **Use grid view** - Quick preview of all extracted objects

## 📚 Related Scripts

- `use_your_image.py` - Simple inference with visualization
- `inference.py` - Full inference script
- `check_coco_classes.py` - Check available classes
- `demo.py` - Test with demo image

## 🚀 Next Steps

After extracting objects, you can:
1. Use them in image editing software
2. Create composite images
3. Build a dataset for training
4. Use masks for further processing
5. Create product catalogs

---

**Happy Object Extracting! 🎨**

