# Quick Command Reference

## ✅ Correct Commands

### Filename with NO spaces:
```bash
python extract_objects.py image.jpg
python extract_objects.py photo.png
```

### Filename WITH spaces (USE QUOTES):
```bash
python extract_objects.py "image 3.png"
python extract_objects.py "my photo.jpg"
python extract_objects.py "D:\DLCV\image 3.png"
```

### With options:
```bash
python extract_objects.py "image 3.png" --conf 0.15
python extract_objects.py "my photo.jpg" --background white
python extract_objects.py "image 3.png" --conf 0.15 --grid
```

## ❌ Common Mistakes

### Wrong (no quotes around filename with space):
```bash
python extract_objects.py image 3.png
# Error: unrecognized arguments: 3.png
```

### Wrong (double command):
```bash
python extract_objects.py python extract_objects.py my_photo.jpg
# Error: multiple issues
```

### Wrong (space in path without quotes):
```bash
python extract_objects.py D:\DLCV\image 3.png
# Error: unrecognized arguments: 3.png
```

## ✅ Correct Solutions

### Solution 1: Use Quotes (Recommended)
```bash
python extract_objects.py "image 3.png"
```

### Solution 2: Use Full Path with Quotes
```bash
python extract_objects.py "D:\DLCV\image 3.png"
```

### Solution 3: Rename File (Remove Spaces)
Rename `image 3.png` to `image3.png` or `image_3.png`, then:
```bash
python extract_objects.py image3.png
```

## 📝 Complete Examples

### Example 1: Basic extraction
```bash
python extract_objects.py "image 3.png"
```

### Example 2: With confidence threshold
```bash
python extract_objects.py "image 3.png" --conf 0.15
```

### Example 3: White background
```bash
python extract_objects.py "image 3.png" --background white
```

### Example 4: All options
```bash
python extract_objects.py "image 3.png" --conf 0.15 --background white --grid
```

## 💡 Pro Tips

1. **Always use quotes** if filename has spaces
2. **Use quotes** even if you're not sure - it won't hurt
3. **Check your filename** - look for spaces in the name
4. **Use Tab completion** - PowerShell can help complete filenames

## 🎯 Your Working Command

For your `image 3.png` file:
```bash
python extract_objects.py "image 3.png" --conf 0.15
```

This successfully extracted:
- 1 clock (71% confidence)
- 3 books (35%, 28%, 25% confidence)

Check the `extracted_objects/` folder for results!

