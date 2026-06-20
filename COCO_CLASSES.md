# COCO Dataset Classes (80 Classes)

The YOLOv8 pretrained models are trained on the COCO (Common Objects in Context) dataset, which contains **80 object classes**. Here's the complete list:

## Complete List of COCO Classes

| ID | Class Name | Category |
|---|------------|----------|
| 0 | person | People |
| 1 | bicycle | Vehicles |
| 2 | car | Vehicles |
| 3 | motorcycle | Vehicles |
| 4 | airplane | Vehicles |
| 5 | bus | Vehicles |
| 6 | train | Vehicles |
| 7 | truck | Vehicles |
| 8 | boat | Vehicles |
| 9 | traffic light | Traffic |
| 10 | fire hydrant | Infrastructure |
| 11 | stop sign | Traffic |
| 12 | parking meter | Infrastructure |
| 13 | bench | Furniture |
| 14 | bird | Animals |
| 15 | cat | Animals |
| 16 | dog | Animals |
| 17 | horse | Animals |
| 18 | sheep | Animals |
| 19 | cow | Animals |
| 20 | elephant | Animals |
| 21 | bear | Animals |
| 22 | zebra | Animals |
| 23 | giraffe | Animals |
| 24 | backpack | Accessories |
| 25 | umbrella | Accessories |
| 26 | handbag | Accessories |
| 27 | tie | Clothing |
| 28 | suitcase | Accessories |
| 29 | frisbee | Sports |
| 30 | skis | Sports |
| 31 | snowboard | Sports |
| 32 | sports ball | Sports |
| 33 | kite | Sports |
| 34 | baseball bat | Sports |
| 35 | baseball glove | Sports |
| 36 | skateboard | Sports |
| 37 | surfboard | Sports |
| 38 | tennis racket | Sports |
| 39 | bottle | Food/Drink |
| 40 | wine glass | Food/Drink |
| 41 | cup | Food/Drink |
| 42 | fork | Food/Drink |
| 43 | knife | Food/Drink |
| 44 | spoon | Food/Drink |
| 45 | bowl | Food/Drink |
| 46 | banana | Food |
| 47 | apple | Food |
| 48 | sandwich | Food |
| 49 | orange | Food |
| 50 | broccoli | Food |
| 51 | carrot | Food |
| 52 | hot dog | Food |
| 53 | pizza | Food |
| 54 | donut | Food |
| 55 | cake | Food |
| 56 | chair | Furniture |
| 57 | couch | Furniture |
| 58 | potted plant | Furniture |
| 59 | bed | Furniture |
| 60 | dining table | Furniture |
| 61 | toilet | Furniture |
| 62 | tv | Electronics |
| 63 | laptop | Electronics |
| 64 | mouse | Electronics |
| 65 | remote | Electronics |
| 66 | keyboard | Electronics |
| 67 | cell phone | Electronics |
| 68 | microwave | Appliances |
| 69 | oven | Appliances |
| 70 | toaster | Appliances |
| 71 | sink | Appliances |
| 72 | refrigerator | Appliances |
| 73 | book | Objects |
| 74 | clock | Objects |
| 75 | vase | Objects |
| 76 | scissors | Objects |
| 77 | teddy bear | Toys |
| 78 | hair drier | Appliances |
| 79 | toothbrush | Personal Care |

## Categories Breakdown

### 🚶 People (1 class)
- person

### 🚗 Vehicles (8 classes)
- bicycle, car, motorcycle, airplane, bus, train, truck, boat

### 🐾 Animals (10 classes)
- bird, cat, dog, horse, sheep, cow, elephant, **bear**, zebra, giraffe

**Note:** Common animals like **lion, tiger, wolf, deer, rabbit, etc. are NOT in COCO**, which is why your lion was detected as "bear" (the closest match).

### 🏠 Furniture (6 classes)
- bench, chair, couch, potted plant, bed, dining table, toilet

### 🍔 Food & Drink (20 classes)
- banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake
- bottle, wine glass, cup, fork, knife, spoon, bowl

### ⚽ Sports (10 classes)
- frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket

### 💻 Electronics (6 classes)
- tv, laptop, mouse, remote, keyboard, cell phone

### 🏠 Appliances (6 classes)
- microwave, oven, toaster, sink, refrigerator, hair drier

### 🎒 Accessories (5 classes)
- backpack, umbrella, handbag, tie, suitcase

### 🚦 Traffic & Infrastructure (3 classes)
- traffic light, stop sign, parking meter, fire hydrant

### 🧸 Toys & Objects (5 classes)
- teddy bear, book, clock, vase, scissors, toothbrush

## Important Notes

### ❌ What's NOT in COCO:
- **Wild animals**: lion, tiger, wolf, deer, rabbit, fox, etc.
- **Marine animals**: fish, dolphin, whale, shark, etc.
- **Reptiles**: snake, lizard, turtle, etc.
- **Insects**: butterfly, bee, spider, etc.
- **Many food items**: grapes, strawberries, bread, rice, etc.
- **Many vehicles**: helicopter, bicycle variants, etc.
- **Many furniture items**: desk, cabinet, shelf, etc.

### ✅ What IS in COCO:
- Common everyday objects
- Common pets (cat, dog)
- Common farm animals (cow, sheep, horse)
- Some wild animals (elephant, bear, zebra, giraffe)
- Common vehicles
- Common food items
- Common furniture

## Why Your Lion Was Detected as "Bear"

Since **"lion" is NOT in the COCO dataset**, the model tries to classify it as the closest match from available classes. The model detected:
- **"bear"** (confidence: 0.48) - because lions and bears share similar features (large mammals, similar body shape, fur)

This is **normal behavior** - the model is doing its best with the classes it was trained on.

## Solutions

### Option 1: Accept the Misclassification
- The detection and segmentation are still accurate
- Just ignore the wrong class label
- The bounding box and mask are correct

### Option 2: Train Custom Model
- Create a dataset with lion images
- Train YOLOv8 to recognize "lion" as a new class
- See `README.md` for training instructions

### Option 3: Use a Different Model
- Use models trained on datasets that include lions (e.g., Open Images, custom datasets)
- Fine-tune YOLOv8 on your custom dataset

## Quick Reference

**Common misclassifications:**
- Lion → bear, dog
- Tiger → bear, cat
- Deer → horse, cow
- Rabbit → dog, cat
- Fish → (often not detected)
- Snake → (often not detected)

**Best detected objects:**
- Person (very accurate)
- Car, bus, truck (very accurate)
- Dog, cat (very accurate)
- Chair, couch, bed (very accurate)
- Common food items (accurate)

