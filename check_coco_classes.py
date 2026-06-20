"""
Check COCO Classes - Display all classes that YOLOv8 can detect
"""

from ultralytics import YOLO


def list_coco_classes():
    """List all COCO classes that YOLOv8 can detect."""
    print("=" * 70)
    print("COCO Dataset Classes (80 Classes)")
    print("=" * 70)
    
    # Load model to get class names
    model = YOLO('yolov8n-seg.pt')
    
    if hasattr(model, 'names'):
        class_names = model.names
        num_classes = len(class_names)
        
        print(f"\nTotal classes: {num_classes}\n")
        print("-" * 70)
        print(f"{'ID':<5} {'Class Name':<25} {'Category':<30}")
        print("-" * 70)
        
        # Categorize classes
        categories = {
            'People': ['person'],
            'Vehicles': ['bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat'],
            'Animals': ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'],
            'Furniture': ['bench', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet'],
            'Food': ['banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake'],
            'Food/Drink': ['bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl'],
            'Sports': ['frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket'],
            'Electronics': ['tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone'],
            'Appliances': ['microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'hair drier'],
            'Accessories': ['backpack', 'umbrella', 'handbag', 'tie', 'suitcase'],
            'Traffic': ['traffic light', 'stop sign', 'parking meter', 'fire hydrant'],
            'Other': []
        }
        
        # Print all classes
        for class_id, class_name in sorted(class_names.items()):
            # Find category
            category = 'Other'
            for cat, items in categories.items():
                if class_name in items:
                    category = cat
                    break
            
            print(f"{class_id:<5} {class_name:<25} {category:<30}")
        
        print("-" * 70)
        print(f"\nTotal: {num_classes} classes")
        
        # Show what's NOT in COCO
        print("\n" + "=" * 70)
        print("Common Objects NOT in COCO Dataset:")
        print("=" * 70)
        print("Wild Animals: lion, tiger, wolf, deer, rabbit, fox, etc.")
        print("Marine Animals: fish, dolphin, whale, shark, etc.")
        print("Reptiles: snake, lizard, turtle, etc.")
        print("Insects: butterfly, bee, spider, etc.")
        print("Many food items: grapes, strawberries, bread, rice, etc.")
        print("=" * 70)
        
    else:
        print("Could not retrieve class names from model")


def check_if_class_exists(class_name):
    """Check if a specific class exists in COCO."""
    model = YOLO('yolov8n-seg.pt')
    
    if hasattr(model, 'names'):
        class_names = model.names
        class_name_lower = class_name.lower()
        
        # Check exact match
        for id, name in class_names.items():
            if name.lower() == class_name_lower:
                print(f"✓ '{class_name}' found! (ID: {id})")
                return True
        
        # Check partial matches
        matches = [name for name in class_names.values() if class_name_lower in name.lower()]
        if matches:
            print(f"✗ '{class_name}' not found, but similar classes exist:")
            for match in matches:
                print(f"  - {match}")
        else:
            print(f"✗ '{class_name}' not found in COCO dataset")
            print("\nSimilar classes you might want:")
            # Suggest similar classes
            suggestions = {
                'lion': ['bear', 'dog', 'cat'],
                'tiger': ['bear', 'cat'],
                'deer': ['horse', 'cow'],
                'rabbit': ['dog', 'cat'],
                'fish': ['(not in dataset)'],
                'snake': ['(not in dataset)'],
            }
            if class_name_lower in suggestions:
                print(f"  Suggestions: {', '.join(suggestions[class_name_lower])}")
        
        return False
    else:
        print("Could not check class names")
        return False


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        # Check specific class
        class_to_check = sys.argv[1]
        print(f"Checking if '{class_to_check}' exists in COCO dataset...\n")
        check_if_class_exists(class_to_check)
    else:
        # List all classes
        list_coco_classes()
        
        print("\n" + "=" * 70)
        print("Usage:")
        print("  python check_coco_classes.py              # List all classes")
        print("  python check_coco_classes.py lion         # Check if 'lion' exists")
        print("  python check_coco_classes.py person        # Check if 'person' exists")
        print("=" * 70)

