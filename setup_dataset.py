"""
Dataset Setup Helper Script
Creates the proper directory structure for YOLOv8 instance segmentation dataset.
"""

import argparse
from pathlib import Path


def create_dataset_structure(dataset_path: str, create_sample: bool = False):
    """
    Create YOLO format dataset directory structure.
    
    Args:
        dataset_path: Path where dataset structure will be created
        create_sample: Whether to create sample placeholder files
    """
    dataset_path = Path(dataset_path)
    
    print("=" * 60)
    print("Creating YOLOv8 Dataset Structure")
    print("=" * 60)
    print(f"Dataset path: {dataset_path}")
    print("=" * 60)
    
    # Create directory structure
    directories = [
        dataset_path / 'train' / 'images',
        dataset_path / 'train' / 'labels',
        dataset_path / 'val' / 'images',
        dataset_path / 'val' / 'labels',
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"[OK] Created: {directory}")
    
    # Create sample files if requested
    if create_sample:
        print("\nCreating sample files...")
        
        # Create sample README
        readme_content = """# Dataset Structure

This dataset follows YOLO format for instance segmentation.

## Directory Structure
- train/images/ - Training images
- train/labels/ - Training labels (.txt files)
- val/images/ - Validation images
- val/labels/ - Validation labels (.txt files)

## Label Format
Each label file (.txt) should contain one line per object:
```
class_id x1 y1 x2 y2 x3 y3 ... xn yn
```

Where:
- class_id: Class index (0-based)
- x1 y1 x2 y2 ...: Normalized polygon coordinates (0-1)

## Example Label File
```
0 0.5 0.5 0.6 0.5 0.6 0.6 0.5 0.6
1 0.2 0.2 0.3 0.2 0.3 0.3 0.2 0.3
```

This represents:
- Object 1: Class 0 with polygon at center-right
- Object 2: Class 1 with polygon at top-left

## Next Steps
1. Add your images to train/images/ and val/images/
2. Create corresponding label files in train/labels/ and val/labels/
3. Create a dataset.yaml file (see utils/data_utils.py for helper function)
4. Start training with: python quick_start.py train --dataset {dataset_path}
"""
        
        readme_path = dataset_path / 'README.txt'
        readme_path.write_text(readme_content)
        print(f"[OK] Created: {readme_path}")
    
    print("\n" + "=" * 60)
    print("Dataset structure created successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Add your images to:")
    print(f"   - {dataset_path / 'train' / 'images'}")
    print(f"   - {dataset_path / 'val' / 'images'}")
    print("\n2. Create label files (.txt) in:")
    print(f"   - {dataset_path / 'train' / 'labels'}")
    print(f"   - {dataset_path / 'val' / 'labels'}")
    print("\n3. Create dataset.yaml file:")
    print("   python -c \"from utils.data_utils import create_dataset_yaml; create_dataset_yaml('datasets/your_dataset', ['class1', 'class2'], 'dataset.yaml')\"")
    print("\n4. Start training:")
    print(f"   python quick_start.py train --dataset {dataset_path}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Create YOLOv8 dataset directory structure',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create basic structure
  python setup_dataset.py datasets/my_dataset
  
  # Create structure with sample README
  python setup_dataset.py datasets/my_dataset --sample
        """
    )
    
    parser.add_argument('dataset_path', type=str,
                       help='Path where dataset structure will be created')
    parser.add_argument('--sample', action='store_true',
                       help='Create sample README file')
    
    args = parser.parse_args()
    
    create_dataset_structure(args.dataset_path, args.sample)


if __name__ == '__main__':
    main()

