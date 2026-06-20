"""
YOLOv8 Instance Segmentation Training Script
This script trains a YOLOv8 model for instance segmentation tasks.
"""

import argparse
import yaml
from pathlib import Path
from ultralytics import YOLO
import torch


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_model(config_path='config.yaml'):
    """
    Train YOLOv8 instance segmentation model.
    
    Args:
        config_path: Path to configuration YAML file
    """
    # Load configuration
    config = load_config(config_path)
    
    # Extract configuration sections
    model_cfg = config['model']
    dataset_cfg = config['dataset']
    training_cfg = config['training']
    hyperparams = config['hyperparameters']
    aug_cfg = config['augmentation']
    output_cfg = config['output']
    
    # Check device availability
    device = training_cfg['device']
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, switching to CPU")
        device = 'cpu'
    
    print(f"Using device: {device}")
    print(f"Model: {model_cfg['name']}")
    print(f"Dataset path: {dataset_cfg['path']}")
    print(f"Training for {training_cfg['epochs']} epochs")
    print("-" * 50)
    
    # Initialize YOLOv8 model
    model = YOLO(model_cfg['name'])
    
    # Prepare training arguments
    train_args = {
        'data': dataset_cfg['path'],
        'epochs': training_cfg['epochs'],
        'batch': training_cfg['batch_size'],
        'imgsz': training_cfg['img_size'],
        'device': device,
        'workers': training_cfg['workers'],
        'patience': training_cfg['patience'],
        'save_period': training_cfg['save_period'],
        'project': output_cfg['project'],
        'name': output_cfg['name'],
        'exist_ok': output_cfg['exist_ok'],
        
        # Hyperparameters
        'lr0': hyperparams['lr0'],
        'lrf': hyperparams['lrf'],
        'momentum': hyperparams['momentum'],
        'weight_decay': hyperparams['weight_decay'],
        'warmup_epochs': hyperparams['warmup_epochs'],
        'warmup_momentum': hyperparams['warmup_momentum'],
        'warmup_bias_lr': hyperparams['warmup_bias_lr'],
        'box': hyperparams['box'],
        'cls': hyperparams['cls'],
        'dfl': hyperparams['dfl'],
        'label_smoothing': hyperparams['label_smoothing'],
        'nbs': hyperparams['nbs'],
        
        # Augmentation
        'hsv_h': aug_cfg['hsv_h'],
        'hsv_s': aug_cfg['hsv_s'],
        'hsv_v': aug_cfg['hsv_v'],
        'degrees': aug_cfg['degrees'],
        'translate': aug_cfg['translate'],
        'scale': aug_cfg['scale'],
        'shear': aug_cfg['shear'],
        'perspective': aug_cfg['perspective'],
        'flipud': aug_cfg['flipud'],
        'fliplr': aug_cfg['fliplr'],
        'mosaic': aug_cfg['mosaic'],
        'mixup': aug_cfg['mixup'],
        'copy_paste': aug_cfg['copy_paste'],
    }
    
    # Start training
    print("Starting training...")
    results = model.train(**train_args)
    
    # Print training summary
    print("\n" + "=" * 50)
    print("Training completed!")
    print("=" * 50)
    print(f"Best model saved at: {model.trainer.best}")
    print(f"Results saved at: {Path(output_cfg['project']) / output_cfg['name']}")
    
    return model, results


def main():
    parser = argparse.ArgumentParser(description='Train YOLOv8 Instance Segmentation Model')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to configuration file (default: config.yaml)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume training from')
    
    args = parser.parse_args()
    
    if args.resume:
        # Resume training from checkpoint
        print(f"Resuming training from: {args.resume}")
        model = YOLO(args.resume)
        config = load_config(args.config)
        training_cfg = config['training']
        output_cfg = config['output']
        
        device = training_cfg['device']
        if device == 'cuda' and not torch.cuda.is_available():
            device = 'cpu'
        
        results = model.train(
            epochs=training_cfg['epochs'],
            batch=training_cfg['batch_size'],
            imgsz=training_cfg['img_size'],
            device=device,
            project=output_cfg['project'],
            name=output_cfg['name'],
            exist_ok=output_cfg['exist_ok'],
            resume=True
        )
    else:
        # Start new training
        train_model(args.config)


if __name__ == '__main__':
    main()

