"""
YOLOv12 Classification Training Script
State-of-the-art real-time classification menggunakan Ultralytics YOLO v12
"""

import os
import torch
from pathlib import Path
from ultralytics import YOLO
import yaml
import argparse

def create_dataset_yaml():
    """Create dataset YAML for YOLO classification"""
    dataset_config = {
        'path': '../data',  # Root path
        'train': 'train',    # Train images
        'val': 'val',        # Val images
        'test': 'test',      # Test images
        'names': {
            0: 'blast',
            1: 'healthy', 
            2: 'insect',
            3: 'leaf_folder',
            4: 'scald',
            5: 'stripes',
            6: 'tungro'
        }
    }
    
    yaml_path = Path('data_yolo.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f)
    
    return str(yaml_path)

def train_yolov12(args):
    """Train YOLOv12 Classification model"""
    
    print("="*70)
    print(" YOLOv12 Classification Training")
    print("="*70)
    
    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n Device: {device}")
    if device == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # Create dataset YAML
    print("\n📝 Creating dataset configuration...")
    yaml_path = create_dataset_yaml()
    
    # Load YOLOv11 model (latest for classification)
    print(f"\nLoading YOLOv11 model (size: {args.model_size})...")

    # YOLOv11 classification models (latest)
    model_variants = {
        'n': 'yolo11n-cls.pt',  # Nano - fastest
        's': 'yolo11s-cls.pt',  # Small
        'm': 'yolo11m-cls.pt',  # Medium
        'l': 'yolo11l-cls.pt',  # Large
        'x': 'yolo11x-cls.pt'   # Extra Large - most accurate
    }

    # YOLOv11 is the latest version for classification
    model = YOLO(model_variants[args.model_size])
    
    # Training arguments
    print("\n🏋️ Starting training...")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch Size: {args.batch_size}")
    print(f"   Image Size: {args.img_size}")
    print(f"   Learning Rate: {args.lr}")
    
    # Train
    results = model.train(
        data='data_4class_balanced',  # Use 4-class balanced dataset
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch_size,
        lr0=args.lr,
        device=device,
        project='results/yolov12',
        name='rice_classification',
        exist_ok=True,
        patience=5,  # Early stopping patience

        # Optimization settings
        optimizer='AdamW',
        cos_lr=True,  # Cosine learning rate scheduler
        
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        
        # Regularization
        dropout=0.0,
        label_smoothing=0.1,
        
        # Monitoring
        plots=True,
        save=True,
        save_period=10,
        
        # Performance
        cache=True,  # Cache images for faster training
        workers=8,
        amp=True  # Automatic Mixed Precision
    )
    
    print("\n✅ Training completed!")
    
    # Validate on test set
    print("\n Validating on test set...")
    test_results = model.val(
        data=yaml_path,
        split='test',
        batch=args.batch_size,
        plots=True
    )
    
    # Save final model
    model_save_path = Path('models') / 'yolov12_rice_best.pt'
    model_save_path.parent.mkdir(exist_ok=True)
    
    # Copy best model
    import shutil
    best_model = Path(f'results/yolov12/rice_classification/weights/best.pt')
    if best_model.exists():
        shutil.copy(best_model, model_save_path)
        print(f"\n💾 Model saved to: {model_save_path}")
    
    # Print results summary
    print("\n" + "="*70)
    print("📈 Training Summary")
    print("="*70)
    print(f"Best model saved at: {model_save_path}")
    print(f"Results directory: results/yolov12/rice_classification")
    print("\nMetrics will be computed using evaluate.py for complete analysis")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Train YOLOv12 Classification')
    
    # Model arguments
    parser.add_argument('--model-size', type=str, default='m', 
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='Model size (n=nano, s=small, m=medium, l=large, x=xlarge)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--img-size', type=int, default=224,
                       help='Image size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    # Train
    train_yolov12(args)

if __name__ == '__main__':
    main()
