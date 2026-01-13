"""
EfficientNetV2 Training Script
Efficient and fast training with state-of-the-art accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from pathlib import Path
import argparse
from tqdm import tqdm
import json

class EfficientNetV2Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Class names
        self.classes = ['blast', 'healthy', 'insect', 'leaf_folder', 'scald', 'stripes', 'tungro']
        self.num_classes = len(self.classes)
        
        # Setup paths
        self.data_dir = Path('data')
        self.save_dir = Path('results/efficientnet_v2')
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        print("="*70)
        print(" EfficientNetV2 Training")
        print("="*70)
        print(f"\n Device: {self.device}")
        if self.device.type == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    def get_data_transforms(self):
        """Data augmentation and preprocessing"""
        
        # Progressive resizing based on model size
        img_sizes = {
            's': 300,
            'm': 384,
            'l': 480,
            'xl': 512
        }
        img_size = img_sizes.get(self.args.model_size, self.args.img_size)
        
        # Training transforms
        train_transforms = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            # RandAugment-like augmentations
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Validation/Test transforms
        val_transforms = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        return train_transforms, val_transforms
    
    def get_data_loaders(self):
        """Create data loaders"""
        train_transforms, val_transforms = self.get_data_transforms()
        
        # Datasets
        train_dataset = datasets.ImageFolder(
            self.data_dir / 'train',
            transform=train_transforms
        )
        val_dataset = datasets.ImageFolder(
            self.data_dir / 'val',
            transform=val_transforms
        )
        test_dataset = datasets.ImageFolder(
            self.data_dir / 'test',
            transform=val_transforms
        )
        
        # Data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"\n Dataset Statistics:")
        print(f"   Train: {len(train_dataset)} images")
        print(f"   Val:   {len(val_dataset)} images")
        print(f"   Test:  {len(test_dataset)} images")
        
        return train_loader, val_loader, test_loader
    
    def create_model(self):
        """Create EfficientNetV2 model"""
        print(f"\nLoading EfficientNetV2 ({self.args.model_size})...")
        
        # EfficientNetV2 variants
        model_variants = {
            's': 'tf_efficientnetv2_s.in21k_ft_in1k',
            'm': 'tf_efficientnetv2_m.in21k_ft_in1k',
            'l': 'tf_efficientnetv2_l.in21k_ft_in1k',
            'xl': 'tf_efficientnetv2_xl.in21k_ft_in1k'
        }
        
        # Load pretrained model
        model = timm.create_model(
            model_variants[self.args.model_size],
            pretrained=True,
            num_classes=self.num_classes,
            drop_rate=0.2,  # Dropout
            drop_path_rate=0.2  # Stochastic depth
        )
        
        model = model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        
        return model
    
    def train_epoch(self, model, train_loader, criterion, optimizer, epoch, scaler):
        """Train one epoch with mixed precision"""
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{self.args.epochs}')
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            
            # Mixed precision training
            with torch.cuda.amp.autocast(enabled=self.args.amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            # Backward with gradient scaling
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss/len(pbar):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, model, val_loader, criterion):
        """Validate model"""
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc='Validating'):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                with torch.cuda.amp.autocast(enabled=self.args.amp):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_loss = running_loss / len(val_loader)
        val_acc = 100. * correct / total
        
        return val_loss, val_acc
    
    def train(self):
        """Main training loop"""
        
        # Get data loaders
        train_loader, val_loader, test_loader = self.get_data_loaders()
        
        # Create model
        model = self.create_model()
        
        # Loss function
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Optimizer - RMSprop (recommended for EfficientNet)
        optimizer = optim.RMSprop(
            model.parameters(),
            lr=self.args.lr,
            momentum=0.9,
            weight_decay=1e-5
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-6
        )
        
        # Mixed precision scaler
        scaler = torch.cuda.amp.GradScaler(enabled=self.args.amp)
        
        # Training history
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

        best_val_acc = 0.0
        patience = 5
        patience_counter = 0

        print("\nStarting training...")
        print(f"   Epochs: {self.args.epochs}")
        print(f"   Batch Size: {self.args.batch_size}")
        print(f"   Learning Rate: {self.args.lr}")
        print(f"   Mixed Precision: {self.args.amp}")
        print(f"   Early Stopping: enabled (patience={patience})")
        
        # Training loop
        for epoch in range(1, self.args.epochs + 1):
            # Train
            train_loss, train_acc = self.train_epoch(
                model, train_loader, criterion, optimizer, epoch, scaler
            )
            
            # Validate
            val_loss, val_acc = self.validate(model, val_loader, criterion)
            
            # Update scheduler
            scheduler.step()
            
            # Save history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)
            
            # Print epoch summary
            print(f'\nEpoch {epoch}/{self.args.epochs}:')
            print(f'  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%')
            print(f'  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%')
            print(f'  LR: {scheduler.get_last_lr()[0]:.6f}')
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'classes': self.classes
                }, self.save_dir / 'best_model.pth')
                print(f'  [OK] New best model saved! (Val Acc: {val_acc:.2f}%)')
            else:
                patience_counter += 1
                print(f'  [INFO] No improvement ({patience_counter}/{patience})')

            # Early stopping
            if patience_counter >= patience:
                print(f'\n[EARLY STOP] No improvement for {patience} epochs. Stopping training.')
                print(f'Best Val Acc: {best_val_acc:.2f}%')
                break

            # Save checkpoint every 10 epochs
            if epoch % 10 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'classes': self.classes
                }, self.save_dir / f'checkpoint_epoch_{epoch}.pth')
        
        # Save training history
        with open(self.save_dir / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        # Final evaluation on test set
        print("\n Evaluating on test set...")
        test_loss, test_acc = self.validate(model, test_loader, criterion)
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
        
        # Copy best model to models folder
        import shutil
        best_model_path = Path('models') / 'efficientnet_v2_rice_best.pth'
        best_model_path.parent.mkdir(exist_ok=True)
        shutil.copy(self.save_dir / 'best_model.pth', best_model_path)
        
        print("\n✅ Training completed!")
        print(f"💾 Best model saved to: {best_model_path}")
        print(f"📈 Results directory: {self.save_dir}")
        
        return history

def main():
    parser = argparse.ArgumentParser(description='Train EfficientNetV2')
    
    # Model arguments
    parser.add_argument('--model-size', type=str, default='m',
                       choices=['s', 'm', 'l', 'xl'],
                       help='Model size')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--img-size', type=int, default=384,
                       help='Image size (will be adjusted based on model size)')
    parser.add_argument('--lr', type=float, default=0.016,
                       help='Learning rate')
    parser.add_argument('--amp', action='store_true', default=True,
                       help='Use automatic mixed precision')
    
    args = parser.parse_args()
    
    # Train
    trainer = EfficientNetV2Trainer(args)
    trainer.train()

if __name__ == '__main__':
    main()
