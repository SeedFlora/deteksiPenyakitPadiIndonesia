"""
Vision Transformer (ViT) Training Script
Transformer-based architecture for image classification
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

class ViTTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Class names
        self.classes = ['blast', 'healthy', 'insect', 'leaf_folder', 'scald', 'stripes', 'tungro']
        self.num_classes = len(self.classes)
        
        # Setup paths
        self.data_dir = Path('data')
        self.save_dir = Path('results/vit')
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        print("="*70)
        print(" Vision Transformer (ViT) Training")
        print("="*70)
        print(f"\n Device: {self.device}")
        if self.device.type == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    def get_data_transforms(self):
        """Data augmentation and preprocessing"""
        
        # Training transforms
        train_transforms = transforms.Compose([
            transforms.Resize((self.args.img_size, self.args.img_size)),
            transforms.RandomResizedCrop(self.args.img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            # RandAugment for ViT
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Validation/Test transforms
        val_transforms = transforms.Compose([
            transforms.Resize((self.args.img_size, self.args.img_size)),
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
        """Create Vision Transformer model"""
        print(f"\nLoading Vision Transformer ({self.args.model_type})...")
        
        # ViT variants
        model_variants = {
            'vit_small': 'vit_small_patch16_224.augreg_in21k_ft_in1k',
            'vit_base': 'vit_base_patch16_224.augreg2_in21k_ft_in1k',
            'vit_large': 'vit_large_patch16_224.augreg_in21k_ft_in1k',
            'deit_small': 'deit3_small_patch16_224.fb_in22k_ft_in1k',
            'deit_base': 'deit3_base_patch16_224.fb_in22k_ft_in1k',
            'deit_large': 'deit3_large_patch16_224.fb_in22k_ft_in1k',
        }
        
        # Load pretrained model
        model = timm.create_model(
            model_variants[self.args.model_type],
            pretrained=True,
            num_classes=self.num_classes,
            drop_rate=0.1,
            attn_drop_rate=0.1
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
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            # Backward with gradient scaling
            scaler.scale(loss).backward()
            
            # Gradient clipping (important for Transformers)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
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
                
                with torch.cuda.amp.autocast():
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
        
        # Optimizer - AdamW (recommended for Transformers)
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.args.lr,
            betas=(0.9, 0.999),
            weight_decay=0.05
        )
        
        # Learning rate scheduler with warmup
        def warmup_lambda(epoch):
            if epoch < self.args.warmup_epochs:
                return (epoch + 1) / self.args.warmup_epochs
            else:
                return 0.5 * (1 + torch.cos(torch.tensor(
                    (epoch - self.args.warmup_epochs) / 
                    (self.args.epochs - self.args.warmup_epochs) * 3.14159
                )))
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, warmup_lambda)
        
        # Mixed precision scaler
        scaler = torch.cuda.amp.GradScaler()
        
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
        print(f"   Warmup Epochs: {self.args.warmup_epochs}")
        print(f"   Batch Size: {self.args.batch_size}")
        print(f"   Learning Rate: {self.args.lr}")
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
        best_model_path = Path('models') / f'{self.args.model_type}_rice_best.pth'
        best_model_path.parent.mkdir(exist_ok=True)
        shutil.copy(self.save_dir / 'best_model.pth', best_model_path)
        
        print("\n✅ Training completed!")
        print(f"💾 Best model saved to: {best_model_path}")
        print(f"📈 Results directory: {self.save_dir}")
        
        return history

def main():
    parser = argparse.ArgumentParser(description='Train Vision Transformer')
    
    # Model arguments
    parser.add_argument('--model-type', type=str, default='deit_small',
                       choices=['vit_small', 'vit_base', 'vit_large',
                               'deit_small', 'deit_base', 'deit_large'],
                       help='ViT model type')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs')
    parser.add_argument('--warmup-epochs', type=int, default=5,
                       help='Number of warmup epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--img-size', type=int, default=224,
                       help='Image size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    
    args = parser.parse_args()
    
    # Train
    trainer = ViTTrainer(args)
    trainer.train()

if __name__ == '__main__':
    main()
