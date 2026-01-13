"""
ResNet50 Training Script
Classic robust CNN architecture for rice disease classification
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from pathlib import Path
import argparse
from tqdm import tqdm
import json
import matplotlib.pyplot as plt

class ResNetTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Class names (4 Indonesia-relevant classes)
        self.classes = ['blast', 'healthy', 'insect', 'leaf_folder']
        self.num_classes = len(self.classes)

        # Setup paths
        self.data_dir = Path('data_4class_balanced')
        self.save_dir = Path('results/resnet50')
        self.save_dir.mkdir(parents=True, exist_ok=True)

        print("="*70)
        print("ResNet50 Training")
        print("="*70)
        print(f"\nDevice: {self.device}")
        if self.device.type == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    def get_data_transforms(self):
        """Data augmentation and preprocessing"""

        # Training transforms with augmentation
        train_transforms = transforms.Compose([
            transforms.Resize((self.args.img_size, self.args.img_size)),
            transforms.RandomResizedCrop(self.args.img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(30),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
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

        print(f"\nDataset Loaded:")
        print(f"  Train: {len(train_dataset)} images")
        print(f"  Val:   {len(val_dataset)} images")
        print(f"  Test:  {len(test_dataset)} images")

        return train_loader, val_loader, test_loader

    def build_model(self):
        """Build ResNet50 model"""
        print(f"\nBuilding ResNet50 model...")

        # Load pretrained ResNet50
        model = models.resnet50(pretrained=True)

        # Modify final layer for our number of classes
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, self.num_classes)

        model = model.to(self.device)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")

        return model

    def train_epoch(self, model, train_loader, criterion, optimizer):
        """Train one epoch"""
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc='Training')
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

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
            for inputs, labels in tqdm(val_loader, desc='Validation'):
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total
        return epoch_loss, epoch_acc

    def train(self):
        """Main training loop"""
        # Get data loaders
        train_loader, val_loader, test_loader = self.get_data_loaders()

        # Build model
        model = self.build_model()

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=self.args.lr, weight_decay=0.01)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.args.epochs)

        # Training history
        history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }

        best_val_acc = 0.0
        patience = 5
        patience_counter = 0

        print(f"\nTraining Configuration:")
        print(f"  Epochs: {self.args.epochs}")
        print(f"  Batch size: {self.args.batch_size}")
        print(f"  Learning rate: {self.args.lr}")
        print(f"  Image size: {self.args.img_size}")
        print(f"  Early Stopping: enabled (patience={patience})")

        print("\n" + "="*70)
        print("Starting Training...")
        print("="*70)

        for epoch in range(self.args.epochs):
            print(f"\nEpoch {epoch+1}/{self.args.epochs}")

            # Train
            train_loss, train_acc = self.train_epoch(model, train_loader, criterion, optimizer)

            # Validate
            val_loss, val_acc = self.validate(model, val_loader, criterion)

            # Update scheduler
            scheduler.step()

            # Save history
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)

            print(f"\nResults:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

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
                print(f"  [OK] Model saved! (Best Val Acc: {best_val_acc:.2f}%)")
            else:
                patience_counter += 1
                print(f"  [INFO] No improvement ({patience_counter}/{patience})")

            # Early stopping
            if patience_counter >= patience:
                print(f'\n[EARLY STOP] No improvement for {patience} epochs. Stopping training.')
                print(f'Best Val Acc: {best_val_acc:.2f}%')
                break

        print("\n" + "="*70)
        print("Training Complete!")
        print("="*70)
        print(f"\nBest Validation Accuracy: {best_val_acc:.2f}%")

        # Save training history
        with open(self.save_dir / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=4)

        # Plot training curves
        self.plot_training_curves(history)

        # Test on test set
        print("\nEvaluating on test set...")
        test_loss, test_acc = self.validate(model, test_loader, criterion)
        print(f"Test Accuracy: {test_acc:.2f}%")

        # Save final results
        results = {
            'best_val_acc': best_val_acc,
            'test_acc': test_acc,
            'num_classes': self.num_classes,
            'classes': self.classes
        }

        with open(self.save_dir / 'results.json', 'w') as f:
            json.dump(results, f, indent=4)

    def plot_training_curves(self, history):
        """Plot and save training curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Loss plot
        ax1.plot(history['train_loss'], label='Train Loss')
        ax1.plot(history['val_loss'], label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)

        # Accuracy plot
        ax2.plot(history['train_acc'], label='Train Acc')
        ax2.plot(history['val_acc'], label='Val Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(self.save_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
        print(f"\nTraining curves saved to {self.save_dir / 'training_curves.png'}")

def main():
    parser = argparse.ArgumentParser(description='ResNet50 Training for Rice Disease Classification')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--img-size', type=int, default=224, help='Image size')

    args = parser.parse_args()

    trainer = ResNetTrainer(args)
    trainer.train()

if __name__ == '__main__':
    main()
