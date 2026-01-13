"""
Comprehensive Evaluation Script
Evaluates trained models with multiple metrics:
- Accuracy
- Precision, Recall, F1-Score (per-class & macro/weighted avg)
- Confusion Matrix
- AUC-ROC (per-class & macro/micro avg)
- Classification Report
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from pathlib import Path
import argparse
from tqdm import tqdm
import json

class ModelEvaluator:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Class names
        self.classes = ['blast', 'healthy', 'insect', 'leaf_folder', 'scald', 'stripes', 'tungro']
        self.num_classes = len(self.classes)
        
        # Setup paths
        self.data_dir = Path('data')
        self.results_dir = Path('results') / 'evaluation'
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        print("="*70)
        print("📊 Model Evaluation")
        print("="*70)
        print(f"\n💻 Device: {self.device}")
        print(f"📁 Model: {args.model_path}")
    
    def get_data_loader(self):
        """Create test data loader"""
        
        # Test transforms (same as validation)
        test_transforms = transforms.Compose([
            transforms.Resize((self.args.img_size, self.args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Dataset
        test_dataset = datasets.ImageFolder(
            self.data_dir / 'test',
            transform=test_transforms
        )
        
        # Data loader
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"\n📊 Test Dataset: {len(test_dataset)} images")
        
        return test_loader
    
    def load_model(self):
        """Load trained model"""
        print(f"\n🔥 Loading model ({self.args.model_type})...")
        
        # Model variants
        model_configs = {
            'convnext_v2_tiny': 'convnextv2_tiny.fcmae_ft_in22k_in1k',
            'convnext_v2_base': 'convnextv2_base.fcmae_ft_in22k_in1k',
            'convnext_v2_large': 'convnextv2_large.fcmae_ft_in22k_in1k',
            'efficientnet_v2_s': 'tf_efficientnetv2_s.in21k_ft_in1k',
            'efficientnet_v2_m': 'tf_efficientnetv2_m.in21k_ft_in1k',
            'efficientnet_v2_l': 'tf_efficientnetv2_l.in21k_ft_in1k',
            'vit_small': 'vit_small_patch16_224.augreg_in21k_ft_in1k',
            'vit_base': 'vit_base_patch16_224.augreg2_in21k_ft_in1k',
            'deit_small': 'deit3_small_patch16_224.fb_in22k_ft_in1k',
            'deit_base': 'deit3_base_patch16_224.fb_in22k_ft_in1k',
        }
        
        # Create model
        model = timm.create_model(
            model_configs[self.args.model_type],
            pretrained=False,
            num_classes=self.num_classes
        )
        
        # Load weights
        checkpoint = torch.load(self.args.model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        print(f"✅ Model loaded successfully!")
        
        return model
    
    def get_predictions(self, model, test_loader):
        """Get all predictions and ground truth labels"""
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        print("\n🔍 Getting predictions...")
        
        with torch.no_grad():
            for inputs, labels in tqdm(test_loader):
                inputs = inputs.to(self.device)
                
                # Get predictions
                outputs = model(inputs)
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                # Store results
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        return np.array(all_preds), np.array(all_labels), np.array(all_probs)
    
    def plot_confusion_matrix(self, cm, save_path):
        """Plot confusion matrix"""
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=self.classes,
            yticklabels=self.classes,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Confusion matrix saved to: {save_path}")
    
    def plot_normalized_confusion_matrix(self, cm, save_path):
        """Plot normalized confusion matrix"""
        
        # Normalize
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm_normalized, annot=True, fmt='.2%', cmap='Blues',
            xticklabels=self.classes,
            yticklabels=self.classes,
            cbar_kws={'label': 'Percentage'}
        )
        plt.title('Normalized Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Normalized confusion matrix saved to: {save_path}")
    
    def plot_roc_curves(self, y_true, y_probs, save_path):
        """Plot ROC curves for all classes"""
        
        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=range(self.num_classes))
        
        # Compute ROC curve and AUC for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(self.num_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Compute micro-average ROC curve and AUC
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Plot
        plt.figure(figsize=(12, 10))
        
        # Plot micro-average
        plt.plot(
            fpr["micro"], tpr["micro"],
            label=f'Micro-average (AUC = {roc_auc["micro"]:.4f})',
            color='deeppink', linestyle=':', linewidth=3
        )
        
        # Plot per-class ROC curves
        colors = plt.cm.tab10(np.linspace(0, 1, self.num_classes))
        for i, color in zip(range(self.num_classes), colors):
            plt.plot(
                fpr[i], tpr[i], color=color, lw=2,
                label=f'{self.classes[i]} (AUC = {roc_auc[i]:.4f})'
            )
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random (AUC = 0.5)')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - All Classes', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right", fontsize=9)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ ROC curves saved to: {save_path}")
        
        return roc_auc
    
    def plot_per_class_metrics(self, precision, recall, f1, save_path):
        """Plot bar chart of per-class metrics"""
        
        x = np.arange(len(self.classes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        bars1 = ax.bar(x - width, precision, width, label='Precision', color='#3498db')
        bars2 = ax.bar(x, recall, width, label='Recall', color='#2ecc71')
        bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#e74c3c')
        
        ax.set_xlabel('Classes', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Per-Class Metrics', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(self.classes, rotation=45, ha='right')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        # Add value labels on bars
        def autolabel(bars):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                          xy=(bar.get_x() + bar.get_width() / 2, height),
                          xytext=(0, 3),
                          textcoords="offset points",
                          ha='center', va='bottom', fontsize=8)
        
        autolabel(bars1)
        autolabel(bars2)
        autolabel(bars3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Per-class metrics chart saved to: {save_path}")
    
    def evaluate(self):
        """Main evaluation function"""
        
        # Load model and data
        model = self.load_model()
        test_loader = self.get_data_loader()
        
        # Get predictions
        y_pred, y_true, y_probs = self.get_predictions(model, test_loader)
        
        print("\n" + "="*70)
        print("📈 Computing Metrics")
        print("="*70)
        
        # Overall Accuracy
        accuracy = accuracy_score(y_true, y_pred)
        print(f"\n✅ Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        # Macro/Weighted averages
        precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Print per-class metrics
        print("\n📊 Per-Class Metrics:")
        print("-" * 70)
        print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 70)
        for i, cls in enumerate(self.classes):
            print(f"{cls:<15} {precision_per_class[i]:<12.4f} {recall_per_class[i]:<12.4f} {f1_per_class[i]:<12.4f}")
        print("-" * 70)
        print(f"{'Macro Avg':<15} {precision_macro:<12.4f} {recall_macro:<12.4f} {f1_macro:<12.4f}")
        print(f"{'Weighted Avg':<15} {precision_weighted:<12.4f} {recall_weighted:<12.4f} {f1_weighted:<12.4f}")
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        print("\n📊 Confusion Matrix:")
        print(cm)
        
        # ROC-AUC scores
        try:
            # Binarize labels for multi-class ROC-AUC
            y_true_bin = label_binarize(y_true, classes=range(self.num_classes))
            
            # Per-class AUC
            auc_per_class = []
            for i in range(self.num_classes):
                auc_score = roc_auc_score(y_true_bin[:, i], y_probs[:, i])
                auc_per_class.append(auc_score)
            
            # Macro and Micro AUC
            auc_macro = roc_auc_score(y_true_bin, y_probs, average='macro', multi_class='ovr')
            auc_micro = roc_auc_score(y_true_bin, y_probs, average='micro', multi_class='ovr')
            auc_weighted = roc_auc_score(y_true_bin, y_probs, average='weighted', multi_class='ovr')
            
            print("\n📊 AUC-ROC Scores:")
            print("-" * 40)
            for i, cls in enumerate(self.classes):
                print(f"{cls:<15} {auc_per_class[i]:.4f}")
            print("-" * 40)
            print(f"{'Macro Avg':<15} {auc_macro:.4f}")
            print(f"{'Micro Avg':<15} {auc_micro:.4f}")
            print(f"{'Weighted Avg':<15} {auc_weighted:.4f}")
            
        except Exception as e:
            print(f"\n⚠️ Could not compute ROC-AUC: {e}")
            auc_per_class = [0] * self.num_classes
            auc_macro = 0
            auc_micro = 0
            auc_weighted = 0
        
        # Save detailed classification report
        print("\n📄 Classification Report:")
        report = classification_report(
            y_true, y_pred,
            target_names=self.classes,
            digits=4
        )
        print(report)
        
        # Save results to file
        results = {
            'accuracy': float(accuracy),
            'precision': {
                'per_class': {cls: float(p) for cls, p in zip(self.classes, precision_per_class)},
                'macro': float(precision_macro),
                'weighted': float(precision_weighted)
            },
            'recall': {
                'per_class': {cls: float(r) for cls, r in zip(self.classes, recall_per_class)},
                'macro': float(recall_macro),
                'weighted': float(recall_weighted)
            },
            'f1_score': {
                'per_class': {cls: float(f) for cls, f in zip(self.classes, f1_per_class)},
                'macro': float(f1_macro),
                'weighted': float(f1_weighted)
            },
            'auc_roc': {
                'per_class': {cls: float(a) for cls, a in zip(self.classes, auc_per_class)},
                'macro': float(auc_macro),
                'micro': float(auc_micro),
                'weighted': float(auc_weighted)
            },
            'confusion_matrix': cm.tolist()
        }
        
        results_file = self.results_dir / f'metrics_{self.args.model_type}.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Metrics saved to: {results_file}")
        
        # Save classification report
        report_file = self.results_dir / f'classification_report_{self.args.model_type}.txt'
        with open(report_file, 'w') as f:
            f.write(report)
        
        # Plot and save visualizations
        print("\n📊 Generating visualizations...")
        
        # Confusion matrices
        cm_path = self.results_dir / f'confusion_matrix_{self.args.model_type}.png'
        self.plot_confusion_matrix(cm, cm_path)
        
        cm_norm_path = self.results_dir / f'confusion_matrix_normalized_{self.args.model_type}.png'
        self.plot_normalized_confusion_matrix(cm, cm_norm_path)
        
        # ROC curves
        roc_path = self.results_dir / f'roc_curves_{self.args.model_type}.png'
        self.plot_roc_curves(y_true, y_probs, roc_path)
        
        # Per-class metrics
        metrics_path = self.results_dir / f'per_class_metrics_{self.args.model_type}.png'
        self.plot_per_class_metrics(precision_per_class, recall_per_class, f1_per_class, metrics_path)
        
        print("\n" + "="*70)
        print("✅ Evaluation Completed!")
        print("="*70)
        print(f"\n📁 Results saved to: {self.results_dir}")
        print(f"\nKey Metrics:")
        print(f"  • Accuracy:     {accuracy*100:.2f}%")
        print(f"  • Precision:    {precision_macro:.4f} (macro avg)")
        print(f"  • Recall:       {recall_macro:.4f} (macro avg)")
        print(f"  • F1-Score:     {f1_macro:.4f} (macro avg)")
        print(f"  • AUC-ROC:      {auc_macro:.4f} (macro avg)")

def main():
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    
    # Model arguments
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--model-type', type=str, required=True,
                       choices=['convnext_v2_tiny', 'convnext_v2_base', 'convnext_v2_large',
                               'efficientnet_v2_s', 'efficientnet_v2_m', 'efficientnet_v2_l',
                               'vit_small', 'vit_base', 'deit_small', 'deit_base'],
                       help='Model architecture type')
    
    # Evaluation arguments
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--img-size', type=int, default=224,
                       help='Image size')
    
    args = parser.parse_args()
    
    # Evaluate
    evaluator = ModelEvaluator(args)
    evaluator.evaluate()

if __name__ == '__main__':
    main()
