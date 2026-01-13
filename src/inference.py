"""
Inference Script for Rice Leaf Disease Classification
Predicts disease class for new images with visualization
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import cv2

class RiceLeafPredictor:
    def __init__(self, model_path, model_type, img_size=224):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model checkpoint
            model_type: Type of model architecture
            img_size: Input image size
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.img_size = img_size
        
        # Class names
        self.classes = ['blast', 'healthy', 'insect', 'leaf_folder', 'scald', 'stripes', 'tungro']
        self.num_classes = len(self.classes)
        
        # Disease information
        self.disease_info = {
            'blast': {
                'severity': 'High',
                'description': 'Rice blast (caused by fungus Magnaporthe oryzae)',
                'symptoms': 'Diamond-shaped lesions with gray centers'
            },
            'healthy': {
                'severity': 'None',
                'description': 'Healthy rice leaf',
                'symptoms': 'No visible disease symptoms'
            },
            'insect': {
                'severity': 'Medium',
                'description': 'Insect damage',
                'symptoms': 'Feeding marks, holes, or discoloration'
            },
            'leaf_folder': {
                'severity': 'Medium',
                'description': 'Leaf folder (caterpillar damage)',
                'symptoms': 'Folded leaves with feeding marks inside'
            },
            'scald': {
                'severity': 'Medium',
                'description': 'Leaf scald (bacterial disease)',
                'symptoms': 'Water-soaked lesions that turn brown'
            },
            'stripes': {
                'severity': 'High',
                'description': 'Brown spot or narrow brown spot',
                'symptoms': 'Narrow brown lesions parallel to leaf veins'
            },
            'tungro': {
                'severity': 'High',
                'description': 'Rice tungro virus',
                'symptoms': 'Yellow-orange discoloration, stunted growth'
            }
        }
        
        # Load model
        self.model = self._load_model(model_path, model_type)
        
        # Transform
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✅ Predictor initialized")
        print(f"   Device: {self.device}")
        print(f"   Model: {model_type}")
    
    def _load_model(self, model_path, model_type):
        """Load trained model"""
        
        # Model configs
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
            model_configs[model_type],
            pretrained=False,
            num_classes=self.num_classes
        )
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def predict(self, image_path):
        """
        Predict disease class for an image
        
        Args:
            image_path: Path to image file
            
        Returns:
            predicted_class: Predicted class name
            confidence: Confidence score
            all_probs: Probabilities for all classes
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Transform
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # Get results
        predicted_class = self.classes[predicted.item()]
        confidence_score = confidence.item()
        all_probs = probabilities.cpu().numpy()[0]
        
        return predicted_class, confidence_score, all_probs
    
    def visualize_prediction(self, image_path, save_path=None):
        """
        Visualize prediction with probabilities and disease info
        
        Args:
            image_path: Path to image file
            save_path: Path to save visualization (optional)
        """
        # Predict
        predicted_class, confidence, all_probs = self.predict(image_path)
        
        # Load original image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create figure
        fig = plt.figure(figsize=(16, 6))
        
        # Plot 1: Original image
        ax1 = plt.subplot(1, 3, 1)
        ax1.imshow(image)
        ax1.axis('off')
        ax1.set_title('Input Image', fontsize=14, fontweight='bold')
        
        # Plot 2: Prediction with overlay
        ax2 = plt.subplot(1, 3, 2)
        ax2.imshow(image)
        ax2.axis('off')
        
        # Get disease info
        info = self.disease_info[predicted_class]
        severity_colors = {
            'None': '#2ecc71',
            'Medium': '#f39c12',
            'High': '#e74c3c'
        }
        
        # Add prediction text overlay
        text_str = f"Prediction: {predicted_class.upper()}\n"
        text_str += f"Confidence: {confidence*100:.1f}%\n"
        text_str += f"Severity: {info['severity']}"
        
        ax2.text(
            0.5, -0.1, text_str,
            transform=ax2.transAxes,
            fontsize=12,
            verticalalignment='top',
            horizontalalignment='center',
            bbox=dict(boxstyle='round', facecolor=severity_colors[info['severity']], alpha=0.8),
            color='white',
            fontweight='bold'
        )
        ax2.set_title('Prediction', fontsize=14, fontweight='bold')
        
        # Plot 3: Probability distribution
        ax3 = plt.subplot(1, 3, 3)
        
        # Sort probabilities
        sorted_indices = np.argsort(all_probs)[::-1]
        sorted_classes = [self.classes[i] for i in sorted_indices]
        sorted_probs = all_probs[sorted_indices]
        
        # Color bars
        colors = ['#2ecc71' if cls == predicted_class else '#3498db' for cls in sorted_classes]
        
        bars = ax3.barh(sorted_classes, sorted_probs, color=colors)
        ax3.set_xlabel('Probability', fontsize=11, fontweight='bold')
        ax3.set_title('Class Probabilities', fontsize=14, fontweight='bold')
        ax3.set_xlim([0, 1])
        ax3.grid(axis='x', alpha=0.3)
        
        # Add percentage labels
        for i, (bar, prob) in enumerate(zip(bars, sorted_probs)):
            ax3.text(
                prob + 0.02, bar.get_y() + bar.get_height()/2,
                f'{prob*100:.1f}%',
                va='center', fontsize=9
            )
        
        # Add disease information at bottom
        info_text = f"Disease: {info['description']}\n"
        info_text += f"Symptoms: {info['symptoms']}"
        
        plt.figtext(
            0.5, 0.02, info_text,
            ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8)
        )
        
        plt.tight_layout(rect=[0, 0.08, 1, 1])
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Visualization saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        return predicted_class, confidence
    
    def batch_predict(self, image_dir, output_dir=None):
        """
        Predict for multiple images in a directory
        
        Args:
            image_dir: Directory containing images
            output_dir: Directory to save results (optional)
        """
        image_dir = Path(image_dir)
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(image_dir.glob(f'*{ext}'))
            image_files.extend(image_dir.glob(f'*{ext.upper()}'))
        
        if len(image_files) == 0:
            print(f"❌ No images found in {image_dir}")
            return
        
        print(f"🔍 Found {len(image_files)} images")
        
        # Create output directory
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        # Predict for each image
        results = []
        
        for img_path in image_files:
            print(f"\n📸 Processing: {img_path.name}")
            
            try:
                predicted_class, confidence, _ = self.predict(img_path)
                
                result = {
                    'filename': img_path.name,
                    'predicted_class': predicted_class,
                    'confidence': confidence
                }
                results.append(result)
                
                print(f"   Prediction: {predicted_class} ({confidence*100:.1f}%)")
                
                # Save visualization
                if output_dir:
                    save_path = output_dir / f"{img_path.stem}_prediction.png"
                    self.visualize_prediction(img_path, save_path)
            
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        # Save results summary
        if output_dir and results:
            import json
            summary_path = output_dir / 'predictions_summary.json'
            with open(summary_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n💾 Summary saved to: {summary_path}")
        
        print(f"\n✅ Batch prediction completed! ({len(results)}/{len(image_files)} successful)")

def main():
    parser = argparse.ArgumentParser(description='Rice Leaf Disease Inference')
    
    # Model arguments
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--model-type', type=str, required=True,
                       choices=['convnext_v2_tiny', 'convnext_v2_base', 'convnext_v2_large',
                               'efficientnet_v2_s', 'efficientnet_v2_m', 'efficientnet_v2_l',
                               'vit_small', 'vit_base', 'deit_small', 'deit_base'],
                       help='Model architecture type')
    
    # Inference arguments
    parser.add_argument('--image', type=str,
                       help='Path to single image for inference')
    parser.add_argument('--image-dir', type=str,
                       help='Directory containing multiple images')
    parser.add_argument('--output-dir', type=str, default='results/inference',
                       help='Output directory for results')
    parser.add_argument('--img-size', type=int, default=224,
                       help='Image size')
    
    args = parser.parse_args()
    
    # Check arguments
    if not args.image and not args.image_dir:
        parser.error("Either --image or --image-dir must be specified")
    
    # Initialize predictor
    predictor = RiceLeafPredictor(
        model_path=args.model_path,
        model_type=args.model_type,
        img_size=args.img_size
    )
    
    # Single image prediction
    if args.image:
        print(f"\n🔍 Predicting for: {args.image}")
        
        output_path = Path(args.output_dir) / f"{Path(args.image).stem}_prediction.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        predicted_class, confidence = predictor.visualize_prediction(
            args.image,
            save_path=output_path
        )
        
        print(f"\n✅ Prediction: {predicted_class}")
        print(f"   Confidence: {confidence*100:.1f}%")
    
    # Batch prediction
    elif args.image_dir:
        predictor.batch_predict(args.image_dir, args.output_dir)

if __name__ == '__main__':
    main()
