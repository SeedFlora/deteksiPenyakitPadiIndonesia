"""
Data Preparation Script untuk Rice Leaf Disease Classification
Download dataset dari Kaggle dan prepare structure
"""

import os
import shutil
from pathlib import Path
import zipfile

def download_dataset():
    """Download dataset dari Kaggle"""
    print("Downloading Rice Leaf Disease Dataset dari Kaggle...")
    
    dataset_name = "chaitanyakamble69/rice-leaf-disease-riceguard-19k-cleaned"
    data_dir = Path("data")
    
    # Create data directory
    data_dir.mkdir(exist_ok=True)
    
    # Download using Kaggle API
    try:
        import kaggle
        kaggle.api.dataset_download_files(
            dataset_name,
            path=str(data_dir),
            unzip=True
        )
        print("Dataset downloaded successfully!")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nManual steps:")
        print(f"1. Download dataset dari: https://www.kaggle.com/datasets/{dataset_name}")
        print(f"2. Extract ke folder: {data_dir.absolute()}")
        return False
    
    return True

def verify_dataset_structure():
    """Verify dataset structure"""
    print("\nVerifying dataset structure...")
    
    data_dir = Path("data")
    required_splits = ["train", "val", "test"]
    classes = ["blast", "healthy", "insect", "leaf_folder", "scald", "stripes", "tungro"]
    
    for split in required_splits:
        split_path = data_dir / split
        if not split_path.exists():
            print(f"Missing split: {split}")
            return False
        
        for cls in classes:
            cls_path = split_path / cls
            if not cls_path.exists():
                print(f"Missing class: {split}/{cls}")
                return False
            
            # Count images
            num_images = len(list(cls_path.glob("*.jpg"))) + len(list(cls_path.glob("*.png")))
            print(f"  {split}/{cls}: {num_images} images")
    
    print("Dataset structure verified!")
    return True

def get_dataset_statistics():
    """Get dataset statistics"""
    print("\nDataset Statistics:")
    
    data_dir = Path("data")
    classes = ["blast", "healthy", "insect", "leaf_folder", "scald", "stripes", "tungro"]
    
    total_train = 0
    total_val = 0
    total_test = 0
    
    for cls in classes:
        train_count = len(list((data_dir / "train" / cls).glob("*.jpg"))) + \
                      len(list((data_dir / "train" / cls).glob("*.png")))
        val_count = len(list((data_dir / "val" / cls).glob("*.jpg"))) + \
                    len(list((data_dir / "val" / cls).glob("*.png")))
        test_count = len(list((data_dir / "test" / cls).glob("*.jpg"))) + \
                     len(list((data_dir / "test" / cls).glob("*.png")))
        
        total_train += train_count
        total_val += val_count
        total_test += test_count
        
        print(f"  {cls:15s} - Train: {train_count:4d} | Val: {val_count:4d} | Test: {test_count:4d}")
    
    print(f"\n  {'Total':15s} - Train: {total_train:4d} | Val: {total_val:4d} | Test: {total_test:4d}")
    print(f"  {'Grand Total':15s}: {total_train + total_val + total_test} images")

if __name__ == "__main__":
    print("="*60)
    print("Rice Leaf Disease - Data Preparation")
    print("="*60)
    
    # Check if dataset already exists
    data_dir = Path("data")
    if (data_dir / "train").exists():
        print("Dataset already exists!")
        verify = input("Re-download dataset? (y/n): ").lower()
        if verify != 'y':
            verify_dataset_structure()
            get_dataset_statistics()
            exit(0)
    
    # Download dataset
    if download_dataset():
        # Verify structure
        if verify_dataset_structure():
            get_dataset_statistics()
            print("\nData preparation complete!")
        else:
            print("\nDataset structure verification failed!")
    else:
        print("\nData preparation failed!")
