"""
Create balanced 4-class dataset (Indonesia-relevant classes only)
Classes: blast, healthy, insect, leaf_folder
Remove: scald, stripes, tungro (rare in Indonesia)
"""
import shutil
from pathlib import Path
from collections import defaultdict
import random

def create_4class_dataset(input_dir, output_dir):
    """Create balanced 4-class dataset"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    # Only keep Indonesia-relevant classes
    keep_classes = ['blast', 'healthy', 'insect', 'leaf_folder']

    print("=" * 70)
    print("Creating 4-Class Balanced Dataset (Indonesia Context)")
    print("=" * 70)
    print("\nKeeping ONLY common classes in Indonesia:")
    print("  - blast (very common)")
    print("  - healthy (normal)")
    print("  - insect (very common)")
    print("  - leaf_folder (common)")
    print("\nRemoving rare classes:")
    print("  - scald (rare)")
    print("  - stripes (rare)")
    print("  - tungro (sporadic/local)")
    print()

    # Get stats for kept classes
    stats = defaultdict(lambda: {'train': 0, 'val': 0, 'test': 0, 'images': {'train': [], 'val': [], 'test': []}})

    for split in ['train', 'val', 'test']:
        split_path = input_dir / split
        if not split_path.exists():
            continue

        for class_dir in split_path.iterdir():
            if class_dir.is_dir() and class_dir.name in keep_classes:
                class_name = class_dir.name
                images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.png'))
                stats[class_name][split] = len(images)
                stats[class_name]['images'][split] = images

    print("Original Dataset (4 classes only):")
    print("-" * 70)
    print(f"{'Class':<15} {'Train':>10} {'Val':>10} {'Test':>10} {'Total':>10}")
    print("-" * 70)

    total_stats = {'train': 0, 'val': 0, 'test': 0, 'total': 0}
    min_per_split = {'train': float('inf'), 'val': float('inf'), 'test': float('inf')}

    for class_name in sorted(stats.keys()):
        train = stats[class_name]['train']
        val = stats[class_name]['val']
        test = stats[class_name]['test']
        total = train + val + test

        print(f"{class_name:<15} {train:>10} {val:>10} {test:>10} {total:>10}")

        total_stats['train'] += train
        total_stats['val'] += val
        total_stats['test'] += test
        total_stats['total'] += total

        if train > 0:
            min_per_split['train'] = min(min_per_split['train'], train)
        if val > 0:
            min_per_split['val'] = min(min_per_split['val'], val)
        if test > 0:
            min_per_split['test'] = min(min_per_split['test'], test)

    print("-" * 70)
    print(f"{'TOTAL':<15} {total_stats['train']:>10} {total_stats['val']:>10} {total_stats['test']:>10} {total_stats['total']:>10}")
    print()

    print(f"Smallest class count per split:")
    print(f"  Train: {min_per_split['train']} images")
    print(f"  Val:   {min_per_split['val']} images")
    print(f"  Test:  {min_per_split['test']} images")
    print()

    # Create balanced dataset
    print("Creating balanced 4-class dataset...")
    print(f"Output directory: {output_dir}")

    if output_dir.exists():
        print("Removing existing dataset...")
        shutil.rmtree(output_dir)

    balanced_stats = defaultdict(lambda: {'train': 0, 'val': 0, 'test': 0})
    random.seed(42)

    for split in ['train', 'val', 'test']:
        target_count = min_per_split[split]

        for class_name in sorted(stats.keys()):
            images = stats[class_name]['images'][split]

            if len(images) == 0:
                continue

            # Sample exactly target_count images
            selected_images = random.sample(images, target_count)

            # Create output directory
            output_class_dir = output_dir / split / class_name
            output_class_dir.mkdir(parents=True, exist_ok=True)

            # Copy selected images
            for img_path in selected_images:
                shutil.copy2(img_path, output_class_dir / img_path.name)

            balanced_stats[class_name][split] = target_count

    # Show final stats
    print("\nBalanced 4-Class Dataset (Final):")
    print("-" * 70)
    print(f"{'Class':<15} {'Train':>10} {'Val':>10} {'Test':>10} {'Total':>10}")
    print("-" * 70)

    total_balanced = {'train': 0, 'val': 0, 'test': 0, 'total': 0}
    for class_name in sorted(balanced_stats.keys()):
        train = balanced_stats[class_name]['train']
        val = balanced_stats[class_name]['val']
        test = balanced_stats[class_name]['test']
        total = train + val + test

        print(f"{class_name:<15} {train:>10} {val:>10} {test:>10} {total:>10}")

        total_balanced['train'] += train
        total_balanced['val'] += val
        total_balanced['test'] += test
        total_balanced['total'] += total

    print("-" * 70)
    print(f"{'TOTAL':<15} {total_balanced['train']:>10} {total_balanced['val']:>10} {total_balanced['test']:>10} {total_balanced['total']:>10}")
    print()

    # Calculate stats
    original_total = total_stats['total']
    balanced_total = total_balanced['total']
    reduction_pct = (1 - balanced_total / original_total) * 100

    print(f"Original (4 classes): {original_total:,} images")
    print(f"Balanced dataset:     {balanced_total:,} images")
    print(f"Reduction:            {reduction_pct:.1f}%")
    print()
    print("PERFECT BALANCE - All 4 Indonesia-relevant classes have IDENTICAL counts!")
    print("=" * 70)

if __name__ == '__main__':
    input_dir = Path('data')
    output_dir = Path('data_4class_balanced')

    create_4class_dataset(input_dir, output_dir)
