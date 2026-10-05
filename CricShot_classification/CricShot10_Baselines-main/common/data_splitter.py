import pathlib
import random
import numpy as np
from sklearn.model_selection import train_test_split

def create_stratified_split(dataset_path, test_size=0.15, val_size=0.15, random_state=None):
    """
    Create stratified train/val/test splits from the cricket shot dataset
    
    Args:
        dataset_path: Path to the dataset directory
        test_size: Proportion of dataset for test split
        val_size: Proportion of remaining data for validation split
        random_state: Random seed for reproducibility
        
    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names
    """
    import inspect
    from .seeding import set_seeds
    
    # Get default seed from set_seeds function if not provided
    if random_state is None:
        random_state = inspect.signature(set_seeds).parameters['seed'].default
    
    dataset_path = pathlib.Path(dataset_path)
    
    # Get class names (sorted for consistency)
    class_names = sorted([p.name for p in dataset_path.iterdir() if p.is_dir()])
    
    # Get all video files and their classes
    video_paths = []
    classes = []
    
    # Support both .mp4 and .avi files
    for ext in ['*.mp4', '*.avi']:
        video_paths.extend(list(dataset_path.glob(f'*/{ext}')))
    
    classes = [p.parent.name for p in video_paths]
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        video_paths, classes, 
        test_size=test_size, 
        stratify=classes,
        random_state=random_state
    )
    
    # Second split: train vs val
    val_ratio = val_size / (1 - test_size)  # Adjust val_size for remaining data
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio,
        stratify=y_temp,
        random_state=random_state
    )
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names

def get_class_distribution(labels, class_names):
    """
    Get the distribution of classes in the dataset
    
    Args:
        labels: List of class labels (strings)
        class_names: List of all class names
        
    Returns:
        Dictionary with class distribution
    """
    from collections import Counter
    
    class_counts = Counter(labels)
    distribution = {}
    
    for class_name in class_names:
        distribution[class_name] = class_counts.get(class_name, 0)
    
    return distribution

def print_split_info(train_labels, val_labels, test_labels, class_names):
    """
    Print information about the data splits in a formatted table
    """
    print(f"Dataset split:")
    print(f"Train: {len(train_labels)} samples")
    print(f"Val: {len(val_labels)} samples")
    print(f"Test: {len(test_labels)} samples")
    print(f"Classes: {class_names}")
    
    # Get distributions
    train_dist = get_class_distribution(train_labels, class_names)
    val_dist = get_class_distribution(val_labels, class_names)
    test_dist = get_class_distribution(test_labels, class_names)
    
    # Print formatted table
    print("\n" + "="*80)
    print(f"{'Name':<20} {'Training Set':<15} {'Validation Set':<15} {'Test Set':<10}")
    print("="*80)
    
    for class_name in class_names:
        train_count = train_dist[class_name]
        val_count = val_dist[class_name]
        test_count = test_dist[class_name]
        print(f"{class_name:<20} {train_count:<15} {val_count:<15} {test_count:<10}")
    
    print("="*80)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create stratified data splits for cricket shot dataset")
    parser.add_argument("dataset_path", type=str, nargs="?", default="/home/st/common_dataset/CricShot10", help="Path to the dataset directory")
    parser.add_argument("--test_size", type=float, default=0.15, help="Proportion of dataset for test split")
    parser.add_argument("--val_size", type=float, default=0.15, help="Proportion of remaining data for validation split")
    parser.add_argument("--random_state", type=int, default=27, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = create_stratified_split(
        args.dataset_path,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state
    )
    
    print_split_info(y_train, y_val, y_test, class_names)