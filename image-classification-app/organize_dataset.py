# organize_dataset.py
import os
import random
import shutil
import argparse
from tqdm import tqdm

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Split processed images into training, validation, and test sets')
    parser.add_argument('--source', type=str, required=True, help='Source directory with preprocessed images')
    parser.add_argument('--dest', type=str, required=True, help='Destination directory for organized dataset')
    parser.add_argument('--train', type=float, default=0.7, help='Ratio for training set (default: 0.7)')
    parser.add_argument('--val', type=float, default=0.15, help='Ratio for validation set (default: 0.15)')
    parser.add_argument('--test', type=float, default=0.15, help='Ratio for test set (default: 0.15)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility (default: 42)')
    
    return parser.parse_args()

def organize_dataset(args):
    """Organize images into train, validation, and test sets"""
    # Validate split ratios
    total = args.train + args.val + args.test
    if abs(total - 1.0) > 0.01:
        print(f"Warning: Split ratios should sum to 1.0, but got {total}")
        args.train /= total
        args.val /= total
        args.test /= total
        print(f"Adjusted ratios: train={args.train:.2f}, val={args.val:.2f}, test={args.test:.2f}")
    
    # Set random seed for reproducibility
    random.seed(args.seed)
    
    # Create destination directories
    train_dir = os.path.join(args.dest, 'train')
    val_dir = os.path.join(args.dest, 'validation')
    test_dir = os.path.join(args.dest, 'test')
    
    # Find all subdirectories (categories) in source
    categories = [d for d in os.listdir(args.source) 
                 if os.path.isdir(os.path.join(args.source, d))]
    
    if not categories:
        print("No category subdirectories found. Processing flat directory structure.")
        # If no subdirectories, use the source directory itself
        categories = ['']
    
    # Process each category
    for category in categories:
        print(f"Processing category: {category or 'root'}")
        
        # Source directory for this category
        source_category = os.path.join(args.source, category) if category else args.source
        
        # Create category directories in train, val, and test dirs
        train_category = os.path.join(train_dir, category) if category else train_dir
        val_category = os.path.join(val_dir, category) if category else val_dir
        test_category = os.path.join(test_dir, category) if category else test_dir
        
        os.makedirs(train_category, exist_ok=True)
        os.makedirs(val_category, exist_ok=True)
        os.makedirs(test_category, exist_ok=True)
        
        # Get all images in this category
        images = [f for f in os.listdir(source_category)
                 if os.path.isfile(os.path.join(source_category, f)) and 
                 f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Shuffle images
        random.shuffle(images)
        
        # Calculate split points
        train_count = int(len(images) * args.train)
        val_count = int(len(images) * args.val)
        
        # Split images
        train_images = images[:train_count]
        val_images = images[train_count:train_count + val_count]
        test_images = images[train_count + val_count:]
        
        # Copy images to respective directories
        print(f"  Copying {len(train_images)} images to training set")
        for img in tqdm(train_images):
            src = os.path.join(source_category, img)
            dst = os.path.join(train_category, img)
            shutil.copy2(src, dst)
        
        print(f"  Copying {len(val_images)} images to validation set")
        for img in tqdm(val_images):
            src = os.path.join(source_category, img)
            dst = os.path.join(val_category, img)
            shutil.copy2(src, dst)
        
        print(f"  Copying {len(test_images)} images to test set")
        for img in tqdm(test_images):
            src = os.path.join(source_category, img)
            dst = os.path.join(test_category, img)
            shutil.copy2(src, dst)
        
        print(f"  Done with category: {category or 'root'}")
    
    print(f"Dataset organization complete. Organized dataset saved to {args.dest}")

def main():
    args = parse_arguments()
    
    if not os.path.exists(args.source):
        print(f"Error: Source directory '{args.source}' does not exist")
        return
    
    organize_dataset(args)

if __name__ == "__main__":
    main()