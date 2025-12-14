# setup_dataset.py
import os
import shutil
import random
from glob import glob

# Configuration
CATEGORIES = ['Humans_People', 'Animals', 'Food', 'Places_Landscapes', 'Vehicles']
DATASET_ROOT = 'dataset'
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15  # Remaining images

def create_dataset_structure():
    """Create the dataset directory structure"""
    # Create main directories
    for split in ['train', 'validation', 'test']:
        for category in CATEGORIES:
            path = os.path.join(DATASET_ROOT, split, category)
            os.makedirs(path, exist_ok=True)
            print(f"Created directory: {path}")

def organize_existing_data():
    """Organize data from a source directory into train/validation/test splits"""
    source_dir = input("Enter the path to your source images directory (or press Enter to skip): ")
    
    if not source_dir.strip():
        print("Skipping data organization. You'll need to manually populate the dataset folders.")
        return
    
    if not os.path.exists(source_dir):
        print(f"Error: Directory {source_dir} does not exist.")
        return
    
    # Check if source directory has category subdirectories
    has_categories = all(os.path.exists(os.path.join(source_dir, category)) for category in CATEGORIES)
    
    if not has_categories:
        print(f"Error: Source directory should have subdirectories for each category: {CATEGORIES}")
        print("Please organize your images into these category folders first.")
        return
    
    # Process each category
    for category in CATEGORIES:
        category_dir = os.path.join(source_dir, category)
        image_files = []
        
        # Collect all image files
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(glob(os.path.join(category_dir, ext)))
        
        if not image_files:
            print(f"Warning: No images found in {category_dir}")
            continue
        
        # Shuffle to ensure random distribution
        random.shuffle(image_files)
        
        # Calculate split indices
        total = len(image_files)
        train_end = int(total * TRAIN_SPLIT)
        val_end = train_end + int(total * VAL_SPLIT)
        
        # Split images
        train_files = image_files[:train_end]
        val_files = image_files[train_end:val_end]
        test_files = image_files[val_end:]
        
        # Copy images to appropriate directories
        for files, split in [(train_files, 'train'), (val_files, 'validation'), (test_files, 'test')]:
            dest_dir = os.path.join(DATASET_ROOT, split, category)
            
            for file in files:
                filename = os.path.basename(file)
                shutil.copy2(file, os.path.join(dest_dir, filename))
            
            print(f"Copied {len(files)} images to {dest_dir}")

def print_dataset_guide():
    """Print a guide for organizing the dataset manually"""
    print("\n" + "="*80)
    print("DATASET ORGANIZATION GUIDE")
    print("="*80)
    print(f"""
To train your custom image classifier, organize your images as follows:

{DATASET_ROOT}/
├── train/               # Training data (70% of images)
│   ├── Humans_People/   # Images of people
│   ├── Animals/         # Images of animals
│   ├── Food/            # Images of food
│   ├── Places_Landscapes/ # Images of places and landscapes
│   └── Vehicles/        # Images of vehicles
├── validation/          # Validation data (15% of images)
│   ├── [same category folders as above]
└── test/                # Test data (15% of images)
    └── [same category folders as above]

Each category folder should contain JPEG or PNG images of that category.
For best results, aim for at least 100 images per category for training.

Tips:
1. Use varied images from different sources to improve model generalization
2. Include images with different lighting, angles, and backgrounds
3. Images will be resized to 224x224 pixels, but starting with larger images is better
4. Remove any irrelevant or poor quality images
5. Try to balance the number of images across categories
""")
    print("="*80)

def main():
    # Create directory structure
    create_dataset_structure()
    
    # Organize existing data if available
    organize_existing_data()
    
    # Print guide
    print_dataset_guide()
    
    print("\nSetup complete! After organizing your dataset, run train_model.py to train your classifier.")

if __name__ == "__main__":
    main()