# preprocess_images.py
import os
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import cv2
import numpy as np
from PIL import Image
import shutil

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Preprocess images for machine learning')
    parser.add_argument('--source', type=str, required=True, help='Source directory with original images')
    parser.add_argument('--dest', type=str, required=True, help='Destination directory for processed images')
    parser.add_argument('--size', type=int, default=160, help='Target size for images (default: 160)')
    parser.add_argument('--workers', type=int, default=4, help='Number of worker processes (default: 4)')
    parser.add_argument('--format', type=str, default='jpg', choices=['jpg', 'png'], help='Output format (default: jpg)')
    parser.add_argument('--quality', type=int, default=95, help='JPEG quality 1-100 (default: 95)')
    parser.add_argument('--preserve', action='store_true', help='Preserve directory structure')
    
    return parser.parse_args()

def process_image(args):
    """Process a single image"""
    input_path, output_path, target_size, img_format, quality = args
    
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Check if output file already exists
        if os.path.exists(output_path):
            return f"Skipped {input_path} (already exists)"
            
        # Use PIL for better compatibility
        try:
            img = Image.open(input_path)
            
            # Convert to RGB if needed (handles PNG with alpha, etc.)
            if img.mode != 'RGB':
                img = img.convert('RGB')
                
            # Resize keeping aspect ratio
            img.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
            
            # Create a new image with padding if needed
            new_img = Image.new("RGB", (target_size, target_size), (0, 0, 0))
            
            # Paste the resized image in the center
            new_img.paste(img, ((target_size - img.width) // 2, 
                              (target_size - img.height) // 2))
            
            # Save the processed image
            if img_format.lower() == 'jpg':
                new_img.save(output_path, 'JPEG', quality=quality)
            else:
                new_img.save(output_path, 'PNG')
                
            return f"Processed {input_path}"
            
        except Exception as e:
            return f"Error processing {input_path}: {str(e)}"
            
    except Exception as e:
        return f"Error with {input_path}: {str(e)}"

def find_images(directory):
    """Find all images in directory and subdirectories"""
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
    images = []
    
    for root, _, files in os.walk(directory):
        for file in files:
            if os.path.splitext(file)[1].lower() in valid_extensions:
                images.append(os.path.join(root, file))
                
    return images

def preprocess_dataset(args):
    """Preprocess all images in the dataset"""
    print(f"Searching for images in {args.source}...")
    image_paths = find_images(args.source)
    
    if not image_paths:
        print("No images found!")
        return
        
    print(f"Found {len(image_paths)} images")
    
    # Create output directory
    os.makedirs(args.dest, exist_ok=True)
    
    # Prepare processing tasks
    tasks = []
    
    for input_path in image_paths:
        if args.preserve:
            # Preserve directory structure
            rel_path = os.path.relpath(input_path, args.source)
            output_path = os.path.join(args.dest, rel_path)
            
            # Update extension
            base, _ = os.path.splitext(output_path)
            output_path = f"{base}.{args.format}"
        else:
            # Flatten directory structure
            filename = os.path.basename(input_path)
            base, _ = os.path.splitext(filename)
            output_path = os.path.join(args.dest, f"{base}.{args.format}")
            
        tasks.append((input_path, output_path, args.size, args.format, args.quality))
    
    # Process images with multiprocessing
    print(f"Processing {len(tasks)} images with {args.workers} workers...")
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_image, task) for task in tasks]
        
        # Show progress
        for future in tqdm(as_completed(futures), total=len(futures)):
            result = future.result()
            if result.startswith("Error"):
                print(result)
                
    print(f"Preprocessing complete. Processed images saved to {args.dest}")

def main():
    args = parse_arguments()
    
    if not os.path.exists(args.source):
        print(f"Error: Source directory '{args.source}' does not exist")
        return
        
    preprocess_dataset(args)

if __name__ == "__main__":
    main()