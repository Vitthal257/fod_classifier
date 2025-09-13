import os
import shutil
import random
from pathlib import Path
import yaml

def split_dataset(dataset_dir="dataset", train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    """
    Split dataset into train/validation/test sets for YOLO training
    """
    # Create YOLO dataset structure
    yolo_dir = "yolo_dataset"
    os.makedirs(f"{yolo_dir}/images/train", exist_ok=True)
    os.makedirs(f"{yolo_dir}/images/val", exist_ok=True)
    os.makedirs(f"{yolo_dir}/images/test", exist_ok=True)
    os.makedirs(f"{yolo_dir}/labels/train", exist_ok=True)
    os.makedirs(f"{yolo_dir}/labels/val", exist_ok=True)
    os.makedirs(f"{yolo_dir}/labels/test", exist_ok=True)
    
    # Get all image files
    images_dir = f"{dataset_dir}/images"
    labels_dir = f"{dataset_dir}/labels"
    
    image_files = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
    random.shuffle(image_files)
    
    total_images = len(image_files)
    train_count = int(total_images * train_ratio)
    val_count = int(total_images * val_ratio)
    test_count = total_images - train_count - val_count
    
    print(f"Total images: {total_images}")
    print(f"Train: {train_count}, Val: {val_count}, Test: {test_count}")
    
    # Split and copy files
    for i, img_file in enumerate(image_files):
        label_file = img_file.replace('.jpg', '.txt')
        
        # Determine split
        if i < train_count:
            split = 'train'
        elif i < train_count + val_count:
            split = 'val'
        else:
            split = 'test'
        
        # Copy image and label
        shutil.copy2(f"{images_dir}/{img_file}", f"{yolo_dir}/images/{split}/{img_file}")
        if os.path.exists(f"{labels_dir}/{label_file}"):
            shutil.copy2(f"{labels_dir}/{label_file}", f"{yolo_dir}/labels/{split}/{label_file}")
        else:
            print(f"Warning: Label file not found for {img_file}")
    
    return yolo_dir

def create_yolo_config(dataset_dir, classes):
    """
    Create YOLO dataset configuration file
    """
    config = {
        'path': os.path.abspath(dataset_dir),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': len(classes),
        'names': list(classes.keys())
    }
    
    config_path = f"{dataset_dir}/fod_dataset.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"YOLO config saved to: {config_path}")
    return config_path

def validate_dataset(dataset_dir):
    """
    Validate the dataset structure and check for issues
    """
    print("\n=== Dataset Validation ===")
    
    for split in ['train', 'val', 'test']:
        images_dir = f"{dataset_dir}/images/{split}"
        labels_dir = f"{dataset_dir}/labels/{split}"
        
        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            print(f"❌ {split} directory missing")
            continue
            
        images = [f for f in os.listdir(images_dir) if f.endswith('.jpg')]
        labels = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]
        
        print(f"{split.capitalize()}: {len(images)} images, {len(labels)} labels")
        
        # Check for missing labels
        missing_labels = []
        for img in images:
            label_file = img.replace('.jpg', '.txt')
            if label_file not in labels:
                missing_labels.append(img)
        
        if missing_labels:
            print(f"  ⚠️  Missing labels: {len(missing_labels)} files")
        else:
            print(f"  ✅ All images have corresponding labels")

if __name__ == "__main__":
    # Load classes
    with open("dataset/classes.json", 'r') as f:
        classes = eval(f.read())
    
    print("=== Preparing YOLO Dataset ===")
    
    # Split dataset
    yolo_dir = split_dataset()
    
    # Create YOLO config
    config_path = create_yolo_config(yolo_dir, classes)
    
    # Validate dataset
    validate_dataset(yolo_dir)
    
    print(f"\n✅ YOLO dataset prepared successfully!")
    print(f"Dataset directory: {yolo_dir}")
    print(f"Config file: {config_path}") 