import os
import random
import cv2
import numpy as np
from PIL import Image, ImageDraw
import json
import math
from pathlib import Path

class FODDatasetGenerator:
    def __init__(self, backgrounds_dir="assets/backgrounds", objects_dir="assets/objects", output_dir="dataset"):
        self.backgrounds_dir = backgrounds_dir
        self.objects_dir = objects_dir
        self.output_dir = output_dir
        self.classes = {
            'bottle_cap': 0,
            'rock': 1,
            'screw': 2
        }
        
        # Create output directories
        os.makedirs(f"{output_dir}/images", exist_ok=True)
        os.makedirs(f"{output_dir}/labels", exist_ok=True)
        
    def load_backgrounds(self):
        """Load all background images from the backgrounds directory"""
        backgrounds = []
        for filename in os.listdir(self.backgrounds_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                backgrounds.append(os.path.join(self.backgrounds_dir, filename))
        return backgrounds
    
    def load_objects(self):
        """Load all FOD objects with their class information"""
        objects = []
        for filename in os.listdir(self.objects_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                # Determine class based on filename - improved matching
                class_name = None
                filename_lower = filename.lower()
                
                # Check for specific patterns in filename
                if 'bottle' in filename_lower or 'cap' in filename_lower:
                    class_name = 'bottle_cap'
                elif 'rock' in filename_lower or 'stone' in filename_lower:
                    class_name = 'rock'
                elif 'screw' in filename_lower or 'bolt' in filename_lower:
                    class_name = 'screw'
                
                if class_name:
                    objects.append({
                        'path': os.path.join(self.objects_dir, filename),
                        'class': class_name,
                        'class_id': self.classes[class_name]
                    })
                    print(f"Loaded object: {filename} -> {class_name}")
        
        print(f"Total objects loaded: {len(objects)}")
        return objects
    
    def remove_white_background(self, img, threshold=240):
        """Remove white background from image and create alpha channel"""
        # Convert to RGBA if not already
        if img.shape[2] == 3:
            img_rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        else:
            img_rgba = img.copy()
        
        # Create mask for white background
        # Convert to grayscale for easier thresholding
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Create mask where white pixels are True
        white_mask = gray > threshold
        
        # Set alpha channel: 0 for white background, 255 for object
        img_rgba[:, :, 3] = np.where(white_mask, 0, 255)
        
        return img_rgba
    
    def resize_object(self, obj_img, max_size=100, min_size=20):
        """Resize object to random size within specified range"""
        h, w = obj_img.shape[:2]
        scale = random.uniform(min_size, max_size) / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        return cv2.resize(obj_img, (new_w, new_h))
    
    def place_object(self, background, obj_img, obj_class, obj_class_id):
        """Place object on background and return updated image with bounding box info"""
        bg_h, bg_w = background.shape[:2]
        obj_h, obj_w = obj_img.shape[:2]
        
        # Ensure object fits within background
        if obj_h >= bg_h or obj_w >= bg_w:
            return background, None
        
        # Random position
        x = random.randint(0, bg_w - obj_w)
        y = random.randint(0, bg_h - obj_h)
        
        # Remove white background and create alpha channel
        obj_with_alpha = self.remove_white_background(obj_img)
        
        # Apply transparency overlay
        alpha = obj_with_alpha[:, :, 3] / 255.0
        
        # Blend the object onto the background
        for c in range(3):
            background[y:y+obj_h, x:x+obj_w, c] = (
                alpha * obj_with_alpha[:, :, c] + 
                (1 - alpha) * background[y:y+obj_h, x:x+obj_w, c]
            )
        
        # Calculate normalized bounding box coordinates (YOLO format)
        x_center = (x + obj_w / 2) / bg_w
        y_center = (y + obj_h / 2) / bg_h
        width = obj_w / bg_w
        height = obj_h / bg_h
        
        bbox = {
            'class_id': obj_class_id,
            'x_center': x_center,
            'y_center': y_center,
            'width': width,
            'height': height
        }
        
        return background, bbox
    
    def generate_dataset(self, num_images=10, objects_per_image=(1, 5)):
        """Generate synthetic dataset with specified parameters"""
        backgrounds = self.load_backgrounds()
        objects = self.load_objects()
        
        if not backgrounds:
            raise ValueError("No background images found!")
        if not objects:
            raise ValueError("No object images found!")
        
        print(f"Found {len(backgrounds)} backgrounds and {len(objects)} object types")
        print(f"Generating {num_images} images...")
        
        for i in range(num_images):
            # Select random background
            bg_path = random.choice(backgrounds)
            background = cv2.imread(bg_path)
            background = cv2.cvtColor(background, cv2.COLOR_BGR2RGB)
            
            # Determine number of objects to place
            num_objects = random.randint(objects_per_image[0], objects_per_image[1])
            
            bboxes = []
            
            # Place objects
            for _ in range(num_objects):
                obj_data = random.choice(objects)
                obj_img = cv2.imread(obj_data['path'], cv2.IMREAD_UNCHANGED)
                
                # Resize object
                obj_img = self.resize_object(obj_img)
                
                # Place object
                background, bbox = self.place_object(
                    background, obj_img, obj_data['class'], obj_data['class_id']
                )
                
                if bbox:
                    bboxes.append(bbox)
            
            # Save image
            img_filename = f"fod_{i:06d}.jpg"
            img_path = os.path.join(self.output_dir, "images", img_filename)
            cv2.imwrite(img_path, cv2.cvtColor(background, cv2.COLOR_RGB2BGR))
            
            # Save label file
            label_filename = f"fod_{i:06d}.txt"
            label_path = os.path.join(self.output_dir, "labels", label_filename)
            
            with open(label_path, 'w') as f:
                for bbox in bboxes:
                    f.write(f"{bbox['class_id']} {bbox['x_center']:.6f} {bbox['y_center']:.6f} "
                           f"{bbox['width']:.6f} {bbox['height']:.6f}\n")
            
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{num_images} images")
        
        # Save class mapping
        class_mapping_path = os.path.join(self.output_dir, "classes.json")
        with open(class_mapping_path, 'w') as f:
            json.dump(self.classes, f, indent=2)
        
        print(f"Dataset generation complete! Generated {num_images} images.")
        print(f"Images saved to: {os.path.join(self.output_dir, 'images')}")
        print(f"Labels saved to: {os.path.join(self.output_dir, 'labels')}")
        print(f"Class mapping saved to: {class_mapping_path}")

if __name__ == "__main__":
    generator = FODDatasetGenerator()
    generator.generate_dataset(num_images=10, objects_per_image=(1, 5))
