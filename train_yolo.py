from ultralytics import YOLO
import os
import torch

def train_fod_model():
    """
    Train YOLOv8 model on FOD dataset
    """
    print("=== FOD Detection Model Training ===")
    
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load YOLOv8 model (you can use different sizes: n, s, m, l, x)
    model = YOLO('yolov8n.pt')  # Start with nano for faster training
    
    # Training parameters
    training_args = {
        'data': 'yolo_dataset/fod_dataset.yaml',
        'epochs': 100,
        'imgsz': 640,
        'batch': 16,
        'device': device,
        'project': 'fod_training',
        'name': 'fod_detection',
        'save': True,
        'save_period': 10,  # Save checkpoint every 10 epochs
        'patience': 20,     # Early stopping patience
        'lr0': 0.01,        # Initial learning rate
        'lrf': 0.01,        # Final learning rate
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 7.5,         # Box loss gain
        'cls': 0.5,         # Class loss gain
        'dfl': 1.5,         # DFL loss gain
        'pose': 12.0,       # Pose loss gain
        'kobj': 2.0,        # Keypoint object loss gain
        'label_smoothing': 0.0,
        'nbs': 64,          # Nominal batch size
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,        # Validate during training
        'plots': True,      # Generate training plots
        'verbose': True,    # Verbose output
    }
    
    print("Starting training...")
    print(f"Training arguments: {training_args}")
    
    # Start training
    results = model.train(**training_args)
    
    print("Training completed!")
    print(f"Results saved to: fod_training/fod_detection/")
    
    return results

def test_model(model_path="fod_training/fod_detection/best.pt"):
    """
    Test the trained model on validation set
    """
    print("\n=== Testing Trained Model ===")
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return
    
    # Load trained model
    model = YOLO(model_path)
    
    # Run validation
    results = model.val(data='yolo_dataset/fod_dataset.yaml')
    
    print("Validation results:")
    print(f"mAP50: {results.box.map50:.3f}")
    print(f"mAP50-95: {results.box.map:.3f}")
    print(f"Precision: {results.box.mp:.3f}")
    print(f"Recall: {results.box.mr:.3f}")
    
    return results

if __name__ == "__main__":
    # Train the model
    train_results = train_fod_model()
    
    # Test the model
    test_results = test_model()
