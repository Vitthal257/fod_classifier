from ultralytics import YOLO

print("=== Simple FOD Training ===")

# Load YOLOv8 nano model (smallest, fastest)
model = YOLO('yolov8n.pt')

# Train with basic parameters
results = model.train(
    data='yolo_dataset/fod_dataset.yaml',  # Your dataset config
    epochs=50,                             # 50 epochs (not too many)
    imgsz=640,                            # 640x640 image size
    batch=8,                              # Small batch size for stability
    project='fod_training',               # Save to fod_training folder
    name='fod_detection'                  # Model name
)

print("✅ Training completed!")
print("Results saved to: fod_training/fod_detection/")