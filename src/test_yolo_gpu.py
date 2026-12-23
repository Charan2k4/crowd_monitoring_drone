    
import torch
from ultralytics import YOLO

# 1. Confirm GPU availability
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Cannot run GPU test.")

print("GPU:", torch.cuda.get_device_name(0))

# 2. Load a pretrained YOLO segmentation model
print("Loading YOLO segmentation model...")
model = YOLO("yolo11n-seg.pt")

# 3. Run inference explicitly on GPU
print("Running inference on GPU...")
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    device=0,
    imgsz=640,
    save=True,
    verbose=True
)

# 4. Show detected objects and allocated GPU memory
for result in results:
    print("Detected classes:", result.names)
    print("Number of detected objects:", len(result.boxes))

print(
    "GPU memory allocated:",
    round(torch.cuda.memory_allocated(0) / 1024**3, 2),
    "GB"
)
print("Test completed successfully.")
