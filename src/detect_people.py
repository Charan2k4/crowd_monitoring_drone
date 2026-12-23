
from pathlib import Path
import csv
import cv2
import torch
from ultralytics import YOLO

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
VIDEO_DIR = PROJECT_DIR / "videos"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Process approximately 2 frames per second for this first test.
SAMPLE_EVERY_SECONDS = 0.5
CONFIDENCE = 0.35
IMAGE_SIZE = 640

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Check your GPU environment.")

print("Using GPU:", torch.cuda.get_device_name(0))

# Load pretrained segmentation model
model = YOLO("yolo11n-seg.pt")

extensions = {".mp4", ".avi", ".mov", ".mkv"}
videos = sorted(
    p for p in VIDEO_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
)

if not videos:
    raise FileNotFoundError(f"No videos found in {VIDEO_DIR}")

for video_path in videos:
    print(f"\nProcessing: {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("Could not open video. Skipping.")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        print("Invalid FPS. Skipping.")
        cap.release()
        continue

    frame_step = max(1, round(fps * SAMPLE_EVERY_SECONDS))
    output_video = OUTPUT_DIR / f"{video_path.stem}_detected.mp4"
    output_csv = OUTPUT_DIR / f"{video_path.stem}_counts.csv"

    writer = None
    rows = []
    frame_index = 0
    processed_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % frame_step != 0:
                frame_index += 1
                continue

            result = model.predict(
                source=frame,
                classes=[0],       # COCO class 0 = person
                device=0,          # Explicitly use NVIDIA GPU
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                verbose=False
            )[0]

            person_count = len(result.boxes)
            annotated = result.plot()

            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_video),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    max(1.0, fps / frame_step),
                    (width, height)
                )

                if not writer.isOpened():
                    raise RuntimeError(
                        f"Could not create output video: {output_video}"
                    )

            writer.write(annotated)
            rows.append({
                "frame_number": frame_index,
                "timestamp_seconds": round(frame_index / fps, 3),
                "person_count": person_count
            })

            processed_frames += 1
            if processed_frames % 50 == 0:
                print(
                    f"  Processed {processed_frames} sampled frames; "
                    f"current person count: {person_count}"
                )

            frame_index += 1

    finally:
        cap.release()
        if writer is not None:
            writer.release()

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        csv_writer = csv.DictWriter(
            file,
            fieldnames=[
                "frame_number",
                "timestamp_seconds",
                "person_count"
            ]
        )
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    print("Sampled frames processed:", processed_frames)
    print("Annotated video:", output_video)
    print("Frame counts:", output_csv)

print("\nAll videos processed.")
