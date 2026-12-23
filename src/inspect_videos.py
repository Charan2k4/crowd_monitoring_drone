
#1. inspect_videos

# from pathlib import Path
# import cv2

# video_extensions = {".mp4", ".avi", ".mov", ".mkv"}
# video_folder = Path("videos")

# videos = [
#     path for path in video_folder.rglob("*")
#     if path.is_file() and path.suffix.lower() in video_extensions
# ]

# if not videos:
#     print("No video files found in the videos folder.")

# for path in videos:
#     cap = cv2.VideoCapture(str(path))

#     print(f"\nFile: {path}")
#     print("Opened:", cap.isOpened())

#     if cap.isOpened():
#         width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#         fps = cap.get(cv2.CAP_PROP_FPS)
#         frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

#         duration = frame_count / fps if fps > 0 else 0

#         print(f"Resolution: {width} x {height}")
#         print(f"FPS: {fps:.2f}")
#         print(f"Frames: {frame_count}")
#         print(f"Duration: {duration:.2f} seconds")

#     cap.release()

#------------------------------------------------------------------------------------------

#2. inspect_video_metadata
# from pathlib import Path
# import subprocess
# import imageio_ffmpeg

# PROJECT_DIR = Path(__file__).resolve().parent.parent
# VIDEO_DIR = PROJECT_DIR / "videos"

# ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
# extensions = {".mp4", ".avi", ".mov", ".mkv"}

# videos = sorted(
#     p for p in VIDEO_DIR.rglob("*")
#     if p.is_file() and p.suffix.lower() in extensions
# )

# for video in videos:
#     print("\n" + "=" * 70)
#     print("VIDEO:", video.name)
#     print("=" * 70)

#     result = subprocess.run(
#         [ffmpeg, "-hide_banner", "-i", str(video)],
#         capture_output=True,
#         text=True,
#         check=False
#     )

#     # FFmpeg prints metadata and stream details to stderr.
#     output = result.stderr

#     relevant_lines = [
#         line.strip()
#         for line in output.splitlines()
#         if any(word in line.lower() for word in [
#             "metadata:",
#             "location",
#             "latitude",
#             "longitude",
#             "gps",
#             "creation_time",
#             "timecode",
#             "handler_name",
#             "comment",
#             "encoder",
#             "stream #",
#             "duration:"
#         ])
#     ]

#     if relevant_lines:
#         print("\n".join(relevant_lines))
#     else:
#         print("No relevant metadata fields were displayed.")

# print("\nMetadata inspection finished. Original videos were not modified.")


#------------------------------------------------------------------------------------------

#3. inspect_streams


from pathlib import Path
import subprocess
import json
import imageio_ffmpeg

root = Path(__file__).resolve().parent.parent
video_dir = root / "videos"
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

extensions = {".mp4", ".avi", ".mov", ".mkv"}

for video in sorted(video_dir.rglob("*")):
    if not video.is_file() or video.suffix.lower() not in extensions:
        continue

    print(f"\n{'=' * 65}\nVIDEO: {video.name}\n{'=' * 65}")

    command = [
        ffmpeg, "-hide_banner",
        "-i", str(video),
        "-map", "0",
        "-c", "copy",
        "-f", "ffmetadata",
        "-"
    ]

    result = subprocess.run(
        command, capture_output=True, text=True, check=False
    )

    print("Metadata:")
    print(result.stdout[:5000] or "(No global metadata returned)")

    print("\nStream details:")
    print("\n".join(
        line for line in result.stderr.splitlines()
        if "Stream #" in line or "Data:" in line
    ) or "(No additional stream details shown)")
