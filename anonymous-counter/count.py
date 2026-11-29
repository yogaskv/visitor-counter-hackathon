import cv2
import csv
import time
from pathlib import Path
from ultralytics import YOLO

VIDEO = Path("data/video_sample1.mp4")
OUTPUT = Path("anonymous-counter/results")
OUTPUT.mkdir(parents=True, exist_ok=True)

MODEL = "yolo11n.pt"
SAMPLE_EVERY = 5
MAX_WIDTH = 640
CONFIDENCE = 0.35

def main():
    model = YOLO(MODEL)
    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    rows = []
    frame_index = 0
    started = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % SAMPLE_EVERY == 0:
            h, w = frame.shape[:2]
            if w > MAX_WIDTH:
                new_h = int(h * MAX_WIDTH / w)
                frame = cv2.resize(frame, (MAX_WIDTH, new_h))

            result = model.predict(
                frame,
                classes=[0],
                conf=CONFIDENCE,
                verbose=False
            )[0]

            count = len(result.boxes) if result.boxes is not None else 0
            rows.append({
                "frame": frame_index,
                "timestamp_seconds": round(frame_index / source_fps, 3),
                "people_detected": count
            })

        frame_index += 1

    cap.release()
    elapsed = time.perf_counter() - started

    csv_path = OUTPUT / "frame_counts.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["frame", "timestamp_seconds", "people_detected"]
        )
        writer.writeheader()
        writer.writerows(rows)

    counts = [r["people_detected"] for r in rows]

    print("Video frames:", total_frames)
    print("Frames sampled:", len(rows))
    print("Average detected per sampled frame:",
          round(sum(counts) / len(counts), 2) if counts else 0)
    print("Maximum detected in a sampled frame:", max(counts, default=0))
    print("Elapsed seconds:", round(elapsed, 2))
    print("CSV:", csv_path)

if __name__ == "__main__":
    main()
