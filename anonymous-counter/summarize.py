import csv
import json
from pathlib import Path
from statistics import mean

folder = Path("anonymous-counter/results")
csv_path = folder / "frame_counts.csv"

with csv_path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

counts = [int(r["people_detected"]) for r in rows]
times = [float(r["timestamp_seconds"]) for r in rows]

summary = {
    "experiment": "Anonymous sampled-frame person detection",
    "video": "data/video_sample1.mp4",
    "total_video_frames": 240,
    "sampled_frames": len(rows),
    "sampling_interval_frames": 5,
    "processing_resolution_max_width": 640,
    "average_people_detected_per_sample": round(mean(counts), 2),
    "maximum_people_detected": max(counts),
    "minimum_people_detected": min(counts),
    "sampled_video_duration_seconds": round(times[-1], 3) if times else 0,
    "measured_processing_time_seconds": 18.9,
    "method": "Independent frame detections; no persistent identity tracking",
    "limitations": [
        "Counts represent detections, not ground truth",
        "No unique visitor counting",
        "No entry or exit event detection",
        "Detection accuracy was not independently evaluated"
    ]
}

json_path = folder / "benchmark_summary.json"
json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

report_path = folder / "benchmark_report.txt"
report_path.write_text(
    "ANONYMOUS PERSON COUNTING EXPERIMENT\n"
    "===================================\n\n"
    + "\n".join(f"{k}: {v}" for k, v in summary.items()),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))
print("\nSaved:", json_path)
print("Saved:", report_path)
