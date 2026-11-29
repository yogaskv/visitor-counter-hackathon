# Anonymous People Counting — Prototype

## Objective
Prototype an anonymous, frame-based people detection system for aggregate occupancy estimation.

## Method
- Model: YOLO11n
- Video: video_sample1.mp4
- Input resolution: 3840x2160
- Processing width: up to 640 pixels
- Sampling interval: every 5 frames
- Confidence threshold: 0.35
- Class: person
- Runtime: CPU-based prototype

## Preliminary Results
- Total frames: 240
- Sampled frames: 48
- Average detections per sampled frame: 22.17
- Maximum detections: 28
- Minimum detections: 18
- Measured processing time: 18.9 seconds

## Output Files
- results/frame_counts.csv
- results/benchmark_summary.json
- results/benchmark_report.txt

## Privacy
This prototype does not perform facial recognition, biometric identification,
or persistent identity tracking. Its output consists of aggregate detections
from sampled video frames.

## Limitations
- Frame detections are not ground-truth counts.
- Counts can fluctuate due to occlusion and detector errors.
- This experiment does not measure unique visitors.
- It does not measure entry/exit events.
- Accuracy has not yet been independently validated.
- Performance results apply to this particular test run.

## Future Work
- Evaluate detection accuracy against manually annotated frames.
- Benchmark different image sizes and sampling intervals.
- Test across more video samples.
- Explore aggregate occupancy visualizations.
