import csv
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path("anonymous-counter/results")
csv_path = folder / "frame_counts.csv"

with csv_path.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

times = [float(r["timestamp_seconds"]) for r in rows]
counts = [int(r["people_detected"]) for r in rows]

plt.figure(figsize=(10, 5))
plt.plot(times, counts, marker="o")
plt.title("Anonymous People Detection — Sampled Frames")
plt.xlabel("Video time (seconds)")
plt.ylabel("People detected")
plt.grid(True)
plt.tight_layout()

chart_path = folder / "detections_chart.png"
plt.savefig(chart_path, dpi=150)
plt.close()

html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Anonymous People Counting</title>
<style>
body {{
    font-family: Arial, sans-serif;
    background: #f3f5f7;
    margin: 30px;
    color: #222;
}}
.card {{
    background: white;
    padding: 24px;
    border-radius: 12px;
    max-width: 950px;
    margin: auto;
    box-shadow: 0 3px 12px rgba(0,0,0,.08);
}}
.metrics {{
    display: flex;
    flex-wrap: wrap;
    gap: 20px;
}}
.metric {{
    background: #eef4ff;
    padding: 18px;
    border-radius: 10px;
    flex: 1;
    min-width: 150px;
}}
.metric h2 {{ margin-bottom: 5px; }}
img {{ max-width: 100%; }}
.note {{
    background: #fff8e8;
    padding: 14px;
    border-radius: 8px;
}}
</style>
</head>
<body>
<div class="card">
<h1>Anonymous People Counting</h1>
<p>Sampled-frame person detection experiment</p>

<div class="metrics">
<div class="metric"><h2>{len(counts)}</h2>Frames sampled</div>
<div class="metric"><h2>{sum(counts)/len(counts):.2f}</h2>Average detections</div>
<div class="metric"><h2>{max(counts)}</h2>Maximum detections</div>
<div class="metric"><h2>{min(counts)}</h2>Minimum detections</div>
</div>

<h2>Detection trend</h2>
<img src="detections_chart.png">

<h3>Experiment configuration</h3>
<ul>
<li>Model: YOLO11n</li>
<li>Sampling: every 5 frames</li>
<li>Processing width: 640 pixels</li>
<li>Confidence threshold: 0.35</li>
<li>Detection category: person</li>
</ul>

<div class="note">
<b>Privacy:</b> Aggregate frame detections only.
No facial recognition or persistent identity tracking.
<br><br>
<b>Limitation:</b> Detection values are estimates and have not
been independently validated against ground truth.
</div>
</div>
</body>
</html>
"""

html_path = folder / "dashboard.html"
html_path.write_text(html, encoding="utf-8")

print("Chart:", chart_path)
print("Dashboard:", html_path)
