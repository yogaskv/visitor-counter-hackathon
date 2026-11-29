# Visitor Counter - Benchmark Results

## Original Baseline

- Date: 28 November 2026
- Version: Original unmodified project
- Test video: record_20250620_190324.mp4
- Video frames: 1502
- Video duration: 60.0 seconds
- Video FPS: 25.03
- Frames processed: 1502
- Unique visitors: 3
- Events: 6

## Performance

| Metric | Original Baseline |
|---|---:|
| Processing FPS | 6.08 |
| Real-time factor | 0.24x |
| First tenth FPS | 6.52 |
| Last tenth FPS | 5.46 |
| FPS decline | 16% |
| Latency p50 | 9510.9 ms |
| Latency p95 | 10031.7 ms |
| Worst latency | 10269.5 ms |
| End-to-end wall time | 248.89 seconds |
| CPU-seconds | 906.2 |
| Average busy cores | 3.64 |
| Average machine CPU load | 45.5% |
| Peak RAM | 866 MB |
| RAM growth | -11.0 MB |

## Output Consistency

- Evaluator output check: PASS
- Events: 6
- Unique visitors: 3
- Faces database rows: 3
- Every entry has an exit: PASS
- Every event has a crop: PASS
- Every event has a database row: PASS
- Every event has a log line: PASS

## Baseline Artifacts

- Scorecard: out-baseline/scorecard.json
- Metrics: out-baseline/metrics.json
- Database: out-baseline/visitors.db
- Events JSONL: out-baseline/events.jsonl
- Event log: out-baseline/events.log
- Entry/exit crops: out-baseline/logs/
- Baseline comparison file: baseline.json

## Notes

This is the original baseline measured before optimization.
No pipeline configuration or source code changes were made for this baseline run.
Output consistency passed, but this is not a ground-truth recognition accuracy measurement.

## Optimization 1 - Reuse ONNX Detector Session

- Change: Created the detector ONNX Runtime session once during initialization and reused it for inference.
- Baseline FPS: 6.08
- Optimized FPS: 11.07
- Speed improvement: +82.1%
- Baseline CPU seconds: 906.2
- Optimized CPU seconds: 607.0
- Baseline memory: 866 MB
- Optimized memory: 875 MB
- Visitors detected: 3 in both runs
- Events: 6 in both runs
- Output consistency: PASS in both runs
- Optimized output folder: out-opt1

The detector session reuse optimization improved throughput while maintaining output consistency on the tested video.
