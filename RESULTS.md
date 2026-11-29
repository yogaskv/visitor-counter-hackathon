# \# Visitor Counter — Validation Results

#

# \## Project

#

# CPU-based face visitor counter using YOLOv8n-face detection, face tracking, ArcFace embeddings, SQLite persistence and event logging.

#

# Validation performed using the video `record\_20250620\_190324.mp4`.

#

# \## Original Baseline

#

# | Metric | Baseline |

# |---|---:|

# | Frames | 1502 |

# | Duration | 60 seconds |

# | Visitors | 3 |

# | Events | 6 |

# | Processing FPS | 6.08 |

# | Real-time factor | 0.24x |

# | CPU-seconds | 906.2 |

# | Peak RAM | 866 MB |

#

# \## Optimized Validation — Stage 9

#

# A clean run using the optimized pipeline was compared against the original baseline.

#

# | Metric | Result |

# |---|---:|

# | Frames | 1502 |

# | Visitors | 3 |

# | Events | 6 |

# | Processing FPS | 11.75 |

# | Speedup vs baseline | 1.93x |

# | Latency p50 | 4348.1 ms |

# | Latency p95 | 5651.8 ms |

# | Worst latency | 5952.5 ms |

# | CPU-seconds | 567.6 |

# | Average busy cores | 4.41 |

# | Peak RAM | 863 MB |

# | Memory growth | +0.1 MB |

#

# \### Event comparison

#

# \- Baseline event matches: 6/6

# \- Entry/exit consistency: PASS

# \- Event crops: PASS

# \- SQLite records: PASS

# \- Event log records: PASS

#

# The optimized run preserved the six baseline events within the evaluator's matching tolerance of 0.25 seconds.

#

# \## Repeated Stability Validation — Stage 10

#

# The source video was repeated twice during one run to test sustained operation.

#

# | Metric | Result |

# |---|---:|

# | Total frames | 3004 |

# | Video duration | 120 seconds |

# | Processing FPS | 12.37 |

# | Real-time factor | 0.49x |

# | Unique visitors | 3 |

# | Events | 12 |

# | Average busy cores | 4.46 |

# | Peak RAM | 869 MB |

# | Memory growth | +0.6 MB |

# | Memory growth per minute | +0.23 MB/min |

#

# \### Stability checks

#

# \- Entries and exits consistent: PASS

# \- Event crops verified: PASS

# \- SQLite records verified: PASS

# \- Event log records verified: PASS

# \- Output integrity: PASS

#

# The repeated run completed without observed output inconsistencies or significant memory growth during the 120-second test.

#

# \## Crash Recovery Validation — Stage 8

#

# A process was interrupted after database activity and subsequently rerun into the same output directory.

#

# \- Recovery test completed: PASS

# \- Event crops verified: PASS

# \- Database records verified: PASS

# \- Log records verified: PASS

#

# The recovery test produced a duplicate entry in the combined event output when replaying into the same output directory. Therefore, crash recovery and output integrity passed, but replay deduplication is not established by this test.

#

# \## Conclusions

#

# \- The optimized pipeline processed the validation video at approximately 1.93x the original baseline throughput.

# \- All six baseline events matched during the clean Stage 9 comparison.

# \- The 120-second repeated test completed with consistent event, database and crop outputs.

# \- Memory growth was low during the repeated test.

# \- Validation demonstrates output consistency and repeat-run stability on the tested footage. It does not establish ground-truth face-recognition accuracy.

#

# \## Test Artifacts

#

# Validation scorecards and runtime outputs are retained locally in the respective `out-stage-\*` directories. These generated artifacts are not intended to be committed to the source repository.
