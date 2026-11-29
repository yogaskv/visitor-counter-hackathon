import numpy as np
import pytest

from vcount.detector import Detector, Detection

MODEL_PATH = "models/yolov8n-face.onnx"


@pytest.mark.skipif(not __import__("os").path.exists(MODEL_PATH), reason="Face model not available")
def test_detector_structure():
    detector = Detector(
        model_path=MODEL_PATH,
        input_size=640,
        conf=0.35
    )

    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    detections = detector.detect(image)

    for detection in detections:
        assert isinstance(detection, Detection)
        assert detection.bbox.shape == (4,)
        assert detection.kps.shape == (5, 2)
