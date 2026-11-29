import os
import cv2
import pytest

from vcount.detector import Detector

IMAGE_PATH = "data/test_face.jpg"
MODEL_PATH = "models/yolov8n-face.onnx"


@pytest.mark.skipif(
    not os.path.exists(IMAGE_PATH) or not os.path.exists(MODEL_PATH),
    reason="Test image or face model not available"
)
def test_real_image_detection():
    detector = Detector(
        MODEL_PATH,
        input_size=640,
        conf=0.35
    )

    image = cv2.imread(IMAGE_PATH)
    assert image is not None, f"Could not load {IMAGE_PATH}"

    detections = detector.detect(image)

    for det in detections:
        assert det.bbox.shape == (4,)
        assert det.kps.shape == (5, 2)
