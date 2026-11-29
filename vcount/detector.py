
"""YOLOv8n-face detector with a persistent ONNX Runtime session."""

from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

REG_MAX = 16
STRIDES = (8, 16, 32)


@dataclass
class Detection:
    bbox: np.ndarray
    score: float
    kps: np.ndarray

    @property
    def size(self):
        return min(
            self.bbox[2] - self.bbox[0],
            self.bbox[3] - self.bbox[1]
        )


class Detector:
    def __init__(self, model_path, input_size, conf, nms_iou=0.45):
        if input_size % 32:
            raise ValueError("det_input_size must be a multiple of 32")

        self.model_path = model_path
        self.size = input_size
        self.conf = conf
        self.nms_iou = nms_iou

        # Create the ONNX Runtime session ONCE.
        # Reuse it for every subsequent detection.
        options = ort.SessionOptions()
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name

        # Precompute detector anchor grids.
        self.anchors = {}

        for stride in STRIDES:
            n = input_size // stride
            ys, xs = np.mgrid[0:n, 0:n]

            self.anchors[stride] = (
                np.stack([xs.ravel(), ys.ravel()], axis=1)
                .astype(np.float32) + 0.5
            )

    def detect(self, frame):
        h, w = frame.shape[:2]

        scale = self.size / max(h, w)

        resized = cv2.resize(
            frame,
            (round(w * scale), round(h * scale)),
            interpolation=cv2.INTER_AREA
        )

        rh, rw = resized.shape[:2]

        canvas = np.full(
            (self.size, self.size, 3),
            114,
            dtype=np.uint8
        )

        canvas[:rh, :rw] = resized

        blob = cv2.dnn.blobFromImage(
            canvas,
            1 / 255.0,
            swapRB=True
        )

        # Reuse the persistent session.
        outputs = self.session.run(
            None,
            {self.input_name: blob}
        )

        boxes = []
        scores = []
        kpss = []

        for out in outputs:
            stride = self.size // out.shape[2]

            p = out[0].reshape(out.shape[1], -1).T

            score = 1 / (
                1 + np.exp(-p[:, 4 * REG_MAX])
            )

            keep = score >= self.conf

            if not keep.any():
                continue

            p = p[keep]
            score = score[keep]
            anchor = self.anchors[stride][keep]

            dfl = p[:, :4 * REG_MAX].reshape(
                -1, 4, REG_MAX
            )

            dfl = np.exp(
                dfl - dfl.max(axis=2, keepdims=True)
            )

            dist = (
                dfl / dfl.sum(axis=2, keepdims=True)
            ) @ np.arange(REG_MAX, dtype=np.float32)

            box = np.concatenate(
                [
                    anchor - dist[:, :2],
                    anchor + dist[:, 2:]
                ],
                axis=1
            ) * stride

            kps = p[
                :, 4 * REG_MAX + 1:
            ].reshape(-1, 5, 3)[:, :, :2]

            kps = (
                kps * 2.0 + (anchor[:, None, :] - 0.5)
            ) * stride

            boxes.append(box)
            scores.append(score)
            kpss.append(kps)

        if not boxes:
            return []

        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        kpss = np.concatenate(kpss) / scale

        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)

        xywh = np.concatenate(
            [
                boxes[:, :2],
                boxes[:, 2:] - boxes[:, :2]
            ],
            axis=1
        )

        indices = cv2.dnn.NMSBoxes(
            xywh.tolist(),
            scores.tolist(),
            self.conf,
            self.nms_iou
        )

        if indices is None or len(indices) == 0:
            return []

        return [
            Detection(
                boxes[i],
                float(scores[i]),
                kpss[i]
            )
            for i in np.array(indices).ravel()
        ]
