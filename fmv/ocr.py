"""Local text reading with RapidOCR. Free, no API calls."""
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from .geometry import Point

WIDTH = 784


def _small(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (WIDTH, round(frame.shape[0] * WIDTH / frame.shape[1])), interpolation=cv2.INTER_AREA)


def _merge(lines, shape) -> list[tuple[str, Point]]:
    """Join lines stacked closely above each other. Takes (x0, y0, x1, y1, text), returns texts with centres."""
    merged = []
    for x0, y0, x1, y1, text in sorted(lines, key=lambda b: b[1]):
        for m in merged:
            if y0 - m[3] < 0.6 * (y1 - y0) and min(x1, m[2]) - max(x0, m[0]) > 0.5 * min(x1 - x0, m[2] - m[0]):
                m[:] = [min(m[0], x0), m[1], max(m[2], x1), max(m[3], y1), f"{m[4]} {text}"]
                break
        else:
            merged.append([x0, y0, x1, y1, text])
    h, w = shape[:2]
    return [(m[4], Point(float((m[0] + m[2]) / 2 / w), float((m[1] + m[3]) / 2 / h))) for m in merged]


class Ocr:
    def __init__(self):
        self._engine = RapidOCR(det_limit_side_len=480, det_limit_type="min")

    def blocks(self, frame: np.ndarray) -> list[tuple[str, Point]]:
        """Read every text block."""
        small = _small(frame)
        found, _ = self._engine(small, use_det=True, use_cls=False, use_rec=True)
        return _merge([(*np.min(box, axis=0), *np.max(box, axis=0), text)
                       for box, text, score in found or [] if float(score) > 0.6], small.shape)

    def places(self, frame: np.ndarray) -> list[Point]:
        """Only find where text is. Several times faster than reading it."""
        small = _small(frame)
        found, _ = self._engine(small, use_det=True, use_cls=False, use_rec=False)
        boxes = [] if found is None else found
        return [at for _, at in _merge([(*np.min(b, axis=0), *np.max(b, axis=0), "") for b in boxes], small.shape)]
