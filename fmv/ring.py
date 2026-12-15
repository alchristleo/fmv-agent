"""Timing rings: a circle shrinks onto a fixed one, and the player must click when they meet.
Asking Claude takes longer than the event lasts, so this is measured locally."""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Point

WIDTH, HEIGHT = 640, 360
MIN_GAP = 0.2            # seconds between samples, so the shrinking is larger than the jitter
SAME = 2.5               # pixels that a fixed circle may jitter
MIN_SPEED, MAX_SPEED = 20, 200   # pixels per second. Measured: a real ring 32, background shapes 10 to 12


@dataclass(frozen=True)
class Ring:
    at: Point
    target: float        # radius to click at
    speed: float         # pixels per second
    hit_at: float        # when the moving circle gets there


def _circles(frame: np.ndarray) -> list[tuple[float, float, float]]:
    gray = cv2.cvtColor(cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    found = cv2.HoughCircles(cv2.GaussianBlur(gray, (3, 3), 0), cv2.HOUGH_GRADIENT_ALT, 1.5, 20,
                             param1=200, param2=0.8, minRadius=12, maxRadius=110)
    return [] if found is None else [tuple(map(float, c)) for c in found[0]]


def _around(circles, x: float, y: float) -> list[float]:
    return sorted((r for cx, cy, r in circles if math.dist((cx, cy), (x, y)) < SAME), reverse=True)


class RingFinder:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._before, self._when = [], 0.0

    def find(self, now: float, frame: np.ndarray) -> Ring | None:
        """Feed one sampled frame. Needs two samples to see that the outer circle shrinks."""
        passed = now - self._when
        if 0 <= passed < MIN_GAP:
            return None
        circles, before = _circles(frame), self._before
        self._before, self._when = circles, now
        if not 0 < passed < 1:
            return None
        for x, y, r in circles:
            old = _around(before, x, y)
            fixed = [f for f in _around(circles, x, y) if f < r - SAME and any(abs(f - o) <= SAME for o in old)]
            if not old or not fixed or any(abs(r - o) <= SAME for o in old):
                continue   # a circle that was already there does not move
            speed = (old[0] - r) / passed
            if old[0] - r > SAME and MIN_SPEED < speed < MAX_SPEED:
                target = sum(fixed[:2]) / len(fixed[:2])   # the middle of a band, or the only circle
                return Ring(Point(x / WIDTH, y / HEIGHT), target, speed, now + (r - target) / speed)
        return None
