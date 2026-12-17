"""Reads a chapter map: which branches have not been seen yet, and which scene card leads to each."""
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .geometry import Point

WIDTH = 1280          # every frame and template is compared at this width
BRANCH = 0.1095      # distance from the middle of a card to the symbols of its branches
TRUNK = 0.0545        # distance from a symbol back to the line that its branch leaves
EDGE = 22             # a line that comes this close to the edge of the view may go on outside it
ON_MAP = 12           # median difference from the empty map below which a frame is the map


class Branch(NamedTuple):
    card: Point        # the scene card to click
    look: np.ndarray   # its picture, to recognise the card after the map moved
    rank: int          # place of one unseen branch from the top, or from the bottom as -1, -2 when the top is not visible
    unseen: int        # branches of this card not seen yet
    whole: bool        # False when some branches are outside the view


def scaled(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (WIDTH, round(frame.shape[0] * WIDTH / frame.shape[1])), interpolation=cv2.INTER_AREA)


def _bright_detail(image: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    return cv2.morphologyEx(image.max(axis=2), cv2.MORPH_TOPHAT, kernel).astype(np.float32)


class Templates:
    """Small pictures of the game's symbols from games/<name>/map: padlock, skip, playing (the rewind button) and back (.png)."""

    def __init__(self, folder: Path):
        self._images = {}
        for name in ("padlock", "skip", "playing", "back"):
            image = cv2.imread(str(folder / f"{name}.png"))
            if image is None:
                raise SystemExit(f"Missing {folder / name}.png. See 'Unlocking a chapter map' in the README.")
            # name-<anything>.png is the same symbol in other lighting, such as a see-through button on a bright scene
            self._images[name] = [image] + [cv2.imread(str(p)) for p in sorted(folder.glob(f"{name}-*.png"))]
        marker = cv2.imread(str(folder / "marker.png"))     # only for games that put symbols on things to click
        self._marker = None if marker is None else _bright_detail(marker)

    def markers(self, frame: np.ndarray, threshold: float = 0.65) -> list[Point]:
        """Symbols drawn over the picture, such as an eye on each thing to look at. The picture behind them is ignored."""
        if self._marker is None:
            return []
        image, small = self._marker, _bright_detail(scaled(frame))
        h, w = image.shape
        score = cv2.matchTemplate(small, image, cv2.TM_CCOEFF_NORMED)
        mean, square = cv2.blur(small, (w, h)), cv2.blur(small * small, (w, h))
        contrast = np.sqrt(np.maximum(square - mean * mean, 0))[h // 2:, w // 2:][:score.shape[0], :score.shape[1]]
        score[~np.isfinite(score) | (contrast < 0.35 * image.std())] = -1
        found = []
        while len(found) < 40:
            _, best, _, (x, y) = cv2.minMaxLoc(score)
            if best < threshold:
                break
            found.append(Point((x + w / 2) / small.shape[1], (y + h / 2) / small.shape[0]))
            score[max(y - h, 0):y + h + 1, max(x - w, 0):x + w + 1] = -1
        return sorted(found, key=lambda p: (round(p.y, 1), p.x))

    def find(self, name: str, frame: np.ndarray, threshold: float = 0.75) -> list[Point]:
        small = scaled(frame)
        found = [p for image in self._images[name] for p in self._find(image, small, threshold)]
        return [p for i, p in enumerate(found) if all(abs(p.x - q.x) + abs(p.y - q.y) > 0.02 for q in found[:i])]

    @staticmethod
    def _find(image: np.ndarray, small: np.ndarray, threshold: float) -> list[Point]:
        score = cv2.matchTemplate(small, image, cv2.TM_CCOEFF_NORMED)
        h, w = image.shape[:2]
        found = []
        score[~np.isfinite(score) | (score > 1.01)] = -1    # flat areas have no defined score
        while len(found) < 40:
            _, best, _, (x, y) = cv2.minMaxLoc(score)
            if best < threshold:
                break
            found.append(Point((x + w / 2) / small.shape[1], (y + h / 2) / small.shape[0]))
            score[max(y - h // 2, 0):y + h // 2 + 1, max(x - w // 2, 0):x + w // 2 + 1] = -1
        return found


class ChapterMap:
    """The backdrop stays still while the cards move over it, so the median of several views is the empty map."""

    def __init__(self, views: list[np.ndarray], templates: Templates, trace: bool = False):
        self.empty = np.median([scaled(v) for v in views], axis=0).astype(np.uint8)
        self._templates = templates
        self._trace = trace

    def shown(self, frame: np.ndarray) -> bool:
        return float(np.median(cv2.absdiff(scaled(frame), self.empty))) < ON_MAP

    def _drawn(self, small: np.ndarray) -> np.ndarray:
        return (cv2.absdiff(small, self.empty).max(axis=2) > 25).astype(np.uint8)

    def same_view(self, a: np.ndarray, b: np.ndarray) -> bool:
        """True when the map did not move. Only the cards and lines count, as some backdrops sparkle."""
        return float((self._drawn(scaled(a)) != self._drawn(scaled(b))).mean()) < 0.005

    def leaves(self, frame: np.ndarray) -> set[tuple[int, int]]:
        """The sides where a line or card goes on outside the view, as (right, down) steps."""
        drawn, b = self._drawn(scaled(frame)), 16
        sides = {(0, -1): drawn[:b], (0, 1): drawn[-b:], (-1, 0): drawn[:, :b], (1, 0): drawn[:, -b:]}
        return {side for side, strip in sides.items() if strip.sum() >= 4}

    def cards(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        drawn = cv2.morphologyEx(self._drawn(scaled(frame)), cv2.MORPH_CLOSE, np.ones((9, 9)))
        solid = cv2.morphologyEx(drawn, cv2.MORPH_OPEN, np.ones((35, 35)))
        _, _, stats, _ = cv2.connectedComponentsWithStats(solid)
        return [tuple(int(v) for v in s[:4]) for s in stats[1:]]

    def _symbols(self, small: np.ndarray, x: int) -> list[float]:
        """Heights of the round symbols in one column. The dashed lines through them are only 1 or 2 pixels tall."""
        strip = cv2.absdiff(small, self.empty)[:, max(x - 8, 0):x + 9].max(axis=2)
        rows = np.flatnonzero((strip > 25).any(axis=1))
        runs = np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1) if len(rows) else []
        return [float(r.mean()) for r in runs if 6 <= r[-1] - r[0] <= 30]

    def _trunk(self, small: np.ndarray, x: int, y: float) -> tuple[int, int]:
        """Top and bottom of the upright line that joins a card's branches, at the height of one of them."""
        drawn = (cv2.absdiff(small, self.empty)[:, max(x - 5, 0):x + 6].max(axis=2) > 25).any(axis=1)
        rows = np.flatnonzero(drawn)
        for run in np.split(rows, np.flatnonzero(np.diff(rows) > 20) + 1) if len(rows) else []:
            if run[0] - 12 <= y <= run[-1] + 12:
                return int(run[0]), int(run[-1])
        return round(y), round(y)

    def _stops(self, small: np.ndarray, x: int, y: float) -> bool:
        """True when no line leaves the symbol on the right, so the story behind it has not been played."""
        row = round(y)
        beyond = cv2.absdiff(small, self.empty)[max(row - 3, 0):row + 4, x + 16:x + round(TRUNK * small.shape[1]) - 4]
        return int((beyond.max(axis=2) > 25).any(axis=0).sum()) < 8

    def branches(self, frame: np.ndarray) -> list[Branch]:
        return self._traced(frame) if self._trace else self._fixed(frame)

    def _traced(self, frame: np.ndarray) -> list[Branch]:
        """For maps whose distances vary: each padlock's line is followed left to its trunk, and the trunk to its card."""
        small = scaled(frame)
        h, w = small.shape[:2]
        drawn = self._drawn(small).astype(bool)
        cards = self.cards(frame)
        found = {}
        for lock in self._templates.find("padlock", frame):
            lx, ly = round(lock.x * w), round(lock.y * h)
            row = drawn[max(ly - 2, 0):ly + 3].any(axis=0)
            x, end = lx - 12, lx - 12
            while x > 0 and x > end - 14:
                if row[x]:
                    end = x
                x -= 1
            top, bottom = self._trunk(small, end, ly)
            near = [c for c in cards if c[0] + c[2] <= end + 4 and top - 12 <= c[1] + c[3] / 2 <= bottom + 12]
            if not near:
                continue
            cx, cy, cw, ch = max(near, key=lambda c: c[0] + c[2])
            if cx <= 4 or cy <= 4 or cy + ch >= h - 4:
                continue
            above, below = top < EDGE, bottom > h - EDGE
            rows = [y for y in self._symbols(small, lx) if max(top - 12, EDGE) <= y <= min(bottom + 12, h - EDGE)]
            if not rows:
                continue
            rank = min(range(len(rows)), key=lambda i: abs(rows[i] - ly))
            key = (cx, cy)
            if key in found:
                found[key][3] += 1
                continue
            found[key] = [Point((cx + cw / 2) / w, (cy + ch * 0.6) / h),
                          small[cy + ch // 3:cy + ch - 4, cx + 8:cx + cw - 8].copy(),
                          rank - len(rows) if above else rank, 1, not (above or below)]
        return [Branch(*b) for b in found.values()]

    def _fixed(self, frame: np.ndarray) -> list[Branch]:
        """The cards with unseen branches. Skips a card while part of it, or both ends of its branches, are outside the view."""
        small = scaled(frame)
        h, w = small.shape[:2]
        locks = [(p.x * w, p.y * h) for p in self._templates.find("padlock", frame)]
        out = []
        for cx, cy, cw, ch in self.cards(frame):
            middle, x = cy + ch / 2, round(cx + cw / 2 + BRANCH * w)
            if cx <= 4 or cy <= 4 or cy + ch >= h - 4 or x + TRUNK * w >= w:
                continue
            top, bottom = self._trunk(small, x - round(TRUNK * w), middle)
            above, below = top < EDGE, bottom > h - EDGE
            if above and below:
                continue
            rows = [y for y in self._symbols(small, x) if max(top - 12, EDGE) <= y <= min(bottom + 12, h - EDGE)]
            unseen = [i for i, y in enumerate(rows) if self._stops(small, x, y)
                      or any(abs(lx - x) < 14 and abs(ly - y) < 10 for lx, ly in locks)]
            if unseen:
                out.append(Branch(Point((cx + cw / 2) / w, (cy + ch * 0.6) / h),
                                  small[cy + ch // 3:cy + ch - 4, cx + 8:cx + cw - 8].copy(),
                                  unseen[-1] - len(rows) if above else unseen[0], len(unseen), not (above or below)))
        return out


def same_card(a: np.ndarray, b: np.ndarray) -> bool:
    b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]) > 0.85     # different cards reach 0.8
