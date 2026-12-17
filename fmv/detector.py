"""Free local detection of choice screens: examples or separate texts (A), little movement (B),
blank-frame filter (C)."""
import hashlib
import math
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

from .config import ROOT, Config
from .geometry import Point, clickable
from .ocr import Ocr

REPO = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
MODEL = "onnx/vision_model_quantized.onnx"
MODEL_SHA256 = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
IMAGE_TEMPERATURE = 0.02
SAME_TEXT = 0.5      # measured: real options at most 0.38 on rejected screens, signs mostly above 0.5
SAME_PICTURE = 0.6   # measured: a waiting screen stays above this for 5 s or more, story video almost never
SAME_OUTLINE = 0.5   # measured: at least 0.97 while a choice is up, at most 0.07 after it


def model_file() -> Path:
    path = ROOT / "models" / Path(MODEL).name
    if not path.exists():
        print(f"Downloading {MODEL} (first run only)...")
        path.parent.mkdir(exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(REPO + MODEL, part)
        if hashlib.sha256(part.read_bytes()).hexdigest() != MODEL_SHA256:
            part.unlink()
            raise SystemExit("The downloaded model is not the expected file. Try again.")
        part.replace(path)
    return path


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Clip:
    def __init__(self):
        self._vision = onnxruntime.InferenceSession(str(model_file()))

    def image(self, bgr: np.ndarray) -> np.ndarray:
        # Squash rather than centre-crop: options can sit at the far left and right edges.
        rgb = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        x = ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        return _unit(self._vision.run(["image_embeds"], {"pixel_values": x})[0][0])


def load_examples(clip: Clip, examples: Path) -> dict[str, np.ndarray]:
    """Embeddings per class, cached on disk by file name, size and modification time."""
    cache_file = examples / "embeddings.npz"
    cache = dict(np.load(cache_file)) if cache_file.exists() else {}
    fresh, out = {}, {}
    for label in ("choice", "normal"):
        rows = []
        for p in sorted((examples / label).glob("*.[jp][pn]g")):
            st = p.stat()
            key = f"{label}/{p.name}/{st.st_size}/{st.st_mtime_ns}"
            fresh[key] = cache[key] if key in cache else clip.image(cv2.imread(str(p)))
            rows.append(fresh[key])
        out[label] = np.array(rows)
    if fresh.keys() != cache.keys():
        examples.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, **fresh)
    return out


def small_gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def outline(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)


def _layout(edges: np.ndarray) -> np.ndarray:
    """The outline as a blurred unit vector, so the dot product of two says how alike the pictures are."""
    v = cv2.resize(cv2.GaussianBlur(edges, (0, 0), 1.5), (320, 180)).ravel()
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def _same_outline(a: np.ndarray, b: np.ndarray, at: Point) -> bool:
    x, y = int(at.x * 640), int(at.y * 360)
    area = np.s_[max(y - 12, 0):y + 13, max(x - 40, 0):x + 41]
    a, b = a[area] - a[area].mean(), b[area] - b[area].mean()
    size = float(np.linalg.norm(a) * np.linalg.norm(b))
    return size > 0 and float((a * b).sum()) / size > SAME_OUTLINE


def _was_seen(before: np.ndarray, now: np.ndarray, at: Point) -> bool:
    """True when the text now at this point was anywhere on the earlier screen. The camera may have moved."""
    x, y = int(at.x * 640), int(at.y * 360)
    text = now[max(y - 8, 0):y + 9, max(x - 16, 0):x + 17]
    return float(cv2.matchTemplate(before, text, cv2.TM_CCOEFF_NORMED).max()) > SAME_TEXT


@dataclass(frozen=True)
class Scene:
    """A remembered screen. With points, it is gone when most option texts are gone, so a moving
    background or a hover highlight does not matter. Without points the whole picture is compared."""
    gray: np.ndarray
    outline: np.ndarray
    points: tuple[Point, ...]

    @classmethod
    def of(cls, frame: np.ndarray, points=()) -> "Scene":
        return cls(small_gray(frame), outline(frame), tuple(points))

    def gone(self, frame: np.ndarray, threshold: float) -> bool:
        if not self.points:
            return float(cv2.absdiff(self.gray, small_gray(frame)).mean()) > threshold
        now = outline(frame)
        return sum(not _same_outline(self.outline, now, p) for p in self.points) > len(self.points) / 2


def _xy(p: Point) -> tuple[float, float]:
    return p.x, p.y


def _without_subtitle(places: tuple[Point, ...]) -> tuple[Point, ...]:
    """Drop a text at the bottom centre, unless another text is in line with it, as in a list of options."""
    def is_subtitle(p: Point) -> bool:
        return abs(p.x - 0.5) < 0.03 and p.y > 0.8 and not any(
            q is not p and (abs(q.x - p.x) < 0.03 or abs(q.y - p.y) < 0.03) for q in places)
    return tuple(p for p in places if not is_subtitle(p))


def _is_prompt(at: Point) -> bool:
    """An instruction such as "Dodge!" is near the middle, above the place for subtitles."""
    return abs(at.x - 0.5) < 0.25 and at.y < 0.75


def _steady(now: tuple[Point, ...], before: tuple[Point, ...]) -> bool:
    """Options drawn over moving video stay in place. A subtitle in two lines does too, so the bottom middle is left out."""
    return (len(now) >= 2 and len(now) == len(before)
            and not all(abs(p.x - 0.5) < 0.15 and p.y > 0.75 for p in now)
            and all(math.dist(_xy(p), _xy(q)) < 0.02 for p, q in zip(sorted(now), sorted(before))))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(min(x, 60), -60)))


class Detector:
    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._clip = Clip()
        ex = load_examples(self._clip, cfg.game_dir / "examples")
        self.few_shot = len(ex["choice"]) > 0 and len(ex["normal"]) > 0
        self._refs = ex
        self._ocr = Ocr()
        print(f"Detector: {len(ex['choice'])} choice and {len(ex['normal'])} normal examples" if self.few_shot else
              "WARNING: no examples in both examples/choice and examples/normal. Only choices with two or more "
              "separate texts will be noticed.")
        self._ignored = deque(maxlen=10)   # (ignored until this sample, outline)
        self._age = 0
        self.reset()

    def reset(self) -> None:
        self._previous = None
        self._diffs = deque(maxlen=max(round(self._cfg.sample_fps), 2))
        self._layouts = deque(maxlen=round(self._cfg.loop_s * self._cfg.sample_fps) + 1)
        self._hits = 0
        self._places: tuple[Point, ...] = ()
        self.score = 0.0
        self.points: tuple[Point, ...] = ()

    def embed(self, frame: np.ndarray) -> np.ndarray:
        return self._clip.image(frame)

    def similarity(self, embedding: np.ndarray) -> float:
        """0..1. Nearest neighbours per class, so uneven example counts don't bias it."""
        near = {label: np.sort(refs @ embedding)[-self._cfg.knn_k:].mean() for label, refs in self._refs.items()}
        return _sigmoid((near["choice"] - near["normal"]) / IMAGE_TEMPERATURE)

    def observe(self, frame: np.ndarray) -> bool:
        """Feed one sampled frame. True when a choice screen is likely showing."""
        cfg, gray = self._cfg, small_gray(frame)
        if self._previous is not None:
            self._diffs.append(float(cv2.absdiff(self._previous, gray).mean()))
        self._previous = gray
        if gray.mean() < cfg.dark_mean or gray.std() < cfg.flat_std:
            self._layouts.clear()
            self._miss()
            return False
        looping = self._looping(frame)
        # The median ignores the one big difference made when the options pop in.
        still = len(self._diffs) == self._diffs.maxlen and np.median(self._diffs) < cfg.still_threshold
        places = self._new(frame, tuple(p for p in self._ocr.places(frame) if clickable(p, cfg.no_click_zones)))
        places = _without_subtitle(places)
        steady, self._places = _steady(places, self._places), places
        # Two separate texts work in scenes that no example covers.
        if (still or steady) and len(places) >= 2:
            points, score = places, 1.0
        elif len(places) == 1 and _is_prompt(places[0]):
            # Quick-time events run over moving video, but their text stays in place.
            points, score = places, 1.0
            if self._hits and len(self.points) == 1 and math.dist(_xy(places[0]), _xy(self.points[0])) > 0.02:
                self._hits = 0
        else:
            points, score = (), self.similarity(self.embed(frame)) if still and self.few_shot else 0.0
            if looping:
                score = 1.0
        if score < cfg.choice_threshold:
            self._miss()
            return False
        self.points, self.score = points, score
        self._hits += 1
        if self._hits == 2 and points and not self._readable(frame, points):
            if looping:
                self.points = ()
            else:
                self._miss()
        return self._hits >= 2

    def _looping(self, frame: np.ndarray) -> bool:
        """True when the picture stayed the same for loop_s, as on a screen that waits for a click on an icon."""
        now = _layout(outline(frame))
        self._layouts.append(now)
        return (len(self._layouts) == self._layouts.maxlen
                and all(float(now @ old) > SAME_PICTURE for old in self._layouts)
                and not any(until > self._age and float(now @ _layout(seen)) > SAME_PICTURE
                            for until, seen in self._ignored))

    def ignore(self, frame: np.ndarray) -> None:
        """Remember a screen that was not a choice, so its texts, such as signs, do not trigger again soon."""
        self._ignored.append((self._age + round(self._cfg.ignore_text_s * self._cfg.sample_fps), outline(frame)))

    def _new(self, frame: np.ndarray, places: tuple[Point, ...]) -> tuple[Point, ...]:
        self._age += 1
        known = [seen for until, seen in self._ignored if until > self._age]
        if not known or not places:
            return places
        now = outline(frame)
        return tuple(p for p in places if not any(_was_seen(seen, now, p) for seen in known))

    def _miss(self) -> None:
        self._hits, self.score, self.points = 0, 0.0, ()

    def _readable(self, frame: np.ndarray, points: tuple[Point, ...]) -> bool:
        """Icons can look like text. Reading is slow, so it runs only when about to trigger."""
        real = [at for text, at in self._ocr.blocks(frame) if sum(c.isalnum() for c in text) >= 2
                and any(math.dist(_xy(at), _xy(p)) < 0.05 for p in points)]
        return len(real) >= min(len(points), 2)
