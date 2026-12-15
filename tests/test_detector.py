import cv2
import numpy as np

from fmv import detector
from fmv.detector import Detector, Scene
from fmv.geometry import Point

RNG = np.random.default_rng(1)


def picture():
    return np.kron(RNG.integers(0, 255, (18, 32, 1), np.uint8), np.ones((20, 20, 3), np.uint8))


class Clip:
    def image(self, bgr):
        return np.array([1.0, 0.0])


class Ocr:
    found = [Point(.3, .8), Point(.7, .8)]

    words = ["Explain", "Run away"]

    def places(self, frame):
        return self.found

    def blocks(self, frame):
        return list(zip(self.words, self.found))


def feed(monkeypatch, cfg, frames):
    monkeypatch.setattr(detector, "Clip", Clip)
    monkeypatch.setattr(detector, "Ocr", Ocr)
    d = Detector(cfg)
    return [d.observe(f) for f in frames]


def test_still_screen_triggers_but_video_and_fades_do_not(monkeypatch, make_cfg):
    cfg, still = make_cfg(), picture()
    assert not any(feed(monkeypatch, cfg, [picture() for _ in range(12)]))
    assert not any(feed(monkeypatch, cfg, [np.zeros_like(still)] * 12))
    assert not any(feed(monkeypatch, cfg, [np.full_like(still, 120)] * 12))
    result = feed(monkeypatch, cfg, [picture() for _ in range(8)] + [still] * 8)
    assert 2 <= result.index(True) - 8 <= 5


def test_subtitles_and_the_back_button_do_not_trigger(monkeypatch, make_cfg):
    still = picture()
    monkeypatch.setattr(Ocr, "found", [Point(.5, .9)])
    assert not any(feed(monkeypatch, make_cfg(), [still] * 12))
    monkeypatch.setattr(Ocr, "found", [Point(.5, .9), Point(.03, .05)])
    assert not any(feed(monkeypatch, make_cfg(no_click_zones=[[0, 0, .1, .1]]), [still] * 12))


def test_a_fixed_prompt_over_moving_video_triggers(monkeypatch, make_cfg):
    monkeypatch.setattr(Ocr, "found", [Point(.5, .2)])
    assert any(feed(monkeypatch, make_cfg(), [picture() for _ in range(4)]))


def test_an_icon_next_to_a_subtitle_does_not_trigger(monkeypatch, make_cfg):
    monkeypatch.setattr(Ocr, "words", ["&", "I have no idea"])
    assert not any(feed(monkeypatch, make_cfg(), [picture()] * 12))


def test_scene_is_gone_only_when_the_option_texts_are():
    def screen(level, *texts):
        f = np.full((720, 1280, 3), level, np.uint8)
        for text, x in texts:
            cv2.putText(f, text, (x, 600), 0, 1, (255, 255, 255), 2)
        return f
    left, right = ("Explain", 260), ("Run away", 900)
    scene = Scene.of(screen(40, left, right), (Point(.25, .82), Point(.75, .82)))
    assert not scene.gone(screen(120, left, right), 8)
    assert not scene.gone(screen(40, left), 8)
    assert scene.gone(screen(40), 8)
    assert scene.gone(screen(40, ("I have no idea", 500)), 8)
