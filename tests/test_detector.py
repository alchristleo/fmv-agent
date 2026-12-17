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
    with monkeypatch.context() as m:
        m.setattr(Ocr, "found", [Point(.5, .84), Point(.5, .9)])     # a subtitle in two lines
        assert not any(feed(m, cfg, [picture() for _ in range(12)]))
    assert not any(feed(monkeypatch, cfg, [np.zeros_like(still)] * 12))
    assert not any(feed(monkeypatch, cfg, [np.full_like(still, 120)] * 12))
    monkeypatch.setattr(Ocr, "places", lambda self, frame: [Point(p.x, p.y - frame[0, 0, 0] / 1000)
                                                           for p in self.found])  # the text moves with the video
    moving = [picture() for _ in range(8)]
    for i, frame in enumerate(moving):
        frame[0, 0] = 30 * i
    still[0, 0] = 0
    result = feed(monkeypatch, cfg, moving + [still] * 8)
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


def test_options_that_stay_put_over_moving_video_trigger(monkeypatch, make_cfg):
    monkeypatch.setattr(Ocr, "found", [Point(.26, .84), Point(.74, .84)])
    assert any(feed(monkeypatch, make_cfg(), [picture() for _ in range(6)]))


def test_a_looping_screen_without_text_triggers_until_it_is_rejected(monkeypatch, make_cfg):
    monkeypatch.setattr(Ocr, "found", [])
    monkeypatch.setattr(detector, "Clip", Clip)
    monkeypatch.setattr(detector, "Ocr", Ocr)
    d, hotspots = Detector(make_cfg(loop_s=5, ignore_text_s=60)), picture()
    seen = [d.observe(hotspots) for _ in range(30)]
    assert 20 <= seen.index(True) <= 23
    assert d.points == ()
    d.ignore(hotspots)
    assert not any([d.observe(hotspots) for _ in range(40)])
    other = picture()
    assert any([d.observe(other) for _ in range(30)])


def test_icons_mistaken_for_text_do_not_hide_a_looping_screen(monkeypatch, make_cfg):
    monkeypatch.setattr(Ocr, "words", ["", ""])
    assert any(feed(monkeypatch, make_cfg(loop_s=5), [picture()] * 30))


def test_rejected_signs_are_ignored_but_new_options_are_not(monkeypatch, make_cfg):
    def street(shake, *options):
        f = np.full((720, 1280, 3), 60, np.uint8)
        for text, x, y in (("CAM1", 100 + shake, 90), ("No. 13", 1000 + shake, 360), *options):
            cv2.putText(f, text, (x, y), 0, 1.2, (255, 255, 255), 2)
        return f
    signs, options = [Point(.11, .11), Point(.83, .48)], [Point(.28, .81), Point(.72, .81)]
    monkeypatch.setattr(Ocr, "found", signs)
    monkeypatch.setattr(Ocr, "words", ["CAM1", "No. 13", "Run", "Call"])
    monkeypatch.setattr(detector, "Clip", Clip)
    monkeypatch.setattr(detector, "Ocr", Ocr)
    d = Detector(make_cfg(ignore_text_s=5))
    assert any([d.observe(street(0)) for _ in range(8)])
    d.ignore(street(0))
    assert not any([d.observe(street(12)) for _ in range(8)])
    monkeypatch.setattr(Ocr, "found", signs + options)
    choice = street(12, ("Run", 320, 600), ("Call", 880, 600))
    assert any([d.observe(choice) for _ in range(4)]) and d.points == tuple(options)
    monkeypatch.setattr(Ocr, "found", signs)
    assert any([d.observe(street(12)) for _ in range(20)])


def test_a_subtitle_is_dropped_but_not_an_option_in_a_row_or_list():
    subtitle, sign = Point(.5, .91), Point(.76, .15)
    assert detector._without_subtitle((subtitle, sign)) == (sign,)
    row = Point(.2, .91), Point(.5, .91), Point(.8, .91)
    column = Point(.5, .7), Point(.5, .8), Point(.5, .9)
    assert detector._without_subtitle(row) == row and detector._without_subtitle(column) == column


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
