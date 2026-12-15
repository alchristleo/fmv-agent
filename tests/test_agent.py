from types import SimpleNamespace

import numpy as np
import pytest

import agent
from fmv import detector
from fmv.brain import Decision, Option
from fmv.geometry import Point
from fmv.machine import State

FRAME = np.zeros((36, 64, 3), np.uint8)


class FakeMachine:
    def __init__(self):
        self.state, self.paused_until, self.handled = State.WATCHING, 0.0, None
        self.attempt = self._last_call = None
        self.resumed = 0

    def resume(self):
        self.paused_until, self.resumed = 0.0, self.resumed + 1


class Symbols:
    def __init__(self, *shown):
        self.shown = shown

    def find(self, name, frame, threshold=0.75):
        return [Point(.5, .5)] if name in self.shown else []


def decision(kind, *texts):
    return Decision(kind, tuple(Option(t, Point(.5, .5)) for t in texts), None, "")


@pytest.mark.parametrize("shown, asks", [(["back"], True), (["back", "playing"], False), ([], False)])
def test_asks_only_when_the_game_waits(shown, asks):
    m, waiting = FakeMachine(), agent.WaitingScreens(Symbols(*shown))
    waiting.check(m, 10.0, FRAME)
    assert m.state is State.WATCHING
    waiting.check(m, 11.5, FRAME)
    assert (m.state is State.CANDIDATE) == asks


def test_does_not_ask_while_paused():
    m, waiting = FakeMachine(), agent.WaitingScreens(Symbols("back"))
    m.paused_until = float("inf")
    for now in (10.0, 11.5, 13.0):
        waiting.check(m, now, FRAME)
    assert m.state is State.WATCHING


def test_stops_at_the_next_chapter_button():
    def deciding(d):
        return agent.StopAtChapterEnd(SimpleNamespace(decide=lambda *a: d)).decide(FRAME, [], 0)
    with pytest.raises(agent.ChapterEnd):
        deciding(decision("menu", "Go Back", "Next Chapter"))
    for d in (decision("choice", "Go", "Stay"), decision("dialogue")):
        assert deciding(d) is d


def test_retries_when_stuck_but_not_after_f9_and_not_forever():
    m, retry = FakeMachine(), agent.Retry()
    m.paused_until, retry.by_user = float("inf"), True
    for now in range(0, 100, 5):
        retry.check(m, now)
    assert m.resumed == 0
    retry.by_user = False
    for now in range(100, 2000, 5):
        m.paused_until = float("inf")
        retry.check(m, now)
    assert m.resumed == agent.MAX_RETRIES


def test_subtitles_are_read(monkeypatch):
    monkeypatch.setattr(agent, "Ocr", lambda: SimpleNamespace(blocks=lambda strip: [("Hello", Point(.5, .9))]))
    into = []
    pool = SimpleNamespace(submit=lambda fn, *a: fn(*a))
    agent.Subtitles(into, pool).feed(1.0, FRAME)
    assert into == ["Hello"]


def test_old_rejected_frames_are_deleted(make_cfg):
    cfg = make_cfg(max_rejected_frames=2)
    hands = agent.GameHands(cfg, None, None, False)
    for kind in "abcd":
        hands.save_rejected(FRAME, kind)
    left = sorted(p.name[-5] for p in (cfg.game_dir / "examples/normal_candidates").iterdir())
    assert left == ["c", "d"]


def test_a_wrong_model_download_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(detector, "ROOT", tmp_path)
    monkeypatch.setattr(detector.urllib.request, "urlretrieve", lambda url, to: to.write_bytes(b"other"))
    with pytest.raises(SystemExit):
        detector.model_file()
    assert not list((tmp_path / "models").iterdir())
